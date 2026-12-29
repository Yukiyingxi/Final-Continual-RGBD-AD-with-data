"""Launch four independent Linux tmux jobs, with a barrier between datasets."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess as sp
import sys
import time


METHOD = Path(__file__).resolve().parent
ROOT = METHOD.parent
RUNS = METHOD / "runs"
SETTINGS = ("10-0", "9-1", "6-4", "6-1x4")
SPLITS = {"10-0": [10], "9-1": [9, 10], "6-4": [6, 10], "6-1x4": [6, 7, 8, 9, 10]}
DATA = {"mvtec3d": "MVTec3D-processed", "eyecandies": "EyeCandies-processed"}


def session(setting):
    return "main_" + setting.replace("-", "_")


def folder(dataset, setting):
    base = RUNS if dataset == "mvtec3d" else RUNS / dataset
    return base / "mainline" / f"binary_qk_{setting}_seed1"


def idle_devices():
    def query(field, columns):
        return sp.check_output(["nvidia-smi", "--query-" + field + "=" + columns,
                                "--format=csv,noheader,nounits"], text=True).splitlines()

    busy = {x.strip() for x in query("compute-apps", "gpu_uuid")}
    devices = {}
    for line in query("gpu", "index,uuid,memory.used,memory.total,utilization.gpu"):
        index, uuid, used, total, util = map(str.strip, line.split(","))
        if uuid not in busy and int(used) < 512 and int(total) >= 22000 and int(util) <= 5:
            devices[int(index)] = uuid
    return devices


def verify(dataset, setting):
    directory = folder(dataset, setting)
    config = json.loads((directory / "args.json").read_text())
    expected = dict(dataset=dataset, setting=setting, seed=1, binary_qk=True, prune_mode="b4",
                    w1_train_kernel="qat", regularization="soft", lambda_cfns=3000, lambda_dsns=1000000,
                    base_iters=40000, incremental_iters=5000, prune_at=32000, score_iters=2000,
                    classifier_restore="stage_anchor_index_copy_checked_v1")
    wrong = [k for k, v in expected.items() if config.get(k) != v]
    if wrong:
        raise RuntimeError(f"{directory}: incompatible settings {wrong}")
    with (directory / "metrics.csv").open(newline="", encoding="utf-8-sig") as stream:
        metrics = list(csv.DictReader(stream))
    for stage, size in enumerate(SPLITS[setting]):
        names = [name for task in config["tasks"][:stage+1] for name in task]
        rows = [row for row in metrics if int(row["stage"]) == stage]
        valid = (len(names) == size and sorted(r["class"] for r in rows) == sorted(names + ["Mean"])
                 and all(math.isfinite(float(r[k])) for r in rows
                         for k in ("i_auroc", "i_aupr", "p_auroc", "p_aupr", "aupro", "class_acc")))
        if not valid or not (directory / f"stage_{stage}_checkpoint.pth").stat().st_size:
            raise RuntimeError(f"{directory}: incomplete stage {stage}")
        if setting == "6-1x4" and stage:
            dest = directory / "visualizations" / f"stage_{stage}"
            with (dest / "index.csv").open(newline="", encoding="utf8") as stream:
                images = list(csv.DictReader(stream))
            if {r["category"] for r in images} != set(names) or not all(
                    (dest / r[k]).stat().st_size for r in images for k in ("panel", "score_map")):
                raise RuntimeError(f"{directory}: incomplete visualizations for {stage}")


def worker(batch, setting, index):
    def report(message):
        text = time.strftime("%F %T") + f" {setting} GPU {index} " + message
        print(text, flush=True)
        with (batch / (setting + ".log")).open("a") as f:
            print(text, file=f)

    for dataset in DATA:
        marker = batch / f"{dataset}_{setting}.ok"
        if marker.exists():
            verify(dataset, setting)
            continue
        if dataset == "eyecandies":
            report("Waiting for all four verified MVTec3D runs")
            while not all((batch / f"mvtec3d_{s}.ok").exists() for s in SETTINGS):
                time.sleep(30)
        report(f"{dataset} waiting for an idle device")
        while True:
            uuid = idle_devices().get(index)
            if uuid:
                break
            time.sleep(30)
        report(f"{dataset} start: {folder(dataset, setting)}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, DATASET=dataset,
                   PRUNE_MODE="mainline", BINARY_QK="1", W1_TRAIN_KERNEL="qat",
                   FROM_SHARED="0", FROM_B4="0", SEED="1", SAVE_EVERY="1000",
                   SMOKE="0", DRY_RUN="0", RESUME="1", PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        cmd = ["bash", "method/run_settings.sh", setting]
        with (batch / f"{dataset}_{setting}.log").open("a") as f:
            with sp.Popen(cmd, env=env, cwd=ROOT, stdout=sp.PIPE, stderr=sp.STDOUT, text=True) as p:
                for line in p.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
            if p.returncode:
                raise sp.CalledProcessError(p.returncode, cmd)
        verify(dataset, setting)
        marker.touch()
        report(f"{dataset} verified")
    report("Complete")


def launch(batch, gpus):
    if len(set(gpus)) != 4:
        raise ValueError("Choose four distinct GPUs")
    mapping = dict(zip(SETTINGS, gpus))
    live = sp.run(["tmux", "list-sessions", "-F", "#S"], text=True, capture_output=True)
    sessions = set(live.stdout.splitlines())
    if any(session(s) in sessions for s in SETTINGS):
        raise RuntimeError("A mainline tmux session already exists")
    for name in DATA.values():
        if not (ROOT / "data" / name).is_dir():
            raise FileNotFoundError(name)
    if not set(gpus) <= idle_devices().keys():
        raise RuntimeError("One or more selected GPUs are busy")
    for dataset in DATA:
        for setting in SETTINGS:
            path = folder(dataset, setting)
            if path.exists() and any(path.iterdir()):
                raise FileExistsError(f"Use worker mode to resume the existing batch: {path}")
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "devices.json").write_text(json.dumps(mapping, indent=2))
    for setting, index in mapping.items():
        name = session(setting)
        sp.run(["tmux", "new-session", "-d", "-s", name, "-c", str(ROOT),
                sys.executable, "-u", str(Path(__file__).resolve()), "--worker", setting], check=True)
        print(name, "GPU", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--launch", nargs=4, type=int, metavar="GPU")
    group.add_argument("--worker", choices=SETTINGS)
    options = parser.parse_args()
    batch = RUNS / "mainline" / "batch_seed1"
    if options.launch:
        launch(batch, options.launch)
    else:
        index = json.loads((batch / "devices.json").read_text())[options.worker]
        try:
            worker(batch, options.worker, index)
        except Exception as exc:
            (batch / (options.worker + ".error")).write_text(str(exc))
            raise
