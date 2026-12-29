#!/usr/bin/env bash
set -euo pipefail

METHOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "${METHOD_DIR}/.." && pwd)"
CODE_DIR="${METHOD_DIR}/code"
PYTHON="${METHOD_DIR}/env/bin/python"
DATASET="${DATASET:-mvtec3d}"
RUNS_DIR="${METHOD_DIR}/runs"
case "$DATASET" in
  mvtec3d) DATA_DIR="${PACKAGE_DIR}/data/MVTec3D-processed" ;;
  eyecandies)
    DATA_DIR="${PACKAGE_DIR}/data/EyeCandies-processed"
    RUNS_DIR="${RUNS_DIR}/eyecandies"
    ;;
  *) echo "Expected DATASET=mvtec3d or eyecandies" >&2; exit 2 ;;
esac
DRY_RUN="${DRY_RUN:-0}"
PRUNE_MODE="${PRUNE_MODE:-mainline}"
if [[ "$PRUNE_MODE" == mainline || "$PRUNE_MODE" == baseline ]]; then
  BINARY_QK="${BINARY_QK:-1}"
else
  BINARY_QK="${BINARY_QK:-0}"
fi
W1_TRAIN_KERNEL="${W1_TRAIN_KERNEL:-qat}"
SMOKE="${SMOKE:-0}"
RESUME="${RESUME:-0}"
FROM_SHARED="${FROM_SHARED:-0}"
if [[ "$PRUNE_MODE" == b4_soft ]]; then
  FROM_B4="${FROM_B4:-1}"
else
  FROM_B4="${FROM_B4:-0}"
fi
SAVE_EVERY="${SAVE_EVERY:-1000}"
SEED="${SEED:-1}"
if [[ ! "$SEED" =~ ^[0-9]+$ || ! "$SAVE_EVERY" =~ ^[0-9]+$ || ! "$RESUME$FROM_SHARED" =~ ^[01]{2}$ ]]; then
  echo "Invalid SEED, SAVE_EVERY, RESUME or FROM_SHARED" >&2
  exit 2
fi
if [[ "$BINARY_QK" != 0 && "$BINARY_QK" != 1 ]]; then
  echo "BINARY_QK must be 0 or 1" >&2
  exit 2
fi
if [[ "$PRUNE_MODE" == mainline ]]; then
  if [[ "$BINARY_QK" != 1 || "$W1_TRAIN_KERNEL" != qat || "$FROM_SHARED" != 0 || "$FROM_B4" != 0 ]]; then
    echo "mainline requires independent B4 + soft + QAT. Use PRUNE_MODE=baseline for controls." >&2
    exit 2
  fi
elif [[ "$BINARY_QK" == 1 && ( "$PRUNE_MODE" != baseline || "$FROM_SHARED" != 0 ) ]]; then
  echo "Binary QK requires PRUNE_MODE=baseline and FROM_SHARED=0" >&2
  exit 2
fi
case "${W1_TRAIN_KERNEL}" in
  qat) ;;
  sign|dot) [[ "$BINARY_QK" == 1 ]] || { echo "Packed training requires BINARY_QK=1" >&2; exit 2; } ;;
  *) echo "Invalid W1_TRAIN_KERNEL: ${W1_TRAIN_KERNEL}" >&2; exit 2 ;;
esac
case "${PRUNE_MODE}" in
  mainline|baseline|b1|b2|b3|b4|b4_soft|shared|pair|scratch2304) ;;
  *) echo "Invalid PRUNE_MODE: ${PRUNE_MODE}" >&2; exit 2 ;;
esac
if [[ "$PRUNE_MODE" == b4_soft && ( "$FROM_SHARED" == 1 || ! "$FROM_B4" =~ ^[01]$ ) ]]; then
  echo "b4_soft expects FROM_SHARED=0 and FROM_B4=0 or 1" >&2
  exit 2
fi
case "${SMOKE}" in
  0|1) ;;
  *) echo "SMOKE must be 0 or 1" >&2; exit 2 ;;
esac

usage() {
  cat <<'EOF'
Usage: bash method/run_settings.sh {10-0|9-1|6-4|6-1x4|all}

DATASET=mvtec3d (default) or eyecandies. EyeCandies has its own output tree.
6-1x4 writes per-image panels and scores for each incremental stage.

Settings:
  10-0    Train all ten categories jointly in one stage.
  9-1     Train the first nine categories, then add tire.
  6-4     Train the first six categories, then add the remaining four.
  6-1x4   Train the first six, then add peach, potato, rope and tire one by one.
  all     Run all four settings sequentially.

BINARY_QK=1 (default) uses binary Q/K projection weights in decoder blocks 2-7.
W1_TRAIN_KERNEL=qat (default), dot or sign. Packed runs use runs/w1train_<kernel>/.
PRUNE_MODE=mainline (default) trains B4 + soft CFNS/DSNS + QAT, evaluates packed sign.
Use PRUNE_MODE=baseline for dense QK controls or experimental training kernels.
BINARY_QK=0 selects the full-precision control or enables the legacy G modes below.
PRUNE_MODE=baseline, b1/b2/b3/b4 (Taylor 2688/2304/1920/1536), scratch2304
PRUNE_MODE=pair trains a shared prefix once, then forks B3 and B4 sequentially.
PRUNE_MODE=b4_soft imports this setting's B4 Stage 0 and trains with soft CFNS/DSNS.
Set FROM_B4=0 to train b4_soft from scratch. Use RESUME=1 for interrupted runs.
PRUNE_MODE=shared stops at pre_prune.pth. Set FROM_SHARED=1 for individual forks.
RESUME=1 continues an interrupted run or pair. SEED=1 and SAVE_EVERY=1000 by default.
SMOKE=1 runs 4 base and 3 mainline incremental steps (2 for controls), stopping after stage 1.
Set DRY_RUN=1 to print the exact commands without creating files or training.
EOF
}

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi

case "$1" in
  10-0|9-1|6-4|6-1x4) SETTINGS=("$1") ;;
  all) SETTINGS=(10-0 9-1 6-4 6-1x4) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

if [[ "${DRY_RUN}" != 1 && ! -x "${PYTHON}" ]]; then
  echo "Missing tested Python environment: ${PYTHON}" >&2
  exit 3
fi
if [[ "${DRY_RUN}" != 1 && ! -d "${DATA_DIR}" ]]; then
  echo "Missing processed MVTec3D dataset: ${DATA_DIR}" >&2
  exit 4
fi

output_for() {
  local prefix=""
  if [[ "$BINARY_QK" == 1 ]]; then prefix="binary_qk_"; fi
  if [[ "$2" != baseline && "$2" != mainline ]]; then prefix="${2}_"; fi
  if [[ "${SMOKE}" == 1 ]]; then prefix="smoke_${prefix}"; fi
  if [[ "$2" == mainline ]]; then prefix="mainline/${prefix}"; fi
  if [[ "$W1_TRAIN_KERNEL" != qat ]]; then prefix="w1train_${W1_TRAIN_KERNEL}/${prefix}"; fi
  printf '%s/%s%s_seed%s' "${RUNS_DIR}" "${prefix}" "$1" "${SEED}"
}

run_one() {
  local setting="$1" mode="$2" source="$3"
  local output_dir
  output_dir="$(output_for "${setting}" "${mode}")"
  if [[ "$mode" == b4_soft || "$mode" == mainline ]]; then mode=b4; fi
  local -a command=(
    "${PYTHON}" train_mvtec3d_jitter_class_continual.py
    --setting "${setting}" --prune-mode "${mode}"
    --dataset "${DATASET}" --data-path "${DATA_DIR}"
    --output-dir "${output_dir}"
    --backbone dinov2reg_vit_base_14
    --device cuda:0
    --image-size 448 --crop-size 392 --metric-size 256
    --batch-size 16 --eval-batch-size 16 --collect-batch-size 4 --workers 4
    --learning-rate 0.002 --dropout 0.4
    --class-loss-weight 1.0
    --feature-jitter-scale 20 --feature-jitter-prob 1
    --cfns-energy 0.995 --cfns-rank 128 --cfns-rows 512
    --dsns-energy 0.97 --dsns-rank 32 --dsns-rows 128
    --rows-per-call 32 --seed "${SEED}" --save-every "${SAVE_EVERY}"
  )
  if [[ "$PRUNE_MODE" == b4_soft || "$PRUNE_MODE" == mainline ]]; then
    command+=(--regularization soft --lambda-cfns 3000 --lambda-dsns 1000000)
  fi
  if [[ "$BINARY_QK" == 1 ]]; then
    command+=(--binary-qk --w1-train-kernel "${W1_TRAIN_KERNEL}")
  fi
  if [[ "${SMOKE}" == 1 ]]; then
    local incremental=2
    if [[ "$PRUNE_MODE" == mainline ]]; then incremental=3; fi
    command+=(--base-iters 4 --incremental-iters "$incremental" --prune-at 3 --score-iters 2
              --collect-batches 1 --stop-after-stage 1 --log-every 1)
  else
    command+=(--base-iters 40000 --incremental-iters 5000 --prune-at 32000
              --score-iters 2000 --collect-batches 16 --log-every 100)
  fi

  if [[ "$DRY_RUN" != 1 ]]; then
    mkdir -p "${output_dir}"
    exec 9>"${output_dir}/.train.lock"
    flock -n 9 || { echo "Run already active: $output_dir" >&2; exit 5; }
  fi
  if [[ "$RESUME" == 1 ]] && { [[ -f "$output_dir/args.json" ]] || compgen -G "${output_dir}/*.pth" >/dev/null; }; then
    command+=(--resume auto)
  elif [[ "$PRUNE_MODE" == b4_soft && "$FROM_B4" == 1 ]]; then
    local base_dir
    base_dir="$(output_for "$setting" b4)"
    if [[ "$DRY_RUN" != 1 && ( ! -f "$base_dir/stage_0_checkpoint.pth" || ! -f "$base_dir/metrics.csv" ) ]]; then
      echo "Missing B4 Stage 0 checkpoint or metrics.csv in $base_dir. Use FROM_B4=0 to train from scratch." >&2
      exit 6
    fi
    command+=(--from-b4-stage0 "$base_dir/stage_0_checkpoint.pth")
  elif [[ -n "$source" ]]; then
    command+=(--from-shared "$source")
  fi
  printf 'setting=%s output=%s\n' "${setting}" "${output_dir}"
  printf 'cd %q &&' "${CODE_DIR}"
  printf ' %q' "${command[@]}"
  printf '\n'
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  (
    cd "${CODE_DIR}"
    "${command[@]}"
  )
}

if [[ "$FROM_SHARED" == 1 && ( "$PRUNE_MODE" == shared || "$PRUNE_MODE" == scratch2304 ) ]]; then
  echo "FROM_SHARED requires a Taylor or baseline target" >&2
  exit 2
fi
for setting in "${SETTINGS[@]}"; do
  # These two protocols have the same ordered stage-0 split.
  base="$setting"
  if [[ "$base" == 6-1x4 ]]; then base=6-4; fi
  shared="$(output_for "$base" shared)/pre_prune.pth"
  if [[ "$PRUNE_MODE" == pair || "$PRUNE_MODE" == shared ]]; then
    if [[ ! -f "$shared" ]]; then
      (run_one "$base" shared "")
    else
      echo "Reusing shared checkpoint $shared"
    fi
    if [[ "$PRUNE_MODE" == pair ]]; then
      (run_one "$setting" b3 "$shared")
      (run_one "$setting" b4 "$shared")
    fi
  elif [[ "$FROM_SHARED" == 1 ]]; then
    (run_one "$setting" "$PRUNE_MODE" "$shared")
  else
    (run_one "$setting" "$PRUNE_MODE" "")
  fi
done
