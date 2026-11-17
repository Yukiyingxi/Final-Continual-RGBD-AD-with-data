"""Check the training entry point and soft regularization without dataset files."""

import argparse
import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

CODE = Path(__file__).resolve().parent / "method" / "code"
sys.path.insert(0, str(CODE))

from joint_cfns_dsns_v2 import JointCFNSDSNS


def check_soft_loss():
    model = nn.Sequential(nn.Linear(3, 3, bias=False))
    bank = JointCFNSDSNS(model)
    basis = torch.eye(3)
    bank.cfns_input["0"].basis = basis[:, :1]
    bank.cfns_error["0"].basis = basis[:, :1]
    bank.dsns_input["0"].basis = basis[:, 1:2]
    bank.dsns_output["0"].basis = basis[:, 1:2]
    bank.set_stage_anchor()

    weight = model[0].weight
    loss = bank.soft_regularization_loss(2.0, 3.0)
    loss.backward()
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
    weight.grad = None

    delta = torch.arange(1.0, 10.0).reshape(3, 3)
    with torch.no_grad():
        weight.add_(delta)
    loss = bank.soft_regularization_loss(2.0, 3.0)
    loss.backward()

    cfns = torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    dsns = torch.zeros_like(delta)
    dsns[1, 1] = 5.0
    torch.testing.assert_close(loss, (2 * cfns.square().sum() + 3 * dsns.square().sum()) / 9)
    torch.testing.assert_close(weight.grad, (4 * cfns + 6 * dsns) / 9)

    uif, uof, _, _, bi, bo = bank._device_bases["0"]
    removed = delta - bank.project_delta(delta, uif, uof, bi, bo)
    torch.testing.assert_close(removed, cfns + dsns)


def check_training_entry():
    script = CODE / "train_mvtec3d_jitter_class_continual.py"
    result = subprocess.run(
        [sys.executable, "-E", script.name, "--help"],
        cwd=CODE,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    for option in ("--lambda-cfns", "--lambda-dsns"):
        if option not in result.stdout:
            raise RuntimeError(f"Missing option in training CLI: {option}")

    import train_mvtec3d_jitter_class_continual as training

    args = SimpleNamespace(
        backbone="dinov2reg_vit_base_14", dropout=0.4,
        linear_attention_eps=1e-8, feature_jitter_scale=20.0,
        feature_jitter_prob=1.0,
    )
    # Exercise the real model factory without downloading pretrained weights.
    with patch.object(training.vit_encoder, "load", return_value=nn.Identity()):
        model = training.build_model(args, torch.device("cpu"))
    assert isinstance(model, training.DinomalyRGBDJitterClass)
    assert model.classifier.out_features == len(training.CATEGORIES)
    check_incremental_stage(training)


def check_incremental_stage(training):
    model = nn.Module()
    model.bottleneck = nn.Linear(2, 2, bias=False)
    model.decoder = nn.Identity()
    model.classifier = nn.Linear(2, len(training.CATEGORIES), bias=False)
    parameters = training.configure_continual_trainability(model)
    bank = JointCFNSDSNS(model, exclude_prefixes=("classifier.",))
    bank.cfns_input["bottleneck"].basis = torch.eye(2)
    before = model.classifier.weight.detach().clone()

    labels = torch.tensor([1, 1])
    data = torch.ones(2, 2)
    dataset = torch.utils.data.TensorDataset(data, labels, labels, labels, labels)
    args = SimpleNamespace(
        seed=1, batch_size=2, workers=0, learning_rate=0.002,
        device=torch.device("cpu"), lambda_cfns=3000, lambda_dsns=1000000,
        log_every=100,
    )

    def toy_loss(model, image, labels, *_):
        logits = model.classifier(model.bottleneck(image))
        loss = training.local_classification_loss(logits, labels, ["bagel", "cable_gland"])
        return loss, loss.new_zeros(()), loss, {
            "jitter_rms": loss.new_zeros(()),
            "feature_rms": loss.new_ones(()),
        }

    stage_args = (
        model, parameters, bank, [dataset], ["cable_gland"],
        ["bagel", "cable_gland"], 1, 2, args, logging.getLogger(__name__),
    )
    with patch.object(training, "compute_loss", side_effect=toy_loss):
        diagnostics = training.train_stage(*stage_args)
    torch.testing.assert_close(model.classifier.weight[0], before[0], atol=0, rtol=0)
    torch.testing.assert_close(model.classifier.weight[2:], before[2:], atol=0, rtol=0)
    assert not torch.equal(model.classifier.weight[1], before[1])
    assert diagnostics["cfns_right"] > 0

    args.batch_size = 3
    try:
        training.train_stage(*stage_args)
    except ValueError as error:
        assert "cannot form a full batch" in str(error)
    else:
        raise AssertionError("Expected an undersized training set to fail immediately")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true", help="Run the PyTorch-only loss check")
    args = parser.parse_args()
    torch.manual_seed(1)
    check_soft_loss()
    print("PASS: soft loss, gradients, and hard-projection decomposition", flush=True)
    if not args.core_only:
        check_training_entry()
        print("PASS: training CLI, model construction, and synthetic incremental stage")


if __name__ == "__main__":
    main()
