"""Numerically hardened joint CFNS+DSNS projector."""

from __future__ import annotations

import torch

from joint_cfns_dsns import JointCFNSDSNS as _JointCFNSDSNS


def _orthonormal_basis(candidate: torch.Tensor) -> torch.Tensor:
    if candidate.numel() == 0:
        return candidate[:, :0]
    u, singular, _ = torch.linalg.svd(candidate.float(), full_matrices=False)
    if singular.numel() == 0 or float(singular[0]) <= 0.0:
        return candidate[:, :0]
    keep = singular > singular[0] * 1e-6
    return u[:, keep].to(device=candidate.device, dtype=candidate.dtype).contiguous()


def _residual_basis(protected: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
    if candidate.numel() == 0:
        return candidate[:, :0]
    residual = candidate
    if protected.numel():
        residual = residual - protected @ (protected.T @ residual)
        residual = residual - protected @ (protected.T @ residual)
    basis = _orthonormal_basis(residual)
    if protected.numel() and basis.numel():
        basis = basis - protected @ (protected.T @ basis)
        basis = basis - protected @ (protected.T @ basis)
        basis = _orthonormal_basis(basis)
    return basis


class JointCFNSDSNS(_JointCFNSDSNS):
    @torch.no_grad()
    def set_stage_anchor(self, anchors=None) -> None:
        # A resumed projection must still constrain displacement from stage start.
        self._anchors = {
            name: module.weight.detach().clone() if anchors is None else anchors[name].to(module.weight)
            for name, module in self.modules.items()
        }
        self._device_bases = {}
        for name, module in self.modules.items():
            device, dtype = module.weight.device, module.weight.dtype
            uif = _orthonormal_basis(self.cfns_input[name].basis.to(device=device, dtype=dtype))
            uof = _orthonormal_basis(self.cfns_error[name].basis.to(device=device, dtype=dtype))
            uid = _orthonormal_basis(self.dsns_input[name].basis.to(device=device, dtype=dtype))
            uod = _orthonormal_basis(self.dsns_output[name].basis.to(device=device, dtype=dtype))
            bi = _residual_basis(uif, uid)
            bo = _residual_basis(uof, uod)
            self._device_bases[name] = (uif, uof, uid, uod, bi, bo)

    def stage_anchors(self):
        return self._anchors

    def state_dict(self):
        return {**super().state_dict(), "generator": self._generator.get_state()}

    def load_state_dict(self, state):
        # A dense or differently pruned basis cannot constrain this decoder.
        for field in ("cfns_input", "cfns_error", "dsns_input", "dsns_output"):
            expected = getattr(self, field)
            if set(state.get(field, {})) != set(expected):
                raise ValueError(f"Checkpoint {field} layers do not match the trainable layers")
            for name, sketch in expected.items():
                basis = state[field][name]["basis"]
                if basis.ndim != 2 or basis.shape[0] != sketch.basis.shape[0]:
                    raise ValueError(f"Checkpoint {field} basis width mismatch for {name}")
        super().load_state_dict(state)
        if "generator" in state:
            self._generator.set_state(state["generator"])

    def soft_regularization_loss(
        self,
        lambda_cfns: float = 1.0,
        lambda_dsns: float = 1.0,
        compute_diagnostics: bool = False,
    ):
        """
        对阶段累计参数更新 delta = W - W_anchor 施加可微分软约束。

        注意：
        1. 该函数不能添加 @torch.no_grad()
        2. 必须在 loss.backward() 之前调用
        3. 软正则训练时不要再调用 hard_project_parameters()
        """
        if not self._anchors:
            raise RuntimeError(
                "set_stage_anchor() must be called before training"
            )

        total_cfns_left = None
        total_cfns_right = None
        total_dsns = None
        total_numel = 0

        diagnostics = {}

        for name, module in self.modules.items():
            # anchor没有梯度，module.weight保留梯度
            delta = (module.weight - self._anchors[name]).float()

            uif, uof, uid, uod, bi, bo = self._device_bases[name]

            # 使用float32计算正则项，提高数值稳定性
            uif = uif.float()
            uof = uof.float()
            bi = bi.float()
            bo = bo.float()

            # 1. CFNS输出/误差子空间禁用分量
            if uof.numel():
                cfns_left_component = uof @ (uof.T @ delta)
            else:
                cfns_left_component = delta * 0.0

            residual = delta - cfns_left_component

            # 2. CFNS输入子空间禁用分量
            if uif.numel():
                cfns_right_component = (residual @ uif) @ uif.T
            else:
                cfns_right_component = delta * 0.0

            residual = residual - cfns_right_component

            # 3. DSNS联合子空间禁用分量
            if bo.numel() and bi.numel():
                dsns_component = (
                    bo @ (bo.T @ residual @ bi) @ bi.T
                )
            else:
                dsns_component = delta * 0.0

            cfns_left_energy = (
                cfns_left_component.square().sum()
            )
            cfns_right_energy = (
                cfns_right_component.square().sum()
            )
            dsns_energy = dsns_component.square().sum()

            if total_cfns_left is None:
                total_cfns_left = cfns_left_energy
                total_cfns_right = cfns_right_energy
                total_dsns = dsns_energy
            else:
                total_cfns_left = (
                    total_cfns_left + cfns_left_energy
                )
                total_cfns_right = (
                    total_cfns_right + cfns_right_energy
                )
                total_dsns = total_dsns + dsns_energy

            total_numel += delta.numel()

            if compute_diagnostics:
                delta_norm = (
                    delta.detach().norm().clamp_min(1e-12)
                )

                diagnostics[name] = {
                    "delta_norm": float(delta_norm),
                    "cfns_left_ratio": float(
                        cfns_left_component.detach().norm()
                        / delta_norm
                    ),
                    "cfns_right_ratio": float(
                        cfns_right_component.detach().norm()
                        / delta_norm
                    ),
                    "dsns_ratio": float(
                        dsns_component.detach().norm()
                        / delta_norm
                    ),
                    "cfns_input_rank": int(uif.shape[1]),
                    "cfns_error_rank": int(uof.shape[1]),
                    "joint_input_rank": int(bi.shape[1]),
                    "joint_output_rank": int(bo.shape[1]),
                }

        if total_numel == 0:
            raise RuntimeError(
                "No projected modules were registered"
            )

        # 按受约束参数总数归一化
        cfns_loss = (
            total_cfns_left + total_cfns_right
        ) / total_numel

        dsns_loss = total_dsns / total_numel

        regularization_loss = (
            lambda_cfns * cfns_loss
            + lambda_dsns * dsns_loss
        )

        if compute_diagnostics:
            summary = {
                "cfns_loss": float(cfns_loss.detach()),
                "dsns_loss": float(dsns_loss.detach()),
                "regularization_loss": float(
                    regularization_loss.detach()
                ),
                "layers": diagnostics,
            }
            return regularization_loss, summary

        return regularization_loss

    @torch.no_grad()
    def hard_project_parameters(self, compute_diagnostics: bool = False) -> dict:
        if not self._anchors:
            raise RuntimeError("set_stage_anchor() must be called before training")
        diagnostics = {}
        for name, module in self.modules.items():
            anchor = self._anchors[name]
            uif, uof, uid, uod, bi, bo = self._device_bases[name]
            candidate = module.weight - anchor
            projected = self.project_delta(candidate, uif, uof, bi, bo)
            module.weight.copy_(anchor + projected)
            if compute_diagnostics:
                norm = candidate.norm().clamp_min(1e-12)
                left = (uof.T @ projected).norm() if uof.numel() else projected.new_zeros(())
                right = (projected @ uif).norm() if uif.numel() else projected.new_zeros(())
                dsns = (
                    (uod.T @ projected @ uid).norm()
                    if uod.numel() and uid.numel()
                    else projected.new_zeros(())
                )
                diagnostics[name] = {
                    "cfns_left_residual": float(left / norm),
                    "cfns_right_residual": float(right / norm),
                    "dsns_block_residual": float(dsns / norm),
                    "cfns_left_absolute": float(left),
                    "cfns_right_absolute": float(right),
                    "dsns_block_absolute": float(dsns),
                    "candidate_norm": float(candidate.norm()),
                    "projected_norm": float(projected.norm()),
                    "removed_fraction": float((candidate - projected).norm() / norm),
                    "cfns_input_rank": int(uif.shape[1]),
                    "cfns_error_rank": int(uof.shape[1]),
                    "dsns_input_rank": int(uid.shape[1]),
                    "dsns_output_rank": int(uod.shape[1]),
                    "joint_input_rank": int(bi.shape[1]),
                    "joint_output_rank": int(bo.shape[1]),
                }
        return diagnostics
