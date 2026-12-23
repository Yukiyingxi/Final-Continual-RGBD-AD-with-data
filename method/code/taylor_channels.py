"""One-time pruning of the hidden channels of decoder MLPs in stage zero."""

import torch
from torch import nn


# Zero-based indices. Keep the first and last decoder blocks intact.
BLOCKS = range(1, 7)
KEEP = {"b1": 2688, "b2": 2304, "b3": 1920, "b4": 1536}


def channel_mask(score, keep):
    if not 0 < keep < score.numel():
        raise ValueError("Invalid number of channels to keep")
    if not torch.isfinite(score).all() or not (score > 0).any():
        raise ValueError("Missing or nonfinite Taylor signal, refusing to prune")
    # Stable ranking breaks ties by original channel index.
    order = torch.argsort(score, descending=True, stable=True)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[order[:keep]] = True
    return mask


class TaylorScores:
    """Accumulate mean |h * dL/dh| at the actual input of each fc2."""

    def __init__(self, decoder):
        self.sums = {}
        self.counts = {}
        self.handles = []
        for i in BLOCKS:
            fc2 = decoder[i].mlp.fc2
            self.sums[i] = fc2.weight.new_zeros(fc2.in_features, dtype=torch.float32)
            self.counts[i] = 0
            self.handles.append(fc2.register_forward_pre_hook(self._observe(i)))

    def _observe(self, i):
        def observe(module, inputs):
            h = inputs[0].detach()

            @torch.no_grad()
            def accumulate(grad):
                rows = (h * grad).reshape(-1, h.shape[-1])
                self.sums[i].add_(rows.abs_().sum(0, dtype=torch.float32))
                self.counts[i] += rows.shape[0]

            inputs[0].register_hook(accumulate)
        return observe

    def state_dict(self):
        return {"sums": self.sums, "counts": self.counts}

    def load_state_dict(self, state):
        for i in BLOCKS:
            self.sums[i].copy_(state["sums"][i])
            self.counts[i] = state["counts"][i]

    def finish(self, keep):
        for handle in self.handles:
            handle.remove()
        if not all(self.counts.values()):
            raise RuntimeError("No gradient samples for one or more decoder MLPs")
        scores = {i: (s / self.counts[i]).cpu() for i, s in self.sums.items()}
        masks = {i: channel_mask(s, keep) for i, s in scores.items()}
        return scores, masks


@torch.no_grad()
def compact_decoder(decoder, masks, optimizer, parameters):
    """Slice the same channels out of the model and StableAdamW moments.

    Keep the optimizer and scheduler objects, scalar step counters and fc2 bias.
    Update the caller's clipping list as well as the optimizer's parameter list.
    """
    replacements = {}

    def slice_parameter(layer, name, axis, idx):
        old = getattr(layer, name)
        new = nn.Parameter(old.index_select(axis, idx), requires_grad=old.requires_grad)
        setattr(layer, name, new)
        replacements[old] = new
        if old in optimizer.state:
            state = optimizer.state.pop(old)
            for key, value in state.items():
                if torch.is_tensor(value) and value.shape == old.shape:
                    state[key] = value.index_select(axis, idx)
            optimizer.state[new] = state

    for i, mask in masks.items():
        fc1, fc2 = decoder[i].mlp.fc1, decoder[i].mlp.fc2
        idx = mask.nonzero(as_tuple=True)[0].to(fc1.weight.device)
        slice_parameter(fc1, "weight", 0, idx)
        slice_parameter(fc1, "bias", 0, idx)
        slice_parameter(fc2, "weight", 1, idx)
        fc1.out_features = fc2.in_features = idx.numel()

    for group in optimizer.param_groups:
        group["params"] = [replacements.get(p, p) for p in group["params"]]
    parameters[:] = [replacements.get(p, p) for p in parameters]
