"""Model parameter vectorization and aggregation helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

import torch


TensorDict = OrderedDict


def clone_state_dict(state_dict: Mapping[str, torch.Tensor]) -> TensorDict:
    return OrderedDict((key, value.detach().clone()) for key, value in state_dict.items())


def subtract_state_dicts(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> TensorDict:
    out = OrderedDict()
    for key in left.keys():
        if not torch.is_floating_point(left[key]):
            continue
        left_tensor = left[key].detach()
        right_tensor = right[key].detach().to(device=left_tensor.device, dtype=left_tensor.dtype)
        out[key] = left_tensor - right_tensor
    return out


def add_delta_to_state(
    state: Mapping[str, torch.Tensor],
    delta: Mapping[str, torch.Tensor],
    scale: float = 1.0,
) -> TensorDict:
    out: TensorDict = OrderedDict()
    for key, value in state.items():
        if key in delta and torch.is_floating_point(value):
            out[key] = value.detach() + scale * delta[key].to(device=value.device, dtype=value.dtype)
        else:
            out[key] = value.detach().clone()
    return out


def trainable_state_keys(state_dict: Mapping[str, torch.Tensor]) -> list[str]:
    return [key for key, value in state_dict.items() if torch.is_floating_point(value)]


def flatten_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    keys: list[str] | None = None,
) -> tuple[torch.Tensor, list[tuple[str, torch.Size, torch.dtype, torch.device]]]:
    if keys is None:
        keys = trainable_state_keys(state_dict)
    metadata: list[tuple[str, torch.Size, torch.dtype, torch.device]] = []
    flat_parts: list[torch.Tensor] = []
    for key in keys:
        tensor = state_dict[key].detach()
        metadata.append((key, tensor.shape, tensor.dtype, tensor.device))
        flat_parts.append(tensor.reshape(-1).float().cpu())
    if not flat_parts:
        return torch.empty(0), metadata
    return torch.cat(flat_parts), metadata


def unflatten_to_state_dict(
    flat: torch.Tensor,
    metadata: list[tuple[str, torch.Size, torch.dtype, torch.device]],
    template: Mapping[str, torch.Tensor] | None = None,
) -> TensorDict:
    out: TensorDict = OrderedDict()
    offset = 0
    for key, shape, dtype, device in metadata:
        size = int(torch.tensor(shape).prod().item()) if len(shape) > 0 else 1
        piece = flat[offset : offset + size].reshape(shape).to(device=device, dtype=dtype)
        out[key] = piece
        offset += size
    if template is not None:
        for key, value in template.items():
            if key not in out:
                out[key] = value.detach().clone()
    return out


def state_l2_norm(state_dict: Mapping[str, torch.Tensor]) -> float:
    total = 0.0
    for value in state_dict.values():
        if torch.is_floating_point(value):
            total += float(torch.sum(value.detach().float().cpu() ** 2).item())
    return total ** 0.5


def cosine_similarity_state(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor]) -> float:
    left_flat, _ = flatten_state_dict(left)
    right_flat, _ = flatten_state_dict(right)
    if left_flat.numel() == 0 or right_flat.numel() == 0:
        return 0.0
    denom = torch.linalg.norm(left_flat) * torch.linalg.norm(right_flat)
    if float(denom.item()) == 0.0:
        return 0.0
    return float(torch.dot(left_flat, right_flat).item() / denom.item())
