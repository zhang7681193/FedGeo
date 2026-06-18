"""Per-sample model-output artifacts for FedRisk."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fedgeo.config import get_cfg
from fedgeo.fl.client import FederatedClient
from fedgeo.utils.params import clone_state_dict


def resolve_fedrisk_artifacts_dir(run_dir: str | Path, config: Mapping[str, Any]) -> Path:
    """Resolve the configured FedRisk artifact directory for one method run."""
    configured = get_cfg(
        config,
        "fedrisk_artifacts_dir",
        get_cfg(config, "fedrisk.artifacts_dir", "fedrisk_artifacts"),
    )
    path = Path(str(configured))
    if not path.is_absolute():
        path = Path(run_dir) / path
    path.mkdir(parents=True, exist_ok=True)
    return path


@torch.no_grad()
def export_fedrisk_model_outputs(
    *,
    run_dir: str | Path,
    round_id: int,
    model: torch.nn.Module,
    clients: Sequence[FederatedClient],
    config: Mapping[str, Any],
    device: torch.device | str,
    num_classes: int,
    client_state_overrides: Mapping[int, Mapping[str, torch.Tensor]] | None = None,
) -> Path | None:
    """Export raw logits and visual features for FedRisk conformal evaluation.

    The calibration/test split is made inside each client's eval dataset, so
    `cal_*` and `test_*` arrays never share samples for the same client.
    """
    if not bool(get_cfg(config, "fedrisk.enabled", True)):
        return None

    output_dir = resolve_fedrisk_artifacts_dir(run_dir, config)
    device = torch.device(device)
    model = model.to(device)
    model_was_training = model.training
    model.eval()

    include_features = bool(get_cfg(config, "fedrisk.include_features", True))
    batch_size = int(get_cfg(config, "data.batch_size", 64))
    num_workers = int(get_cfg(config, "data.num_workers", 0))
    pin_memory = bool(get_cfg(config, "data.pin_memory", False))

    cal = _empty_split()
    test = _empty_split()
    feature_dim: int | None = None
    corruption_seen = False

    for client in clients:
        restore_state = _apply_client_state_override(model, client, client_state_overrides)
        cal_indices, test_indices = _split_eval_indices(client, config)
        try:
            feature_dim, corruption_seen = _collect_client_split(
                target=cal,
                model=model,
                dataset=client.test_dataset,
                indices=cal_indices,
                client_id=client.client_id,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=pin_memory,
                include_features=include_features,
                feature_dim=feature_dim,
                corruption_seen=corruption_seen,
            )
            feature_dim, corruption_seen = _collect_client_split(
                target=test,
                model=model,
                dataset=client.test_dataset,
                indices=test_indices,
                client_id=client.client_id,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=pin_memory,
                include_features=include_features,
                feature_dim=feature_dim,
                corruption_seen=corruption_seen,
            )
        finally:
            if restore_state is not None:
                model.load_state_dict(restore_state, strict=True)

    if model_was_training:
        model.train()

    feature_dim = int(feature_dim or 0)
    arrays: dict[str, np.ndarray] = {
        "cal_logits": _cat_2d(cal["logits"], width=num_classes, dtype=np.float32),
        "cal_labels": _cat_1d(cal["labels"], dtype=np.int64),
        "cal_client_ids": _cat_1d(cal["client_ids"], dtype=np.int64),
        "test_logits": _cat_2d(test["logits"], width=num_classes, dtype=np.float32),
        "test_labels": _cat_1d(test["labels"], dtype=np.int64),
        "test_client_ids": _cat_1d(test["client_ids"], dtype=np.int64),
    }
    if include_features:
        arrays["cal_features"] = _cat_2d(cal["features"], width=feature_dim, dtype=np.float32)
        arrays["test_features"] = _cat_2d(test["features"], width=feature_dim, dtype=np.float32)
    if corruption_seen:
        arrays["cal_corruption_severity"] = _cat_1d(cal["corruption_severity"], dtype=np.int64)
        arrays["test_corruption_severity"] = _cat_1d(test["corruption_severity"], dtype=np.int64)

    class_names = _infer_class_names(config, clients, num_classes)
    if class_names:
        arrays["class_names"] = np.asarray(class_names, dtype=str)

    output_path = output_dir / f"model_outputs_round_{round_id}.npz"
    np.savez_compressed(output_path, **arrays)
    return output_path


def _apply_client_state_override(
    model: torch.nn.Module,
    client: FederatedClient,
    client_state_overrides: Mapping[int, Mapping[str, torch.Tensor]] | None,
) -> dict[str, torch.Tensor] | None:
    if not client_state_overrides:
        return None
    overrides = client_state_overrides.get(int(client.client_id))
    if not overrides:
        return None
    restore = clone_state_dict(model.state_dict())
    merged = clone_state_dict(model.state_dict())
    for key, value in overrides.items():
        if key not in merged:
            continue
        target = merged[key]
        merged[key] = value.detach().clone().to(device=target.device, dtype=target.dtype)
    model.load_state_dict(merged, strict=True)
    return dict(restore)


def _empty_split() -> dict[str, list[np.ndarray]]:
    return {
        "logits": [],
        "labels": [],
        "client_ids": [],
        "features": [],
        "corruption_severity": [],
    }


def _split_eval_indices(client: FederatedClient, config: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    n = len(client.test_dataset)
    if n <= 0:
        return [], []
    indices = np.arange(n, dtype=np.int64)
    mode = str(get_cfg(config, "fedrisk.split_mode", "prefix")).lower()
    if mode == "random":
        seed = int(get_cfg(config, "run.seed", 0)) + int(get_cfg(config, "fedrisk.split_seed_offset", 7919))
        rng = np.random.default_rng(seed + int(client.client_id))
        rng.shuffle(indices)

    if n == 1:
        return [], indices.tolist()

    cal_fraction = float(get_cfg(config, "fedrisk.cal_fraction", 0.5))
    cal_fraction = min(max(cal_fraction, 0.0), 1.0)
    cal_count = int(round(n * cal_fraction))
    cal_count = min(max(1, cal_count), n - 1)
    return indices[:cal_count].tolist(), indices[cal_count:].tolist()


def _collect_client_split(
    *,
    target: dict[str, list[np.ndarray]],
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    indices: list[int],
    client_id: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    include_features: bool,
    feature_dim: int | None,
    corruption_seen: bool,
) -> tuple[int | None, bool]:
    if not indices:
        return feature_dim, corruption_seen

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    for batch in loader:
        inputs, labels, corruption = _unpack_batch(batch)
        inputs = inputs.to(device)
        labels = labels.to(device).view(-1).long()
        logits, features = _forward_raw(model, inputs, include_features=include_features)
        labels_np = labels.detach().cpu().numpy().reshape(-1).astype(np.int64)
        target["logits"].append(logits.detach().cpu().float().numpy().astype(np.float32))
        target["labels"].append(labels_np)
        target["client_ids"].append(np.full(labels_np.shape, int(client_id), dtype=np.int64))
        if features is not None:
            features_np = features.detach().cpu().float().numpy().astype(np.float32)
            if features_np.ndim > 2:
                features_np = features_np.reshape(features_np.shape[0], -1)
            feature_dim = int(features_np.shape[1]) if features_np.ndim == 2 else 0
            target["features"].append(features_np)
        if corruption is not None:
            corruption_np = torch.as_tensor(corruption).detach().cpu().numpy().astype(np.int64)
            target["corruption_severity"].append(corruption_np.reshape(-1))
            corruption_seen = True
    return feature_dim, corruption_seen


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, Any | None]:
    if isinstance(batch, Mapping):
        inputs = batch.get("image", batch.get("inputs", batch.get("x")))
        labels = batch.get("label", batch.get("labels", batch.get("y")))
        corruption = batch.get("corruption_severity", batch.get("severity"))
        if inputs is None or labels is None:
            raise ValueError("FedRisk artifact export requires image/input and label fields.")
        return inputs, labels, corruption
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        corruption = None
        if len(batch) >= 3:
            extra = batch[2]
            if isinstance(extra, Mapping):
                corruption = extra.get("corruption_severity", extra.get("severity"))
            else:
                corruption = extra
        return batch[0], batch[1], corruption
    raise ValueError("FedRisk artifact export expects batches as (inputs, labels, ...).")


def _forward_raw(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    include_features: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if include_features:
        try:
            outputs = model(inputs, return_features=True)
        except TypeError:
            outputs = None
        if isinstance(outputs, tuple) and len(outputs) == 2:
            return outputs[0], outputs[1]
        if hasattr(model, "extract_features"):
            features = model.extract_features(inputs)
            return model(inputs), features
    return model(inputs), None


def _cat_2d(chunks: list[np.ndarray], *, width: int, dtype) -> np.ndarray:
    if chunks:
        return np.concatenate(chunks, axis=0).astype(dtype, copy=False)
    return np.zeros((0, width), dtype=dtype)


def _cat_1d(chunks: list[np.ndarray], *, dtype) -> np.ndarray:
    if chunks:
        return np.concatenate(chunks, axis=0).reshape(-1).astype(dtype, copy=False)
    return np.zeros((0,), dtype=dtype)


def _infer_class_names(
    config: Mapping[str, Any],
    clients: Sequence[FederatedClient],
    num_classes: int,
) -> list[str]:
    configured = list(get_cfg(config, "data.class_names", []) or [])
    if configured:
        return [str(name) for name in configured[:num_classes]]

    for client in clients:
        dataset = _unwrap_dataset(client.test_dataset)
        if hasattr(dataset, "classes"):
            names = list(getattr(dataset, "classes"))
            if names:
                return [str(name) for name in names[:num_classes]]
        if hasattr(dataset, "class_to_idx"):
            class_to_idx = dict(getattr(dataset, "class_to_idx"))
            ordered = sorted(class_to_idx.items(), key=lambda item: int(item[1]))
            if ordered:
                return [str(name) for name, _idx in ordered[:num_classes]]
    return []


def _unwrap_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset
