"""Federated client abstraction."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fedgeo.config import get_cfg
from fedgeo.fl.state import ClientUpdate
from fedgeo.geometry.signature import ClientVisualSignature, compute_client_visual_signature
from fedgeo.utils.params import clone_state_dict, subtract_state_dicts


class FederatedClient:
    """A client owns local train/test data and local optimization."""

    def __init__(
        self,
        client_id: int,
        train_dataset: Dataset,
        test_dataset: Dataset,
        config: Mapping[str, Any],
    ) -> None:
        self.client_id = client_id
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.config = config

        batch_size = int(get_cfg(config, "data.batch_size", 64))
        num_workers = int(get_cfg(config, "data.num_workers", 0))
        pin_memory = bool(get_cfg(config, "data.pin_memory", False))
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        self.eval_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    @property
    def num_samples(self) -> int:
        return len(self.train_dataset)

    def compute_signature(
        self,
        model: torch.nn.Module,
        round_id: int,
        num_classes: int,
        device: torch.device | str,
    ) -> ClientVisualSignature:
        max_batches = get_cfg(self.config, "geometry.max_batches", None)
        return compute_client_visual_signature(
            model=model,
            dataloader=self.train_loader,
            client_id=self.client_id,
            round_id=round_id,
            num_classes=num_classes,
            device=device,
            max_batches=max_batches,
        )

    def train(
        self,
        global_model: torch.nn.Module,
        device: torch.device | str,
        fedprox_mu: float | None = None,
        proto_anchors: Mapping[int, torch.Tensor] | None = None,
        proto_reg_lambda: float = 0.0,
        state_overrides: Mapping[str, torch.Tensor] | None = None,
        return_state: bool = False,
        scaffold_global_control: Mapping[str, torch.Tensor] | None = None,
        scaffold_client_control: Mapping[str, torch.Tensor] | None = None,
        local_lr: float | None = None,
        local_momentum: float | None = None,
        local_weight_decay: float | None = None,
    ) -> ClientUpdate:
        device = torch.device(device)
        local_model = copy.deepcopy(global_model).to(device)
        if state_overrides:
            merged_state = clone_state_dict(local_model.state_dict())
            for key, value in state_overrides.items():
                if key in merged_state:
                    merged_state[key] = value.detach().clone().to(device=merged_state[key].device, dtype=merged_state[key].dtype)
            local_model.load_state_dict(merged_state, strict=True)
        global_state = clone_state_dict(local_model.state_dict())
        local_model.train()
        parameter_names = [name for name, _param in local_model.named_parameters()]
        use_scaffold = scaffold_global_control is not None or scaffold_client_control is not None

        optimizer_name = str(get_cfg(self.config, "training.optimizer", "sgd")).lower()
        lr = float(get_cfg(self.config, "training.lr", 0.05)) if local_lr is None else float(local_lr)
        weight_decay = (
            float(get_cfg(self.config, "training.weight_decay", 0.0))
            if local_weight_decay is None
            else float(local_weight_decay)
        )
        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(local_model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            momentum = float(get_cfg(self.config, "training.momentum", 0.0)) if local_momentum is None else float(local_momentum)
            optimizer = torch.optim.SGD(
                local_model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )

        criterion = torch.nn.CrossEntropyLoss()
        local_epochs = int(get_cfg(self.config, "training.local_epochs", 1))
        if fedprox_mu is None:
            fedprox_mu = float(get_cfg(self.config, "training.fedprox_mu", 0.0))
        global_params = [param.detach().clone().to(device) for param in local_model.parameters()]
        anchors = _prepare_proto_anchors(proto_anchors, device)
        proto_reg_lambda = max(float(proto_reg_lambda), 0.0)

        total_loss = 0.0
        total_proto_reg = 0.0
        total_correct = 0
        total_seen = 0
        local_steps = 0
        for _ in range(local_epochs):
            for inputs, targets in self.train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device).view(-1).long()
                optimizer.zero_grad(set_to_none=True)
                logits, features = _forward_with_optional_features(
                    local_model,
                    inputs,
                    need_features=bool(anchors) and proto_reg_lambda > 0.0,
                )
                loss = criterion(logits, targets)
                if fedprox_mu > 0:
                    prox = torch.zeros((), device=device)
                    for param, global_param in zip(local_model.parameters(), global_params):
                        prox = prox + torch.sum((param - global_param) ** 2)
                    loss = loss + 0.5 * fedprox_mu * prox
                proto_reg = torch.zeros((), device=device)
                if features is not None and anchors and proto_reg_lambda > 0.0:
                    proto_reg = _prototype_regularization(features, targets, anchors)
                    loss = loss + proto_reg_lambda * proto_reg
                loss.backward()
                if use_scaffold:
                    _apply_scaffold_gradient_correction(
                        model=local_model,
                        global_control=scaffold_global_control,
                        client_control=scaffold_client_control,
                        device=device,
                    )
                optimizer.step()
                local_steps += 1

                batch_size = int(targets.numel())
                total_loss += float(loss.detach().item()) * batch_size
                total_proto_reg += float(proto_reg.detach().item()) * batch_size
                total_correct += int((logits.argmax(dim=1) == targets).sum().item())
                total_seen += batch_size

        local_state = clone_state_dict(local_model.state_dict())
        delta = subtract_state_dicts(local_state, global_state)
        control_delta = None
        if use_scaffold:
            control_delta = _scaffold_control_delta(
                parameter_names=parameter_names,
                delta=delta,
                global_control=scaffold_global_control,
                client_control=scaffold_client_control,
                local_steps=local_steps,
                lr=lr,
            )
        return ClientUpdate(
            client_id=self.client_id,
            num_samples=self.num_samples,
            delta=dict(delta),
            train_metrics={
                "train_loss": total_loss / max(total_seen, 1),
                "train_acc": total_correct / max(total_seen, 1),
                "fedprox_mu": float(fedprox_mu),
                "proto_reg_lambda": float(proto_reg_lambda),
                "proto_reg_loss": total_proto_reg / max(total_seen, 1),
                "local_lr": float(lr),
                "local_momentum": float(local_momentum if local_momentum is not None else get_cfg(self.config, "training.momentum", 0.0)),
            },
            state=dict(local_state) if return_state else None,
            control_delta=control_delta,
        )

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, device: torch.device | str) -> dict[str, float]:
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        for inputs, targets in self.eval_loader:
            inputs = inputs.to(device)
            targets = targets.to(device).view(-1).long()
            logits = model(inputs)
            total_loss += float(criterion(logits, targets).item())
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_seen += int(targets.numel())
        return {
            "eval_loss": total_loss / max(total_seen, 1),
            "eval_acc": total_correct / max(total_seen, 1),
            "eval_samples": float(total_seen),
        }

    @torch.no_grad()
    def evaluate_class_counts(
        self,
        model: torch.nn.Module,
        device: torch.device | str,
        num_classes: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-class correct/total counts on this client's eval split."""
        device = torch.device(device)
        model = model.to(device)
        model.eval()
        correct = np.zeros(num_classes, dtype=float)
        total = np.zeros(num_classes, dtype=float)
        for inputs, targets in self.eval_loader:
            inputs = inputs.to(device)
            targets = targets.to(device).view(-1).long()
            predictions = model(inputs).argmax(dim=1)
            for cls in range(num_classes):
                mask = targets == cls
                count = int(mask.sum().item())
                if count == 0:
                    continue
                total[cls] += count
                correct[cls] += int((predictions[mask] == targets[mask]).sum().item())
        return correct, total


def _forward_with_optional_features(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    need_features: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not need_features:
        return model(inputs), None
    try:
        outputs = model(inputs, return_features=True)
    except TypeError:
        outputs = model(inputs)
    if isinstance(outputs, tuple) and len(outputs) == 2:
        return outputs[0], outputs[1]
    if hasattr(model, "extract_features"):
        features = model.extract_features(inputs)
        return model.classifier(features) if hasattr(model, "classifier") else model(inputs), features
    return outputs, None


def _prepare_proto_anchors(
    proto_anchors: Mapping[int, torch.Tensor] | None,
    device: torch.device,
) -> dict[int, torch.Tensor]:
    if not proto_anchors:
        return {}
    anchors: dict[int, torch.Tensor] = {}
    for cls, anchor in proto_anchors.items():
        if anchor is None:
            continue
        anchors[int(cls)] = anchor.detach().float().to(device)
    return anchors


def _prototype_regularization(
    features: torch.Tensor,
    targets: torch.Tensor,
    anchors: Mapping[int, torch.Tensor],
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    features = features.float()
    for cls, anchor in anchors.items():
        mask = targets == int(cls)
        if not bool(mask.any()):
            continue
        cls_features = features[mask]
        if cls_features.ndim != 2 or anchor.ndim != 1 or cls_features.shape[1] != anchor.numel():
            continue
        losses.append(torch.mean((cls_features - anchor.view(1, -1)) ** 2))
    if not losses:
        return torch.zeros((), device=features.device)
    return torch.stack(losses).mean()


def _apply_scaffold_gradient_correction(
    *,
    model: torch.nn.Module,
    global_control: Mapping[str, torch.Tensor] | None,
    client_control: Mapping[str, torch.Tensor] | None,
    device: torch.device,
) -> None:
    global_control = global_control or {}
    client_control = client_control or {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        global_value = global_control.get(name)
        client_value = client_control.get(name)
        if global_value is None and client_value is None:
            continue
        correction = torch.zeros_like(parameter.grad)
        if global_value is not None:
            correction = correction + global_value.detach().to(device=device, dtype=parameter.grad.dtype)
        if client_value is not None:
            correction = correction - client_value.detach().to(device=device, dtype=parameter.grad.dtype)
        parameter.grad = parameter.grad + correction


def _scaffold_control_delta(
    *,
    parameter_names: list[str],
    delta: Mapping[str, torch.Tensor],
    global_control: Mapping[str, torch.Tensor] | None,
    client_control: Mapping[str, torch.Tensor] | None,
    local_steps: int,
    lr: float,
) -> dict[str, torch.Tensor]:
    global_control = global_control or {}
    client_control = client_control or {}
    denom = max(float(local_steps) * float(lr), 1e-12)
    out: dict[str, torch.Tensor] = {}
    for name in parameter_names:
        if name not in delta:
            continue
        delta_value = delta[name].detach().float().cpu()
        old_client = client_control.get(name)
        global_value = global_control.get(name)
        old_client_cpu = torch.zeros_like(delta_value) if old_client is None else old_client.detach().float().cpu()
        global_cpu = torch.zeros_like(delta_value) if global_value is None else global_value.detach().float().cpu()
        new_client = old_client_cpu - global_cpu - delta_value / denom
        out[name] = new_client - old_client_cpu
    return out
