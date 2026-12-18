"""Model construction and checkpoint loading on top of MDistiller."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch

from .common import load_state_dict_file


def _registry(repo_root):
    repo_root = str(repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    last = None
    for modname in ("mdistiller.models", "mdistiller.models.cifar"):
        try:
            mod = importlib.import_module(modname)
            if hasattr(mod, "cifar_model_dict"):
                return mod.cifar_model_dict
        except Exception as e:  # pragma: no cover - depends on repo layout
            last = e
    raise ImportError(f"cannot locate cifar_model_dict in MDistiller: {last}")


def build_model(repo_root, name, num_classes: int = 100):
    registry = _registry(repo_root)
    if name not in registry:
        raise KeyError(f"{name} not in MDistiller cifar registry: {sorted(registry)}")
    fn, _default_ckpt = registry[name]
    try:
        return fn(num_classes=num_classes)
    except TypeError:
        return fn()


def load_checkpoint(model, path):
    sd, meta = load_state_dict_file(path)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"missing keys when loading {path}: {missing[:5]}")
    if unexpected:
        # DataParallel checkpoints or auxiliary heads are not fatal.
        print(f"[warn] unexpected keys in {path}: {unexpected[:5]}", flush=True)
    return meta


def verify_teacher(model, loader, device="cuda"):
    model.eval().to(device)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / max(1, total)
