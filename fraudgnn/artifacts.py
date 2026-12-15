"""Save / load a trained model with everything the streaming scorer needs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import Scaler, TemporalDataset
from .features import DAY
from .models import FraudModel


def save(path, model: FraudModel, ds: TemporalDataset, threshold: float, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": model.config,
        "state_dict": model.state_dict(),
        "node_scaler": (ds.node_scaler.mean, ds.node_scaler.std),
        "edge_scaler": (ds.edge_scaler.mean, ds.edge_scaler.std),
        "window": ds.split.window_days * DAY,
        "threshold": threshold,
        "extra": extra or {},
    }, path)


def load(path):
    ck = torch.load(path, weights_only=False)
    model = FraudModel(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {
        "model": model,
        "node_scaler": Scaler(*map(np.asarray, ck["node_scaler"])),
        "edge_scaler": Scaler(*map(np.asarray, ck["edge_scaler"])),
        "window": ck["window"],
        "threshold": ck["threshold"],
        "extra": ck["extra"],
    }
