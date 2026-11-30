"""Traceability helpers for the publication protocol.

The helpers record execution conditions. They do not select models,
hyperparameters, or checkpoints.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from typing import Dict, List, Mapping, Optional


def sha256_file(path: str) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_record() -> Dict[str, str]:
    """Record the interpreter and the scientific libraries that are importable."""
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for name in ("numpy", "pandas", "sklearn", "torch", "h5py"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            versions[name] = "unavailable"
    return versions


def require_chronological_entrypoint(
    blocked_by_index: bool,
    time_column: Optional[str],
) -> None:
    """Refuse a random split when the publication entrypoint is active."""
    if os.environ.get("PUBLICATION_STRICT", "") != "1":
        return
    if blocked_by_index or time_column:
        return
    raise ValueError(
        "PUBLICATION_STRICT=1 requires --blocked_by_index or --time_column; "
        "a random split is refused."
    )


def partition_problems(
    train_present: int,
    val_present: int,
    test_present: int,
    min_train: int,
    min_val: int,
    min_test: int,
) -> List[str]:
    """Return the names of observed folds that miss their minimum count."""
    problems: List[str] = []
    if int(train_present) < int(min_train):
        problems.append("train")
    if int(val_present) < int(min_val):
        problems.append("val")
    if int(test_present) < int(min_test):
        problems.append("test")
    return problems


def skip_record(
    requested: float,
    used: float,
    auto: bool,
    max_frac: float,
) -> Dict[str, object]:
    """Record both the requested head skip and the fraction actually applied."""
    return {
        "requested_skip_head_frac": float(requested),
        "skip_head_frac_used": float(used),
        "auto_skip_until_coverage": bool(auto),
        "max_skip_head_frac": float(max_frac),
    }


def temporal_domain(index: object) -> Optional[Dict[str, object]]:
    """Record the calendar span when the frame index is a datetime index."""
    try:
        import pandas as pd
    except Exception:
        return None
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return None
    return {
        "start": index[0].isoformat(),
        "end": index[-1].isoformat(),
        "rows": int(len(index)),
    }


def hgb_resolved(
    model: object,
    template: Mapping[str, object],
) -> Dict[str, object]:
    """Separate the fitted estimator parameters from the unused template."""
    get_params = getattr(model, "get_params")
    params = get_params()
    resolved = {
        "early_stopping": bool(params.get("early_stopping")),
        "max_depth": params.get("max_depth"),
        "learning_rate": params.get("learning_rate"),
        "max_iter": params.get("max_iter"),
        "min_samples_leaf": params.get("min_samples_leaf"),
        "l2_regularization": params.get("l2_regularization"),
        "n_iter_no_change": params.get("n_iter_no_change"),
        "random_state": params.get("random_state"),
    }
    n_iter = getattr(model, "n_iter_", None)
    return {
        "estimator_get_params": resolved,
        "n_iter_": None if n_iter is None else int(n_iter),
        "hyperparameters_template": dict(template),
        "template_is_not_the_constructor": True,
    }
