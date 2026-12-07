"""Data loading, splits, and train-only preprocessing for baseline runs."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from teste_controlado_cdae_v2 import (
    blocked_split_indices,
    blocked_split_indices_with_skip,
    compute_target_coverage,
    temporal_split_indices,
    temporal_split_indices_with_skip,
)
from publication_provenance import (
    environment_record,
    publication_strict,
    validate_chronological_frame,
    validate_chronological_folds,
    require_chronological_entrypoint,
    sha256_file,
    temporal_domain,
)
from teste_controlado_dados_faltantes_improved import load_feature_config, set_seed

from baselines.config import BaselineProtocolConfig


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load HDF5 or CSV industrial dataset."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if data_path.suffix in {".h5", ".hdf5"}:
        return pd.read_hdf(str(data_path))
    return pd.read_csv(data_path)


def create_splits(
    df: pd.DataFrame,
    target_var: str,
    cfg: BaselineProtocolConfig,
) -> Tuple[List, List, List, Dict[str, object]]:
    """Create chronological splits using the same logic as CDAE."""
    skip_used = 0.0
    if cfg.blocked_by_index:
        if cfg.auto_skip_until_coverage or cfg.time_skip_head_frac > 0.0:
            train_idx, val_idx, test_idx, skip_used = blocked_split_indices_with_skip(
                df,
                cfg.time_test_size,
                cfg.time_val_size,
                target_var,
                cfg.min_target_coverage,
                cfg.min_target_count,
                skip_head_frac=cfg.time_skip_head_frac,
                auto_skip_until_coverage=bool(cfg.auto_skip_until_coverage),
                max_skip_head_frac=cfg.max_skip_head_frac,
            )
        else:
            train_idx, val_idx, test_idx = blocked_split_indices(
                df, cfg.time_test_size, cfg.time_val_size
            )
    else:
        from sklearn.model_selection import train_test_split

        all_indices = df.index.to_numpy()
        train_idx, temp_idx = train_test_split(
            all_indices, test_size=0.3, random_state=cfg.seed
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.5, random_state=cfg.seed
        )

    cov_train, cnt_train, tot_train = compute_target_coverage(
        df, np.array(train_idx), target_var
    )
    cov_val, cnt_val, tot_val = compute_target_coverage(
        df, np.array(val_idx), target_var
    )
    cov_test, cnt_test, tot_test = compute_target_coverage(
        df, np.array(test_idx), target_var
    )

    coverage_report: Dict[str, object] = {
        "train": {"coverage": cov_train, "present": cnt_train, "total": tot_train},
        "val": {"coverage": cov_val, "present": cnt_val, "total": tot_val},
        "test": {"coverage": cov_test, "present": cnt_test, "total": tot_test},
        "thresholds": {
            "min_target_coverage": float(cfg.min_target_coverage),
            "min_target_count": int(cfg.min_target_count),
        },
        "split_mode": "blocked_by_index" if cfg.blocked_by_index else "random",
        "skip_head_frac_used": float(skip_used),
    }
    return train_idx, val_idx, test_idx, coverage_report


def _reference_path(cfg):
    # Path("") is represented as "." by pathlib.
    value = str(cfg.cdae_splits_file).strip()
    return None if value in ("", ".") else Path(value)


def _protocol_identity(cfg):
    reference = _reference_path(cfg)
    if reference is not None and not reference.is_file():
        raise FileNotFoundError(f"Requested reference split is missing: {reference}")
    keys = (
        "seed", "robust_target", "blocked_by_index", "time_test_size",
        "time_val_size", "min_target_coverage", "min_target_count",
        "auto_skip_until_coverage", "max_skip_head_frac", "time_skip_head_frac",
    )
    return {
        "data_sha256": sha256_file(str(cfg.data_path)),
        "feature_config_sha256": sha256_file(str(cfg.feature_config_path)),
        "reference_sha256": None if reference is None else sha256_file(str(reference)),
        "settings": {key: getattr(cfg, key) for key in keys},
    }


def validate_splits_against_reference(train_idx, val_idx, test_idx, splits_file, strict):
    if splits_file is None or str(splits_file).strip() in ("", "."):
        return True
    path = Path(splits_file)
    if not path.is_file():
        raise FileNotFoundError(f"Requested reference split is missing: {path}")
    with np.load(str(path), allow_pickle=True) as ref:
        ok = all(
            pd.Index(indices).equals(pd.Index(ref[key]))
            for key, indices in zip(("train_idx", "val_idx", "test_idx"),
                                    (train_idx, val_idx, test_idx))
        )
    if not ok:
        raise ValueError("Observed split indices do not match the requested CDAE reference file in order.")
    return True


def _observed_splits(df, target_var, cfg):
    strict = publication_strict(cfg.strict_validation)
    require_chronological_entrypoint(bool(cfg.blocked_by_index), None, strict)
    if cfg.blocked_by_index:
        validate_chronological_frame(df)
    train, val, test, report = create_splits(df, target_var, cfg)
    if cfg.blocked_by_index and strict:
        if (report["train"]["coverage"] < cfg.min_target_coverage
                or report["train"]["present"] < cfg.min_target_count):
            raise ValueError("Training coverage/count below the strict chronological threshold.")
    observed = df[df[target_var].notna()]
    folds = [[i for i in part if i in observed.index] for part in (train, val, test)]
    if any(not part for part in folds):
        raise ValueError("Empty observed-target fold; no implicit random fallback.")
    if cfg.blocked_by_index:
        validate_chronological_folds(df, folds)
    validate_splits_against_reference(*folds, _reference_path(cfg), strict)
    return observed, folds, report


def _validate_features(df, target, features):
    if target in features or not features or len(set(features)) != len(features):
        raise ValueError("Auxiliary list must be nonempty, unique and exclude the target.")
    if any(col not in df.columns for col in [target, *features]):
        raise ValueError("Target or auxiliary missing from dataset.")


def _shared_files(shared_dir):
    return [shared_dir / name for name in (
        "splits_indices.npz", "train_feature_means.json", "scaler_X.joblib",
        "scaler_y.joblib", "dataset_metadata.json", "coverage_report.json",
        "feature_selection_config.json",
    )]


def prepare_protocol_artifacts(cfg: BaselineProtocolConfig) -> Dict[str, object]:
    """Build a new shared protocol, refusing to overwrite an existing directory."""
    strict = publication_strict(cfg.strict_validation)
    require_chronological_entrypoint(bool(cfg.blocked_by_index), None, strict)
    set_seed(cfg.seed)
    shared_dir = cfg.shared_dir()
    if cfg.output_root.exists() and any(cfg.output_root.iterdir()):
        raise FileExistsError("Output root is not empty; use a new directory or load validated shared artifacts.")
    df = load_dataset(cfg.data_path)
    identity = _protocol_identity(cfg)
    target_var, features = load_feature_config(str(cfg.feature_config_path))
    _validate_features(df, target_var, features)
    df_with_target, folds, coverage_report = _observed_splits(df, target_var, cfg)
    train_idx_model, val_idx_model, test_idx_model = folds
    shared_dir.mkdir(parents=True, exist_ok=False)
    with open(cfg.output_root / "protocol_config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2, ensure_ascii=True)

    x_all = df_with_target[features].apply(pd.to_numeric, errors="coerce")
    y_all = df_with_target[[target_var]]
    train_feature_means = x_all.loc[train_idx_model].mean()
    if train_feature_means.isna().any():
        bad = train_feature_means[train_feature_means.isna()].index.tolist()
        raise ValueError(f"No training data to compute mean for: {bad}")

    def impute_train_means(part: pd.DataFrame) -> pd.DataFrame:
        return part.fillna(train_feature_means)

    x_train_raw = impute_train_means(x_all.loc[train_idx_model]).values.astype(np.float32)
    x_val_raw = impute_train_means(x_all.loc[val_idx_model]).values.astype(np.float32)
    x_test_raw = impute_train_means(x_all.loc[test_idx_model]).values.astype(np.float32)
    y_train_raw = y_all.loc[train_idx_model].values.astype(np.float32).reshape(-1)
    y_val_raw = y_all.loc[val_idx_model].values.astype(np.float32).reshape(-1)
    y_test_raw = y_all.loc[test_idx_model].values.astype(np.float32).reshape(-1)

    scaler_x = StandardScaler()
    x_train_scaled = scaler_x.fit_transform(x_train_raw).astype(np.float32)
    x_val_scaled = scaler_x.transform(x_val_raw).astype(np.float32)
    x_test_scaled = scaler_x.transform(x_test_raw).astype(np.float32)

    scaler_y = RobustScaler() if cfg.robust_target else StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train_raw.reshape(-1, 1)).astype(np.float32)
    y_val_scaled = scaler_y.transform(y_val_raw.reshape(-1, 1)).astype(np.float32)
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).astype(np.float32)

    np.savez(
        shared_dir / "splits_indices.npz",
        train_pos=np.array(
            [df_with_target.index.get_loc(i) for i in train_idx_model], dtype=np.int64
        ),
        val_pos=np.array(
            [df_with_target.index.get_loc(i) for i in val_idx_model], dtype=np.int64
        ),
        test_pos=np.array(
            [df_with_target.index.get_loc(i) for i in test_idx_model], dtype=np.int64
        ),
        train_idx=np.array(train_idx_model),
        val_idx=np.array(val_idx_model),
        test_idx=np.array(test_idx_model),
    )
    coverage_report["observed_folds"] = {
        "train": int(len(train_idx_model)),
        "val": int(len(val_idx_model)),
        "test": int(len(test_idx_model)),
    }
    coverage_report["environment"] = environment_record()
    domain = temporal_domain(df.index)
    if domain is not None:
        coverage_report["temporal_domain"] = domain
    data_path = Path(cfg.data_path)
    if data_path.is_file():
        coverage_report["data_sha256"] = sha256_file(str(data_path))
    with open(shared_dir / "coverage_report.json", "w", encoding="utf-8") as fh:
        json.dump(coverage_report, fh, indent=2, ensure_ascii=True)
    train_feature_means.to_json(shared_dir / "train_feature_means.json")
    joblib.dump(scaler_x, shared_dir / "scaler_X.joblib")
    joblib.dump(scaler_y, shared_dir / "scaler_y.joblib")
    shutil.copy2(cfg.feature_config_path, shared_dir / "feature_selection_config.json")

    metadata = {
        "target_variable": target_var,
        "features": features,
        "dataset_shape": list(df.shape),
        "train_samples": len(train_idx_model),
        "val_samples": len(val_idx_model),
        "test_samples": len(test_idx_model),
    }
    with open(shared_dir / "dataset_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=True)

    manifest = {"identity": identity, "artifacts": {
        file.name: sha256_file(str(file)) for file in _shared_files(shared_dir)
    }}
    with open(shared_dir / "publication_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=True)

    return {
        "df_with_target": df_with_target,
        "target_var": target_var,
        "features": features,
        "train_idx_model": train_idx_model,
        "val_idx_model": val_idx_model,
        "test_idx_model": test_idx_model,
        "train_feature_means": train_feature_means,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "x_train_scaled": x_train_scaled,
        "x_val_scaled": x_val_scaled,
        "x_test_scaled": x_test_scaled,
        "x_train_raw": x_train_raw,
        "x_val_raw": x_val_raw,
        "x_test_raw": x_test_raw,
        "y_train_scaled": y_train_scaled.reshape(-1),
        "y_val_scaled": y_val_scaled.reshape(-1),
        "y_test_scaled": y_test_scaled.reshape(-1),
        "y_train_raw": y_train_raw,
        "y_val_raw": y_val_raw,
        "y_test_raw": y_test_raw,
        "coverage_report": coverage_report,
        "metadata": metadata,
    }


def load_protocol_artifacts(cfg: BaselineProtocolConfig) -> Dict[str, object]:
    """Reload shared artifacts if they already exist."""
    strict = publication_strict(cfg.strict_validation)
    require_chronological_entrypoint(bool(cfg.blocked_by_index), None, strict)
    shared_dir = cfg.shared_dir()
    manifest_path = shared_dir / "publication_manifest.json"
    if not shared_dir.exists():
        return prepare_protocol_artifacts(cfg)
    if not manifest_path.is_file():
        raise ValueError("Shared artifacts lack a publication manifest; use a new output root.")
    with manifest_path.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest["identity"] != _protocol_identity(cfg):
        raise ValueError("Cached protocol does not match dataset, feature configuration or split settings.")
    for file in _shared_files(shared_dir):
        if not file.is_file() or manifest["artifacts"].get(file.name) != sha256_file(str(file)):
            raise ValueError(f"Shared artifact missing or changed: {file.name}")

    df = load_dataset(cfg.data_path)
    target_var, features = load_feature_config(str(cfg.feature_config_path))
    _validate_features(df, target_var, features)
    df_with_target, expected, _ = _observed_splits(df, target_var, cfg)
    with (shared_dir / "dataset_metadata.json").open(encoding="utf-8") as fh:
        metadata = json.load(fh)
    if target_var != metadata["target_variable"] or list(features) != metadata["features"]:
        raise ValueError("Cached target or ordered auxiliary list differs.")
    with np.load(shared_dir / "splits_indices.npz", allow_pickle=True) as splits:
        folds = [df_with_target.index[splits[key]].tolist()
                 for key in ("train_pos", "val_pos", "test_pos")]
        for key, fold, wanted in zip(("train_idx", "val_idx", "test_idx"), folds, expected):
            if not pd.Index(fold).equals(pd.Index(wanted)) or not pd.Index(fold).equals(pd.Index(splits[key])):
                raise ValueError("Cached split identities/order do not match the requested protocol.")
    train_idx_model, val_idx_model, test_idx_model = folds

    train_feature_means = pd.read_json(shared_dir / "train_feature_means.json", typ="series")
    scaler_x = joblib.load(shared_dir / "scaler_X.joblib")
    scaler_y = joblib.load(shared_dir / "scaler_y.joblib")

    x_all = df_with_target[features].apply(pd.to_numeric, errors="coerce")
    y_all = df_with_target[[target_var]]

    def impute_train_means(part: pd.DataFrame) -> pd.DataFrame:
        return part.fillna(train_feature_means)

    x_train_raw = impute_train_means(x_all.loc[train_idx_model]).values.astype(np.float32)
    x_val_raw = impute_train_means(x_all.loc[val_idx_model]).values.astype(np.float32)
    x_test_raw = impute_train_means(x_all.loc[test_idx_model]).values.astype(np.float32)
    y_train_raw = y_all.loc[train_idx_model].values.astype(np.float32).reshape(-1)
    y_val_raw = y_all.loc[val_idx_model].values.astype(np.float32).reshape(-1)
    y_test_raw = y_all.loc[test_idx_model].values.astype(np.float32).reshape(-1)

    x_train_scaled = scaler_x.transform(x_train_raw).astype(np.float32)
    x_val_scaled = scaler_x.transform(x_val_raw).astype(np.float32)
    x_test_scaled = scaler_x.transform(x_test_raw).astype(np.float32)
    y_train_scaled = scaler_y.transform(y_train_raw.reshape(-1, 1)).astype(np.float32).reshape(-1)
    y_val_scaled = scaler_y.transform(y_val_raw.reshape(-1, 1)).astype(np.float32).reshape(-1)
    y_test_scaled = scaler_y.transform(y_test_raw.reshape(-1, 1)).astype(np.float32).reshape(-1)

    with open(shared_dir / "coverage_report.json", "r", encoding="utf-8") as fh:
        coverage_report = json.load(fh)

    return {
        "df_with_target": df_with_target,
        "target_var": target_var,
        "features": features,
        "train_idx_model": train_idx_model,
        "val_idx_model": val_idx_model,
        "test_idx_model": test_idx_model,
        "train_feature_means": train_feature_means,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "x_train_scaled": x_train_scaled,
        "x_val_scaled": x_val_scaled,
        "x_test_scaled": x_test_scaled,
        "x_train_raw": x_train_raw,
        "x_val_raw": x_val_raw,
        "x_test_raw": x_test_raw,
        "y_train_scaled": y_train_scaled,
        "y_val_scaled": y_val_scaled,
        "y_test_scaled": y_test_scaled,
        "y_train_raw": y_train_raw,
        "y_val_raw": y_val_raw,
        "y_test_raw": y_test_raw,
        "coverage_report": coverage_report,
        "metadata": metadata,
    }
