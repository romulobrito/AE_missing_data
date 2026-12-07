"""Synthetic checks for the publication protocol constraints."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SCRIPT_DIR = Path(__file__).resolve().parents[1]
PARENT_DIR = SCRIPT_DIR.parent
for entry in (str(SCRIPT_DIR), str(PARENT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from CDAE import blocked_split_indices_with_skip
from publication_provenance import (
    hgb_resolved,
    partition_problems,
    require_chronological_entrypoint,
)
from teste_controlado_dados_faltantes_improved import inject_missing_data


def _frame(rows: int, tail_missing: int) -> pd.DataFrame:
    """Build a chronological frame with an optional unobserved tail."""
    index = pd.date_range("2021-01-01", periods=rows, freq="5min")
    values = np.linspace(0.0, 10.0, rows)
    if tail_missing > 0:
        values[-tail_missing:] = np.nan
    return pd.DataFrame(
        {
            "target": values,
            "aux_a": np.linspace(1.0, 2.0, rows),
            "aux_b": np.linspace(2.0, 1.0, rows),
        },
        index=index,
    )


class PublicationProtocolTests(unittest.TestCase):
    """Check temporal order, empty folds, and mask identity."""

    def test_blocked_split_is_chronological(self) -> None:
        frame = _frame(200, 0)
        train_idx, val_idx, test_idx, skip_used = blocked_split_indices_with_skip(
            frame,
            0.05,
            0.10,
            "target",
            0.0,
            10,
            skip_head_frac=0.0,
            auto_skip_until_coverage=False,
            max_skip_head_frac=0.5,
        )
        self.assertEqual(float(skip_used), 0.0)
        self.assertLess(train_idx.max(), val_idx.min())
        self.assertLess(val_idx.max(), test_idx.min())
        self.assertEqual(len(set(train_idx) & set(val_idx)), 0)
        self.assertEqual(len(set(val_idx) & set(test_idx)), 0)

    def test_empty_observed_fold_is_rejected(self) -> None:
        frame = _frame(200, 40)
        _train, _val, test_idx, _skip = blocked_split_indices_with_skip(
            frame,
            0.10,
            0.10,
            "target",
            0.0,
            1,
            skip_head_frac=0.0,
            auto_skip_until_coverage=False,
            max_skip_head_frac=0.5,
        )
        observed = frame.loc[test_idx, "target"].notna().sum()
        problems = partition_problems(
            train_present=100,
            val_present=20,
            test_present=int(observed),
            min_train=10,
            min_val=1,
            min_test=1,
        )
        self.assertEqual(observed, 0)
        self.assertEqual(problems, ["test"])

    def test_publication_strict_refuses_random_split(self) -> None:
        import os

        previous = os.environ.get("PUBLICATION_STRICT")
        os.environ["PUBLICATION_STRICT"] = "1"
        try:
            with self.assertRaises(ValueError):
                require_chronological_entrypoint(False, None)
            require_chronological_entrypoint(True, None)
        finally:
            if previous is None:
                os.environ.pop("PUBLICATION_STRICT", None)
            else:
                os.environ["PUBLICATION_STRICT"] = previous

    def test_same_seed_reproduces_the_mask(self) -> None:
        frame = _frame(80, 0)
        first = inject_missing_data(frame, "MAR", 0.8, "target", "aux_a", 42)
        second = inject_missing_data(frame, "MAR", 0.8, "target", "aux_a", 42)
        other_seed = inject_missing_data(frame, "MAR", 0.8, "target", "aux_a", 0)
        self.assertTrue(first["target"].isna().equals(second["target"].isna()))
        self.assertFalse(first["target"].isna().equals(other_seed["target"].isna()))

    def test_strict_flag_and_chronological_folds(self) -> None:
        from publication_provenance import validate_chronological_frame, validate_chronological_folds
        with self.assertRaises(ValueError):
            require_chronological_entrypoint(False, None, True)
        frame = _frame(20, 0)
        validate_chronological_folds(frame, (frame.index[:10], frame.index[10:15], frame.index[15:]))
        with self.assertRaises(ValueError):
            validate_chronological_frame(frame.iloc[::-1])
        with self.assertRaises(ValueError):
            validate_chronological_folds(frame, (frame.index[:10], frame.index[9:15], frame.index[15:]))
        with self.assertRaises(ValueError):
            validate_chronological_frame(pd.concat([frame, frame.iloc[:1]]))

    def test_reference_identity_is_ordered_and_required(self) -> None:
        from tempfile import TemporaryDirectory
        from baselines.protocol import validate_splits_against_reference
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ref.npz"
            np.savez(path, train_idx=np.array([1, 2]), val_idx=np.array([3]), test_idx=np.array([4]))
            self.assertTrue(validate_splits_against_reference([1, 2], [3], [4], path, True))
            with self.assertRaises(ValueError):
                validate_splits_against_reference([2, 1], [3], [4], path, True)
            with self.assertRaises(FileNotFoundError):
                validate_splits_against_reference([1, 2], [3], [4], path.with_name("missing.npz"), True)

    def test_neural_entrypoints_refuse_existing_output_before_seed(self) -> None:
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        import CDAE
        import teste_controlado_cdae_v2 as controlled

        with TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            sentinel = output / "best_model.pth"
            sentinel.write_bytes(b"historical")
            args = SimpleNamespace(strict_temporal=True, blocked_by_index=True,
                                   time_column="", output=str(output), seed=42)
            for module in (CDAE, controlled):
                with self.subTest(module=module.__name__):
                    with patch.object(module, "set_seed") as seed:
                        with self.assertRaises(FileExistsError):
                            module.main(args)
                        seed.assert_not_called()
                    self.assertEqual(sentinel.read_bytes(), b"historical")

    def test_hgb_trace_keeps_constructor_apart_from_template(self) -> None:
        rng = np.random.default_rng(42)
        features = rng.normal(size=(40, 3))
        response = features[:, 0] + rng.normal(scale=0.1, size=40)
        model = HistGradientBoostingRegressor(
            max_iter=20,
            early_stopping=False,
            random_state=42,
        )
        model.fit(features, response)
        traced = hgb_resolved(model, {"early_stopping": True, "max_iter": 20})
        params = traced["estimator_get_params"]
        self.assertIsInstance(params, dict)
        self.assertFalse(params["early_stopping"])
        self.assertTrue(traced["hyperparameters_template"]["early_stopping"])
        self.assertIsInstance(traced["n_iter_"], int)


if __name__ == "__main__":
    unittest.main()
