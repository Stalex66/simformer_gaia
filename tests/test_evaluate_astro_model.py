import csv
from types import SimpleNamespace

import evaluate_astro_model as evaluator
import numpy as np
import pytest

from evaluate_astro_model import (
    binary_calibration_metrics,
    binary_precision_recall_curve,
    training_young_fraction_from_setup,
)


def test_binary_calibration_metrics_for_well_separated_probabilities():
    metrics = binary_calibration_metrics(
        np.asarray([0.1, 0.2, 0.8, 0.9]),
        np.asarray([False, False, True, True]),
        num_bins=2,
    )

    assert metrics["case_count"] == 4
    assert metrics["young_count"] == 2
    assert metrics["observed_young_fraction"] == pytest.approx(0.5)
    assert metrics["mean_predicted_young_probability"] == pytest.approx(0.5)
    assert metrics["brier_score"] == pytest.approx(0.025)
    assert metrics["expected_calibration_error"] == pytest.approx(0.15)
    assert [item["count"] for item in metrics["bins"]] == [2, 2]
    assert metrics["bins"][0]["observed_young_lower_95pct"] == pytest.approx(0.0)
    assert metrics["bins"][0]["observed_young_upper_95pct"] > 0.0


def test_binary_precision_recall_curve_is_perfect_for_perfect_ranking():
    curve = binary_precision_recall_curve(
        np.asarray([0.9, 0.8, 0.2, 0.1]),
        np.asarray([True, True, False, False]),
    )

    assert curve["positive_count"] == 2
    assert curve["average_precision"] == pytest.approx(1.0)
    assert curve["recall"][-1] == pytest.approx(1.0)


def test_binary_precision_recall_curve_handles_no_young_cases():
    curve = binary_precision_recall_curve(
        np.asarray([0.3, 0.1]),
        np.asarray([False, False]),
    )

    assert curve == {
        "positive_count": 0,
        "average_precision": None,
        "thresholds": [],
        "precision": [],
        "recall": [],
    }


def test_training_young_fraction_prefers_full_streaming_statistics():
    setup = {
        "streaming_stats": {"young_fraction": 0.031},
        "data_metadata": {"sampling_stats": {"loaded_young_fraction": 0.5}},
    }

    assert training_young_fraction_from_setup(setup) == pytest.approx(0.031)


def test_streaming_validation_reconstruction_checks_saved_row_ids(monkeypatch):
    setup = {
        "validation_metadata": {
            "source_path": "/server/catalog.parquet",
            "theta_columns": ["logAge"],
            "observable_columns": ["flux", "flux"],
            "observable_kinds": ["column", "difference"],
            "max_rows": 2,
            "scan_rows": 100,
            "batch_rows": 16,
            "seed": 10005,
            "randomize_scan_rows": True,
            "global_row_indices": [7, 9],
            "sampling_stats": {"young_logage_max": 7.8},
        },
        "value_normalization": {"means": [0.0, 0.0], "stds": [1.0, 1.0]},
        "streaming_stats": {
            "global_feature_stats": {},
            "uncertainty_stats": {},
            "young_fraction": 0.1,
        },
    }
    captured = {}

    def fake_build_astro_data_bundle(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(metadata={"global_row_indices": [7, 9]})

    monkeypatch.setattr(evaluator, "build_astro_data_bundle", fake_build_astro_data_bundle)
    evaluator.build_streaming_validation_bundle_from_setup(setup)

    assert captured["args"] == ("/server/catalog.parquet",)
    assert captured["kwargs"]["observable_columns"] == ["flux"]
    assert captured["kwargs"]["include_global_row_indices"] is True


def test_young_probability_diagnostic_writes_per_case_outputs(monkeypatch, tmp_path):
    raw_data = np.asarray(
        [
            [[7.0], [1.0]],
            [[8.0], [1.0]],
            [[7.2], [1.0]],
            [[8.5], [1.0]],
        ],
        dtype=np.float32,
    )
    bundle = SimpleNamespace(
        raw_data=raw_data,
        observed_training_data=raw_data,
        node_features=np.ones((4, 2, 1), dtype=np.float32),
        global_features=None,
        metadata={
            "node_labels": ["logAge", "observable"],
            "theta_node_ids": [0],
            "observable_node_ids": [1],
            "node_feature_names": ["observable_flag"],
            "global_row_indices": [100, 101, 102, 103],
        },
    )
    posterior_logages = {
        0: [7.0, 7.1, 7.2, 7.3],
        1: [7.7, 7.75, 8.1, 8.2],
        2: [7.4, 8.0, 8.1, 8.2],
        3: [8.0, 8.1, 8.2, 8.3],
    }

    def fake_sample_case(_experiment, _bundle, *, case_index, **_kwargs):
        logage = np.asarray(posterior_logages[case_index], dtype=np.float32)
        return np.column_stack((logage, np.ones(logage.size, dtype=np.float32)))

    monkeypatch.setattr(evaluator, "sample_case", fake_sample_case)
    summary = evaluator.young_probability_calibration_diagnostic(
        SimpleNamespace(),
        bundle,
        tmp_path,
        case_indices=np.arange(4, dtype=np.int32),
        num_samples=4,
        num_bins=2,
        young_logage_max=7.8,
        subset_probability=1.0,
        training_young_fraction=0.25,
        progress_every=0,
        seed=1,
    )

    assert summary["case_count"] == 4
    assert summary["young_count"] == 2
    assert summary["mean_predicted_young_probability"] == pytest.approx(0.4375)
    assert (tmp_path / "young_probability_reliability.png").exists()
    assert (tmp_path / "young_probability_precision_recall.png").exists()
    assert (tmp_path / "young_probability_predictions.npz").exists()
    with (tmp_path / "young_probability_predictions.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert [int(record["global_row_index"]) for record in records] == [100, 101, 102, 103]
    assert [int(record["young_posterior_sample_count"]) for record in records] == [4, 2, 1, 0]
