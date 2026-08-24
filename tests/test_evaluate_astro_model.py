import csv
from types import SimpleNamespace

import evaluate_astro_model as evaluator
import numpy as np
import pytest

from evaluate_astro_model import (
    apply_binary_logit_intercept,
    binary_calibration_metrics,
    binary_prior_odds_multiplier,
    binary_precision_recall_curve,
    empirical_crps,
    fit_binary_logit_intercept,
    logage_bin_importance_correction,
    nested_condition_subsets,
    parse_evidence_fractions,
    posterior_adjustment_weights,
    posterior_logage_case_metrics,
    prior_correct_binary_probabilities,
    resolve_target_logage_bin_fractions,
    training_logage_bin_prior_from_setup,
    training_young_fraction_from_setup,
)


def test_information_fractions_and_subsets_are_valid_and_nested():
    fractions = parse_evidence_fractions("0, 1, 0.5, 0.5")
    subsets = nested_condition_subsets(
        np.asarray([4, 8, 9, 12], dtype=np.int32),
        fractions=fractions,
        seed=17,
    )

    assert fractions.tolist() == [1.0, 0.5, 0.0]
    assert len(subsets[1.0]) == 4
    assert len(subsets[0.5]) == 2
    assert len(subsets[0.0]) == 0
    assert set(subsets[0.5]).issubset(set(subsets[1.0]))


def test_empirical_crps_and_weighted_posterior_metrics():
    samples = np.asarray([7.0, 8.0])
    weights, method = posterior_adjustment_weights(
        samples,
        young_logage_max=7.8,
        training_young_fraction=0.5,
        target_young_fraction=0.2,
        training_logage_bin_prior=None,
        target_logage_bin_fractions=None,
        post_calibration_intercept=None,
    )
    metrics = posterior_logage_case_metrics(
        samples,
        7.5,
        young_logage_max=7.8,
        weights=weights,
    )

    assert empirical_crps(np.asarray([0.0, 2.0]), 1.0) == pytest.approx(0.5)
    assert method == "binary_prior_odds"
    assert weights == pytest.approx([0.2, 0.8])
    assert metrics["posterior_logage_mean"] == pytest.approx(7.8)
    assert metrics["young_probability_adjusted"] == pytest.approx(0.2)
    assert metrics["posterior_effective_sample_size"] == pytest.approx(1.0 / 0.68)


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


def test_training_prior_helpers_accept_legacy_null_metadata():
    setup = {
        "training_age_prior": None,
        "streaming_stats": {"young_fraction": 0.0076},
    }

    assert training_young_fraction_from_setup(setup) == pytest.approx(0.0076)
    assert training_logage_bin_prior_from_setup(setup) is None


def test_training_young_fraction_prefers_recorded_resampled_model_prior():
    setup = {
        "training_age_prior": {"model_young_fraction": 0.2},
        "streaming_stats": {"young_fraction": 0.031},
    }

    assert training_young_fraction_from_setup(setup) == pytest.approx(0.2)


def test_binary_prior_correction_restores_target_odds():
    probabilities = prior_correct_binary_probabilities(
        np.asarray([0.0, 0.2, 0.5, 1.0]),
        source_young_fraction=0.5,
        target_young_fraction=0.1,
    )

    assert binary_prior_odds_multiplier(0.5, 0.1) == pytest.approx(1.0 / 9.0)
    assert probabilities == pytest.approx([0.0, 1.0 / 37.0, 0.1, 1.0])


def test_logage_bin_importance_correction_weights_individual_posterior_samples():
    corrected = logage_bin_importance_correction(
        np.asarray([7.0, 7.5, 8.0, 9.0]),
        young_logage_max=7.8,
        bin_boundaries=[7.8, 8.5],
        model_bin_fractions=[0.5, 0.25, 0.25],
        target_bin_fractions=[0.1, 0.2, 0.7],
    )

    assert corrected["importance_weights"] == pytest.approx([0.2, 0.8, 2.8])
    assert corrected["sample_bin_counts"] == [2, 1, 1]
    assert corrected["probability"] == pytest.approx(0.1)
    assert corrected["smoothed_probability"] == pytest.approx(0.18)
    assert corrected["effective_sample_size"] == pytest.approx(16.0 / 8.56)


def test_resolve_target_logage_bin_fractions_can_restore_source_prior():
    setup = {
        "training_age_prior": {
            "kind": "logage_bin_resampling",
            "logage_bin_boundaries": [7.8, 8.5],
            "source_bin_fractions": [0.1, 0.2, 0.7],
            "model_bin_fractions": [0.3, 0.3, 0.4],
        }
    }
    prior = training_logage_bin_prior_from_setup(setup)

    assert resolve_target_logage_bin_fractions("source", prior) == pytest.approx(
        [0.1, 0.2, 0.7]
    )


def test_logit_intercept_matches_calibration_prevalence_and_preserves_ranking():
    probabilities = np.asarray([0.01, 0.05, 0.10, 0.20])
    labels = np.asarray([False, False, True, True])

    intercept = fit_binary_logit_intercept(probabilities, labels)
    calibrated = apply_binary_logit_intercept(probabilities, intercept)

    assert calibrated.mean() == pytest.approx(labels.mean())
    assert np.all(np.diff(calibrated) > 0.0)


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
    assert captured["kwargs"]["randomized_row_group_sampling"] == "equal"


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
        target_young_fraction=0.5,
        training_logage_bin_prior=None,
        target_logage_bin_fractions=None,
        post_calibration_fraction=0.0,
        progress_every=0,
        seed=1,
    )

    assert summary["case_count"] == 4
    assert summary["young_count"] == 2
    assert summary["mean_predicted_young_probability"] == pytest.approx(0.4375)
    assert summary["prior_correction"]["enabled"] is True
    assert summary["prior_correction"]["odds_multiplier"] == pytest.approx(3.0)
    assert summary["prior_correction"]["metrics"][
        "mean_predicted_young_probability"
    ] == pytest.approx(0.5625)
    assert (tmp_path / "young_probability_reliability.png").exists()
    assert (tmp_path / "young_probability_reliability_prior_corrected.png").exists()
    assert (tmp_path / "young_probability_precision_recall.png").exists()
    assert (tmp_path / "young_probability_predictions.npz").exists()
    with (tmp_path / "young_probability_predictions.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert [int(record["global_row_index"]) for record in records] == [100, 101, 102, 103]
    assert [int(record["young_posterior_sample_count"]) for record in records] == [4, 2, 1, 0]
    assert [float(record["young_probability_prior_corrected"]) for record in records] == pytest.approx(
        [1.0, 0.75, 0.5, 0.0]
    )


def test_young_probability_diagnostic_applies_multibin_sample_weights(monkeypatch, tmp_path):
    raw_data = np.asarray(
        [
            [[7.0], [1.0]],
            [[9.0], [1.0]],
        ],
        dtype=np.float32,
    )
    bundle = SimpleNamespace(
        raw_data=raw_data,
        observed_training_data=raw_data,
        node_features=np.ones((2, 2, 1), dtype=np.float32),
        global_features=None,
        metadata={
            "node_labels": ["logAge", "observable"],
            "theta_node_ids": [0],
            "observable_node_ids": [1],
            "node_feature_names": ["observable_flag"],
            "global_row_indices": [200, 201],
        },
    )
    posterior_logages = {
        0: [7.0, 7.5, 8.0, 9.0],
        1: [8.0, 8.2, 9.0, 9.1],
    }

    def fake_sample_case(_experiment, _bundle, *, case_index, **_kwargs):
        logage = np.asarray(posterior_logages[case_index], dtype=np.float32)
        return np.column_stack((logage, np.ones(logage.size, dtype=np.float32)))

    training_bin_prior = {
        "kind": "logage_bin_resampling",
        "young_logage_max": 7.8,
        "logage_bin_boundaries": [7.8, 8.5],
        "source_bin_fractions": [0.1, 0.2, 0.7],
        "model_bin_fractions": [0.5, 0.25, 0.25],
    }
    monkeypatch.setattr(evaluator, "sample_case", fake_sample_case)
    summary = evaluator.young_probability_calibration_diagnostic(
        SimpleNamespace(),
        bundle,
        tmp_path,
        case_indices=np.arange(2, dtype=np.int32),
        num_samples=4,
        num_bins=2,
        young_logage_max=7.8,
        subset_probability=1.0,
        training_young_fraction=0.5,
        target_young_fraction=None,
        training_logage_bin_prior=training_bin_prior,
        target_logage_bin_fractions=np.asarray([0.1, 0.2, 0.7]),
        post_calibration_fraction=0.0,
        progress_every=0,
        seed=2,
    )

    correction = summary["prior_correction"]
    assert correction["method"] == "logage_bin_importance_weighting"
    assert correction["importance_weights"] == pytest.approx([0.2, 0.8, 2.8])
    with (tmp_path / "young_probability_predictions.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert float(records[0]["young_probability_prior_corrected"]) == pytest.approx(0.1)
    assert float(records[0]["posterior_importance_effective_sample_size"]) == pytest.approx(
        16.0 / 8.56
    )
    arrays = np.load(tmp_path / "young_probability_predictions.npz")
    assert arrays["posterior_logage_bin_sample_counts"].tolist() == [[2, 1, 1], [0, 2, 2]]


def test_young_star_cmd_diagnostic_splits_recovered_and_missed_cases(
    monkeypatch,
    tmp_path,
):
    raw_data = np.asarray(
        [
            [[7.0], [1.0], [16.0], [15.0], [14.0], [1.0]],
            [[7.2], [10.0], [21.0], [20.0], [19.0], [1.0]],
            [[7.4], [2.0], [18.0], [17.0], [16.0], [1.0]],
            [[7.8], [4.0], [19.5], [18.5], [17.5], [1.0]],
        ],
        dtype=np.float32,
    )
    bundle = SimpleNamespace(
        raw_data=raw_data,
        observed_training_data=raw_data,
        node_features=np.ones((4, 6, 1), dtype=np.float32),
        global_features=None,
        metadata={
            "node_labels": [
                "logAge",
                "rad",
                "GAIA_GAIA3.Gbp_mag",
                "GAIA_GAIA3.G_mag",
                "GAIA_GAIA3.Grp_mag",
                "observable",
            ],
            "theta_node_ids": [0, 1],
            "observable_node_ids": [2, 3, 4, 5],
            "node_feature_names": ["observable_flag"],
            "global_row_indices": [400, 401, 402, 403],
        },
    )
    posterior_logages = {
        0: [7.0] * 8,
        1: [7.0] * 4 + [8.0] * 4,
        2: [7.0] * 2 + [8.0] * 6,
        3: [8.0] * 8,
    }

    def fake_sample_case(_experiment, _bundle, *, case_index, num_samples, **_kwargs):
        assert num_samples == 8
        samples = np.zeros((num_samples, 6), dtype=np.float32)
        samples[:, 0] = posterior_logages[case_index]
        return samples

    monkeypatch.setattr(evaluator, "sample_case", fake_sample_case)
    summary = evaluator.young_star_cmd_diagnostic(
        SimpleNamespace(),
        bundle,
        tmp_path,
        case_indices=np.arange(4, dtype=np.int32),
        num_samples=8,
        probability_threshold=0.5,
        young_logage_max=7.8,
        subset_probability=1.0,
        training_young_fraction=0.25,
        target_young_fraction=None,
        training_logage_bin_prior=None,
        target_logage_bin_fractions=None,
        post_calibration=None,
        progress_every=0,
        seed=3,
    )

    assert summary["posterior_adjustment"] == "raw_model_posterior"
    assert summary["recovered_count"] == 2
    assert summary["missed_count"] == 2
    assert summary["recovery_fraction"] == pytest.approx(0.5)
    assert summary["cmd_case_count"] == 4
    assert (tmp_path / "young_star_recovery_cmd.png").exists()
    assert (tmp_path / "young_star_recovery_cmd_summary.json").exists()
    with (tmp_path / "young_star_recovery_cmd.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert [record["recovered"] for record in records] == ["True", "True", "False", "False"]
    assert [float(record["gaia_bp_rp"]) for record in records] == pytest.approx([2.0] * 4)
    assert float(records[0]["absolute_gaia_g"]) == pytest.approx(5.0)
    assert float(records[1]["absolute_gaia_g"]) == pytest.approx(5.0)


def test_old_star_cmd_diagnostic_counts_false_positives_and_correct_rejections(
    monkeypatch,
    tmp_path,
):
    raw_data = np.asarray(
        [
            [[8.0], [1.0], [16.0], [15.0], [14.0], [1.0]],
            [[8.2], [10.0], [21.0], [20.0], [19.0], [1.0]],
            [[9.0], [2.0], [18.0], [17.0], [16.0], [1.0]],
            [[10.0], [4.0], [19.5], [18.5], [17.5], [1.0]],
        ],
        dtype=np.float32,
    )
    bundle = SimpleNamespace(
        raw_data=raw_data,
        observed_training_data=raw_data,
        node_features=np.ones((4, 6, 1), dtype=np.float32),
        global_features=None,
        metadata={
            "node_labels": [
                "logAge",
                "rad",
                "GAIA_GAIA3.Gbp_mag",
                "GAIA_GAIA3.G_mag",
                "GAIA_GAIA3.Grp_mag",
                "observable",
            ],
            "theta_node_ids": [0, 1],
            "observable_node_ids": [2, 3, 4, 5],
            "node_feature_names": ["observable_flag"],
            "global_row_indices": [500, 501, 502, 503],
        },
    )
    posterior_logages = {
        0: [7.0] * 8,
        1: [7.0] * 4 + [8.0] * 4,
        2: [7.0] * 2 + [8.0] * 6,
        3: [8.0] * 8,
    }

    def fake_sample_case(_experiment, _bundle, *, case_index, num_samples, **_kwargs):
        assert num_samples == 8
        samples = np.zeros((num_samples, 6), dtype=np.float32)
        samples[:, 0] = posterior_logages[case_index]
        return samples

    monkeypatch.setattr(evaluator, "sample_case", fake_sample_case)
    summary = evaluator.old_star_cmd_diagnostic(
        SimpleNamespace(),
        bundle,
        tmp_path,
        case_indices=np.arange(4, dtype=np.int32),
        num_samples=8,
        probability_threshold=0.5,
        young_logage_max=7.8,
        subset_probability=1.0,
        training_young_fraction=0.25,
        target_young_fraction=None,
        training_logage_bin_prior=None,
        target_logage_bin_fractions=None,
        post_calibration=None,
        progress_every=0,
        seed=4,
    )

    assert summary["posterior_adjustment"] == "raw_model_posterior"
    assert summary["false_positive_count"] == 2
    assert summary["correct_rejection_count"] == 2
    assert summary["false_positive_rate"] == pytest.approx(0.5)
    assert summary["cmd_case_count"] == 4
    assert (tmp_path / "old_star_false_positive_cmd.png").exists()
    assert (tmp_path / "old_star_false_positive_cmd_summary.json").exists()
    with (tmp_path / "old_star_false_positive_cmd.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert [record["false_positive"] for record in records] == [
        "True",
        "True",
        "False",
        "False",
    ]
    assert [float(record["gaia_bp_rp"]) for record in records] == pytest.approx([2.0] * 4)
    assert float(records[0]["absolute_gaia_g"]) == pytest.approx(5.0)
    assert float(records[1]["absolute_gaia_g"]) == pytest.approx(5.0)


def test_information_degradation_diagnostic_writes_nested_stress_test_outputs(
    monkeypatch,
    tmp_path,
):
    raw_data = np.asarray(
        [
            [[7.0], [1.0], [2.0], [10.0]],
            [[8.0], [1.0], [4.0], [11.0]],
            [[7.5], [1.0], [8.0], [12.0]],
            [[8.5], [1.0], [16.0], [13.0]],
        ],
        dtype=np.float32,
    )
    bundle = SimpleNamespace(
        raw_data=raw_data,
        observed_training_data=raw_data,
        node_features=np.ones((4, 4, 1), dtype=np.float32),
        global_features=None,
        metadata={
            "node_labels": ["logAge", "parallax", "parallax_snr", "band"],
            "theta_node_ids": [0],
            "observable_node_ids": [1, 2, 3],
            "observable_kinds": ["column", "parallax_snr", "column"],
            "node_feature_names": ["observable_flag"],
            "global_row_indices": [300, 301, 302, 303],
        },
    )

    def fake_sample_case(_experiment, _bundle, *, case_index, num_samples, **_kwargs):
        center = float(raw_data[case_index, 0, 0])
        logage = center + np.linspace(-0.4, 0.4, num_samples, dtype=np.float32)
        samples = np.zeros((num_samples, 4), dtype=np.float32)
        samples[:, 0] = logage
        return samples

    monkeypatch.setattr(evaluator, "sample_case", fake_sample_case)
    summary = evaluator.information_degradation_diagnostic(
        SimpleNamespace(),
        bundle,
        tmp_path,
        case_indices=np.arange(4, dtype=np.int32),
        num_samples=8,
        fractions=np.asarray([1.0, 0.5, 0.0]),
        num_bins=2,
        young_logage_max=7.8,
        training_young_fraction=0.5,
        target_young_fraction=None,
        training_logage_bin_prior=None,
        target_logage_bin_fractions=None,
        post_calibration=None,
        progress_every=0,
        seed=4,
    )

    assert summary["case_count"] == 4
    assert summary["posterior_adjustment"] == "raw_model_posterior"
    assert summary["by_parallax_snr"]["case_count"] == 4
    assert summary["by_natural_measurement_availability"]["case_count"] == 4
    assert (tmp_path / "posterior_information_predictions.csv").exists()
    assert (tmp_path / "posterior_information_summary.json").exists()
    assert (tmp_path / "posterior_quality_by_information.png").exists()
    assert (tmp_path / "posterior_information_degradation.png").exists()
    with (tmp_path / "posterior_information_predictions.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 12
    first_case_counts = [
        int(record["conditioned_node_count"])
        for record in records
        if int(record["case_index"]) == 0
    ]
    assert first_case_counts == [3, 1, 0]
    assert {int(record["naturally_available_base_measurement_count"]) for record in records} == {2}
