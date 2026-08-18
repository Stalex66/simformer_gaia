import pytest

import numpy as np
from types import SimpleNamespace

import train_interface.astro_data as astro_data
from train_interface.astro_data import (
    age_bin_resampling_probabilities,
    assign_logage_bins,
    select_age_bin_resampled_indices,
    select_binary_resampled_indices,
    young_resampling_probabilities,
)


def _selected_young_fraction(source: float, metadata: dict[str, float]) -> float:
    selected_young = source * metadata["young_inclusion_probability"]
    selected_old = (1.0 - source) * metadata["old_inclusion_probability"]
    return selected_young / (selected_young + selected_old)


@pytest.mark.parametrize(
    ("source", "target", "expected_young_keep", "expected_old_keep"),
    [
        (0.01, 0.10, 1.0, 0.01 * 0.90 / (0.10 * 0.99)),
        (0.20, 0.05, 0.05 * 0.80 / (0.20 * 0.95), 1.0),
        (0.25, 0.25, 1.0, 1.0),
    ],
)
def test_young_resampling_probabilities_reach_requested_fraction(
    source,
    target,
    expected_young_keep,
    expected_old_keep,
):
    metadata = young_resampling_probabilities(source, target)

    assert metadata["young_inclusion_probability"] == pytest.approx(expected_young_keep)
    assert metadata["old_inclusion_probability"] == pytest.approx(expected_old_keep)
    assert _selected_young_fraction(source, metadata) == pytest.approx(target)
    assert metadata["expected_retained_fraction"] == pytest.approx(
        source * expected_young_keep + (1.0 - source) * expected_old_keep
    )


def test_young_resampling_rejects_unavailable_stratum():
    with pytest.raises(ValueError, match="Cannot create young rows"):
        young_resampling_probabilities(0.0, 0.1)

    with pytest.raises(ValueError, match="Cannot create old rows"):
        young_resampling_probabilities(1.0, 0.9)


def test_select_binary_resampled_indices_builds_reproducible_model_prior_view():
    young_mask = np.asarray([True] * 10 + [False] * 90)

    first = select_binary_resampled_indices(young_mask, 0.25, seed=7)
    second = select_binary_resampled_indices(young_mask, 0.25, seed=7)

    assert first.tolist() == second.tolist()
    assert first.size == 40
    assert young_mask[first].mean() == pytest.approx(0.25)
    assert set(np.flatnonzero(young_mask)).issubset(set(first))


def test_age_bin_resampling_maximizes_retained_rows_and_reaches_target():
    source = np.asarray([0.1, 0.3, 0.6])
    target = np.asarray([0.2, 0.3, 0.5])

    metadata = age_bin_resampling_probabilities(source, target)
    inclusion = np.asarray(metadata["bin_inclusion_probabilities"])
    selected = source * inclusion

    assert metadata["expected_retained_fraction"] == pytest.approx(0.5)
    assert inclusion == pytest.approx([1.0, 0.5, 5.0 / 12.0])
    assert selected / selected.sum() == pytest.approx(target)


def test_assign_logage_bins_puts_boundary_values_in_lower_bin():
    assignments = assign_logage_bins(
        np.asarray([6.9, 7.2, 7.2001, 7.8, 8.0]),
        [7.2, 7.8],
    )

    assert assignments.tolist() == [0, 0, 1, 1, 2]


def test_select_age_bin_resampled_indices_is_reproducible_and_maximum_size():
    assignments = np.repeat(np.arange(3), [10, 30, 60])
    target = np.asarray([0.2, 0.3, 0.5])

    first = select_age_bin_resampled_indices(assignments, target, seed=11)
    second = select_age_bin_resampled_indices(assignments, target, seed=11)

    assert first.tolist() == second.tolist()
    assert first.size == 50
    assert np.bincount(assignments[first], minlength=3).tolist() == [10, 15, 25]


def test_streaming_stats_record_requested_logage_bins(monkeypatch):
    logage = np.asarray([7.0, 7.8, 8.0, 9.0], dtype=np.float32)
    arrays = {
        "state_values": logage[:, None],
        "observed_values": np.column_stack((logage, np.ones(logage.size))),
        "observable_flags": np.ones((logage.size, 1), dtype=np.float32),
        "errors": np.ones((logage.size, 1), dtype=np.float32),
        "global_features": np.ones((logage.size, 1), dtype=np.float32),
        "global_feature_names": ["observable_fraction"],
    }
    monkeypatch.setattr(
        astro_data,
        "_astro_stream_setup",
        lambda *_args, **_kwargs: {
            "theta_columns": ["logAge"],
            "specs": [SimpleNamespace(label="observable")],
        },
    )
    monkeypatch.setattr(
        astro_data,
        "iter_astro_record_arrays",
        lambda *_args, **_kwargs: iter([arrays]),
    )

    stats = astro_data.compute_astro_streaming_stats(
        "unused.parquet",
        logage_bin_boundaries=[7.8, 8.5],
    )

    assert stats["logage_bin_boundaries"] == [7.8, 8.5]
    assert stats["logage_bin_counts"] == [2, 1, 1]
    assert stats["logage_bin_fractions"] == pytest.approx([0.5, 0.25, 0.25])


def test_streaming_iterator_applies_age_resampling(monkeypatch):
    logage = np.asarray([7.0] * 10 + [9.0] * 90, dtype=np.float32)
    arrays = {
        "state_values": logage[:, None],
        "observed_values": np.column_stack((logage, np.ones(logage.size, dtype=np.float32))),
        "observable_flags": np.ones((logage.size, 1), dtype=np.float32),
        "errors": np.ones((logage.size, 1), dtype=np.float32),
        "global_features": np.ones((logage.size, 1), dtype=np.float32),
        "global_feature_names": ["observable_fraction"],
    }
    monkeypatch.setattr(
        astro_data,
        "_astro_stream_setup",
        lambda *_args, **_kwargs: {"theta_columns": ["logAge"]},
    )
    monkeypatch.setattr(
        astro_data,
        "iter_astro_record_arrays",
        lambda *_args, **_kwargs: iter([arrays]),
    )

    batches = list(
        astro_data.iter_normalized_astro_training_batches(
            "unused.parquet",
            value_means=[0.0, 0.0],
            value_stds=[1.0, 1.0],
            uncertainty_stats={
                "log_error_mean": [0.0],
                "log_error_std": [1.0],
                "error_floor": 1e-6,
            },
            global_feature_stats={"enabled": False},
            global_batch_size=10,
            pad_last_batch=False,
            resample_young_fraction=1.0,
            source_young_fraction=0.1,
            young_logage_max=7.8,
        )
    )

    assert len(batches) == 1
    batch_values, _, _ = batches[0]
    assert batch_values.shape == (10, 2, 1)
    assert np.all(batch_values[:, 0, 0] <= 7.8)


def test_streaming_iterator_distributes_resampled_logage_bins_across_batches(monkeypatch):
    logage = np.repeat(np.asarray([7.0, 8.0, 9.0], dtype=np.float32), 12)
    arrays = {
        "state_values": logage[:, None],
        "observed_values": np.column_stack((logage, np.ones(logage.size, dtype=np.float32))),
        "observable_flags": np.ones((logage.size, 1), dtype=np.float32),
        "errors": np.ones((logage.size, 1), dtype=np.float32),
        "global_features": np.ones((logage.size, 1), dtype=np.float32),
        "global_feature_names": ["observable_fraction"],
    }
    monkeypatch.setattr(
        astro_data,
        "_astro_stream_setup",
        lambda *_args, **_kwargs: {"theta_columns": ["logAge"]},
    )
    monkeypatch.setattr(
        astro_data,
        "iter_astro_record_arrays",
        lambda *_args, **_kwargs: iter([arrays]),
    )

    batches = list(
        astro_data.iter_normalized_astro_training_batches(
            "unused.parquet",
            value_means=[0.0, 0.0],
            value_stds=[1.0, 1.0],
            uncertainty_stats={
                "log_error_mean": [0.0],
                "log_error_std": [1.0],
                "error_floor": 1e-6,
            },
            global_feature_stats={"enabled": False},
            global_batch_size=6,
            pad_last_batch=False,
            stratify_logage_batches=True,
            resample_logage_bin_boundaries=[7.5, 8.5],
            resample_logage_source_fractions=[1.0 / 3.0] * 3,
            resample_logage_target_fractions=[1.0 / 3.0] * 3,
            young_logage_max=7.8,
        )
    )

    assert len(batches) == 6
    for batch_values, _, _ in batches:
        bin_ids = assign_logage_bins(batch_values[:, 0, 0], [7.5, 8.5])
        assert np.bincount(bin_ids, minlength=3).tolist() == [2, 2, 2]
