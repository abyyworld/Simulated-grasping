"""The scaling study's statistics and outputs: fits, scatter, seed variance, CSV, figure.

These run on a synthetic result rather than a real one so they stay fast and so
they exercise the edge cases a real run would not reach for hours: a single
point, a missing control, a poorly supported slope. The last section checks
the numbers quoted in docs/scaling.md against the committed result files.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from simgrasp.scaling import measure_seed_variance, write_csv
from simgrasp.scaling_plot import plot_scaling


def _point(scenes: int, samples: int, seen: float, unseen: float, angle: float) -> dict:
    return {
        "train_scenes": scenes, "train_samples": samples, "epochs": 10,
        "best_val_ap": 0.5, "train_seconds": 12.0, "point_seconds": 20.0,
        "seen": {"rate": seen, "ci95": [seen - 0.05, seen + 0.05], "n": 200},
        "unseen": {"rate": unseen, "ci95": [unseen - 0.05, unseen + 0.05], "n": 200},
        "generalisation_gap_pp": 100.0 * (seen - unseen),
        "angle": {"angle_error_deg": angle, "angle_error_deg_seen": angle - 3,
                  "angle_error_deg_heldout": angle + 2, "bin_spread": 0.05},
    }


@pytest.fixture
def result() -> dict:
    return {
        "config": {"eval_episodes": 200},
        "dataset": {"backend": "mujoco", "n_scenes": 6000, "angles_per_scene": 3},
        "controls": {"heuristic": {"seen": {"rate": 0.88, "ci95": [0.8, 0.93], "n": 200},
                                   "unseen": {"rate": 0.75, "ci95": [0.65, 0.83], "n": 200}}},
        "points": [_point(128, 384, 0.55, 0.35, 52.0),
                   _point(512, 1536, 0.70, 0.45, 48.0),
                   _point(2048, 6144, 0.80, 0.55, 44.0)],
    }


def test_csv_has_one_row_per_point(result, tmp_path):
    path = tmp_path / "scaling.csv"
    write_csv(result, path)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 3
    assert [int(r["train_samples"]) for r in rows] == [384, 1536, 6144]
    assert float(rows[-1]["unseen_rate"]) == pytest.approx(0.55)
    assert float(rows[-1]["angle_error_deg"]) == pytest.approx(44.0)


def test_figure_is_written(result, tmp_path):
    path = plot_scaling(result, tmp_path / "curve.png")
    assert path.exists()
    # A PNG signature, so a silently empty file fails rather than passing.
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 10_000


def test_figure_survives_a_missing_control(result, tmp_path):
    result["controls"] = {}
    assert plot_scaling(result, tmp_path / "curve.png").exists()


def test_figure_survives_a_single_point(result, tmp_path):
    result["points"] = result["points"][:1]
    assert plot_scaling(result, tmp_path / "curve.png").exists()


def test_plot_rejects_an_empty_curve(result, tmp_path):
    result["points"] = []
    with pytest.raises(ValueError, match="no scaling points"):
        plot_scaling(result, tmp_path / "curve.png")


# --------------------------------------------------------------------------- #
# Reading the curve.
# --------------------------------------------------------------------------- #


def test_slope_is_points_of_success_per_doubling():
    """A synthetic curve rising exactly 5 points per doubling must fit as 5."""
    from simgrasp.scaling import fit_log_trend

    samples = [1000, 2000, 4000, 8000, 16000]
    rates = [0.30 + 0.05 * i for i in range(5)]
    trend = fit_log_trend(samples, rates)
    assert trend["slope_per_doubling_pp"] == pytest.approx(5.0, abs=1e-9)
    assert trend["r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert trend["n_points"] == 5


def test_a_flat_curve_has_a_flat_slope_and_no_projection():
    from simgrasp.scaling import fit_log_trend, samples_to_reach

    trend = fit_log_trend([1000, 2000, 4000], [0.5, 0.5, 0.5])
    assert trend["slope_per_doubling_pp"] == pytest.approx(0.0, abs=1e-9)
    assert samples_to_reach(trend, 0.75) == float("inf")


def test_a_falling_curve_never_reaches_the_target():
    from simgrasp.scaling import fit_log_trend, samples_to_reach

    trend = fit_log_trend([1000, 2000, 4000], [0.6, 0.55, 0.5])
    assert trend["slope_per_doubling_pp"] < 0
    assert samples_to_reach(trend, 0.75) == float("inf")


def test_projection_inverts_the_fit():
    """Feeding the fit's own prediction back must return the size it came from."""
    from simgrasp.scaling import fit_log_trend, samples_to_reach

    samples = [1000, 2000, 4000, 8000]
    rates = [0.30 + 0.05 * i for i in range(4)]
    trend = fit_log_trend(samples, rates)
    # The fit passes through 0.45 at 8000 samples, so asking where it reaches
    # 0.45 must give 8000 back.
    assert samples_to_reach(trend, 0.45) == pytest.approx(8000, rel=1e-6)


def test_a_single_point_cannot_be_fitted():
    from simgrasp.scaling import fit_log_trend

    trend = fit_log_trend([1000], [0.5])
    assert trend["n_points"] == 1
    assert trend["slope_per_doubling_pp"] != trend["slope_per_doubling_pp"]  # NaN


def test_read_curve_labels_the_extrapolation(result):
    """The projection must never appear without the word extrapolation."""
    from simgrasp.scaling import read_curve

    reading = read_curve(result)
    assert reading["measured_range"] == [384, 6144]
    assert reading["trends"]["held_out_success"]["slope_per_doubling_pp"] > 0
    extrapolation = reading["extrapolation"]
    assert "Extrapolated" in extrapolation["note"]
    assert "not a measurement" in extrapolation["note"].lower()
    assert extrapolation["projected_samples"] > 6144


def test_a_poorly_supported_slope_is_not_extrapolated():
    """A slope that explains almost none of the scatter must not be inverted.

    This is the case the real five-point curve hit: a positive fitted slope with
    an r-squared of 0.09, which inverted to a projection of 2.7e14 samples. A
    confident-looking number derived from noise is worse than no number.
    """
    from simgrasp.scaling import fit_log_trend, read_curve, samples_to_reach

    noisy = fit_log_trend([384, 768, 1536, 3072, 6144],
                          [0.42, 0.48, 0.42, 0.52, 0.44])
    assert 0 < noisy["slope_per_doubling_pp"] < 2
    assert noisy["r_squared"] < 0.5
    assert samples_to_reach(noisy, 0.755) == float("inf")

    reading = read_curve({
        "points": [
            {"train_samples": n, "seen": {"rate": 0.7}, "unseen": {"rate": r},
             "angle": {"angle_error_deg_heldout": 45.0}}
            for n, r in zip([384, 768, 1536, 3072, 6144],
                            [0.42, 0.48, 0.42, 0.52, 0.44], strict=True)],
        "controls": {"heuristic": {"unseen": {"rate": 0.755}}},
    })
    extrapolation = reading["extrapolation"]
    assert extrapolation["projected_samples"] is None
    assert "not distinguishable from flat" in extrapolation["note"]
    assert "not evidence that the curve is flat" in extrapolation["note"]


def test_the_slope_carries_a_confidence_interval():
    """A null result is only useful if it comes with a bound."""
    from simgrasp.scaling import fit_log_trend

    trend = fit_log_trend([384, 768, 1536, 3072, 6144],
                          [0.42, 0.48, 0.42, 0.52, 0.44])
    low, high = trend["slope_ci95_pp"]
    assert low < trend["slope_per_doubling_pp"] < high
    assert trend["slope_stderr_pp"] > 0
    assert trend["degrees_of_freedom"] == 3


def test_a_perfect_fit_has_a_zero_width_interval():
    from simgrasp.scaling import fit_log_trend

    trend = fit_log_trend([1000, 2000, 4000, 8000], [0.30, 0.35, 0.40, 0.45])
    low, high = trend["slope_ci95_pp"]
    assert low == pytest.approx(5.0, abs=1e-6)
    assert high == pytest.approx(5.0, abs=1e-6)
    assert trend["slope_stderr_pp"] == pytest.approx(0.0, abs=1e-9)


def test_two_points_cannot_support_an_interval():
    """With two points the fit is exact and there are no residual degrees of freedom."""
    from simgrasp.scaling import fit_log_trend

    trend = fit_log_trend([1000, 2000], [0.30, 0.40])
    assert trend["degrees_of_freedom"] == 0
    assert trend["slope_stderr_pp"] != trend["slope_stderr_pp"]  # NaN


# --------------------------------------------------------------------------- #
# Where the scatter comes from.
# --------------------------------------------------------------------------- #


def _points_with_n(rates, n):
    return [{"train_samples": s, "unseen": {"rate": r, "n": n}}
            for s, r in zip([384, 768, 1536, 3072, 6144], rates, strict=True)]


def test_scatter_splits_into_evaluation_and_training_noise():
    from simgrasp.scaling import decompose_scatter, fit_log_trend

    rates = [0.435, 0.485, 0.447, 0.519, 0.484]
    trend = fit_log_trend([384, 768, 1536, 3072, 6144], rates)
    scatter = decompose_scatter(_points_with_n(rates, 1500), trend)
    # Variances add, so each part is smaller than the total.
    assert scatter["evaluation_sd_pp"] < scatter["residual_sd_pp"]
    assert scatter["training_sd_pp"] < scatter["residual_sd_pp"]
    combined = (scatter["evaluation_sd_pp"] ** 2 + scatter["training_sd_pp"] ** 2) ** 0.5
    assert combined == pytest.approx(scatter["residual_sd_pp"], rel=1e-6)


def test_more_episodes_shrink_only_the_evaluation_term():
    """The point of the decomposition: it says when more episodes stop helping."""
    from simgrasp.scaling import decompose_scatter, fit_log_trend

    rates = [0.435, 0.485, 0.447, 0.519, 0.484]
    trend = fit_log_trend([384, 768, 1536, 3072, 6144], rates)
    small = decompose_scatter(_points_with_n(rates, 200), trend)
    large = decompose_scatter(_points_with_n(rates, 1500), trend)
    assert large["evaluation_sd_pp"] < small["evaluation_sd_pp"]
    # The residual is a property of the points, so it does not move.
    assert large["residual_sd_pp"] == pytest.approx(small["residual_sd_pp"])
    assert large["training_sd_pp"] > small["training_sd_pp"]


def test_scatter_explained_entirely_by_evaluation_leaves_no_training_term():
    """A negative variance estimate must floor at zero, not produce a NaN."""
    from simgrasp.scaling import decompose_scatter, fit_log_trend

    rates = [0.40, 0.45, 0.50, 0.55, 0.60]  # exactly linear, so no residual at all
    trend = fit_log_trend([384, 768, 1536, 3072, 6144], rates)
    scatter = decompose_scatter(_points_with_n(rates, 50), trend)
    assert scatter["training_sd_pp"] == 0.0
    assert scatter["dominant_noise_source"] == "evaluation"


# --------------------------------------------------------------------------- #
# Repeated runs at one size: what a re-run does, measured directly.
# --------------------------------------------------------------------------- #


def _sv_point(samples, seed, rate, n=1500):
    return {"train_samples": samples, "train_seed": seed,
            "unseen": {"rate": rate, "n": n}}


def test_a_single_seed_per_size_supports_no_estimate():
    """One run cannot tell you how much a re-run would move."""
    result = measure_seed_variance([_sv_point(384, 0, 0.43), _sv_point(1536, 0, 0.45)])
    assert result["per_size"] == []
    assert "pooled" not in result


def test_identical_replicates_leave_no_training_variance():
    """Same number three times means the only spread is the sampling floor."""
    points = [_sv_point(1536, seed, 0.45) for seed in (0, 1, 2)]
    result = measure_seed_variance(points)
    row = result["per_size"][0]
    assert row["n_seeds"] == 3
    assert row["observed_sd_pp"] == pytest.approx(0.0)
    assert row["training_sd_pp"] == 0.0


def test_observed_spread_is_the_sample_standard_deviation():
    points = [_sv_point(1536, 0, 0.40), _sv_point(1536, 1, 0.50), _sv_point(1536, 2, 0.45)]
    row = measure_seed_variance(points)["per_size"][0]
    expected = math.sqrt(((40 - 45) ** 2 + (50 - 45) ** 2 + 0) / 2)
    assert row["observed_sd_pp"] == pytest.approx(expected)
    assert row["mean_pp"] == pytest.approx(45.0)
    assert row["range_pp"] == pytest.approx(10.0)
    assert row["seeds"] == [0, 1, 2]


def test_evaluation_noise_is_removed_from_the_training_estimate():
    """Spread no larger than the binomial floor is not evidence of run variance."""
    points = [_sv_point(1536, 0, 0.450), _sv_point(1536, 1, 0.455), _sv_point(1536, 2, 0.452)]
    row = measure_seed_variance(points)["per_size"][0]
    assert row["evaluation_sd_pp"] > row["observed_sd_pp"]
    assert row["training_sd_pp"] == 0.0, "must floor at zero, not go imaginary"


def test_more_evaluation_episodes_shift_spread_into_the_training_term():
    """The same observed spread means more when each measurement is tighter."""
    rates = (0.40, 0.50, 0.45)
    loose = measure_seed_variance([_sv_point(1536, i, r, n=100)
                                   for i, r in enumerate(rates)])["per_size"][0]
    tight = measure_seed_variance([_sv_point(1536, i, r, n=5000)
                                   for i, r in enumerate(rates)])["per_size"][0]
    assert loose["observed_sd_pp"] == pytest.approx(tight["observed_sd_pp"])
    assert tight["training_sd_pp"] > loose["training_sd_pp"]


def test_pooling_weights_by_degrees_of_freedom():
    """Three seeds at one size must count twice as much as two at another."""
    points = [
        _sv_point(384, 0, 0.40), _sv_point(384, 1, 0.50), _sv_point(384, 2, 0.45),
        _sv_point(1536, 0, 0.44), _sv_point(1536, 1, 0.46),
    ]
    result = measure_seed_variance(points)
    pooled = result["pooled"]
    assert pooled["degrees_of_freedom"] == 3, "2 from the triple, 1 from the pair"

    small = next(r for r in result["per_size"] if r["train_samples"] == 384)
    large = next(r for r in result["per_size"] if r["train_samples"] == 1536)
    expected = math.sqrt((2 * small["observed_sd_pp"] ** 2
                          + 1 * large["observed_sd_pp"] ** 2) / 3)
    assert pooled["observed_sd_pp"] == pytest.approx(expected)


def test_sizes_are_reported_in_order():
    points = [_sv_point(6144, 0, 0.48), _sv_point(6144, 1, 0.50),
              _sv_point(384, 0, 0.43), _sv_point(384, 1, 0.45)]
    sizes = [row["train_samples"] for row in measure_seed_variance(points)["per_size"]]
    assert sizes == [384, 6144]


def test_points_without_an_episode_count_are_skipped():
    """A point written before the count was recorded must not crash the estimate."""
    points = [_sv_point(1536, 0, 0.44), _sv_point(1536, 1, 0.46),
              {"train_samples": 1536, "train_seed": 2, "unseen": {"rate": 0.45}}]
    row = measure_seed_variance(points)["per_size"][0]
    assert row["n_seeds"] == 2


# --------------------------------------------------------------------------- #
# The committed results. Every number docs/scaling.md quotes is recomputed here
# from the files in results/scaling/mujoco, so the write-up cannot drift away
# from the artefacts.
# --------------------------------------------------------------------------- #

RESULTS = Path(__file__).resolve().parents[1] / "results" / "scaling" / "mujoco"


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads((RESULTS / "scaling.json").read_text())


def test_committed_curve_has_six_points_at_1500_episodes(committed):
    points = committed["points"]
    assert [p["train_samples"] for p in points] == [384, 768, 1536, 3072, 6144, 12288]
    for p in points:
        assert p["seen"]["n"] == 1500 and p["unseen"]["n"] == 1500
        assert p["epochs"] == 12
        # The orientation means rest on far fewer grasps than the success rates.
        assert p["angle"]["n_seen"] == 59 and p["angle"]["n_heldout"] == 167
    assert committed["config"]["input_size"] == 112
    assert committed["dataset"]["backend"] == "mujoco"


def test_committed_control_is_the_quoted_number(committed):
    held_out = committed["controls"]["heuristic"]["unseen"]
    assert held_out["n"] == 1500
    assert round(100 * held_out["rate"], 1) == 79.5
    assert [round(100 * x, 1) for x in held_out["ci95"]] == [77.3, 81.4]


def test_committed_trends_are_recomputed_not_copied(committed):
    from simgrasp.scaling import read_curve

    trends = read_curve(committed)["trends"]
    held = trends["held_out_success"]
    angle = trends["held_out_angle_error"]
    assert held["slope_per_doubling_pp"] == pytest.approx(1.06, abs=0.01)
    assert held["slope_ci95_pp"] == pytest.approx([-0.70, 2.83], abs=0.01)
    assert angle["slope_per_doubling_pp"] == pytest.approx(-0.74, abs=0.01)
    assert angle["slope_ci95_pp"] == pytest.approx([-1.39, -0.08], abs=0.01)
    assert committed["reading"]["trends"]["held_out_success"]["slope_per_doubling_pp"] == \
        pytest.approx(held["slope_per_doubling_pp"])


def test_committed_seed_variance_is_recomputed():
    from simgrasp.scaling import load_points

    measured = measure_seed_variance(load_points(RESULTS))
    assert [row["train_samples"] for row in measured["per_size"]] == [384, 1536, 6144]
    assert all(row["n_seeds"] == 3 for row in measured["per_size"])
    middle = measured["per_size"][1]
    assert [round(r, 1) for r in middle["rates_pp"]] == [44.7, 50.2, 55.7]
    assert measured["pooled"]["degrees_of_freedom"] == 6
    assert measured["pooled"]["training_sd_pp"] == pytest.approx(3.29, abs=0.01)
    stored = json.loads((RESULTS / "seed_variance.json").read_text())
    assert stored["pooled"]["training_sd_pp"] == pytest.approx(
        measured["pooled"]["training_sd_pp"])
