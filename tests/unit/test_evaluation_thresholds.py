
"""Tests for regression threshold configuration."""

import json

import pytest

from backend.app.evaluation.thresholds import (
    get_metric_threshold,
    load_thresholds,
    validate_thresholds,
)


def sample_thresholds():
    return {
        "schema_version": 1,
        "default": {
            "direction": "higher_is_better",
            "max_allowed_degradation": 0.05,
        },
        "metrics": {
            "exact_match": {
                "direction": "higher_is_better",
                "max_allowed_degradation": 0.02,
            }
        },
        "security": {
            "require_all_pass": True,
            "require_same_cases": True,
        },
    }


def test_load_default_threshold_configuration():
    thresholds = load_thresholds()

    assert thresholds["schema_version"] == 1
    assert thresholds["metrics"]["exact_match"][
        "max_allowed_degradation"
    ] == 0.02

    assert thresholds["security"]["require_all_pass"] is True
    assert thresholds["security"]["require_same_cases"] is True


def test_get_metric_specific_threshold():
    thresholds = sample_thresholds()

    result = get_metric_threshold("exact_match", thresholds)

    assert result["direction"] == "higher_is_better"
    assert result["max_allowed_degradation"] == 0.02


def test_unknown_metric_uses_default_threshold():
    thresholds = sample_thresholds()

    result = get_metric_threshold("response_latency", thresholds)

    assert result["direction"] == "higher_is_better"
    assert result["max_allowed_degradation"] == 0.05


def test_lower_is_better_metric_is_supported(tmp_path):
    config = sample_thresholds()

    config["metrics"]["response_latency"] = {
        "direction": "lower_is_better",
        "max_allowed_degradation": 0.10,
    }

    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    thresholds = load_thresholds(path)
    result = get_metric_threshold("response_latency", thresholds)

    assert result["direction"] == "lower_is_better"
    assert result["max_allowed_degradation"] == 0.10


def test_validate_thresholds_rejects_invalid_direction():
    config = sample_thresholds()
    config["metrics"]["exact_match"]["direction"] = "ascending"

    with pytest.raises(ValueError, match="Invalid direction"):
        validate_thresholds(config)


@pytest.mark.parametrize(
    "degradation",
    [-0.1, 1.1, True, float("nan"), float("inf")],
)
def test_validate_thresholds_rejects_invalid_degradation(degradation):
    config = sample_thresholds()
    config["metrics"]["exact_match"][
        "max_allowed_degradation"
    ] = degradation

    with pytest.raises(ValueError, match="max_allowed_degradation"):
        validate_thresholds(config)


def test_validate_thresholds_rejects_unsupported_version():
    config = sample_thresholds()
    config["schema_version"] = 2

    with pytest.raises(ValueError, match="Unsupported threshold schema"):
        validate_thresholds(config)


def test_validate_thresholds_requires_security_booleans():
    config = sample_thresholds()
    config["security"]["require_all_pass"] = "true"

    with pytest.raises(ValueError, match="must be a boolean"):
        validate_thresholds(config)


def test_load_thresholds_rejects_invalid_json(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid regression threshold JSON"):
        load_thresholds(path)


def test_load_thresholds_rejects_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_thresholds(path)

def test_noise_sensitivity_is_lower_is_better():
    thresholds = load_thresholds()
    rule = get_metric_threshold("noise_sensitivity", thresholds)

    assert rule["direction"] == "lower_is_better"
    assert rule["max_allowed_degradation"] == 0.05