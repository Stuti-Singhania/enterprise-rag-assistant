
"""Load and validate configurable evaluation regression thresholds."""

import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_THRESHOLDS_PATH = (
    PROJECT_ROOT / "evals" / "regression_thresholds.json"
)

SUPPORTED_DIRECTIONS = {
    "higher_is_better",
    "lower_is_better",
}


def _validate_metric_rule(
    rule: dict[str, Any],
    metric_name: str,
) -> None:
    """Validate the threshold rule for one metric."""

    if not isinstance(rule, dict):
        raise ValueError(
            f"Threshold rule for {metric_name} must be an object."
        )

    direction = rule.get("direction")

    if direction not in SUPPORTED_DIRECTIONS:
        raise ValueError(
            f"Invalid direction for metric {metric_name}."
        )

    degradation = rule.get("max_allowed_degradation")

    if (
        not isinstance(degradation, (int, float))
        or isinstance(degradation, bool)
        or not math.isfinite(degradation)
        or not 0 <= degradation <= 1
    ):
        raise ValueError(
            f"Invalid max_allowed_degradation for {metric_name}."
        )


def validate_thresholds(
    thresholds: dict[str, Any],
) -> None:
    """Validate the complete regression threshold configuration."""

    if not isinstance(thresholds, dict):
        raise TypeError("Threshold configuration must be an object.")

    version = thresholds.get("schema_version")

    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != 1
    ):
        raise ValueError("Unsupported threshold schema version.")

    _validate_metric_rule(
        thresholds.get("default"),
        "default",
    )

    metrics = thresholds.get("metrics")

    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object.")

    for metric_name, rule in metrics.items():
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError("Metric names must be non-empty strings.")

        _validate_metric_rule(rule, metric_name)

    security = thresholds.get("security")

    if not isinstance(security, dict):
        raise ValueError("security configuration must be an object.")

    for field in ("require_all_pass", "require_same_cases"):
        if not isinstance(security.get(field), bool):
            raise ValueError(
                f"security.{field} must be a boolean."
            )


def load_thresholds(
    thresholds_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate regression thresholds from JSON."""

    path = Path(
        thresholds_path or DEFAULT_THRESHOLDS_PATH
    ).expanduser()

    if not path.is_file():
        raise FileNotFoundError(
            f"Regression threshold file not found: {path}"
        )

    try:
        thresholds = json.loads(
            path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid regression threshold JSON: {exc}"
        ) from exc

    validate_thresholds(thresholds)

    return thresholds


def get_metric_threshold(
    metric_name: str,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Get a metric-specific rule or fall back to the default rule."""

    validate_thresholds(thresholds)

    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError("metric_name must be a non-empty string.")

    rule = thresholds["metrics"].get(
        metric_name,
        thresholds["default"],
    )

    return dict(rule)
