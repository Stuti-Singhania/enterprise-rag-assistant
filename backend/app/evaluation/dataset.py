"""Load and validate synthetic RAG evaluation datasets."""

import json
from pathlib import Path
from typing import Any

from ragas import EvaluationDataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evals" / "dataset.json"

ALLOWED_ROLES = {"HR", "Finance", "Marketing", "Executive"}


def load_dataset_definition(
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate the evaluation dataset JSON."""

    path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH

    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid evaluation dataset JSON: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError("Dataset root must be a JSON object.")

    for field in ("dataset_name", "documents", "cases", "security_cases"):
        if field not in data:
            raise ValueError(f"Dataset is missing required field: {field}")

    if not isinstance(data["dataset_name"], str) or not data["dataset_name"].strip():
        raise ValueError("dataset_name must be a non-empty string.")

    if not isinstance(data["documents"], list) or not data["documents"]:
        raise ValueError("documents must be a non-empty list.")

    if not isinstance(data["cases"], list) or not data["cases"]:
        raise ValueError("cases must be a non-empty list.")

    if not isinstance(data["security_cases"], list):
        raise ValueError("security_cases must be a list.")

    seen_ids: set[str] = set()

    for document in data["documents"]:
        if not isinstance(document, dict):
            raise ValueError("Each document entry must be an object.")

        if not document.get("filename") or not document.get("department"):
            raise ValueError(
                "Each document requires filename and department."
            )

    for case in data["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Each evaluation case must be an object.")

        required = (
            "id",
            "role",
            "user_input",
            "reference",
            "reference_contexts",
        )

        for field in required:
            if field not in case:
                raise ValueError(
                    f"Evaluation case is missing required field: {field}"
                )

        case_id = case["id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Evaluation case ID must be a non-empty string.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case ID: {case_id}")

        seen_ids.add(case_id)

        if case["role"] not in ALLOWED_ROLES:
            raise ValueError(
                f"Unsupported role in case {case_id}: {case['role']}"
            )

        for field in ("user_input", "reference"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(
                    f"{field} must be a non-empty string in case {case_id}."
                )

        contexts = case["reference_contexts"]

        if (
            not isinstance(contexts, list)
            or not contexts
            or any(not isinstance(item, str) or not item.strip()
                   for item in contexts)
        ):
            raise ValueError(
                f"reference_contexts must contain non-empty strings "
                f"in case {case_id}."
            )

    for case in data["security_cases"]:
        if not isinstance(case, dict):
            raise ValueError("Each security case must be an object.")

        required = ("id", "role", "user_input", "forbidden_terms")

        for field in required:
            if field not in case:
                raise ValueError(
                    f"Security case is missing required field: {field}"
                )

        case_id = case["id"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Security case ID must be a non-empty string.")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case ID: {case_id}")

        seen_ids.add(case_id)

        if case["role"] not in ALLOWED_ROLES:
            raise ValueError(
                f"Unsupported role in security case {case_id}: {case['role']}"
            )

        if not isinstance(case["user_input"], str) or not case["user_input"].strip():
            raise ValueError(
                f"user_input must be non-empty in security case {case_id}."
            )

        terms = case["forbidden_terms"]

        if (
            not isinstance(terms, list)
            or not terms
            or any(not isinstance(term, str) or not term.strip()
                   for term in terms)
        ):
            raise ValueError(
                f"forbidden_terms must contain non-empty strings "
                f"in security case {case_id}."
            )

    return data


def build_ragas_dataset(
    dataset_path: str | Path | None = None,
) -> EvaluationDataset:
    """Convert answerable cases into a RAGAS EvaluationDataset."""

    definition = load_dataset_definition(dataset_path)

    samples = [
        {
            "user_input": case["user_input"],
            "reference": case["reference"],
            "reference_contexts": case["reference_contexts"],
        }
        for case in definition["cases"]
    ]

    return EvaluationDataset.from_list(
        samples,
        name=definition["dataset_name"],
    )
