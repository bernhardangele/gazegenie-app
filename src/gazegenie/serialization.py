"""JSON serialization and DataFrame helper utilities (no Streamlit dependencies)."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

DEFAULT_REORDER_COLS: list[str] = [
    "subject",
    "trial_id",
    "item",
    "condition",
    "fixation_number",
    "num",
    "word_number",
    "sentence_number",
    "duration",
    "start_uncorrected",
    "stop_uncorrected",
    "start_time",
    "end_time",
    "corrected_start_time",
    "corrected_end_time",
    "dX",
    "dY",
]

LARGE_TRIAL_KEYS: tuple[str, ...] = (
    "dffix_no_clean",
    "chars_list",
    "trial_lines",
    "dffix",
    "gaze_df",
    "chars_df",
    "saccade_df",
    "combined_df",
    "own_sentence_measures_dfs_for_algo",
    "own_word_measures_dfs_for_algo",
    "words_list",
    "chars_df_alt",
    "EMReading_fix",
    "dffix_sacdf_popEye",
    "fixdf_popEye",
    "sacdf_popEye",
    "events_df",
)


class NpEncoder(json.JSONEncoder):
    """JSON encoder supporting NumPy scalars/arrays and ``pathlib.Path``."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def make_json_serializable(obj: Any) -> Any:
    """Recursively convert objects into JSON-serializable Python primitives."""
    if isinstance(obj, dict):
        return {str(key): make_json_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    if isinstance(obj, set):
        return [make_json_serializable(item) for item in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return make_json_serializable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Series):
        return make_json_serializable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return make_json_serializable(obj.to_dict(orient="records"))
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, type(None))):
        return obj
    try:
        return str(obj)
    except Exception:
        return None


def _convert_to_json(obj: Any) -> Any:
    """Convert nested objects (including DataFrames) to JSON-compatible structures."""
    if isinstance(obj, (int, float, str, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _convert_to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_to_json(item) for item in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _convert_to_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if hasattr(obj, "to_dict"):
        return _convert_to_json(obj.to_dict())
    if hasattr(obj, "tolist"):
        return _convert_to_json(obj.tolist())
    if obj is None:
        return None
    try:
        return str(obj)
    except Exception as exc:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable") from exc


def save_trial_to_json(trial: dict[str, Any], savename: str | Path) -> Path:
    """Write a trial or metadata dictionary to a UTF-8 JSON file."""
    filtered_trial: dict[str, Any] = {}
    for key, value in trial.items():
        try:
            filtered_trial[key] = _convert_to_json(value)
        except TypeError as err:
            LOGGER.warning("Skipping non-serializable key '%s': %s", key, err)

    out_path = Path(savename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(filtered_trial, f, ensure_ascii=False, indent=4, cls=NpEncoder)
    return out_path


def ensure_dataframe(obj: Any, *, label: str = "data", context: str | None = None) -> pd.DataFrame:
    """Convert ``obj`` to a ``pd.DataFrame`` or raise ``ValueError`` when ``None``."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if obj is None:
        parts = [f"{label} is missing"]
        if context:
            parts.append(f"({context})")
        message = " ".join(parts) + "."
        LOGGER.error(message)
        raise ValueError(message)
    return pd.DataFrame(obj)


def reorder_columns(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Move ``cols`` (that exist in ``df``) to the front while preserving remaining order."""
    target_cols = cols if cols is not None else DEFAULT_REORDER_COLS
    existing_cols = [col for col in target_cols if col in df.columns]
    other_cols = [col for col in df.columns if col not in target_cols]
    return df[existing_cols + other_cols]


def filter_trial_for_export(trial: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied trial dict stripped of large DataFrames/arrays for JSON export."""
    cleaned = copy.deepcopy(trial)
    for k in list(cleaned.keys()):
        if isinstance(cleaned[k], (pd.DataFrame, np.ndarray)) or k in LARGE_TRIAL_KEYS:
            cleaned.pop(k, None)
    if "line_heights" in cleaned:
        cleaned["line_heights"] = list(np.unique(cleaned["line_heights"]))
    return cleaned


def pop_large_trial_entries(
    all_trials_by_subj: dict[str, dict[str, Any]],
    subject: str,
    trial_id: str,
    trial: dict[str, Any],
) -> dict[str, Any]:
    """Store a compact copy of ``trial`` in ``all_trials_by_subj[subject][trial_id]``."""
    trial_for_comb = filter_trial_for_export(trial)
    all_trials_by_subj.setdefault(subject, {})[trial_id] = trial_for_comb
    return trial_for_comb


def check_for_32bit_dtypes(x: Any) -> Any:
    """Convert NumPy numeric scalars to native Python ``int`` or ``float``."""
    if np.issubdtype(type(x), np.number) and int(x) == x and not isinstance(x, bool):
        return int(x)
    if np.issubdtype(type(x), np.number) and float(x) == x and not isinstance(x, bool):
        return float(x)
    return x
