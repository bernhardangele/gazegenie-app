"""Custom CSV/TXT/DAT fixation and stimulus loading utilities (no Streamlit)."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path
from typing import Any

import jellyfish as jf
import numpy as np
import pandas as pd

from gazegenie.config import FixationColumnMapping, StimulusColumnMapping
from gazegenie.constants import (
    COLNAME_CANDIDATES_CUSTOM_CSV_FIX,
    COLNAMES_CUSTOM_CSV_STIM,
)
from gazegenie.io.asc import (
    add_words,
    calc_xdiff_ydiff,
    close_gaps_in_words_list,
)
from gazegenie.io.asc import (
    close_gaps_between_lines as _close_gaps_between_lines,
)

LOGGER = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
CSV_EXTENSIONS = {".csv", ".txt", ".dat"}


def make_ints_float(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast integer columns to float for consistent downstream arithmetic."""
    for col in df.columns:
        if "int" in str(df[col].dtype).lower():
            df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def get_decoded_input_from_file(file: Any) -> str:
    """Decode a path or file-like object trying UTF-8 and ISO-8859-1."""
    if isinstance(file, (str, Path)):
        raw = Path(file).read_bytes()
    elif hasattr(file, "getvalue"):
        raw = file.getvalue()
        if isinstance(raw, str):
            return raw
    elif hasattr(file, "read"):
        if hasattr(file, "seek"):
            file.seek(0)
        raw = file.read()
        if isinstance(raw, str):
            return raw
    else:
        raise TypeError(f"Unsupported file object: {type(file)}")

    for enc in ("utf-8-sig", "utf-8", "ISO-8859-1"):
        try:
            return raw.decode(enc)
        except Exception as err:
            LOGGER.debug("File decoding failed using %s: %s", enc, err)
    return raw.decode("utf-8", errors="replace")


def load_csv_delim_agnostic(file_path: Any) -> pd.DataFrame:
    """Load a CSV/TSV/semicolon-delimited table from a path or file-like object."""
    try:
        if hasattr(file_path, "seek"):
            file_path.seek(0)
        df = pd.read_csv(file_path)
        if df.shape[1] > 1:
            return make_ints_float(df)
    except Exception:
        pass

    dec_file = get_decoded_input_from_file(file_path)
    df = pd.read_csv(StringIO(dec_file.replace(";", ",").replace("\t", ",")))
    return make_ints_float(df)


def stringify_column_keep_decimal_if_needed(series: pd.Series) -> pd.Series:
    """Convert numeric IDs cleanly to strings without trailing ``.0`` for integers."""
    try:
        floats = series.astype(float)
        ints = floats.astype(int)
        if (floats == ints).all():
            return ints.astype(str)
        return floats.astype(str)
    except Exception:
        return series.astype(str)


def find_col_name_suggestions(cols: list[str], candidates_dict: dict[str, list[str]]) -> dict[str, str]:
    """Guess column mappings using Levenshtein distance."""
    scores_lists = []
    for k, v in candidates_dict.items():
        for word in cols:
            for candidate in v:
                scores_lists.append(
                    {
                        "category": k,
                        "word_in_df": word,
                        "candidate": candidate,
                        "score": jf.levenshtein_distance(candidate, word),
                    }
                )
    scores_df = pd.DataFrame(scores_lists)
    mappings: dict[str, str] = {}
    for _, row in scores_df.loc[scores_df.groupby(["category"])["score"].idxmin(), :].iterrows():
        mappings[row["category"]] = row["word_in_df"]
    return mappings


def prepare_fixation_dataframe(
    dffix: pd.DataFrame,
    column_mapping: FixationColumnMapping | None = None,
) -> pd.DataFrame:
    """Normalize custom fixation table columns and drop malformed rows."""
    dffix = dffix.copy()
    mapping = column_mapping or FixationColumnMapping()

    explicit_pairs = [
        (mapping.x, "x"),
        (mapping.y, "y"),
        (mapping.start_time, "corrected_start_time"),
        (mapping.end_time, "corrected_end_time"),
        (mapping.trial_id, "trial_id"),
        (mapping.subject, "subject"),
    ]
    rename_map: dict[str, str] = {}
    for source, target in explicit_pairs:
        if source in dffix.columns and target not in dffix.columns:
            rename_map[source] = target

    # Fall back to standard candidate names if canonical target is still absent
    fallback_candidates = [
        ("x", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["x_col_name_fix"]),
        ("y", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["y_col_name_fix"]),
        ("trial_id", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["trial_id_col_name_fix"]),
        ("subject", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["subject_col_name_fix"]),
        ("corrected_start_time", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["time_start_col_name_fix"]),
        ("corrected_end_time", COLNAME_CANDIDATES_CUSTOM_CSV_FIX["time_stop_col_name_fix"]),
    ]
    for target, candidates in fallback_candidates:
        if target not in dffix.columns and target not in rename_map.values():
            for cand in candidates:
                if cand in dffix.columns and cand not in rename_map:
                    rename_map[cand] = target
                    break

    if rename_map:
        dffix = dffix.rename(columns=rename_map)

    if "trial_id" not in dffix.columns:
        raise ValueError("No trial_id column found after applying column mappings.")

    if "corrected_start_time" not in dffix.columns:
        if "start_time" in dffix.columns:
            dffix["corrected_start_time"] = dffix["start_time"]
        elif "start" in dffix.columns:
            dffix["corrected_start_time"] = dffix["start"]

    if "corrected_end_time" not in dffix.columns:
        if "end_time" in dffix.columns:
            dffix["corrected_end_time"] = dffix["end_time"]
        elif "stop" in dffix.columns:
            dffix["corrected_end_time"] = dffix["stop"]

    if "corrected_start_time" not in dffix.columns or "corrected_end_time" not in dffix.columns:
        raise ValueError("Fixation dataframe requires start and end time columns after mapping.")

    for num_col in ("x", "y", "corrected_start_time", "corrected_end_time"):
        if num_col in dffix.columns:
            dffix[num_col] = pd.to_numeric(dffix[num_col], errors="coerce")

    required_cols = [c for c in ("x", "y", "corrected_start_time", "corrected_end_time", "trial_id") if c in dffix.columns]
    before_rows = len(dffix)
    dffix = dffix.dropna(subset=required_cols).reset_index(drop=True)
    dropped = before_rows - len(dffix)
    if dropped > 0:
        LOGGER.warning("Dropped %d malformed fixation row(s) with missing/non-numeric required fields.", dropped)

    dffix["trial_id"] = stringify_column_keep_decimal_if_needed(dffix["trial_id"])
    if "subject" in dffix.columns:
        dffix["subject"] = stringify_column_keep_decimal_if_needed(dffix["subject"])

    if "start_uncorrected" not in dffix.columns:
        dffix["start_uncorrected"] = dffix["corrected_start_time"]
    if "stop_uncorrected" not in dffix.columns:
        dffix["stop_uncorrected"] = dffix["corrected_end_time"]
    if "duration" not in dffix.columns:
        dffix["duration"] = dffix["corrected_end_time"] - dffix["corrected_start_time"]

    return dffix


def prepare_stimulus_dataframe(
    stim_df: pd.DataFrame,
    trial_id: str,
    column_mapping: StimulusColumnMapping | None = None,
) -> pd.DataFrame:
    """Normalize stimulus character bounding-box columns."""
    stim_df = stim_df.copy()
    mapping = column_mapping or StimulusColumnMapping()
    explicit_pairs = [
        (mapping.char_x_center, "char_x_center"),
        (mapping.char_y_center, "char_y_center"),
        (mapping.char_xmin, "char_xmin"),
        (mapping.char_xmax, "char_xmax"),
        (mapping.char_ymin, "char_ymin"),
        (mapping.char_ymax, "char_ymax"),
        (mapping.char, "char"),
        (mapping.trial_id, "trial_id"),
        (mapping.assigned_line, "assigned_line"),
    ]
    rename_map: dict[str, str] = {}
    for source, target in explicit_pairs:
        if source in stim_df.columns and target not in stim_df.columns:
            rename_map[source] = target

    fallback_candidates = [
        ("char_x_center", COLNAMES_CUSTOM_CSV_STIM["x_col_name_fix_stim"]),
        ("char_y_center", COLNAMES_CUSTOM_CSV_STIM["y_col_name_fix_stim"]),
        ("char_xmin", COLNAMES_CUSTOM_CSV_STIM["x_start_col_name_fix_stim"]),
        ("char_xmax", COLNAMES_CUSTOM_CSV_STIM["x_end_col_name_fix_stim"]),
        ("char_ymin", COLNAMES_CUSTOM_CSV_STIM["y_start_col_name_fix_stim"]),
        ("char_ymax", COLNAMES_CUSTOM_CSV_STIM["y_end_col_name_fix_stim"]),
        ("char", COLNAMES_CUSTOM_CSV_STIM["char_col_name_fix_stim"]),
        ("trial_id", COLNAMES_CUSTOM_CSV_STIM["trial_id_col_name_stim"]),
        ("assigned_line", COLNAMES_CUSTOM_CSV_STIM["line_num_col_name_stim"]),
    ]
    for target, candidates in fallback_candidates:
        if target not in stim_df.columns and target not in rename_map.values():
            for cand in candidates:
                if cand in stim_df.columns and cand not in rename_map:
                    rename_map[cand] = target
                    break

    if rename_map:
        stim_df = stim_df.rename(columns=rename_map)

    if "trial_id" not in stim_df.columns:
        stim_df["trial_id"] = str(trial_id)
    else:
        stim_df["trial_id"] = stringify_column_keep_decimal_if_needed(stim_df["trial_id"])

    if "assigned_line" in stim_df.columns:
        stim_df["assigned_line"] = stim_df["assigned_line"] - stim_df["assigned_line"].min()

    required_cols = {"char_xmin", "char_xmax", "char_ymin", "char_ymax", "char"}
    missing_cols = required_cols - set(stim_df.columns)
    if missing_cols:
        raise ValueError(f"Stimulus dataframe missing required columns: {', '.join(sorted(missing_cols))}")

    if "char_x_center" not in stim_df.columns:
        stim_df["char_x_center"] = ((stim_df["char_xmin"] + stim_df["char_xmax"]) / 2).round().astype(int)
    if "char_y_center" not in stim_df.columns:
        stim_df["char_y_center"] = ((stim_df["char_ymin"] + stim_df["char_ymax"]) / 2).round().astype(int)

    return stim_df.dropna(how="all", axis=0)


def make_trial_from_stimulus_df(
    stim_plot_df: pd.DataFrame,
    filename: str,
    trial_id: str,
    *,
    close_gaps_between_words: bool = True,
    close_gaps_between_lines: bool = True,
) -> dict[str, Any]:
    """Construct a canonical GazeGenie trial dictionary from a character-box DataFrame."""
    chars_list = [row.to_dict() for _, row in stim_plot_df.reset_index(drop=True).iterrows()]
    words_list, chars_list = add_words(chars_list)
    if close_gaps_between_words:
        words_list = close_gaps_in_words_list(words_list)
    if close_gaps_between_lines:
        chars_list = _close_gaps_between_lines(chars_list, prefix="char")
        words_list = _close_gaps_between_lines(words_list, prefix="word")

    letter_width_avg = float(
        np.mean([x["char_xmax"] - x["char_xmin"] for x in chars_list if x["char_xmax"] > x["char_xmin"]])
    )
    line_heights = [x["char_ymax"] - x["char_ymin"] for x in chars_list]
    line_xcoords_no_pad = np.unique([x["char_x_center"] for x in chars_list])
    line_ycoords_no_pad = np.unique([x["char_y_center"] for x in chars_list])

    trial: dict[str, Any] = dict(
        filename=filename,
        y_midline=[float(x) for x in list(stim_plot_df["char_y_center"].unique())],
        num_char_lines=len(line_ycoords_no_pad),
        y_diff=[float(x) for x in list(np.round(np.unique(np.diff(stim_plot_df["char_ymin"])), decimals=2))],
        trial_id=trial_id,
        chars_list=chars_list,
        words_list=words_list,
        trial_is="paragraph",
        text="".join(x["char"] for x in chars_list),
    )
    trial["x_char_unique"] = [float(x) for x in list(line_xcoords_no_pad)]
    trial["y_char_unique"] = list(map(float, list(line_ycoords_no_pad)))
    x_diff, y_diff = calc_xdiff_ydiff(
        line_xcoords_no_pad, line_ycoords_no_pad, line_heights, allow_multiple_values=False
    )
    trial["x_diff"] = float(x_diff)
    trial["y_diff"] = float(y_diff)
    trial["line_heights"] = list(map(float, line_heights))
    trial["letter_width_avg"] = letter_width_avg
    return trial


def collect_csv_inputs(inputs: Any) -> list[Any]:
    """Expand paths or directories into a list of custom CSV/TXT/DAT fixation sources."""
    items = inputs if isinstance(inputs, (list, tuple)) else [inputs]
    csv_files: list[Any] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = Path(item)
            if p.is_dir():
                for ext in sorted(CSV_EXTENSIONS):
                    csv_files.extend(sorted(p.glob(f"*{ext}")))
            elif p.suffix.lower() in CSV_EXTENSIONS:
                csv_files.append(p)
            else:
                LOGGER.warning("Unsupported CSV input file: %s", p)
        else:
            csv_files.append(item)
    return csv_files


def collect_stimulus_inputs(stimuli: Any) -> dict[str, Any]:
    """Resolve stimulus inputs (images directory, image list, JSON, or CSV table)."""
    items = stimuli if isinstance(stimuli, (list, tuple)) else [stimuli]
    if not items:
        raise ValueError("No stimulus inputs provided.")

    images: dict[str, Any] = {}
    for item in items:
        if isinstance(item, (str, Path)):
            p = Path(item)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                        images[child.stem] = child
            elif p.suffix.lower() in IMAGE_EXTENSIONS:
                images[p.stem] = p
            elif p.suffix.lower() == ".json" and len(items) == 1:
                with open(p, encoding="utf-8") as f:
                    return {"mode": "json", "data": json.load(f), "name": p.name}
            elif p.suffix.lower() in CSV_EXTENSIONS and len(items) == 1:
                return {"mode": "table", "data": load_csv_delim_agnostic(p), "name": p.name}
            else:
                raise ValueError(f"Unsupported stimulus input: {p}")
        elif hasattr(item, "name"):
            name = str(item.name)
            suffix = Path(name).suffix.lower()
            if suffix in IMAGE_EXTENSIONS:
                images[Path(name).stem] = item
            elif suffix == ".json" and len(items) == 1:
                return {"mode": "json", "data": json.loads(get_decoded_input_from_file(item)), "name": name}
            elif suffix in CSV_EXTENSIONS and len(items) == 1:
                return {"mode": "table", "data": load_csv_delim_agnostic(item), "name": name}
            else:
                raise ValueError(f"Unsupported stimulus stream: {name}")

    if images:
        return {"mode": "images", "images": images}
    raise ValueError("No valid stimulus files found.")


def build_single_csv_trials(
    dffix: pd.DataFrame,
    stimulus: pd.DataFrame | dict[str, Any],
    *,
    fixation_columns: FixationColumnMapping | None = None,
    stimulus_columns: StimulusColumnMapping | None = None,
    close_gap_between_words: bool = True,
    close_gap_between_lines: bool = True,
    stimulus_name: str = "stimulus",
    plots_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build per-trial dictionaries from a single fixation table and a CSV/JSON stimulus."""
    dffix = prepare_fixation_dataframe(dffix, fixation_columns)
    if isinstance(stimulus, pd.DataFrame):
        stimulus = prepare_stimulus_dataframe(stimulus, trial_id="trial_0", column_mapping=stimulus_columns)

    if "subject" in dffix.columns and len(dffix["subject"].unique()) > 1:
        dffix["subject_trialID"] = [f"{s}_{t}" for s, t in zip(dffix["subject"], dffix["trial_id"], strict=False)]
        enum = dffix.groupby("subject_trialID")
        trial_keys = list(dffix["subject_trialID"].unique())
    else:
        enum = dffix.groupby("trial_id")
        trial_keys = list(dffix["trial_id"].unique())

    base_plots = Path(plots_dir) if plots_dir is not None else Path("plots")
    trials_by_ids: dict[str, dict[str, Any]] = {}
    for trial_key, subdf in enum:
        if isinstance(stimulus, pd.DataFrame):
            stim_df = stimulus[stimulus["trial_id"] == subdf["trial_id"].iloc[0]].dropna(axis=0, how="all").dropna(
                axis=1, how="all"
            )
            subdf = subdf.dropna(axis=0, how="all").dropna(axis=1, how="all")
            if subdf.empty:
                continue
            subdf = subdf.reset_index(drop=True).copy()
            stim_df = stim_df.reset_index(drop=True).copy()
            if stim_df.empty:
                raise ValueError(f"Stimulus dataframe is empty for trial {trial_key}")
            trial = make_trial_from_stimulus_df(
                stim_df,
                stimulus_name,
                str(trial_key),
                close_gaps_between_words=close_gap_between_words,
                close_gaps_between_lines=close_gap_between_lines,
            )
        else:
            if "trial_id" in stimulus and isinstance(stimulus["trial_id"], (dict, pd.DataFrame)):
                trial = dict(stimulus["trial_id"])
            else:
                trial = dict(stimulus)

        chars_df = pd.DataFrame(trial["chars_list"])
        subdf = subdf.copy()
        subdf["fixation_number"] = np.arange(subdf.shape[0], dtype=int)
        subdf["trial_id"] = str(trial_key)
        trial["dffix"] = subdf
        trial.setdefault("filename", str(trial_key))
        trial.setdefault("subject", Path(str(trial["filename"])).stem)
        trial["letter_width_avg"] = float((chars_df["char_xmax"] - chars_df["char_xmin"]).mean())
        trial["plot_file"] = str(base_plots / f"{trial_key}_2ndInput_chars_channel_sep.png")
        trials_by_ids[str(trial_key)] = trial

    return trials_by_ids, [str(k) for k in trial_keys]
