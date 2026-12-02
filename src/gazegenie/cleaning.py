"""Fixation cleaning and outlier/short-fixation handling (no Streamlit dependencies)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gazegenie.serialization import reorder_columns


def get_time_cols(dffix: pd.DataFrame) -> tuple[str, str]:
    """Identify the stop and start timestamp column names in ``dffix``."""
    if "stop" in dffix.columns:
        stop_time_col = "stop"
    elif "end_time" in dffix.columns:
        stop_time_col = "end_time"
    elif "corrected_end_time" in dffix.columns:
        stop_time_col = "corrected_end_time"
    else:
        raise KeyError("No stop/end_time column found in fixation dataframe.")

    if "start" in dffix.columns:
        start_time_col = "start"
    elif "start_time" in dffix.columns:
        start_time_col = "start_time"
    elif "corrected_start_time" in dffix.columns:
        start_time_col = "corrected_start_time"
    else:
        raise KeyError("No start/start_time column found in fixation dataframe.")
    return stop_time_col, start_time_col


def add_time_cols(dffix: pd.DataFrame, stop_time_col: str, start_time_col: str) -> None:
    """Ensure ``start_time``, ``end_time``, and ``duration`` columns exist."""
    if "start_time" not in dffix.columns:
        dffix["start_time"] = dffix[start_time_col]
    if "end_time" not in dffix.columns:
        dffix["end_time"] = dffix[stop_time_col]
    if "duration" not in dffix.columns:
        dffix["duration"] = dffix["end_time"] - dffix["start_time"]


def get_outlier_indeces(
    dffix: pd.DataFrame,
    chars_df: pd.DataFrame,
    x_thres_in_chars: float,
    y_thresh_in_heights: float,
    xcol: str,
    ycol: str,
    letter_width_avg: float,
    line_heights_avg: float,
) -> list[int]:
    """Return indices of fixations that fall outside every line's expanded bounding box."""
    indeces_out: list[set[int]] = []
    for _linenum, line_chars_subdf in chars_df.groupby("assigned_line"):
        left = line_chars_subdf["char_xmin"].min()
        right = line_chars_subdf["char_xmax"].max()
        top = line_chars_subdf["char_ymin"].min()
        bottom = line_chars_subdf["char_ymax"].max()
        left_min = left - (x_thres_in_chars * letter_width_avg)
        right_max = right + (x_thres_in_chars * letter_width_avg)
        top_max = top - (line_heights_avg * y_thresh_in_heights)
        bottom_min = bottom + (line_heights_avg * y_thresh_in_heights)
        indeces_out_line: list[int] = []
        indeces_out_line.extend(list(dffix.loc[dffix[xcol] < left_min, :].index))
        indeces_out_line.extend(list(dffix.loc[dffix[xcol] > right_max, :].index))
        indeces_out_line.extend(list(dffix.loc[dffix[ycol] < top_max, :].index))
        indeces_out_line.extend(list(dffix.loc[dffix[ycol] > bottom_min, :].index))
        indeces_out.append(set(indeces_out_line))
    if not indeces_out:
        return []
    return list(set.intersection(*indeces_out))


get_outlier_indices = get_outlier_indeces


def get_distance_between_fixations_in_characters_and_recalc_duration(
    fix: pd.DataFrame,
    letter_width_avg: float,
    start_colname: str = "start",
    stop_colname: str = "stop",
    xcol: str = "xs",
) -> pd.DataFrame:
    """Recompute fixation durations and inter-fixation horizontal distance in character widths."""
    fix = fix.reset_index(drop=True)
    fix["duration"] = fix[stop_colname] - fix[start_colname]
    fix["distance_in_char_widths"] = 0.0
    for i in range(1, len(fix)):
        fix.loc[i, "distance_in_char_widths"] = np.round(
            np.abs(fix.loc[i, xcol] - fix.loc[i - 1, xcol]) / letter_width_avg, decimals=3
        )
    return fix


def clean_fixations_popeye_no_sacc(
    fix: pd.DataFrame,
    trial: dict[str, Any],
    duration_threshold: int | float,
    distance_threshold: float,
) -> pd.DataFrame:
    """Merge short fixations with adjacent fixations within ``distance_threshold`` char widths."""
    letter_width_avg = trial.get("letter_width_avg", 12)
    stop_time_col, start_time_col = get_time_cols(fix)
    if "xs" in fix.columns:
        x_colname, y_colname = "xs", "ys"
    else:
        x_colname, y_colname = "x", "y"
    if "blink" not in fix.columns:
        fix["blink"] = 0
    fix = fix.dropna(subset=[x_colname, y_colname], how="any", axis=0).reset_index(drop=True)
    fix = get_distance_between_fixations_in_characters_and_recalc_duration(
        fix, letter_width_avg, start_time_col, stop_time_col, x_colname
    )
    fix["num"] = np.arange(len(fix), dtype=int)

    i = 0
    while i <= len(fix) - 1:
        merge_before = False
        merge_after = False
        if fix["duration"].iloc[i] <= duration_threshold:
            if i > 1 and (
                fix["duration"].iloc[i - 1] > duration_threshold
                and fix["blink"].iloc[i - 1] == 0
                and fix["distance_in_char_widths"].iloc[i] <= distance_threshold
            ):
                merge_before = True
            if i < len(fix) - 1 and (
                fix["duration"].iloc[i + 1] > duration_threshold
                and fix["blink"].iloc[i + 1] == 0
                and fix["distance_in_char_widths"].iloc[i + 1] <= distance_threshold
            ):
                merge_after = True

            if merge_before and not merge_after:
                merge = -1
            elif not merge_before and merge_after:
                merge = 1
            elif not merge_before and not merge_after:
                merge = 0
            else:
                merge = -1 if fix["duration"].iloc[i - 1] >= fix["duration"].iloc[i + 1] else 1
        else:
            merge = 0

        if merge == 0:
            i += 1
        elif merge == -1:
            fix.loc[i - 1, stop_time_col] = fix.loc[i, stop_time_col]
            fix.loc[i - 1, x_colname] = round((fix.loc[i - 1, x_colname] + fix.loc[i, x_colname]) / 2)
            fix.loc[i - 1, y_colname] = round((fix.loc[i - 1, y_colname] + fix.loc[i, y_colname]) / 2)
            fix = fix.drop(i, axis=0).reset_index(drop=True)
            fix = get_distance_between_fixations_in_characters_and_recalc_duration(
                fix, letter_width_avg, start_time_col, stop_time_col, x_colname
            )
        elif merge == 1:
            fix.loc[i + 1, start_time_col] = fix.loc[i, start_time_col]
            fix.loc[i + 1, x_colname] = round((fix.loc[i, x_colname] + fix.loc[i + 1, x_colname]) / 2)
            fix.loc[i + 1, y_colname] = round((fix.loc[i, y_colname] + fix.loc[i + 1, y_colname]) / 2)
            fix = fix.drop(index=i).reset_index(drop=True)
            fix = get_distance_between_fixations_in_characters_and_recalc_duration(
                fix, letter_width_avg, start_time_col, stop_time_col, x_colname
            )

    fix["num"] = np.arange(len(fix), dtype=int)
    if not fix.empty and fix.iloc[-1]["duration"] < duration_threshold:
        fix = fix.iloc[:-1]
        trial["last_fixation_was_discarded_because_too_short"] = True
    else:
        trial["last_fixation_was_discarded_because_too_short"] = False
    return fix.reset_index(drop=True).copy()


def clean_dffix_own(
    trial: dict[str, Any],
    choice_handle_short_and_close_fix: str,
    discard_far_out_of_text_fix: bool,
    x_thres_in_chars: float,
    y_thresh_in_heights: float,
    short_fix_threshold: int | float,
    merge_distance_threshold: float,
    discard_long_fix: bool,
    discard_long_fix_threshold: int,
    discard_blinks: bool,
    dffix: pd.DataFrame,
    *,
    save_plots: bool = False,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply blink, long-fixation, short-fixation, and outside-text cleaning to ``dffix``."""
    dffix = dffix.dropna(how="all", axis=1).copy()
    if dffix.empty:
        return dffix, trial
    dffix = dffix.rename(
        {k: v for k, v in {"xs": "x", "ys": "y", "num": "fixation_number"}.items() if v not in dffix.columns},
        axis=1,
    )
    stop_time_col, start_time_col = get_time_cols(dffix)
    add_time_cols(dffix, stop_time_col, start_time_col)
    if "dffix_no_clean" not in trial:
        trial["dffix_no_clean"] = dffix.copy()
    add_time_cols(trial["dffix_no_clean"], stop_time_col, start_time_col)

    trial["dffix_no_clean"]["was_merged"] = False
    trial["dffix_no_clean"]["was_discarded_short_fix"] = False
    trial["dffix_no_clean"]["was_discarded_outside_text"] = False

    num_fix_before_clean = trial["dffix_no_clean"].shape[0]
    stats: dict[str, Any] = {
        "Number of fixations before cleaning": num_fix_before_clean,
        "Discard fixation before or after blinks": discard_blinks,
    }
    trial["Fixation Cleaning Stats"] = stats

    if discard_blinks and "blink" in dffix.columns:
        trial["dffix_no_clean"]["was_discarded_due_blinks"] = False
        dffix = dffix[dffix["blink"] == False].copy()  # noqa: E712
        trial["dffix_no_clean"].loc[
            ~trial["dffix_no_clean"]["start_time"].isin(dffix["start_time"]), "was_discarded_due_blinks"
        ] = True
        n_blinks = num_fix_before_clean - dffix.shape[0]
        stats["Number of discarded fixations due to blinks"] = n_blinks
        stats["Number of discarded fixations due to blinks (%)"] = round(100 * (n_blinks / num_fix_before_clean), 2)

    stats["Discard long fixations"] = discard_long_fix
    if discard_long_fix and not dffix.empty:
        dffix_before_long = dffix.copy()
        trial["dffix_no_clean"]["was_discarded_due_to_long_duration"] = False
        dffix = dffix[dffix["duration"] < discard_long_fix_threshold].copy()
        trial["dffix_no_clean"].loc[
            (~trial["dffix_no_clean"]["start_time"].isin(dffix["start_time"]))
            & (trial["dffix_no_clean"]["start_time"].isin(dffix_before_long["start_time"])),
            "was_discarded_due_to_long_duration",
        ] = True
        n_long = num_fix_before_clean - dffix.shape[0]
        stats["Number of discarded long fixations"] = n_long
        stats["Number of discarded long fixations (%)"] = round(100 * (n_long / num_fix_before_clean), 2)

    num_fix_before_merge = dffix.shape[0]
    stats["How short and close fixations were handled"] = choice_handle_short_and_close_fix
    if choice_handle_short_and_close_fix in ("Merge", "Merge then discard") and not dffix.empty:
        dffix_before_merge = dffix.copy()
        dffix = clean_fixations_popeye_no_sacc(dffix, trial, short_fix_threshold, merge_distance_threshold)
        trial["dffix_no_clean"].loc[
            (~trial["dffix_no_clean"]["start_time"].isin(dffix["start_time"]))
            & (trial["dffix_no_clean"]["start_time"].isin(dffix_before_merge["start_time"])),
            "was_merged",
        ] = True
        if trial.get("last_fixation_was_discarded_because_too_short"):
            trial["dffix_no_clean"].iloc[-1, trial["dffix_no_clean"].columns.get_loc("was_merged")] = False
            trial["dffix_no_clean"].iloc[-1, trial["dffix_no_clean"].columns.get_loc("was_discarded_short_fix")] = True
        n_merged = num_fix_before_merge - dffix.shape[0]
        stats["Number of merged fixations"] = n_merged
        stats["Number of merged fixations (%)"] = round(100 * (n_merged / num_fix_before_merge), 2)

    if not dffix.empty:
        dffix = dffix.reset_index(drop=True)
        dffix["fixation_number"] = np.arange(dffix.shape[0])

    trial["x_thres_in_chars"], trial["y_thresh_in_heights"] = x_thres_in_chars, y_thresh_in_heights
    if "chars_list" in trial and not dffix.empty:
        indeces_out = get_outlier_indeces(
            dffix,
            pd.DataFrame(trial["chars_list"]),
            x_thres_in_chars,
            y_thresh_in_heights,
            "x",
            "y",
            trial["letter_width_avg"],
            float(np.mean(trial["line_heights"])),
        )
    else:
        indeces_out = []

    dffix["is_far_out_of_text_uncorrected"] = "in"
    times_out = pd.Series(dtype=float)
    if indeces_out:
        times_out = dffix.loc[indeces_out, "start_time"].copy()
        dffix.loc[indeces_out, "is_far_out_of_text_uncorrected"] = "out"

    stats["Far out of text fixations were discarded"] = discard_far_out_of_text_fix
    if discard_far_out_of_text_fix and indeces_out:
        n_before_out = dffix.shape[0]
        trial["dffix_no_clean"].loc[
            trial["dffix_no_clean"]["start_time"].isin(times_out), "was_discarded_outside_text"
        ] = True
        dffix = dffix.loc[dffix["is_far_out_of_text_uncorrected"] == "in", :].reset_index(drop=True).copy()
        n_out = n_before_out - dffix.shape[0]
        stats["Number of discarded far-out-of-text fixations"] = n_out
        stats["Number of discarded far-out-of-text fixations (%)"] = round(100 * (n_out / n_before_out), 2)
    dffix = dffix.drop(columns="is_far_out_of_text_uncorrected")

    if (
        choice_handle_short_and_close_fix == "Discard" or choice_handle_short_and_close_fix == "Merge then discard"
    ) and not dffix.empty:
        n_before_short = dffix.shape[0]
        short_times = dffix.loc[dffix["duration"] < short_fix_threshold, "start_time"].copy()
        if len(short_times) > 0:
            trial["dffix_no_clean"].loc[
                trial["dffix_no_clean"]["start_time"].isin(short_times), "was_discarded_short_fix"
            ] = True
            dffix = dffix[dffix["duration"] >= short_fix_threshold].reset_index(drop=True).copy()
            n_short = n_before_short - dffix.shape[0]
            stats["Number of discarded short fixations"] = n_short
            stats["Number of discarded short fixations (%)"] = round(100 * (n_short / n_before_short), 2)

    stats["Total number of discarded and merged fixations"] = num_fix_before_clean - dffix.shape[0]
    stats["Total number of discarded and merged fixations (%)"] = round(
        100 * stats["Total number of discarded and merged fixations"] / num_fix_before_clean, 2
    )

    if not dffix.empty:
        droplist = ["num", "msg"]
        if discard_blinks:
            droplist += ["blink", "blink_before", "blink_after"]
        for col in droplist:
            if col in dffix.columns:
                dffix = dffix.drop(col, axis=1)

        if "start" in dffix.columns:
            dffix = dffix.drop(axis=1, labels=["start", "stop"])
        if "corrected_start_time" not in dffix.columns:
            min_start_time = min(dffix["start_uncorrected"])
            dffix["corrected_start_time"] = dffix["start_uncorrected"] - min_start_time
            dffix["corrected_end_time"] = dffix["stop_uncorrected"] - min_start_time
        assert all(np.diff(dffix["corrected_start_time"]) > 0), "start times not in order"

        if save_plots and results_dir is not None:
            from gazegenie.plotting import matplotlib_plot_df

            out_dir = Path(results_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            dffix_no_clean_fig, _, _ = matplotlib_plot_df(
                dffix,
                trial,
                None,
                trial["dffix_no_clean"],
                box_annotations=None,
                fix_to_plot=["Uncorrected Fixations"],
                stim_info_to_plot=["Characters", "Word boxes"],
            )
            dffix_no_clean_fig.savefig(
                out_dir / f"{trial['subject']}_{trial['trial_id']}_clean_compare.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(dffix_no_clean_fig)

            dffix_clean_fig, _, _ = matplotlib_plot_df(
                dffix,
                trial,
                None,
                None,
                box_annotations=None,
                fix_to_plot=["Uncorrected Fixations"],
                stim_info_to_plot=["Characters", "Word boxes"],
                use_duration_arrow_sizes=False,
            )
            dffix_clean_fig.savefig(
                out_dir / f"{trial['subject']}_{trial['trial_id']}_after_clean.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(dffix_clean_fig)

        if "item" not in dffix.columns and "item" in trial:
            dffix.insert(loc=0, column="item", value=trial["item"])
        if "condition" not in dffix.columns and "condition" in trial:
            dffix.insert(loc=0, column="condition", value=trial["condition"])
        if "subject" not in dffix.columns and "subject" in trial:
            dffix.insert(loc=0, column="subject", value=trial["subject"])
        if "trial_id" not in dffix.columns and "trial_id" in trial:
            dffix.insert(loc=0, column="trial_id", value=trial["trial_id"])
        dffix = reorder_columns(dffix)

    return dffix, trial
