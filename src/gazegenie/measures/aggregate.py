"""Fixation, word, saccade, trial, and subject measure aggregation (no Streamlit)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gazegenie.constants import ALL_FIX_MEASURES
from gazegenie.measures import analysis as anf
from gazegenie.measures import popeye as pf
from gazegenie.serialization import reorder_columns


def _make_hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_make_hashable(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in value.items()))
    return value


def nan_or_int_minus_one(x: Any) -> Any:
    if not pd.isna(x):
        return int(x - 1.0)
    return pd.NA


def add_popEye_cols_to_chars_df(chars_df: pd.DataFrame) -> pd.DataFrame:
    """Add ``letternum``, ``letline``, ``wordline``, ``wordsent``, and ``letword`` columns."""
    if "letternum" not in chars_df.columns or "letline" not in chars_df.columns:
        chars_df = chars_df.reset_index(drop=False).rename({"index": "letternum"}, axis=1)
        chars_df["letline"] = -1
        chars_df["wordline"] = (
            chars_df.groupby("assigned_line")["in_word_number"].rank(method="dense").map(nan_or_int_minus_one)
        )
        chars_df["wordsent"] = (
            chars_df.groupby("in_sentence_number")["in_word_number"].rank(method="dense").map(nan_or_int_minus_one)
        )
        chars_df["letword"] = (
            chars_df.groupby("in_word_number")["letternum"].rank(method="dense").map(nan_or_int_minus_one)
        )
        for line_idx in chars_df.assigned_line.unique():
            chars_df.loc[chars_df.assigned_line == line_idx, "letline"] = (
                chars_df.loc[chars_df.assigned_line == line_idx, "char"].reset_index().index
            )
    return chars_df


def add_popEye_cols_to_dffix(
    dffix: pd.DataFrame,
    algo_choice: str,
    chars_df: pd.DataFrame,
    trial: dict[str, Any],
    xcol: str,
    cols_to_add: list[str],
) -> pd.DataFrame:
    """Assign each fixation to its nearest character, word, and sentence, then compute popEye features."""
    if "angle_incoming" in cols_to_add:
        x_diff_in = dffix[xcol].values - dffix[xcol].shift(1).values
        y_diff_in = dffix["y"].values - dffix["y"].shift(1).values
        dffix["angle_incoming"] = np.arctan2(y_diff_in, x_diff_in) * (180 / np.pi)
    if "angle_outgoing" in cols_to_add:
        x_diff_out = dffix[xcol].shift(-1).values - dffix[xcol].values
        y_diff_out = dffix["y"].shift(-1).values - dffix["y"].values
        dffix["angle_outgoing"] = np.arctan2(y_diff_out, x_diff_out) * (180 / np.pi)

    dffix[f"line_change_{algo_choice}"] = (
        np.concatenate(([0], np.diff(dffix[f"line_num_{algo_choice}"])), axis=0).astype(int).tolist()
    )

    for i in list(dffix.index):
        line_val = dffix.loc[i, f"line_num_{algo_choice}"]
        if line_val > -1 and not pd.isna(line_val):
            selected_stimmat = chars_df[chars_df["assigned_line"] == line_val].reset_index()
            selected_stimmat["letword"] = selected_stimmat.groupby("in_word_number")["letternum"].rank()
            letters_on_line = selected_stimmat.shape[0]
            if len(selected_stimmat["char_x_center"]) > 0:
                out = dffix.loc[i, xcol] - selected_stimmat["char_x_center"]
                min_idx = out.abs().idxmin()
            else:
                min_idx = 0
            dffix.loc[i, f"letternum_{algo_choice}"] = selected_stimmat.loc[min_idx, "letternum"]
            dffix.loc[i, f"letter_{algo_choice}"] = selected_stimmat.loc[min_idx, "char"]
            dffix.loc[i, f"line_let_{algo_choice}"] = selected_stimmat.loc[min_idx, "letline"]
            if "line_let_from_last_letter" in cols_to_add:
                dffix.loc[i, f"line_let_from_last_letter_{algo_choice}"] = (
                    letters_on_line - dffix.loc[i, f"line_let_{algo_choice}"]
                )
            word_min_idx = min_idx
            if (
                selected_stimmat.loc[min_idx, "char"] == " "
                and (min_idx - 1) in selected_stimmat.index
                and (min_idx + 1) in selected_stimmat.index
            ):
                dist_prev = np.abs(dffix.loc[i, xcol] - selected_stimmat.loc[min_idx - 1, "char_x_center"])
                dist_next = np.abs(dffix.loc[i, xcol] - selected_stimmat.loc[min_idx + 1, "char_x_center"])
                if dist_prev < dist_next:
                    word_min_idx = min_idx - 1
            if not pd.isna(selected_stimmat.loc[min_idx, "in_word_number"]):
                dffix.loc[i, f"on_word_number_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "in_word_number"]
                dffix.loc[i, f"on_word_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "in_word"]
                dffix.loc[i, f"word_land_{algo_choice}"] = selected_stimmat.loc[
                    word_min_idx, "num_letters_from_start_of_word"
                ]
                dffix.loc[i, f"line_word_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "wordline"]
                if "sentence_word" in cols_to_add:
                    dffix.loc[i, f"sentence_word_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "wordsent"]
            dffix.loc[i, "num_words_in_sentence"] = len(selected_stimmat.loc[word_min_idx, "in_sentence"].split(" "))
            dffix.loc[i, f"on_sentence_num_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "in_sentence_number"]
            dffix.loc[i, f"on_sentence_{algo_choice}"] = selected_stimmat.loc[word_min_idx, "in_sentence"]

    if "line_let_previous" in cols_to_add:
        dffix[f"line_let_previous_{algo_choice}"] = dffix[f"line_let_{algo_choice}"].shift(-1)
    if "line_let_next" in cols_to_add:
        dffix[f"line_let_next_{algo_choice}"] = dffix[f"line_let_{algo_choice}"].shift(1)

    dffix = pf.compute_saccade_length(dffix, chars_df, algo_choice)
    dffix = pf.compute_launch_distance(dffix, algo_choice)
    dffix = pf.compute_refixation(dffix, algo_choice)
    dffix = pf.compute_regression(dffix, algo_choice)
    dffix = pf.compute_firstskip(dffix, algo_choice)
    dffix = pf.compute_run(dffix, algo_choice)
    dffix = pf.compute_landing_position(dffix, algo_choice)
    return dffix.loc[:, ~dffix.columns.duplicated()]


def get_all_measures(
    trial: dict[str, Any],
    dffix: pd.DataFrame,
    prefix: str,
    use_corrected_fixations: bool = True,
    correction_algo: str = "Wisdom_of_Crowds",
    measures_to_calculate: list[str] = ("initial_landing_position",),
    include_coords: bool = False,
    save_to_csv: bool = False,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Compute word-level reading measures for a single trial."""
    stim_df = pd.DataFrame(trial[f"{prefix}s_list"])
    if f"{prefix}_number" not in stim_df.columns:
        stim_df[f"{prefix}_number"] = np.arange(stim_df.shape[0])
    if use_corrected_fixations:
        dffix_copy = copy.deepcopy(dffix)
        dffix_copy["y"] = dffix_copy[f"y_{correction_algo}"]
    else:
        dffix_copy = dffix
        correction_algo = "uncorrected"

    res_dfs = []
    for measure in measures_to_calculate:
        if hasattr(anf, f"{measure}_own"):
            function = getattr(anf, f"{measure}_own")
            res_dfs.append(function(trial, dffix_copy, prefix, correction_algo, stim_df))

    dfs_list = [df for df in [stim_df] + res_dfs if not df.empty]
    own_measure_df = stim_df
    if len(dfs_list) > 1:
        for df in dfs_list[1:]:
            droplist = [col for col in df.columns if col != f"{prefix}_number" and col in stim_df.columns]
            own_measure_df = own_measure_df.merge(df.drop(columns=droplist), how="left", on=[f"{prefix}_number"])

    first_column = own_measure_df.pop(prefix)
    own_measure_df.insert(0, prefix, first_column)

    wordfirst = pf.aggregate_words_firstrun(dffix_copy, correction_algo, list(measures_to_calculate))
    wordtmp = pf.aggregate_words(
        dffix_copy, pd.DataFrame(trial["words_list"]), correction_algo, list(measures_to_calculate)
    )
    out = pf.combine_words(
        dffix_copy,
        wordfirst=wordfirst,
        wordtmp=wordtmp,
        algo_choice=correction_algo,
        measures_to_calculate=list(measures_to_calculate),
    )

    extra_cols = list(set(out.columns) - set(own_measure_df.columns))
    own_measure_df = pd.merge(own_measure_df, out.loc[:, ["word_number"] + extra_cols], on="word_number", how="left")

    for col in ("subject", "trial_id", "item", "condition", "question_correct", "word_number", "word"):
        if col in trial and col not in own_measure_df.columns:
            own_measure_df.insert(loc=0, column=col, value=trial[col])

    own_measure_df = own_measure_df.dropna(how="all", axis=1).copy()
    if not include_coords:
        word_cols = [
            c
            for c in ("word_xmin", "word_xmax", "word_ymax", "word_ymin", "word_x_center", "word_y_center")
            if c in own_measure_df.columns
        ]
        own_measure_df = own_measure_df.drop(columns=word_cols)

    own_measure_df = reorder_columns(own_measure_df)
    if "question_correct" in own_measure_df.columns:
        own_measure_df = own_measure_df.drop(columns=["question_correct"])
    if save_to_csv:
        out_dir = Path(output_dir) if output_dir is not None else Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        own_measure_df.to_csv(out_dir / f"{trial['subject']}_{trial['trial_id']}_{correction_algo}_word_measures.csv")

    object_cols = own_measure_df.select_dtypes(include="object").columns
    if len(object_cols) > 0:
        for col in object_cols:
            own_measure_df[col] = own_measure_df[col].map(_make_hashable)
    return own_measure_df


def add_cols_from_trial(
    trial: dict[str, Any],
    df: pd.DataFrame,
    cols: tuple[str, ...] | list[str] = ("item", "condition", "trial_id", "subject"),
) -> None:
    """Insert trial metadata columns into ``df`` if missing."""
    for col in cols:
        if col not in df.columns and col in trial:
            df.insert(loc=0, column=col, value=trial[col])


def add_cols_from_trial_info(
    file_stem: str,
    trial_id: str,
    trial: dict[str, Any],
    dffix: pd.DataFrame,
    saccade_df: pd.DataFrame,
    chars_df: pd.DataFrame,
    words_df: pd.DataFrame | None,
    sent_measures_multi: pd.DataFrame | None,
) -> None:
    """Ensure ``subject``, ``trial_id``, ``item``, ``condition``, and ``subject_trialID`` exist."""
    subject_for_key = str(trial.get("subject") or file_stem)
    trial_id_for_key = str(trial.get("trial_id", trial_id))
    subject_trial_key = f"{subject_for_key}_{trial_id_for_key}"

    for df in (dffix, saccade_df, chars_df):
        if df is not None and not df.empty:
            add_cols_from_trial(trial, df, cols=["item", "condition", "trial_id", "subject"])
    if "subject_trialID" not in dffix.columns:
        dffix.insert(loc=0, column="subject_trialID", value=subject_trial_key)
    if words_df is not None:
        add_cols_from_trial(trial, words_df, cols=["item", "condition", "trial_id", "subject"])
        if "subject_trialID" not in words_df.columns:
            words_df.insert(loc=0, column="subject_trialID", value=subject_trial_key)
    if sent_measures_multi is not None:
        add_cols_from_trial(trial, sent_measures_multi, cols=["item", "condition", "trial_id", "subject"])


def filter_fixation_columns(dffix: pd.DataFrame, fix_cols_to_add: list[str]) -> pd.DataFrame:
    """Keep non-measure columns plus requested fixation-level measure columns."""
    fix_cols_to_keep = [
        c
        for c in dffix.columns
        if (
            (any(lname in c for lname in ALL_FIX_MEASURES) and any(lname in c for lname in fix_cols_to_add))
            or (not any(lname in c for lname in ALL_FIX_MEASURES))
        )
    ]
    return dffix.loc[:, fix_cols_to_keep].copy()


def get_saccade_df(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    algo_choices: str | list[str],
    events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build saccade DataFrame aligned to cleaned/corrected fixations."""
    if not isinstance(algo_choices, list):
        algo_choices = [algo_choices]
    sac_df_as_detected = events_df[events_df["msg"] == "SAC"].copy()
    last_sacc_stop_time = sac_df_as_detected["stop_uncorrected"].iloc[-1]
    dffix_after_last_sacc = dffix.loc[dffix["start_uncorrected"] > last_sacc_stop_time, :].copy()
    if not dffix_after_last_sacc.empty:
        dffix_before_last_sacc = dffix.loc[dffix["start_uncorrected"] < last_sacc_stop_time, :].copy()
        dffix = pd.concat([dffix_before_last_sacc, dffix_after_last_sacc.iloc[[0], :]], axis=0)
    sac_df_as_detected = sac_df_as_detected[sac_df_as_detected["start"] >= dffix["end_time"].iloc[0]]
    sac_df_as_detected = sac_df_as_detected[sac_df_as_detected["stop"] <= dffix["start_time"].iloc[-1]]

    sac_index_keep = [
        i for i, row in sac_df_as_detected.iterrows() if np.abs(row["start"] - dffix["start_time"].values).min() < 100
    ]
    sac_df_as_detected = sac_df_as_detected.loc[sac_index_keep, :]

    starts = pd.Series(dffix["start_time"].values, dffix["start_time"])
    ends = pd.Series(dffix["end_time"].values, dffix["end_time"])
    starts_reind = starts.reindex(sac_df_as_detected["stop"], method="bfill").dropna()
    ends_reind = ends.reindex(sac_df_as_detected["start"], method="ffill").dropna()

    sac_df_start_indexed = sac_df_as_detected.copy().set_index("start")
    saccade_df = (
        sac_df_start_indexed.loc[ends_reind.index, :]
        .reset_index(drop=False)
        .rename({"start": "start_time", "stop": "end_time"}, axis=1)
    )
    saccade_df = pf.get_angle_and_eucl_dist(saccade_df)

    dffix_start_indexed = dffix.copy().set_index("start_time")
    dffix_end_indexed = dffix.copy().set_index("end_time")
    for algo_choice in algo_choices:
        saccade_df[f"ys_{algo_choice}"] = dffix_end_indexed.loc[ends_reind.values, f"y_{algo_choice}"].values
        saccade_df[f"ye_{algo_choice}"] = dffix_start_indexed.loc[starts_reind.values, f"y_{algo_choice}"].values
        saccade_df = pf.get_angle_and_eucl_dist(saccade_df, algo_choice)
        saccade_df[f"lines_{algo_choice}"] = dffix_end_indexed.loc[ends_reind.values, f"line_num_{algo_choice}"].values
        saccade_df[f"linee_{algo_choice}"] = dffix_start_indexed.loc[
            starts_reind.values, f"line_num_{algo_choice}"
        ].values
        saccade_df[f"line_word_s_{algo_choice}"] = dffix_end_indexed.loc[
            ends_reind.values, f"line_word_{algo_choice}"
        ].values
        saccade_df[f"line_word_e_{algo_choice}"] = dffix_start_indexed.loc[
            starts_reind.values, f"line_word_{algo_choice}"
        ].values
        saccade_df[f"lets_{algo_choice}"] = dffix_end_indexed.loc[ends_reind.values, f"letternum_{algo_choice}"].values
        saccade_df[f"lete_{algo_choice}"] = dffix_start_indexed.loc[
            starts_reind.values, f"letternum_{algo_choice}"
        ].values

    blink_df = events_df[events_df["msg"] == "BLINK"]
    for i in range(len(saccade_df)):
        if saccade_df.loc[i, "start_time"] in blink_df["start"]:
            saccade_df.loc[i, "blink"] = True

    saccade_df = pf.compute_non_line_dependent_saccade_measures(saccade_df, trial)
    for algo_choice in algo_choices:
        saccade_df = pf.compute_saccade_measures(saccade_df, trial, algo_choice)

    if "msg" in saccade_df.columns:
        saccade_df = saccade_df.drop(axis=1, labels=["msg"])
    saccade_df = reorder_columns(saccade_df)
    return saccade_df.dropna(how="all", axis=1).copy()


def get_summaries_from_trials(
    all_trials_by_subj: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build correction summary, cleaning summary, and quick item/trial metadata DataFrames."""
    keep_list = ["condition", "item", "text"]
    correction_summary_list: list[dict[str, Any]] = []
    cleaning_summary_list: list[dict[str, Any]] = []
    trials_quick_meta_list: list[dict[str, Any]] = []

    for subj, v_subj in all_trials_by_subj.items():
        if not isinstance(v_subj, dict):
            continue
        for trial_id, v_trials in v_subj.items():
            if not isinstance(v_trials, dict) or "Fixation Cleaning Stats" not in v_trials:
                continue
            record: dict[str, Any] = {}
            for k, v in v_trials.items():
                if k in keep_list:
                    record[k] = v
                if k == "line_list":
                    record["text_with_newlines"] = "\n".join(v)
                if k == "Fixation Cleaning Stats":
                    clean_rec = {"subject": subj, "trial_id": trial_id}
                    clean_rec.update(v)
                    cleaning_summary_list.append(clean_rec)
                if k == "average_y_corrections":
                    v_dict = v.to_dict("records") if isinstance(v, pd.DataFrame) else v
                    corr_dict: dict[str, Any] = {"subject": subj, "trial_id": trial_id}
                    for v_sub in v_dict:
                        corr_dict[f"average_y_correction_{v_sub['Algorithm']}"] = v_sub["average_y_correction"]
                    correction_summary_list.append(corr_dict)
            trials_quick_meta_list.append(record)

    return (
        pd.DataFrame(correction_summary_list),
        pd.DataFrame(cleaning_summary_list),
        pd.DataFrame(trials_quick_meta_list),
    )
