"""Core GazeGenie pipeline orchestrator shared by CLI and Streamlit GUI."""

from __future__ import annotations

import logging
import multiprocessing
import os
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gazegenie.alignment.dispatch import apply_correction_algo
from gazegenie.alignment.dist_inference import (
    _set_algorithm_status,
    _set_trial_skip_reason,
    get_trial_skip_reason,
    set_up_models,
)
from gazegenie.animation import save_trial_animation
from gazegenie.cleaning import clean_dffix_own
from gazegenie.config import PipelineConfig
from gazegenie.io.asc import (
    collect_asc_inputs,
    collect_ias_inputs,
    get_raw_events_df_and_trial,
    get_trials_list,
)
from gazegenie.io.custom_csv import (
    collect_csv_inputs,
    collect_stimulus_inputs,
    load_csv_delim_agnostic,
    make_trial_from_stimulus_df,
    prepare_fixation_dataframe,
    prepare_stimulus_dataframe,
    stringify_column_keep_decimal_if_needed,
)
from gazegenie.io.ocr import get_cached_or_run_ocr
from gazegenie.measures import eyekit as ekm
from gazegenie.measures import popeye as pf
from gazegenie.measures.aggregate import (
    add_cols_from_trial,
    add_cols_from_trial_info,
    add_popEye_cols_to_chars_df,
    add_popEye_cols_to_dffix,
    filter_fixation_columns,
    get_all_measures,
    get_saccade_df,
    get_summaries_from_trials,
)
from gazegenie.plotting import matplotlib_plot_df, plot_saccade_df
from gazegenie.serialization import (
    ensure_dataframe,
    filter_trial_for_export,
    pop_large_trial_entries,
    reorder_columns,
    save_trial_to_json,
)

LOGGER = logging.getLogger(__name__)

_WORKER_MODELS: dict[str, Any] = {}
_WORKER_CONFIG: PipelineConfig | None = None
_WORKER_PLOTS_DIR: Path | None = None
_WORKER_ANIMATIONS_DIR: Path | None = None
_WORKER_OUTPUT_DIR: Path | None = None


def _init_asc_worker(
    config_json: str,
    plots_dir_str: str | None,
    animations_dir_str: str | None,
    output_dir_str: str | None,
) -> None:
    global _WORKER_MODELS, _WORKER_CONFIG, _WORKER_PLOTS_DIR, _WORKER_ANIMATIONS_DIR, _WORKER_OUTPUT_DIR
    _WORKER_CONFIG = PipelineConfig.from_json_str(config_json)
    _WORKER_PLOTS_DIR = Path(plots_dir_str) if plots_dir_str else None
    _WORKER_ANIMATIONS_DIR = Path(animations_dir_str) if animations_dir_str else None
    _WORKER_OUTPUT_DIR = Path(output_dir_str) if output_dir_str else None
    if _WORKER_CONFIG.requires_dist_models:
        _WORKER_MODELS = set_up_models(
            _WORKER_CONFIG.resolve_models_dir(),
            load_ensemble=_WORKER_CONFIG.requires_dist_ensemble,
            load_single=True,
        )
    else:
        _WORKER_MODELS = {}


def _asc_worker_task(trial: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    assert _WORKER_CONFIG is not None
    return process_asc_trial(
        trial,
        _WORKER_CONFIG,
        models_dict=_WORKER_MODELS,
        for_multi=True,
        plots_dir=_WORKER_PLOTS_DIR,
        animations_dir=_WORKER_ANIMATIONS_DIR,
        output_dir=_WORKER_OUTPUT_DIR,
    )


@dataclass
class PipelineResult:
    """Standardized result container returned by ``run_asc_pipeline`` and ``run_csv_pipeline``."""

    fixations: pd.DataFrame
    saccades: pd.DataFrame
    chars: pd.DataFrame
    words: pd.DataFrame
    sentences: pd.DataFrame
    trials: pd.DataFrame
    subjects: pd.DataFrame
    items: pd.DataFrame
    metadata_df: pd.DataFrame
    metadata: dict[str, dict[str, Any]]
    per_trial_results: dict[str, dict[str, Any]]
    trial_lists: list[dict[str, dict[str, Any]]]
    lines_by_file: list[list[str]]
    warnings: list[str]
    config: PipelineConfig
    output_files: dict[str, Path] = field(default_factory=dict)
    zip_path: Path | None = None


def _load_models_if_needed(
    config: PipelineConfig,
    models_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if models_dict is not None:
        return models_dict
    if not config.requires_dist_models:
        return {}
    return set_up_models(
        config.resolve_models_dir(),
        load_ensemble=config.requires_dist_ensemble,
        load_single=True,
    )


def _resolve_worker_count(parallel_workers: int, num_items: int) -> int:
    if num_items <= 1 or parallel_workers == 1:
        return 1
    if parallel_workers == 0:
        cpu = os.cpu_count() or 2
        return max(1, min(num_items, 32, cpu - 1))
    return max(1, min(num_items, parallel_workers))


def correct_trial_df(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    config: PipelineConfig,
    *,
    for_multi: bool = True,
    models_dict: dict[str, Any] | None = None,
    plots_dir: Path | None = None,
    save_plots: bool | None = None,
    animations_dir: Path | None = None,
    save_animations: bool | None = None,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Apply configured line-assignment algorithms and compute fixation/word/sentence measures."""
    if isinstance(dffix, dict):
        dffix = dffix["value"]
    if "x" not in dffix.columns or "y" not in dffix.columns:
        LOGGER.warning("x or y not in dffix columns: %s", list(dffix.columns))
        return dffix

    models = _load_models_if_needed(config, models_dict)
    do_plots = config.save_plots if save_plots is None else save_plots
    do_animations = config.save_animations if save_animations is None else save_animations

    chars_df_source = trial.get("chars_df")
    if chars_df_source is None:
        chars_df_source = trial.get("chars_list")
    trial_context = f"trial {trial.get('trial_id', 'unknown')}"
    if trial.get("subject"):
        trial_context = f"{trial.get('subject')} / {trial_context}"
    chars_df = ensure_dataframe(chars_df_source, label="Character stimulus data", context=trial_context)

    own_word_measures_dfs_for_algo: list[pd.DataFrame] = []
    own_sentence_measures_dfs_for_algo: list[pd.DataFrame] = []
    trial["average_y_corrections"] = []
    successful_algorithms = 0

    for algo_choice in config.algorithms:
        dffix = apply_correction_algo(
            dffix,
            algo_choice,
            trial,
            models,
            config.classic_algo_params,
            plots_dir=plots_dir,
        )
        y_col = f"y_{algo_choice}"
        if y_col not in dffix.columns:
            _set_algorithm_status(trial, algo_choice, "failed", "Expected corrected y column missing after correction")
            raise AssertionError(
                f"Expected column '{y_col}' not found in dffix after applying {algo_choice}."
            )

        if dffix[y_col].isna().all():
            existing = trial.get("correction_status", {}).get("algorithms", {}).get(algo_choice, {})
            if not (isinstance(existing, dict) and existing.get("status") == "failed" and existing.get("reason")):
                _set_algorithm_status(trial, algo_choice, "skipped", "All corrected y values are NaN for this algorithm")
            trial["average_y_corrections"].append({"Algorithm": algo_choice, "average_y_correction": np.nan})
            continue

        _set_algorithm_status(trial, algo_choice, "applied")
        successful_algorithms += 1
        avg_corr = (dffix[y_col] - dffix["y"]).mean().round(1)
        trial["average_y_corrections"].append({"Algorithm": algo_choice, "average_y_correction": avg_corr})

        if do_plots and plots_dir is not None and (
            config.plot_algorithms is None or algo_choice in config.plot_algorithms
        ):
            plots_dir.mkdir(parents=True, exist_ok=True)
            fig, _, _ = matplotlib_plot_df(
                dffix,
                trial,
                algo_choice,
                None,
                box_annotations=None,
                fix_to_plot=["Uncorrected Fixations", "Corrected Fixations"],
                stim_info_to_plot=["Characters", "Word boxes"],
            )
            subject_for_name = trial.get("subject") or (
                Path(trial["filename"]).stem if trial.get("filename") else "unknown_subject"
            )
            trial_id_for_name = trial.get("trial_id") or "unknown_trial"
            fig.savefig(plots_dir / f"{subject_for_name}_{trial_id_for_name}_corr_{algo_choice}_fix.png", dpi=300)
            plt.close(fig)

        if do_animations and animations_dir is not None and (
            config.plot_algorithms is None or algo_choice in config.plot_algorithms
        ):
            subject_for_name = trial.get("subject") or (
                Path(trial["filename"]).stem if trial.get("filename") else "unknown_subject"
            )
            trial_id_for_name = trial.get("trial_id") or "unknown_trial"
            ext = "png" if config.animation_format == "apng" else "gif"
            save_trial_animation(
                dffix,
                trial,
                algo_choice,
                animations_dir / f"{subject_for_name}_{trial_id_for_name}_corr_{algo_choice}_anim.{ext}",
                fmt=config.animation_format,
                speed=config.animation_speed,
                target_width=config.animation_width,
                trail_length=config.animation_trail_length,
                show_gaps=config.animation_show_gaps,
                end_pause_ms=config.animation_end_pause_ms,
            )

        dffix = add_popEye_cols_to_dffix(
            dffix, algo_choice, chars_df, trial, "x", cols_to_add=config.fixation_measures
        )

        if for_multi and config.word_measures and dffix.shape[0] > 1:
            own_word_measures = get_all_measures(
                trial,
                dffix,
                prefix="word",
                use_corrected_fixations=True,
                correction_algo=algo_choice,
                measures_to_calculate=config.word_measures,
                include_coords=config.include_word_coords,
            )
            if "item" not in own_word_measures.columns:
                add_cols_from_trial(trial, own_word_measures, cols=["item", "condition", "trial_id", "subject"])
            own_word_measures_dfs_for_algo.append(own_word_measures)
            if config.sentence_measures:
                sent_measures_multi = pf.compute_sentence_measures(
                    dffix, chars_df, algo_choice, config.sentence_measures
                )
                own_sentence_measures_dfs_for_algo.append(sent_measures_multi)

    if successful_algorithms == 0:
        _set_trial_skip_reason(trial, "No correction algorithm produced valid corrected y values.")

    if for_multi and own_word_measures_dfs_for_algo:
        words_df = (
            chars_df.drop_duplicates(subset="in_word_number", keep="first")
            .loc[:, ["in_word_number", "in_word"]]
            .rename({"in_word_number": "word_number", "in_word": "word"}, axis=1)
            .reset_index(drop=True)
        )
        add_cols_from_trial(trial, words_df, cols=["item", "condition", "trial_id", "subject"])
        words_df["subject_trialID"] = [f"{s}_{t}" for s, t in zip(words_df["subject"], words_df["trial_id"], strict=False)]
        for word_measure_df in own_word_measures_dfs_for_algo:
            merge_cols = [
                c
                for c in ("subject", "trial_id", "item", "condition", "word_number", "word")
                if c in words_df.columns and c in word_measure_df.columns
            ]
            dup_cols = [c for c in word_measure_df.columns if c in words_df.columns and c not in merge_cols]
            if dup_cols:
                word_measure_df = word_measure_df.drop(columns=dup_cols)
            words_df = words_df.merge(word_measure_df, how="left", on=merge_cols)
        words_df = reorder_columns(words_df, ["subject", "trial_id", "item", "condition", "word_number", "word"])
        trial["own_word_measures_dfs_for_algo"] = words_df

        if own_sentence_measures_dfs_for_algo:
            sentence_df = (
                chars_df.drop_duplicates(subset="in_sentence_number", keep="first")
                .loc[:, ["in_sentence_number", "in_sentence"]]
                .rename({"in_sentence_number": "sentence_number", "in_sentence": "sentence"}, axis=1)
                .reset_index(drop=True)
            )
            add_cols_from_trial(trial, sentence_df, cols=["item", "condition", "trial_id", "subject"])
            sentence_df["subject_trialID"] = [
                f"{s}_{t}" for s, t in zip(sentence_df["subject"], sentence_df["trial_id"], strict=False)
            ]
            for sent_measure_df in own_sentence_measures_dfs_for_algo:
                merge_cols = [
                    c
                    for c in (
                        "subject",
                        "trial_id",
                        "item",
                        "condition",
                        "sentence_number",
                        "sentence",
                        "number_of_words",
                    )
                    if c in sentence_df.columns and c in sent_measure_df.columns
                ]
                sentence_df = sentence_df.merge(sent_measure_df, how="left", on=merge_cols)
            sentence_df = reorder_columns(
                sentence_df,
                ["subject", "trial_id", "item", "condition", "sentence_number", "sentence", "number_of_words"],
            )
            trial["own_sentence_measures_dfs_for_algo"] = sentence_df

    if config.eyekit_params.enabled and output_dir is not None and successful_algorithms > 0:
        valid_algo = next(
            (a for a in config.algorithms if f"y_{a}" in dffix.columns and not dffix[f"y_{a}"].isna().all()),
            None,
        )
        if valid_algo is not None:
            ekm.get_fix_seq_and_text_block(
                dffix,
                trial,
                x_txt_start=config.eyekit_params.x_txt_start,
                y_txt_start=config.eyekit_params.y_txt_start,
                font_face=config.eyekit_params.font_face or "Courier New",
                font_size=config.eyekit_params.font_size,
                line_height=config.eyekit_params.line_height,
                use_corrected_fixations=True,
                correction_algo=valid_algo,
                output_dir=Path(output_dir) / "eyekit",
            )

    return reorder_columns(dffix)


def process_asc_trial(
    trial: dict[str, Any],
    config: PipelineConfig,
    *,
    models_dict: dict[str, Any] | None = None,
    for_multi: bool = True,
    plots_dir: Path | None = None,
    animations_dir: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract events, clean, align, and compute measures for a single ASC trial."""
    events_df, trial = get_raw_events_df_and_trial(
        trial, config.discard_fixations_without_sfix, plots_dir=plots_dir
    )
    dffix, trial = clean_dffix_own(
        trial,
        config.choice_handle_short_and_close_fix,
        config.discard_far_out_of_text_fix,
        config.x_thresh_in_chars,
        config.y_thresh_in_heights,
        config.short_fix_threshold,
        config.merge_distance_threshold,
        config.discard_long_fix,
        config.discard_long_fix_threshold,
        config.discard_blinks,
        events_df[events_df["msg"] == "FIX"].copy(),
        save_plots=config.save_plots,
        results_dir=plots_dir,
    )
    dffix = dffix.dropna(how="all", axis=1).copy()
    trial["dffix"] = dffix
    trial["events_df"] = events_df

    if not trial.get("subject") and trial.get("filename"):
        trial["subject"] = Path(str(trial["filename"])).stem

    if "chars_list" in trial:
        chars_df_source = trial.get("chars_df") if trial.get("chars_df") is not None else trial.get("chars_list")
        chars_df = ensure_dataframe(chars_df_source, label="Character stimulus data")
        trial["chars_df"] = chars_df
        trial["y_char_unique"] = list(chars_df.char_y_center.sort_values().unique())

    if config.algorithms and ("chars_list" in trial or "words_list" in trial):
        if dffix.shape[0] > 1:
            dffix = correct_trial_df(
                dffix,
                trial,
                config,
                for_multi=for_multi,
                models_dict=models_dict,
                plots_dir=plots_dir,
                animations_dir=animations_dir,
                output_dir=output_dir,
            )
            saccade_df = get_saccade_df(dffix, trial, config.algorithms, trial.pop("events_df"))
            trial["saccade_df"] = saccade_df
            if config.save_plots and plots_dir is not None:
                plots_dir.mkdir(parents=True, exist_ok=True)
                fig = plot_saccade_df(dffix, saccade_df, trial, True, False)
                subj = trial.get("subject") or (
                    Path(trial["filename"]).stem if trial.get("filename") else "unknown_subject"
                )
                tid = trial.get("trial_id") or "unknown_trial"
                fig.savefig(plots_dir / f"{subj}_{tid}_saccades.png")
                plt.close(fig)
        else:
            _set_trial_skip_reason(
                trial,
                f"Only {dffix.shape[0]} fixation(s) remained after cleaning; minimum of 2 required for correction.",
            )

    for c in ("gaze_df", "dffix", "events_df"):
        trial.pop(c, None)
    return dffix, trial


def write_pipeline_outputs(
    result: PipelineResult,
    output_dir: Path,
    *,
    create_zip: bool = False,
    zip_name: str = "gazegenie_results.zip",
) -> PipelineResult:
    """Write standardized GazeGenie outputs to ``output_dir`` and optionally zip them."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, Path] = {}

    table_map: list[tuple[str, str, pd.DataFrame]] = [
        ("fixations", "fixations.csv", result.fixations),
        ("saccades", "saccades.csv", result.saccades),
        ("chars", "chars.csv", result.chars),
        ("words", "words.csv", result.words),
        ("sentences", "sentences.csv", result.sentences),
        ("trials", "trials.csv", result.trials),
        ("subjects", "subjects.csv", result.subjects),
        ("metadata_df", "metadata.csv", result.metadata_df),
    ]
    for key, filename, df in table_map:
        if df is not None and not df.empty:
            target = out_dir / filename
            df.to_csv(target, index=False)
            output_files[key] = target

    meta_json_path = out_dir / "metadata.json"
    save_trial_to_json(result.metadata, meta_json_path)
    output_files["metadata_json"] = meta_json_path

    cfg_path = out_dir / "config.json"
    result.config.to_json_file(cfg_path)
    output_files["config"] = cfg_path

    if result.config.save_per_trial and result.per_trial_results:
        per_trial_dir = out_dir / "per_trial"
        per_trial_dir.mkdir(parents=True, exist_ok=True)
        for key, entry in result.per_trial_results.items():
            trial = entry["trial"]
            entry["dffix"].to_csv(per_trial_dir / f"{key}_fixations.csv", index=False)
            if "saccade_df" in trial and isinstance(trial["saccade_df"], pd.DataFrame) and not trial["saccade_df"].empty:
                trial["saccade_df"].to_csv(per_trial_dir / f"{key}_saccades.csv", index=False)
            if "chars_df" in entry and isinstance(entry["chars_df"], pd.DataFrame):
                entry["chars_df"].to_csv(per_trial_dir / f"{key}_chars.csv", index=False)
            save_trial_to_json(filter_trial_for_export(trial), per_trial_dir / f"{key}_trial.json")

    if create_zip:
        zip_target = out_dir / zip_name
        with zipfile.ZipFile(zip_target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(out_dir.rglob("*")):
                if file_path.is_file() and file_path != zip_target:
                    zf.write(file_path, arcname=str(file_path.relative_to(out_dir)))
        result.zip_path = zip_target
        output_files["zip"] = zip_target

    result.output_files = output_files
    return result


def _finalize_batch_result(
    *,
    config: PipelineConfig,
    all_fix_dfs: list[pd.DataFrame],
    all_sacc_dfs: list[pd.DataFrame],
    all_chars_dfs: list[pd.DataFrame],
    all_words_dfs: list[pd.DataFrame],
    all_sentence_dfs: list[pd.DataFrame],
    all_trials_by_subj: dict[str, dict[str, Any]],
    per_trial_results: dict[str, dict[str, Any]],
    trial_lists: list[dict[str, dict[str, Any]]],
    lines_by_file: list[list[str]],
    warnings: list[str],
    output_dir: Path | None,
    create_zip: bool,
    zip_name: str,
) -> PipelineResult:
    if not all_fix_dfs:
        empty = pd.DataFrame()
        res = PipelineResult(
            fixations=empty,
            saccades=empty,
            chars=empty,
            words=empty,
            sentences=empty,
            trials=empty,
            subjects=empty,
            items=empty,
            metadata_df=empty,
            metadata=all_trials_by_subj,
            per_trial_results=per_trial_results,
            trial_lists=trial_lists,
            lines_by_file=lines_by_file,
            warnings=warnings,
            config=config,
        )
        if output_dir is not None:
            return write_pipeline_outputs(res, output_dir, create_zip=create_zip, zip_name=zip_name)
        return res

    fix_concat = pd.concat(all_fix_dfs, axis=0).reset_index(drop=True, allow_duplicates=True)
    droplist = ["num", "msg"]
    if config.discard_blinks:
        droplist += ["blink", "blink_before", "blink_after"]
    for col in droplist:
        if col in fix_concat.columns:
            fix_concat = fix_concat.drop(col, axis=1)

    sacc_concat = (
        pd.concat(all_sacc_dfs, axis=0).reset_index(drop=True, allow_duplicates=True)
        if all_sacc_dfs
        else pd.DataFrame()
    )
    chars_concat = pd.concat(all_chars_dfs, axis=0).reset_index(drop=True, allow_duplicates=True)

    if all_words_dfs:
        words_concat = pd.concat(all_words_dfs, axis=0).reset_index(drop=True, allow_duplicates=True)
        if not config.include_word_coords:
            word_coord_cols = [
                c
                for c in ("word_xmin", "word_xmax", "word_ymax", "word_ymin", "word_x_center", "word_y_center")
                if c in words_concat.columns
            ]
            if word_coord_cols:
                words_concat = words_concat.drop(columns=word_coord_cols)
    else:
        words_concat = pd.DataFrame()

    sent_concat = (
        pd.concat(all_sentence_dfs, axis=0).reset_index(drop=True, allow_duplicates=True)
        if all_sentence_dfs
        else pd.DataFrame()
    )

    corr_summary, clean_summary, items_df = get_summaries_from_trials(all_trials_by_subj)
    if not corr_summary.empty and not clean_summary.empty:
        meta_df = corr_summary.merge(clean_summary, on=["subject", "trial_id"])
    elif not clean_summary.empty:
        meta_df = clean_summary
    else:
        meta_df = corr_summary

    if "question_correct" in words_concat.columns:
        words_concat["question_correct"] = words_concat["question_correct"].astype("boolean")

    trials_summary = pf.aggregate_trials(fix_concat, words_concat, all_trials_by_subj, config.algorithms)
    if "subject_trialID" in trials_summary.columns:
        trials_summary = trials_summary.drop(columns="subject_trialID")
    if not meta_df.empty and not trials_summary.empty:
        trials_summary = meta_df.merge(trials_summary, on=["subject", "trial_id"])
    trials_summary = reorder_columns(trials_summary, ["subject", "trial_id", "item", "condition"])

    subjects_summary = pf.aggregate_subjects(trials_summary, config.algorithms)

    for df in (fix_concat, words_concat, sent_concat):
        if "subject_trialID" in df.columns:
            df.drop(columns="subject_trialID", inplace=True)

    fix_concat = reorder_columns(
        fix_concat,
        [
            "subject",
            "trial_id",
            "item",
            "condition",
            "fixation_number",
            "duration",
            "start_uncorrected",
            "stop_uncorrected",
            "start_time",
            "stop_time",
            "corrected_start_time",
            "corrected_end_time",
        ],
    )
    if not sacc_concat.empty:
        if "msg" in sacc_concat.columns:
            sacc_concat = sacc_concat.drop(columns="msg")
        sacc_concat = reorder_columns(sacc_concat, ["subject", "trial_id", "item", "condition", "num"])

    res = PipelineResult(
        fixations=fix_concat,
        saccades=sacc_concat,
        chars=chars_concat,
        words=words_concat,
        sentences=sent_concat,
        trials=trials_summary,
        subjects=subjects_summary,
        items=items_df,
        metadata_df=meta_df,
        metadata=all_trials_by_subj,
        per_trial_results=per_trial_results,
        trial_lists=trial_lists,
        lines_by_file=lines_by_file,
        warnings=warnings,
        config=config,
    )
    if output_dir is not None:
        return write_pipeline_outputs(res, output_dir, create_zip=create_zip, zip_name=zip_name)
    return res


def run_asc_pipeline(
    asc_inputs: Any,
    config: PipelineConfig,
    *,
    ias_inputs: Any = None,
    output_dir: Path | None = None,
    models_dict: dict[str, Any] | None = None,
    trial_filter: set[str] | None = None,
    create_zip: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the full GazeGenie pipeline on one or more ASC (+ optional IAS) inputs."""
    with tempfile.TemporaryDirectory() as extract_tmp:
        asc_files = collect_asc_inputs(asc_inputs, extract_dir=Path(extract_tmp))
        ias_files = collect_ias_inputs(ias_inputs, extract_dir=Path(extract_tmp) / "ias_extracted")
        bundled_ias = sorted(Path(extract_tmp).rglob("*.ias"))
        if bundled_ias:
            seen_ias = {str(p) for p in ias_files}
            for p in bundled_ias:
                if str(p) not in seen_ias:
                    ias_files.append(p)
                    seen_ias.add(str(p))

        if not asc_files:
            raise FileNotFoundError("No .asc files found in the provided input.")

        plots_dir = (Path(output_dir) / "plots") if (output_dir is not None and config.save_plots) else None
        animations_dir = (
            (Path(output_dir) / "plots" / "animations")
            if (output_dir is not None and config.save_animations)
            else None
        )
        out_dir_path = Path(output_dir) if output_dir is not None else None

        all_fix_dfs: list[pd.DataFrame] = []
        all_sacc_dfs: list[pd.DataFrame] = []
        all_chars_dfs: list[pd.DataFrame] = []
        all_words_dfs: list[pd.DataFrame] = []
        all_sentence_dfs: list[pd.DataFrame] = []
        all_trials_by_subj: dict[str, dict[str, Any]] = {}
        per_trial_results: dict[str, dict[str, Any]] = {}
        trial_lists: list[dict[str, dict[str, Any]]] = []
        lines_by_file: list[list[str]] = []
        warnings: list[str] = []

        loaded_models: dict[str, Any] | None = models_dict

        for asc_file in asc_files:
            asc_stem = Path(asc_file.name).stem if hasattr(asc_file, "name") else Path(str(asc_file)).stem
            if progress_callback:
                progress_callback(f"Parsing {asc_stem}")
            _trial_keys, trials_by_ids, lines, _, _trials_dict = get_trials_list(
                asc_file,
                close_gap_between_words=config.close_gap_between_words,
                close_gap_between_lines=config.close_gap_between_lines,
                paragraph_trials_only=config.paragraph_trials_only,
                ias_files=ias_files,
                trial_start_keyword=config.resolved_trial_start_keyword,
                end_trial_at_keyword=config.resolved_trial_end_keyword,
                skip_trials_missing_keywords=config.skip_trials_missing_keywords,
                asc_encoding=config.asc_encoding,
            )
            if trial_filter is not None:
                trials_by_ids = {k: v for k, v in trials_by_ids.items() if k in trial_filter}

            if not trials_by_ids:
                warnings.append(f"No matching trials found in {asc_stem}.")
                continue

            trial_lists.append(trials_by_ids)
            lines_by_file.append(lines)

            for trial in trials_by_ids.values():
                trial["trial_lines"] = lines[trial["trial_start_idx"] + 1 : trial["trial_end_idx"] + 1]

            workers = _resolve_worker_count(config.parallel_workers, len(trials_by_ids))
            if workers > 1:
                cfg_json = config.model_dump_json()
                with multiprocessing.Pool(
                    processes=workers,
                    initializer=_init_asc_worker,
                    initargs=(
                        cfg_json,
                        str(plots_dir) if plots_dir is not None else None,
                        str(animations_dir) if animations_dir is not None else None,
                        str(out_dir_path) if out_dir_path is not None else None,
                    ),
                ) as pool:
                    processed = pool.map(_asc_worker_task, list(trials_by_ids.values()))
            else:
                loaded_models = _load_models_if_needed(config, loaded_models)
                processed = [
                    process_asc_trial(
                        trial,
                        config,
                        models_dict=loaded_models,
                        for_multi=True,
                        plots_dir=plots_dir,
                        animations_dir=animations_dir,
                        output_dir=out_dir_path,
                    )
                    for trial in trials_by_ids.values()
                ]

            for dffix, trial in processed:
                if dffix.shape[0] < 2:
                    tid = trial.get("trial_id", "unknown")
                    msg = get_trial_skip_reason(
                        trial,
                        f"Trial {tid} in {asc_stem} skipped ({dffix.shape[0]} fixation(s) after cleaning).",
                    )
                    warnings.append(msg)
                    continue

                dffix = filter_fixation_columns(dffix, config.fixation_measures)
                trial_id = str(trial["trial_id"])
                saccade_df = ensure_dataframe(
                    trial.get("saccade_df"), label="Saccade dataframe", context=f"{asc_stem} / {trial_id}"
                )
                chars_src = trial.get("chars_df") if trial.get("chars_df") is not None else trial.get("chars_list")
                chars_df = ensure_dataframe(chars_src, label="Character stimulus data", context=f"{asc_stem} / {trial_id}")

                subject = str(trial.get("subject", asc_stem))
                pop_large_trial_entries(all_trials_by_subj, subject, trial_id, trial)

                if "words_list" in trial:
                    if "own_word_measures_dfs_for_algo" in trial:
                        words_df = trial.pop("own_word_measures_dfs_for_algo")
                    else:
                        words_df = ensure_dataframe(trial.get("words_list"), label="Word stimulus data")
                else:
                    words_df = None

                sent_df = trial.get("own_sentence_measures_dfs_for_algo")
                add_cols_from_trial_info(asc_stem, trial_id, trial, dffix, saccade_df, chars_df, words_df, sent_df)

                res_key = f"{asc_stem}_{trial_id}"
                per_trial_results[res_key] = {"trial": trial, "dffix": dffix.copy(), "chars_df": chars_df}
                if words_df is not None:
                    per_trial_results[res_key]["words_df"] = words_df
                    all_words_dfs.append(words_df)
                if sent_df is not None:
                    per_trial_results[res_key]["sent_measures_multi"] = sent_df
                    all_sentence_dfs.append(sent_df)

                all_fix_dfs.append(dffix)
                all_sacc_dfs.append(saccade_df)
                all_chars_dfs.append(chars_df)

        return _finalize_batch_result(
            config=config,
            all_fix_dfs=all_fix_dfs,
            all_sacc_dfs=all_sacc_dfs,
            all_chars_dfs=all_chars_dfs,
            all_words_dfs=all_words_dfs,
            all_sentence_dfs=all_sentence_dfs,
            all_trials_by_subj=all_trials_by_subj,
            per_trial_results=per_trial_results,
            trial_lists=trial_lists,
            lines_by_file=lines_by_file,
            warnings=warnings,
            output_dir=out_dir_path,
            create_zip=create_zip,
            zip_name="gazegenie_asc_results.zip",
        )


def run_csv_pipeline(
    csv_inputs: Any,
    stimulus_inputs: Any,
    config: PipelineConfig,
    *,
    output_dir: Path | None = None,
    models_dict: dict[str, Any] | None = None,
    trial_filter: set[str] | None = None,
    subject_filter: set[str] | None = None,
    create_zip: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Run the full GazeGenie pipeline on custom fixation CSV/TXT/DAT files + stimuli (images/CSV/JSON)."""
    csv_files = collect_csv_inputs(csv_inputs)
    if not csv_files:
        raise FileNotFoundError("No CSV/TXT/DAT fixation files found.")

    stim_bundle = collect_stimulus_inputs(stimulus_inputs)
    out_dir_path = Path(output_dir) if output_dir is not None else None
    plots_dir = (out_dir_path / "plots") if (out_dir_path is not None and config.save_plots) else None
    animations_dir = (
        (out_dir_path / "plots" / "animations") if (out_dir_path is not None and config.save_animations) else None
    )
    ocr_cache_dir = (
        Path(config.ocr_cache_dir)
        if config.ocr_cache_dir
        else ((out_dir_path / "ocr_cache") if out_dir_path is not None else Path("results/ocr_cache"))
    )

    loaded_models = _load_models_if_needed(config, models_dict)

    all_fix_dfs: list[pd.DataFrame] = []
    all_sacc_dfs: list[pd.DataFrame] = []
    all_chars_dfs: list[pd.DataFrame] = []
    all_words_dfs: list[pd.DataFrame] = []
    all_sentence_dfs: list[pd.DataFrame] = []
    all_trials_by_subj: dict[str, dict[str, Any]] = {}
    per_trial_results: dict[str, dict[str, Any]] = {}
    trial_lists: list[dict[str, dict[str, Any]]] = []
    warnings: list[str] = []

    for csv_file in csv_files:
        csv_stem = Path(csv_file.name).stem if hasattr(csv_file, "name") else Path(str(csv_file)).stem
        if progress_callback:
            progress_callback(f"Processing {csv_stem}")

        dffix_raw = load_csv_delim_agnostic(csv_file)
        dffix_prepped = prepare_fixation_dataframe(dffix_raw, config.fixation_columns)

        if "subject" not in dffix_prepped.columns:
            dffix_prepped["subject"] = csv_stem
        else:
            dffix_prepped["subject"] = stringify_column_keep_decimal_if_needed(dffix_prepped["subject"])
            dffix_prepped["subject"] = dffix_prepped["subject"].replace(
                {"nan": np.nan, "NaN": np.nan, "": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan}
            )
            dffix_prepped["subject"] = dffix_prepped["subject"].fillna(csv_stem).astype(str).str.strip()
            dffix_prepped.loc[
                dffix_prepped["subject"].isin(["", "nan", "NaN", "None", "NA", "N/A"]), "subject"
            ] = csv_stem

        if subject_filter is not None:
            dffix_prepped = dffix_prepped[dffix_prepped["subject"].isin(subject_filter)]
        if trial_filter is not None:
            dffix_prepped = dffix_prepped[dffix_prepped["trial_id"].isin(trial_filter)]

        dffix_prepped = dffix_prepped.sort_values("corrected_start_time").reset_index(drop=True)
        grouped = dffix_prepped.groupby(["subject", "trial_id"], dropna=False)
        trials_by_ids: dict[str, dict[str, Any]] = {}

        for (subject_value, trial_id_value), subdf in grouped:
            if subdf.empty:
                continue
            trial_id_str = str(trial_id_value)
            subject_str = str(subject_value) if pd.notna(subject_value) else csv_stem
            if subject_str.strip().lower() in {"", "nan", "none", "n/a"}:
                subject_str = csv_stem

            if stim_bundle["mode"] == "images":
                image_obj = stim_bundle["images"].get(trial_id_str)
                if image_obj is None:
                    warnings.append(
                        f"No image found for trial {trial_id_str} (subject: {subject_str}) in {csv_stem}. Skipping."
                    )
                    continue
                stim_df_raw = get_cached_or_run_ocr(
                    image_obj,
                    cache_dir=ocr_cache_dir,
                    tesseract_config=config.ocr_config,
                    image_name=getattr(image_obj, "name", f"{trial_id_str}.png"),
                    trial_label=f"{csv_stem}:{subject_str}:{trial_id_str}",
                )
                stim_df = prepare_stimulus_dataframe(stim_df_raw, trial_id_str, config.stimulus_columns)
                trial = make_trial_from_stimulus_df(
                    stim_df,
                    csv_stem,
                    trial_id_str,
                    close_gaps_between_words=config.close_gap_between_words,
                    close_gaps_between_lines=config.close_gap_between_lines,
                )
            elif stim_bundle["mode"] == "table":
                stim_table = prepare_stimulus_dataframe(stim_bundle["data"], trial_id_str, config.stimulus_columns)
                stim_df = stim_table[stim_table["trial_id"] == trial_id_str].reset_index(drop=True)
                if stim_df.empty:
                    warnings.append(f"No stimulus rows found for trial {trial_id_str}. Skipping.")
                    continue
                trial = make_trial_from_stimulus_df(
                    stim_df,
                    csv_stem,
                    trial_id_str,
                    close_gaps_between_words=config.close_gap_between_words,
                    close_gaps_between_lines=config.close_gap_between_lines,
                )
            else:
                raw_json = stim_bundle["data"]
                trial = dict(raw_json["trial_id"]) if "trial_id" in raw_json and isinstance(raw_json["trial_id"], dict) else dict(raw_json)
                trial["trial_id"] = trial_id_str

            trial["filename"] = csv_stem
            trial["subject"] = subject_str
            base_plots = plots_dir if plots_dir is not None else Path("plots")
            trial["plot_file"] = str(base_plots / f"{subject_str}_{trial_id_str}_2ndInput_chars_channel_sep.png")

            words_df_for_trial = pd.DataFrame(trial["words_list"])
            if "word_number" not in words_df_for_trial.columns:
                words_df_for_trial["word_number"] = np.arange(words_df_for_trial.shape[0])
            trial["words_list"] = words_df_for_trial.to_dict("records")

            chars_df_full = add_popEye_cols_to_chars_df(pd.DataFrame(trial["chars_list"]))
            trial["chars_df"] = chars_df_full
            trial["chars_list"] = chars_df_full.to_dict("records")
            trial["y_char_unique"] = list(chars_df_full["char_y_center"].sort_values().unique())

            subdf = subdf.reset_index(drop=True).copy()
            subdf["subject"] = subject_str
            subdf["trial_id"] = trial_id_str
            if "blink" not in subdf.columns:
                subdf["blink"] = False
            for meta_col in ("item", "condition"):
                if meta_col in subdf.columns and meta_col not in trial:
                    trial[meta_col] = subdf[meta_col].iloc[0]
            trial.setdefault("item", None)
            trial.setdefault("condition", None)
            trial["dffix"] = subdf.copy()

            dffix_cleaned, trial = clean_dffix_own(
                trial,
                config.choice_handle_short_and_close_fix,
                config.discard_far_out_of_text_fix,
                config.x_thresh_in_chars,
                config.y_thresh_in_heights,
                config.short_fix_threshold,
                config.merge_distance_threshold,
                config.discard_long_fix,
                config.discard_long_fix_threshold,
                config.discard_blinks,
                subdf.copy(),
                save_plots=config.save_plots,
                results_dir=plots_dir,
            )
            if dffix_cleaned.shape[0] < 2:
                warnings.append(
                    f"Trial {trial_id_str} (subject: {subject_str}) skipped ({dffix_cleaned.shape[0]} fixation(s) after cleaning)."
                )
                continue

            dffix_cleaned = filter_fixation_columns(dffix_cleaned, config.fixation_measures)
            dffix_corrected = correct_trial_df(
                dffix_cleaned,
                trial,
                config,
                for_multi=True,
                models_dict=loaded_models,
                plots_dir=plots_dir,
                animations_dir=animations_dir,
                output_dir=out_dir_path,
            )

            valid_algos = [
                a for a in config.algorithms if f"y_{a}" in dffix_corrected.columns and not dffix_corrected[f"y_{a}"].isna().all()
            ]
            if not valid_algos:
                warnings.append(f"Trial {trial_id_str} (subject: {subject_str}) skipped: no valid corrected y values.")
                continue

            trial["dffix"] = dffix_corrected.copy()
            saccade_df_dict = trial.get("saccade_df", {})
            saccade_df = pd.DataFrame(saccade_df_dict) if len(saccade_df_dict) > 0 else pd.DataFrame()
            chars_df = pd.DataFrame(trial["chars_list"])

            pop_large_trial_entries(all_trials_by_subj, subject_str, trial_id_str, trial)
            words_df = trial.pop("own_word_measures_dfs_for_algo", None)
            if words_df is None and "words_list" in trial:
                words_df = pd.DataFrame(trial["words_list"])
            sent_measures_multi = trial.pop("own_sentence_measures_dfs_for_algo", None)

            add_cols_from_trial_info(
                csv_stem,
                trial_id_str,
                trial,
                dffix_corrected,
                saccade_df,
                chars_df,
                words_df,
                sent_measures_multi,
            )

            res_key = f"{subject_str}_{trial_id_str}"
            per_trial_results[res_key] = {
                "trial": trial,
                "dffix": dffix_corrected.copy(),
                "chars_df": chars_df.copy(),
            }
            if words_df is not None:
                per_trial_results[res_key]["words_df"] = words_df.copy()
                if not words_df.empty:
                    all_words_dfs.append(words_df.copy())
            if isinstance(sent_measures_multi, pd.DataFrame):
                per_trial_results[res_key]["sent_measures_multi"] = sent_measures_multi.copy()
                if not sent_measures_multi.empty:
                    all_sentence_dfs.append(sent_measures_multi.copy())

            all_fix_dfs.append(dffix_corrected.copy())
            if not saccade_df.empty:
                all_sacc_dfs.append(saccade_df.copy())
            all_chars_dfs.append(chars_df.copy())
            trials_by_ids[trial_id_str] = trial

        if trials_by_ids:
            trial_lists.append(trials_by_ids)

    return _finalize_batch_result(
        config=config,
        all_fix_dfs=all_fix_dfs,
        all_sacc_dfs=all_sacc_dfs,
        all_chars_dfs=all_chars_dfs,
        all_words_dfs=all_words_dfs,
        all_sentence_dfs=all_sentence_dfs,
        all_trials_by_subj=all_trials_by_subj,
        per_trial_results=per_trial_results,
        trial_lists=trial_lists,
        lines_by_file=[],
        warnings=warnings,
        output_dir=out_dir_path,
        create_zip=create_zip,
        zip_name="gazegenie_csv_results.zip",
    )


def inspect_input(
    input_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    ias_inputs: Any = None,
    stimulus_inputs: Any = None,
    trial_id: str | None = None,
    subject: str | None = None,
) -> dict[str, Any]:
    """Inspect an ASC or custom CSV input and return trial metadata & cleaning counts."""
    cfg = config or PipelineConfig()
    path = Path(input_path)
    if path.suffix.lower() == ".asc":
        ias_files = collect_ias_inputs(ias_inputs)
        trial_keys, trials_by_ids, lines, _, _ = get_trials_list(
            path,
            close_gap_between_words=cfg.close_gap_between_words,
            close_gap_between_lines=cfg.close_gap_between_lines,
            paragraph_trials_only=cfg.paragraph_trials_only,
            ias_files=ias_files,
            trial_start_keyword=cfg.resolved_trial_start_keyword,
            end_trial_at_keyword=cfg.resolved_trial_end_keyword,
            skip_trials_missing_keywords=cfg.skip_trials_missing_keywords,
            asc_encoding=cfg.asc_encoding,
        )
        selected_id = trial_id or (trial_keys[0] if trial_keys else None)
        summary: dict[str, Any] = {
            "input_type": "asc",
            "file": str(path),
            "trial_count": len(trial_keys),
            "trial_ids": trial_keys,
        }
        if selected_id and selected_id in trials_by_ids:
            trial = dict(trials_by_ids[selected_id])
            trial["trial_lines"] = lines[trial["trial_start_idx"] + 1 : trial["trial_end_idx"] + 1]
            events_df, trial = get_raw_events_df_and_trial(trial, cfg.discard_fixations_without_sfix)
            raw_fix = events_df[events_df["msg"] == "FIX"].copy()
            cleaned_fix, trial = clean_dffix_own(
                trial,
                cfg.choice_handle_short_and_close_fix,
                cfg.discard_far_out_of_text_fix,
                cfg.x_thresh_in_chars,
                cfg.y_thresh_in_heights,
                cfg.short_fix_threshold,
                cfg.merge_distance_threshold,
                cfg.discard_long_fix,
                cfg.discard_long_fix_threshold,
                cfg.discard_blinks,
                raw_fix.copy(),
                save_plots=False,
            )
            summary["selected_trial"] = {
                "trial_id": selected_id,
                "subject": trial.get("subject"),
                "item": trial.get("item"),
                "condition": trial.get("condition"),
                "num_char_lines": trial.get("num_char_lines"),
                "line_list": trial.get("line_list", []),
                "raw_fixations": int(len(raw_fix)),
                "cleaned_fixations": int(len(cleaned_fix)),
                "cleaning_stats": trial.get("Fixation Cleaning Stats", {}),
            }
        return summary

    # Custom CSV/TXT/DAT
    dffix_raw = load_csv_delim_agnostic(path)
    dffix = prepare_fixation_dataframe(dffix_raw, cfg.fixation_columns)
    if subject and "subject" in dffix.columns:
        dffix = dffix[dffix["subject"] == subject]
    trial_ids = sorted(dffix["trial_id"].unique().tolist())
    selected_id = trial_id or (trial_ids[0] if trial_ids else None)
    summary = {
        "input_type": "csv",
        "file": str(path),
        "trial_count": len(trial_ids),
        "trial_ids": trial_ids,
        "subjects": sorted(dffix["subject"].unique().tolist()) if "subject" in dffix.columns else [],
    }
    if selected_id is not None:
        sub = dffix[dffix["trial_id"] == selected_id]
        summary["selected_trial"] = {
            "trial_id": selected_id,
            "raw_fixations": int(len(sub)),
        }
        if stimulus_inputs is not None:
            stim_bundle = collect_stimulus_inputs(stimulus_inputs)
            if stim_bundle["mode"] == "images" and selected_id in stim_bundle["images"]:
                summary["selected_trial"]["stimulus_image"] = str(stim_bundle["images"][selected_id])
    return summary
