"""Line-assignment algorithm dispatch (classical, DIST, DIST-Ensemble, Wisdom of Crowds)."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gazegenie.alignment import classic as calgo
from gazegenie.alignment.dist_inference import (
    get_DIST_preds,
    get_EDIST_preds_with_model_check,
)

LOGGER = logging.getLogger(__name__)


def get_all_classic_preds(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    classic_algos_cfg: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Run all classical line-assignment algorithms and collect their y-predictions."""
    corrections: list[np.ndarray] = []
    for algo, classic_params in copy.deepcopy(classic_algos_cfg).items():
        y_col = f"y_{algo}"
        if y_col not in dffix.columns or dffix[y_col].isna().all():
            dffix = calgo.apply_classic_algo(dffix, trial, algo, classic_params)
        corrections.append(np.asarray(dffix.loc[:, y_col]))
    return dffix, corrections


def apply_woc(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    corrections: list[np.ndarray],
    algo_choice: str,
) -> pd.DataFrame:
    """Apply Wisdom-of-Crowds voting across ``corrections``."""
    corrected_y = calgo.wisdom_of_the_crowd(corrections)
    dffix.loc[:, f"y_{algo_choice}"] = corrected_y
    dffix[f"y_{algo_choice}_correction"] = (dffix.loc[:, f"y_{algo_choice}"] - dffix.loc[:, "y"]).round(1)
    corrected_line_nums = [trial["y_char_unique"].index(y) for y in corrected_y]
    dffix.loc[:, f"line_num_y_{algo_choice}"] = corrected_line_nums
    dffix.loc[:, f"line_num_{algo_choice}"] = corrected_line_nums
    return dffix


def apply_correction_algo(
    dffix: pd.DataFrame,
    algo_choice: str,
    trial: dict[str, Any],
    models_dict: dict[str, Any],
    classic_algos_cfg: dict[str, dict[str, Any]],
    *,
    plots_dir: Path | None = None,
) -> pd.DataFrame:
    """Apply a single line-assignment algorithm to ``dffix``."""
    if algo_choice == "DIST":
        dffix = get_DIST_preds(dffix, trial, models_dict=models_dict, plots_dir=plots_dir)
    elif algo_choice == "DIST-Ensemble":
        dffix = get_EDIST_preds_with_model_check(dffix, trial, models_dict=models_dict, plots_dir=plots_dir)
    elif algo_choice == "Wisdom_of_Crowds_with_DIST":
        dffix, corrections = get_all_classic_preds(dffix, trial, classic_algos_cfg)
        if "y_DIST" not in dffix.columns or dffix["y_DIST"].isna().all():
            dffix = get_DIST_preds(dffix, trial, models_dict=models_dict, plots_dir=plots_dir)
        if "y_DIST" in dffix.columns and not dffix["y_DIST"].isna().all():
            for _ in range(3):
                corrections.append(np.asarray(dffix.loc[:, "y_DIST"]))
        else:
            LOGGER.warning(
                "DIST failed for trial %s subject %s; proceeding with classic-only WOC fallback.",
                trial.get("trial_id", "unknown"),
                trial.get("subject", "unknown"),
            )
        dffix = apply_woc(dffix, trial, corrections, algo_choice)
    elif algo_choice == "Wisdom_of_Crowds_with_DIST_Ensemble":
        dffix, corrections = get_all_classic_preds(dffix, trial, classic_algos_cfg)
        if "y_DIST-Ensemble" not in dffix.columns or dffix["y_DIST-Ensemble"].isna().all():
            dffix = get_EDIST_preds_with_model_check(dffix, trial, models_dict=models_dict, plots_dir=plots_dir)
        if "y_DIST-Ensemble" in dffix.columns and not dffix["y_DIST-Ensemble"].isna().all():
            for _ in range(3):
                corrections.append(np.asarray(dffix.loc[:, "y_DIST-Ensemble"]))
        else:
            LOGGER.warning(
                "DIST-Ensemble failed for trial %s subject %s; proceeding with classic-only WOC fallback.",
                trial.get("trial_id", "unknown"),
                trial.get("subject", "unknown"),
            )
        dffix = apply_woc(dffix, trial, corrections, algo_choice)
    elif algo_choice == "Wisdom_of_Crowds":
        dffix, corrections = get_all_classic_preds(dffix, trial, classic_algos_cfg)
        dffix = apply_woc(dffix, trial, corrections, algo_choice)
    else:
        algo_cfg = classic_algos_cfg[algo_choice]
        dffix = calgo.apply_classic_algo(dffix, trial, algo_choice, algo_cfg)
        dffix[f"y_{algo_choice}_correction"] = (dffix.loc[:, f"y_{algo_choice}"] - dffix.loc[:, "y"]).round(1)
    return dffix.copy()
