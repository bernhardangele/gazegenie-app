"""Line-assignment algorithms (classical, DIST, DIST-Ensemble, Wisdom of Crowds)."""

from gazegenie.alignment.classic import apply_classic_algo, wisdom_of_the_crowd
from gazegenie.alignment.dispatch import apply_correction_algo, apply_woc, get_all_classic_preds
from gazegenie.alignment.dist_inference import (
    DSet,
    get_DIST_ensemble_preds,
    get_DIST_preds,
    get_EDIST_preds_with_model_check,
    get_trial_skip_reason,
    set_up_models,
)

__all__ = [
    "DSet",
    "apply_classic_algo",
    "apply_correction_algo",
    "apply_woc",
    "get_DIST_ensemble_preds",
    "get_DIST_preds",
    "get_EDIST_preds_with_model_check",
    "get_all_classic_preds",
    "get_trial_skip_reason",
    "set_up_models",
    "wisdom_of_the_crowd",
]
