"""Single-source-of-truth constants and default parameter loaders for GazeGenie."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ALGO_CHOICES: list[str] = [
    "warp",
    "regress",
    "compare",
    "attach",
    "segment",
    "split",
    "stretch",
    "chain",
    "slice",
    "cluster",
    "merge",
    "Wisdom_of_Crowds",
    "DIST",
    "DIST-Ensemble",
    "Wisdom_of_Crowds_with_DIST",
    "Wisdom_of_Crowds_with_DIST_Ensemble",
]

DEFAULT_ALGO_CHOICE: list[str] = ["slice", "DIST"]

DIST_SINGLE_ALGOS: set[str] = {"DIST", "Wisdom_of_Crowds_with_DIST"}
DIST_ENSEMBLE_ALGOS: set[str] = {"DIST-Ensemble", "Wisdom_of_Crowds_with_DIST_Ensemble"}
DIST_ALGOS: set[str] = DIST_SINGLE_ALGOS | DIST_ENSEMBLE_ALGOS

START_KEYWORD_OPTIONS: list[str] = ["SYNCTIME", "START", "GAZE TARGET ON", "custom"]
END_KEYWORD_OPTIONS: list[str] = ["ENDBUTTON", "END", "KEYBOARD", "custom"]
SHORT_FIX_CLEAN_OPTIONS: list[str] = ["Merge", "Merge then discard", "Discard", "Leave unchanged"]

DEFAULT_LONG_FIX_THRESHOLD: int = 800
DEFAULT_SHORT_FIX_THRESHOLD: int = 80
DEFAULT_MERGE_DISTANCE_THRESHOLD: float = 1.0
DEFAULT_OCR_CONFIG: str = "--psm 6 -l spa"

STIM_FIX_PLOT_OPTIONS: list[str] = [
    "Uncorrected Fixations",
    "Corrected Fixations",
    "Word boxes",
    "Characters",
    "Character boxes",
]

DEFAULT_FIX_MEASURES: list[str] = [
    "letternum",
    "letter",
    "on_word_number",
    "on_word",
    "on_sentence",
    "num_words_in_sentence",
    "on_sentence_num",
    "word_land",
    "line_let",
    "line_word",
    "sac_in",
    "sac_out",
    "word_launch",
    "word_refix",
    "word_reg_in",
    "word_reg_out",
    "sentence_reg_in",
    "word_firstskip",
    "word_run",
    "sentence_run",
    "word_run_fix",
    "word_cland",
]

ALL_FIX_MEASURES: list[str] = DEFAULT_FIX_MEASURES + [
    "angle_incoming",
    "angle_outgoing",
    "line_let_from_last_letter",
    "sentence_word",
    "line_let_previous",
    "line_let_next",
    "sentence_refix",
    "word_reg_out_to",
    "word_reg_in_from",
    "sentence_reg_out",
    "sentence_reg_in_from",
    "sentence_reg_out_to",
    "sentence_firstskip",
    "word_runid",
    "sentence_runid",
    "word_fix",
    "sentence_fix",
    "sentence_run_fix",
]

ALL_WORD_MEASURES: list[str] = [
    "blink",
    "first_of_many_duration",
    "firstfix_cland",
    "firstfix_dur",
    "firstfix_land",
    "firstfix_launch",
    "firstfix_sac_in",
    "firstfix_sac_out",
    "firstrun_blink",
    "firstrun_dur",
    "firstrun_gopast",
    "firstrun_gopast_sel",
    "firstrun_nfix",
    "firstrun_refix",
    "firstrun_reg_in",
    "firstrun_reg_out",
    "firstrun_skip",
    "gopast",
    "gopast_sel",
    "initial_landing_distance",
    "initial_landing_position",
    "landing_distances",
    "nrun",
    "number_of_fixations",
    "number_of_regressions_in",
    "refix",
    "skip",
    "reg_in",
    "reg_out",
    "reread",
    "second_pass_duration",
    "singlefix",
    "singlefix_cland",
    "singlefix_dur",
    "singlefix_land",
    "singlefix_launch",
    "singlefix_sac_in",
    "singlefix_sac_out",
    "total_fixation_duration",
]
ALL_MEASURES_OWN: list[str] = ALL_WORD_MEASURES

DEFAULT_WORD_MEASURES: list[str] = [
    "firstrun_dur",
    "firstrun_nfix",
    "firstfix_dur",
    "singlefix_dur",
    "total_fixation_duration",
    "firstrun_gopast",
    "skip",
    "reg_in",
    "reg_out",
    "number_of_fixations",
    "number_of_regressions_in",
]

ALL_SENT_MEASURES: list[str] = [
    "on_sentence_num",
    "on_sentence",
    "num_words_in_sentence",
    "skip",
    "nrun",
    "reread",
    "reg_in",
    "reg_out",
    "total_n_fixations",
    "total_dur",
    "rate",
    "gopast",
    "gopast_sel",
    "firstrun_skip",
    "firstrun_reg_in",
    "firstrun_reg_out",
    "firstpass_n_fixations",
    "firstpass_dur",
    "firstpass_forward_n_fixations",
    "firstpass_forward_dur",
    "firstpass_reread_n_fixations",
    "firstpass_reread_dur",
    "lookback_n_fixations",
    "lookback_dur",
    "lookfrom_n_fixations",
    "lookfrom_dur",
]

DEFAULT_SENT_MEASURES: list[str] = [
    "on_sentence_num",
    "on_sentence",
    "num_words_in_sentence",
    "total_n_fixations",
    "total_dur",
]

COLNAMES_CUSTOM_CSV_FIX: dict[str, str] = {
    "x_col_name_fix": "x",
    "y_col_name_fix": "y",
    "x_col_name_fix_stim": "char_x_center",
    "x_start_col_name_fix_stim": "char_xmin",
    "x_end_col_name_fix_stim": "char_xmax",
    "y_col_name_fix_stim": "char_y_center",
    "y_start_col_name_fix_stim": "char_ymin",
    "y_end_col_name_fix_stim": "char_ymax",
    "char_col_name_fix_stim": "char",
    "trial_id_col_name_fix": "trial_id",
    "trial_id_col_name_stim": "trial_id",
    "subject_col_name_fix": "subject",
    "line_num_col_name_stim": "assigned_line",
    "time_start_col_name_fix": "start",
    "time_stop_col_name_fix": "stop",
}

COLNAME_CANDIDATES_CUSTOM_CSV_FIX: dict[str, list[str]] = {
    "x_col_name_fix": ["x", "xs"],
    "y_col_name_fix": ["y", "ys"],
    "trial_id_col_name_fix": ["trial_id", "trialid", "trial", "trial_num", "id"],
    "subject_col_name_fix": ["subject", "sub", "subid", "sub_id"],
    "time_start_col_name_fix": ["start", "start_time", "ts", "t_start", "starttime"],
    "time_stop_col_name_fix": ["end", "stop", "stop_time", "te", "t_end", "t_stop", "stoptime"],
}
COLNAME_CANDIDATES_CUSTOM_CSV_FIX_DEFAULT: dict[str, str] = {
    k: v[0] for k, v in COLNAME_CANDIDATES_CUSTOM_CSV_FIX.items()
}

COLNAMES_CUSTOM_CSV_STIM: dict[str, list[str]] = {
    "x_col_name_fix_stim": ["char_x_center", "xm"],
    "x_start_col_name_fix_stim": ["char_xmin", "xs", "xstart", "xmin"],
    "x_end_col_name_fix_stim": ["char_xmax", "xe", "xend", "xstop", "xmax"],
    "y_col_name_fix_stim": ["char_y_center", "ym"],
    "y_start_col_name_fix_stim": ["char_ymin", "ys", "ystart", "ymin"],
    "y_end_col_name_fix_stim": ["char_ymax", "ye", "yend", "ystop", "ymax"],
    "char_col_name_fix_stim": ["char", "letter", "let", "character"],
    "trial_id_col_name_stim": ["trial_id", "trialid", "trial", "trial_num", "id"],
    "line_num_col_name_stim": ["assigned_line", "line"],
}
COLNAMES_CUSTOM_CSV_STIM_DEFAULT: dict[str, str] = {
    k: v[0] for k, v in COLNAMES_CUSTOM_CSV_STIM.items()
}

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

POPEYE_FIXATION_COLS_DICT: dict[str, str] = {
    "start": "start_time",
    "stop": "end_time",
    "xs": "x",
    "ys": "y",
}
EMREADING_COLS_DROPLIST: list[str] = ["hasText", "char_trial"]
EMREADING_COLS_DICT: dict[str, str] = {
    "sub": "subject",
    "item": "item",
    "condition": "condition",
    "SFIX": "start_time",
    "EFIX": "end_time",
    "xPos": "x",
    "yPos": "y",
    "fix_number": "fixation_number",
    "fix_dur": "duration",
    "wordID": "on_word_EM",
    "outOfBnds": "out_of_bounds",
    "outsideText": "out_of_text_area",
}


def get_project_root() -> Path:
    """Resolve the GazeGenie repository root directory."""
    cwd = Path.cwd()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "algo_cfgs_all.json").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "algo_cfgs_all.json").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return cwd


def load_default_classic_algo_configs(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load default classical line-assignment parameters from ``algo_cfgs_all.json``."""
    cfg_path = path if path is not None else (get_project_root() / "algo_cfgs_all.json")
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            return json.load(f)
    return {
        "compare": {"x_thresh": 512, "n_nearest_lines": 3},
        "attach": {},
        "segment": {},
        "split": {},
        "stretch": {"stretch_bounds": [0.9, 1.1], "offset_bounds": [-50, 50]},
        "slice": {"x_thresh": 192, "y_thresh": 32, "w_thresh": 32, "n_thresh": 90},
        "warp": {},
        "chain": {"x_thresh": 192, "y_thresh": 55},
        "regress": {"slope_bounds": [-0.1, 0.1], "offset_bounds": [-50, 50], "std_bounds": [1, 20]},
        "cluster": {},
        "merge": {"y_thresh": 32, "gradient_thresh": 0.1, "error_thresh": 20},
    }
