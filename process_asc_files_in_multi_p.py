import json
import logging
from functools import partial
import multiprocessing
import os
from multi_proc_funcs import DIST_MODELS_FOLDER, process_trial_choice, set_up_models
import sys
import pandas as pd
import numpy as np


logger = logging.getLogger('multiproc')
logger.propagate = False
logger.setLevel("DEBUG")
ch = logging.FileHandler("MULTI_LOG.log", "a")
ch.setFormatter(
    logging.Formatter(
        "%(asctime)s-{%(filename)s:%(lineno)d}-%(levelname)s >>> %(message)s",
        "%m-%d %H:%M:%S",
    )
)
logger.addHandler(ch)
def get_cpu_count():
    if os.sys.platform in ("linux", "linux2", "darwin"):
        return os.cpu_count()
    elif os.sys.platform == "win32":
        return multiprocessing.cpu_count()
    else:
        return 1


def process_asc_files_in_multi_proc(
    algo_choice,
    choice_handle_short_and_close_fix,
    discard_fixations_without_sfix,
    discard_far_out_of_text_fix,
    x_thres_in_chars,
    y_thresh_in_heights,
    short_fix_threshold,
    merge_distance_threshold,
    discard_long_fix,
    discard_long_fix_threshold,
    discard_blinks,
    measures_to_calculate_multi_asc,
    include_coords_multi_asc,
    sent_measures_to_calculate_multi_asc,
    trials_by_ids,
    classic_algos_cfg,
    models_dict,
    fix_cols_to_add_multi_asc,
):
    funcc = partial(
        process_trial_choice,
        algo_choice=algo_choice,
        choice_handle_short_and_close_fix=choice_handle_short_and_close_fix,
        for_multi=True,
        discard_fixations_without_sfix=discard_fixations_without_sfix,
        discard_far_out_of_text_fix=discard_far_out_of_text_fix,
        x_thres_in_chars=x_thres_in_chars,
        y_thresh_in_heights=y_thresh_in_heights,
        short_fix_threshold=short_fix_threshold,
        merge_distance_threshold=merge_distance_threshold,
        discard_long_fix=discard_long_fix,
        discard_long_fix_threshold=discard_long_fix_threshold,
        discard_blinks=discard_blinks,
        measures_to_calculate_multi_asc=measures_to_calculate_multi_asc,
        include_coords_multi_asc=include_coords_multi_asc,
        sent_measures_to_calculate_multi_asc=sent_measures_to_calculate_multi_asc,
        classic_algos_cfg=classic_algos_cfg,
        models_dict=models_dict,
        fix_cols_to_add=fix_cols_to_add_multi_asc,
    )
    workers = min(len(trials_by_ids), 32, get_cpu_count() - 1)
    with multiprocessing.Pool(workers) as pool:
        out = pool.map(funcc, trials_by_ids.values())
    return out


def make_json_compatible(obj):
    if isinstance(obj, dict):
        return {k: make_json_compatible(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_compatible(v) for v in obj]
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return make_json_compatible(obj.tolist())
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super(NpEncoder, self).default(obj)


def main():
    try:
        input_data = sys.stdin.buffer.read()

        (
            algo_choice,
            choice_handle_short_and_close_fix,
            discard_fixations_without_sfix,
            discard_far_out_of_text_fix,
            x_thres_in_chars,
            y_thresh_in_heights,
            short_fix_threshold,
            merge_distance_threshold,
            discard_long_fix,
            discard_long_fix_threshold,
            discard_blinks,
            measures_to_calculate_multi_asc,
            include_coords_multi_asc,
            sent_measures_to_calculate_multi_asc,
            trials_by_ids,
            classic_algos_cfg,
            models_dict,
            fix_cols_to_add_multi_asc,
        ) = json.loads(input_data)
        logger.info("Finished loading from json")
        if (
            "DIST" in algo_choice
            or "Wisdom_of_Crowds_with_DIST" in algo_choice
            or "DIST-Ensemble" in algo_choice
            or "Wisdom_of_Crowds_with_DIST_Ensemble" in algo_choice
        ):
            del models_dict  # Needed to stop pickling from failing for multiproc
            models_dict = set_up_models(DIST_MODELS_FOLDER)
        else:
            models_dict = {}
        out = process_asc_files_in_multi_proc(
            algo_choice,
            choice_handle_short_and_close_fix,
            discard_fixations_without_sfix,
            discard_far_out_of_text_fix,
            x_thres_in_chars,
            y_thresh_in_heights,
            short_fix_threshold,
            merge_distance_threshold,
            discard_long_fix,
            discard_long_fix_threshold,
            discard_blinks,
            measures_to_calculate_multi_asc,
            include_coords_multi_asc,
            sent_measures_to_calculate_multi_asc,
            trials_by_ids,
            classic_algos_cfg,
            models_dict,
            fix_cols_to_add_multi_asc,
        )
        logger.info("Finished process_asc_files_in_multi_proc")
        out2 = []
        for dffix, trial in out:
            dffix = dffix.to_dict("records")
            trial = make_json_compatible(trial)
            out2.append((dffix, trial))
        json_data_out = json.dumps(out2, cls=NpEncoder)
        logger.info("Finished appending")
        sys.stdout.flush()
        print(json_data_out)
    except Exception as e:
        logger.warning(e)
        print(json.dumps({"error": str(e)}, cls=NpEncoder))
        with open("MULTI_ERROR.log", "w", encoding="utf-8") as f:
            f.write(str(e))


if __name__ == "__main__":
    main()
