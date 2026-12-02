"""DIST and DIST-Ensemble PyTorch model loading and inference (no Streamlit)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import einops as eo
import numpy as np
import pandas as pd
import torch as t
import torchvision.transforms.functional as tvfunc
import yaml
from PIL import Image
from torch.utils.data import Dataset as torch_dset
from torch.utils.data.dataloader import DataLoader as dl

from gazegenie.alignment.dist_models import EnsembleModel, LitModel
from gazegenie.alignment.loss_functions import corn_label_from_logits
from gazegenie.constants import IMAGENET_MEAN, IMAGENET_STD

LOGGER = logging.getLogger(__name__)


def _set_algo_outputs_to_nan(dffix: pd.DataFrame, algo_choice: str) -> pd.DataFrame:
    dffix[f"line_num_{algo_choice}"] = np.nan
    dffix[f"y_{algo_choice}"] = np.nan
    dffix[f"y_{algo_choice}_correction"] = np.nan
    return dffix


def _init_trial_correction_status(trial: dict[str, Any]) -> dict[str, Any]:
    status = trial.get("correction_status")
    if not isinstance(status, dict):
        status = {}
    if "trial_level_reasons" not in status or not isinstance(status["trial_level_reasons"], list):
        status["trial_level_reasons"] = []
    if "algorithms" not in status or not isinstance(status["algorithms"], dict):
        status["algorithms"] = {}
    trial["correction_status"] = status
    return status


def _set_trial_skip_reason(trial: dict[str, Any], reason: str) -> None:
    status = _init_trial_correction_status(trial)
    status["trial_level_reasons"].append(str(reason))


def _set_algorithm_status(
    trial: dict[str, Any], algo_choice: str, status_value: str, reason: str | None = None
) -> None:
    status = _init_trial_correction_status(trial)
    algo_status: dict[str, Any] = {"status": status_value}
    if reason is not None:
        algo_status["reason"] = str(reason)
    status["algorithms"][algo_choice] = algo_status


def get_trial_skip_reason(trial: Any, default_reason: str) -> str:
    """Return a human-readable skip reason from ``trial['correction_status']`` if present."""
    if not isinstance(trial, dict):
        return default_reason
    status = trial.get("correction_status")
    if not isinstance(status, dict):
        return default_reason
    reasons = [str(r) for r in status.get("trial_level_reasons", []) if r]
    for algo, algo_info in status.get("algorithms", {}).items():
        if isinstance(algo_info, dict) and algo_info.get("reason"):
            reasons.append(f"{algo}: {algo_info['reason']}")
    if not reasons:
        return default_reason
    return f"{default_reason} Reason(s): {'; '.join(dict.fromkeys(reasons))}"


class DSet(torch_dset):
    """PyTorch Dataset wrapping fixation sequences and optional channel-separated stimulus images."""

    def __init__(
        self,
        in_sequence: t.Tensor,
        chars_center_coords_padded: t.Tensor | None,
        out_categories: t.Tensor,
        trialslist: list[dict[str, Any]],
        padding_list: list[int] | None = None,
        padding_at_end: bool = False,
        return_images_for_conv: bool = False,
        im_partial_string: str = "fixations_chars_channel_sep",
        input_im_shape: list[int] | tuple[int, int] = (224, 224),
    ) -> None:
        super().__init__()
        self.in_sequence = in_sequence
        self.chars_center_coords_padded = chars_center_coords_padded
        self.out_categories = out_categories
        self.padding_list = padding_list
        self.padding_at_end = padding_at_end
        self.trialslist = trialslist
        self.return_images_for_conv = return_images_for_conv
        self.input_im_shape = list(input_im_shape)
        if return_images_for_conv:
            self.im_partial_string = im_partial_string
            self.plot_files = [
                str(x["plot_file"]).replace("fixations_words", im_partial_string) for x in self.trialslist
            ]

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        im = None
        if self.return_images_for_conv:
            im = Image.open(self.plot_files[index])
            if [im.size[1], im.size[0]] != self.input_im_shape:
                im = tvfunc.resize(im, self.input_im_shape)
            im = tvfunc.normalize(tvfunc.to_tensor(im), IMAGENET_MEAN, IMAGENET_STD)

        if self.chars_center_coords_padded is not None:
            if self.padding_list is not None:
                attention_mask = t.ones(self.in_sequence[index].shape[:-1], dtype=t.long)
                if self.padding_at_end and self.padding_list[index] > 0:
                    attention_mask[-self.padding_list[index] :] = 0
                elif not self.padding_at_end:
                    attention_mask[: self.padding_list[index]] = 0
                if self.return_images_for_conv:
                    return (
                        self.in_sequence[index],
                        self.chars_center_coords_padded[index],
                        im,
                        attention_mask,
                        self.out_categories[index],
                    )
                return (
                    self.in_sequence[index],
                    self.chars_center_coords_padded[index],
                    attention_mask,
                    self.out_categories[index],
                )
            if self.return_images_for_conv:
                return (
                    self.in_sequence[index],
                    self.chars_center_coords_padded[index],
                    im,
                    self.out_categories[index],
                )
            return (self.in_sequence[index], self.chars_center_coords_padded[index], self.out_categories[index])

        if self.padding_list is not None:
            attention_mask = t.ones(self.in_sequence[index].shape[:-1], dtype=t.long)
            if self.padding_at_end and self.padding_list[index] > 0:
                attention_mask[-self.padding_list[index] :] = 0
            elif not self.padding_at_end:
                attention_mask[: self.padding_list[index]] = 0
            if self.return_images_for_conv:
                return (self.in_sequence[index], im, attention_mask, self.out_categories[index])
            return (self.in_sequence[index], attention_mask, self.out_categories[index])
        if self.return_images_for_conv:
            return (self.in_sequence[index], im, self.out_categories[index])
        return (self.in_sequence[index], self.out_categories[index])

    def __len__(self) -> int:
        if isinstance(self.in_sequence, t.Tensor):
            return int(self.in_sequence.shape[0])
        return len(self.in_sequence)


def remove_compile_from_model(model: LitModel) -> LitModel:
    """Unwrap ``torch.compile`` ``_orig_mod`` attributes if present."""
    for attr in ("project", "chars_conv", "chars_classifier", "layer_norm_in", "bert_model", "linear"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "_orig_mod"):
            setattr(model, attr, sub._orig_mod)
    return model


def remove_compile_from_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip ``._orig_mod.`` from checkpoint state_dict keys."""
    for key in list(state_dict.keys()):
        newkey = key.replace("._orig_mod.", ".")
        state_dict[newkey] = state_dict.pop(key)
    return state_dict


def load_model(model_file: str | Path, cfg: dict[str, Any]) -> LitModel | None:
    """Load a trained DIST ``LitModel`` checkpoint on CPU without network calls."""
    try:
        model_loaded = t.load(model_file, map_location="cpu", weights_only=True)
        model_cfg_temp = (
            model_loaded["hyper_parameters"]["cfg"] if "hyper_parameters" in model_loaded else cfg
        )
        model_state_dict = model_loaded["state_dict"]
    except Exception as err:
        LOGGER.error("Failed to load %s: %s", model_file, err)
        return None

    model = LitModel(
        [1, 500, 3],
        model_cfg_temp["hidden_dim_bert"],
        model_cfg_temp["num_attention_heads"],
        model_cfg_temp["n_layers_BERT"],
        model_cfg_temp["loss_function"],
        1e-4,
        model_cfg_temp["weight_decay"],
        model_cfg_temp,
        model_cfg_temp["use_lr_warmup"],
        model_cfg_temp["use_reduce_on_plateau"],
        track_gradient_histogram=model_cfg_temp["track_gradient_histogram"],
        register_forw_hook=model_cfg_temp["track_activations_via_hook"],
        char_dims=model_cfg_temp["char_dims"],
        pretrained=False,
    )
    model = remove_compile_from_model(model)
    model_state_dict = remove_compile_from_dict(model_state_dict)
    with t.no_grad():
        model.load_state_dict(model_state_dict, strict=False)
    model.eval()
    model.freeze()
    return model


def find_and_load_model(
    model_date: str,
    models_dir: Path | str = Path("models"),
) -> tuple[LitModel | None, dict[str, Any] | None]:
    """Locate and load a DIST checkpoint and its YAML config by date stamp."""
    models_path = Path(models_dir)
    model_cfg_files = sorted(models_path.glob(f"*{model_date}*.yaml"))
    if not model_cfg_files:
        LOGGER.warning("No model cfg yaml found for %s in %s", model_date, models_path)
        return None, None
    with open(model_cfg_files[0], encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    ckpt_files = sorted(models_path.glob(f"*{model_date}*.ckpt"))
    if not ckpt_files:
        LOGGER.warning("No model checkpoint found for %s in %s", model_date, models_path)
        return None, None
    model = load_model(ckpt_files[0], model_cfg)
    return model, model_cfg


def set_up_models(
    dist_models_folder: str | Path,
    *,
    load_ensemble: bool = True,
    load_single: bool = True,
) -> dict[str, Any]:
    """Load DIST single and/or ensemble models from ``dist_models_folder``."""
    models_path = Path(dist_models_folder)
    out_dict: dict[str, Any] = {}
    dist_models_with_norm = sorted(models_path.glob("*normalize_by_line_height_and_width_True*.ckpt"))
    dist_models_without_norm = sorted(models_path.glob("*normalize_by_line_height_and_width_False*.ckpt"))

    if not dist_models_with_norm:
        raise FileNotFoundError(f"No normalized DIST checkpoints found in {models_path}")

    dist_model_date_with_norm = dist_models_with_norm[0].stem.split("_")[1]

    if load_ensemble:
        models_without_norm_loaded = [
            find_and_load_model(m_file.stem.split("_")[1], models_path) for m_file in dist_models_without_norm
        ]
        models_with_norm_loaded = [
            find_and_load_model(m_file.stem.split("_")[1], models_path) for m_file in dist_models_with_norm
        ]
        model_cfg_without_norm_df = [x[1] for x in models_without_norm_loaded if x[1] is not None][0]
        model_cfg_with_norm_df = [x[1] for x in models_with_norm_loaded if x[1] is not None][0]
        models_without_norm_df = [x[0] for x in models_without_norm_loaded if x[0] is not None]
        models_with_norm_df = [x[0] for x in models_with_norm_loaded if x[0] is not None]
        out_dict["ensemble_model_avg"] = EnsembleModel(
            models_without_norm_df, models_with_norm_df, learning_rate=0.0058, use_simple_average=True
        )
        out_dict["model_cfg_without_norm_df"] = model_cfg_without_norm_df
        out_dict["model_cfg_with_norm_df"] = model_cfg_with_norm_df

    if load_single:
        single_dist_model, single_dist_model_cfg = find_and_load_model(dist_model_date_with_norm, models_path)
        out_dict["single_DIST_model"] = single_dist_model
        out_dict["single_DIST_model_cfg"] = single_dist_model_cfg

    return out_dict


def add_line_overlaps_to_sample(trial: dict[str, Any], sample: t.Tensor) -> t.Tensor:
    """Append line-overlap index feature to ``sample`` tensor."""
    char_df = pd.DataFrame(trial["chars_list"])
    line_overlaps = []
    for arr in sample:
        y_val = arr[1]
        line_overlap = t.tensor(-1, dtype=t.float32)
        for idx, (x1, x2) in enumerate(zip(char_df.char_ymin.unique(), char_df.char_ymax.unique(), strict=False)):
            if x1 <= y_val <= x2:
                line_overlap = t.tensor(idx, dtype=t.float32)
                break
        line_overlaps.append(line_overlap)
    line_olaps_tensor = t.stack(line_overlaps, dim=0)
    return t.cat([sample, line_olaps_tensor.unsqueeze(1)], dim=1)


def norm_coords_by_letter_min_x_y(
    sample_idx: int,
    trialslist: list[dict[str, Any]],
    samplelist: list[t.Tensor],
    chars_center_coords_list: list[t.Tensor] | None = None,
) -> tuple[list[dict[str, Any]], list[t.Tensor], list[t.Tensor] | None]:
    """Shift fixation coordinates by minimum character x/y."""
    chars_df = pd.DataFrame(trialslist[sample_idx]["chars_list"])
    trialslist[sample_idx]["x_char_unique"] = list(chars_df.char_xmin.unique())
    min_x_chars = chars_df.char_xmin.min()
    min_y_chars = chars_df.char_ymin.min()

    norm_vector_substract = t.zeros(
        (1, samplelist[sample_idx].shape[1]),
        dtype=samplelist[sample_idx].dtype,
        device=samplelist[sample_idx].device,
    )
    norm_vector_substract[0, 0] += min_x_chars
    norm_vector_substract[0, 1] += min_y_chars
    samplelist[sample_idx] = samplelist[sample_idx] - norm_vector_substract

    if chars_center_coords_list is not None:
        vec = norm_vector_substract.squeeze(0)[:2]
        if chars_center_coords_list[sample_idx].shape[-1] == vec.shape[-1] * 2:
            chars_center_coords_list[sample_idx][:, :2] -= vec
            chars_center_coords_list[sample_idx][:, 2:] -= vec
        else:
            chars_center_coords_list[sample_idx] -= vec
    return trialslist, samplelist, chars_center_coords_list


def norm_coords_by_letter_positions(
    sample_idx: int,
    trialslist: list[dict[str, Any]],
    samplelist: list[t.Tensor],
    meanlist: list[np.ndarray] | None = None,
    stdlist: list[np.ndarray] | None = None,
    return_mean_std_lists: bool = False,
    norm_by_char_averages: bool = False,
    chars_center_coords_list: list[t.Tensor] | None = None,
    add_normalised_values_as_features: bool = False,
) -> tuple[Any, ...]:
    """Normalize fixation coordinates by line height/width or average character dimensions."""
    chars_df = pd.DataFrame(trialslist[sample_idx]["chars_list"])
    trialslist[sample_idx]["x_char_unique"] = list(chars_df.char_xmin.unique())
    min_x_chars = chars_df.char_xmin.min()
    max_x_chars = chars_df.char_xmax.max()

    norm_vector_multi = t.ones(
        (1, samplelist[sample_idx].shape[1]),
        dtype=samplelist[sample_idx].dtype,
        device=samplelist[sample_idx].device,
    )
    if norm_by_char_averages:
        chars_list = trialslist[sample_idx]["chars_list"]
        char_widths = np.asarray([x["char_xmax"] - x["char_xmin"] for x in chars_list])
        char_heights = np.asarray([x["char_ymax"] - x["char_ymin"] for x in chars_list])
        norm_vector_multi[0, 0] *= np.mean(char_widths[char_widths > 0])
        norm_vector_multi[0, 1] *= np.mean(char_heights[char_heights > 0])
    else:
        line_height = min(np.unique(trialslist[sample_idx]["line_heights"]))
        line_width = max_x_chars - min_x_chars
        norm_vector_multi[0, 0] *= line_width
        norm_vector_multi[0, 1] *= line_height
    assert ~t.any(t.isnan(norm_vector_multi)), "Nan found in char norming vector"

    norm_vector_multi = norm_vector_multi.squeeze(0)
    if add_normalised_values_as_features:
        norm_vector_multi = norm_vector_multi[norm_vector_multi != 1]
        normed_features = samplelist[sample_idx][:, : norm_vector_multi.shape[0]] / norm_vector_multi
        samplelist[sample_idx] = t.cat([samplelist[sample_idx], normed_features], dim=1)
    else:
        samplelist[sample_idx] = samplelist[sample_idx] / norm_vector_multi

    if chars_center_coords_list is not None:
        vec = norm_vector_multi[:2]
        if chars_center_coords_list[sample_idx].shape[-1] == vec.shape[-1] * 2:
            chars_center_coords_list[sample_idx][:, :2] /= vec
            chars_center_coords_list[sample_idx][:, 2:] /= vec
        else:
            chars_center_coords_list[sample_idx] /= vec

    if return_mean_std_lists and meanlist is not None and stdlist is not None:
        mean_val = samplelist[sample_idx].mean(axis=0).cpu().numpy()
        std_val = samplelist[sample_idx].std(axis=0).cpu().numpy()
        meanlist.append(mean_val)
        stdlist.append(std_val)
        return trialslist, samplelist, meanlist, stdlist, chars_center_coords_list
    return trialslist, samplelist, chars_center_coords_list


def prep_data_for_dist(
    model_cfg: dict[str, Any],
    dffix: pd.DataFrame | dict[str, Any],
    trial: dict[str, Any],
    *,
    plots_dir: Path | None = None,
) -> tuple[dl, DSet]:
    """Prepare normalized fixation tensor and channel-separated stimulus image for DIST."""
    from gazegenie.plotting import plot_text_boxes_fixations

    if isinstance(dffix, dict):
        dffix = dffix["value"]
    sample_tensor = t.tensor(dffix.loc[:, model_cfg["sample_cols"]].to_numpy(), dtype=t.float32)

    if model_cfg["add_line_overlap_feature"]:
        sample_tensor = add_line_overlaps_to_sample(trial, sample_tensor)

    assert not t.any(t.isnan(sample_tensor)), "NaNs found in sample tensor"
    samplelist_eval = [sample_tensor]
    trialslist_eval = [trial]
    chars_center_coords_list_eval = None
    if model_cfg["norm_coords_by_letter_min_x_y"]:
        for sample_idx in range(len(samplelist_eval)):
            trialslist_eval, samplelist_eval, chars_center_coords_list_eval = norm_coords_by_letter_min_x_y(
                sample_idx, trialslist_eval, samplelist_eval, chars_center_coords_list=chars_center_coords_list_eval
            )

    if model_cfg["normalize_by_line_height_and_width"]:
        meanlist_eval: list[np.ndarray] = []
        stdlist_eval: list[np.ndarray] = []
        for sample_idx in range(len(samplelist_eval)):
            trialslist_eval, samplelist_eval, meanlist_eval, stdlist_eval, chars_center_coords_list_eval = (
                norm_coords_by_letter_positions(
                    sample_idx,
                    trialslist_eval,
                    samplelist_eval,
                    meanlist_eval,
                    stdlist_eval,
                    return_mean_std_lists=True,
                    norm_by_char_averages=model_cfg["norm_by_char_averages"],
                    chars_center_coords_list=chars_center_coords_list_eval,
                    add_normalised_values_as_features=model_cfg["add_normalised_values_as_features"],
                )
            )

    sample_tensor = samplelist_eval[0]
    sample_means = t.tensor(model_cfg["sample_means"], dtype=t.float32)
    sample_std = t.tensor(model_cfg["sample_std"], dtype=t.float32)
    sample_tensor = ((sample_tensor - sample_means) / sample_std).unsqueeze(0)

    plot_path = Path(trial["plot_file"]) if "plot_file" in trial else None
    if plot_path is None or not plot_path.exists():
        if plots_dir is not None:
            plots_dir.mkdir(parents=True, exist_ok=True)
            target_path = plots_dir / (plot_path.name if plot_path else f"{trial.get('trial_id', 'trial')}_dist.png")
            trial["plot_file"] = str(target_path)
            plot_text_boxes_fixations(
                fpath=target_path,
                dpi=250,
                screen_res=(1024, 768),
                set_font_size=True,
                font_size=4,
                dffix=dffix,
                trial=trial,
                temp_dir=plots_dir,
            )
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="gazegenie_dist_"))
            target_path = tmp_dir / "dist_input.png"
            trial["plot_file"] = str(target_path)
            plot_text_boxes_fixations(
                fpath=target_path,
                dpi=250,
                screen_res=(1024, 768),
                set_font_size=True,
                font_size=4,
                dffix=dffix,
                trial=trial,
                temp_dir=tmp_dir,
            )

    val_set = DSet(
        sample_tensor,
        None,
        t.zeros((1, sample_tensor.shape[1])),
        trialslist_eval,
        padding_list=[0],
        padding_at_end=model_cfg["padding_at_end"],
        return_images_for_conv=True,
        im_partial_string=model_cfg["im_partial_string"],
        input_im_shape=model_cfg["char_plot_shape"],
    )
    return dl(val_set, batch_size=1, shuffle=False, num_workers=0), val_set


def fold_in_seq_dim(out: t.Tensor, y: t.Tensor | None = None) -> tuple[t.Tensor, t.Tensor | None]:
    seq_len = out.shape[1]
    out = eo.rearrange(out, "b s c -> (b s) c", s=seq_len)
    if y is None:
        return out, None
    if len(y.shape) > 2:
        y = eo.rearrange(y, "b s c -> (b s) c", s=seq_len)
    else:
        y = eo.rearrange(y, "b s -> (b s)", s=seq_len)
    return out, y


def logits_to_pred(out: t.Tensor, y: t.Tensor | None = None) -> tuple[t.Tensor, t.Tensor | None]:
    seq_len = out.shape[1]
    out, y = fold_in_seq_dim(out, y)
    preds = corn_label_from_logits(out)
    preds = eo.rearrange(preds, "(b s) -> b s", s=seq_len)
    if y is not None:
        y = eo.rearrange(y.squeeze(), "(b s) -> b s", s=seq_len)
    return preds, y


def get_DIST_preds(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    models_dict: dict[str, Any],
    *,
    plots_dir: Path | None = None,
) -> pd.DataFrame:
    """Run single-model DIST line assignment."""
    algo_choice = "DIST"
    model = models_dict["single_DIST_model"]
    loader, _dset = prep_data_for_dist(models_dict["single_DIST_model_cfg"], dffix, trial, plots_dir=plots_dir)
    batch = next(iter(loader))

    if "cpu" not in str(model.device):
        batch = [x.cuda() for x in batch]

    seq_len = int(batch[0].shape[1])
    max_seq_len = int(model.max_seq_length)
    if seq_len > max_seq_len:
        reason = (
            f"Too many fixations for DIST: sequence length {seq_len} exceeds model limit {max_seq_len}. "
            "Try stronger cleaning or select a non-DIST algorithm for this trial."
        )
        LOGGER.warning("Skipping DIST for trial %s: %s", trial.get("trial_id", "unknown"), reason)
        _set_algorithm_status(trial, algo_choice, "failed", reason)
        return _set_algo_outputs_to_nan(dffix, algo_choice)

    try:
        assert not t.any(t.isnan(batch[0])), "NaNs found in batch tensor"
        with t.inference_mode():
            out = model(batch)
        preds, _ = logits_to_pred(out, y=None)
        y_char_unique = (
            pd.DataFrame(trial["chars_list"]).char_y_center.sort_values().unique()
            if len(trial.get("y_char_unique", [])) < 1
            else trial["y_char_unique"]
        )
        num_lines = trial["num_char_lines"] - 1
        preds_np = np.atleast_1d(t.clamp(preds, 0, num_lines).squeeze().cpu().numpy())
        y_pred_dist = [y_char_unique[idx] for idx in preds_np]

        dffix[f"line_num_{algo_choice}"] = preds_np
        dffix[f"y_{algo_choice}"] = np.round(y_pred_dist, decimals=0).astype(int).tolist()
        dffix[f"y_{algo_choice}_correction"] = (dffix[f"y_{algo_choice}"] - dffix["y"]).round(2)
    except Exception as err:
        LOGGER.warning("DIST inference failed for trial %s: %s", trial.get("trial_id", "unknown"), err)
        _set_algorithm_status(trial, algo_choice, "failed", f"DIST inference failed: {err}")
        dffix = _set_algo_outputs_to_nan(dffix, algo_choice)
    return dffix


def get_DIST_ensemble_preds(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    model_cfg_without_norm_df: dict[str, Any],
    model_cfg_with_norm_df: dict[str, Any],
    ensemble_model_avg: EnsembleModel,
    *,
    plots_dir: Path | None = None,
) -> pd.DataFrame:
    """Run DIST-Ensemble line assignment."""
    algo_choice = "DIST-Ensemble"
    loader_without_norm, _ = prep_data_for_dist(model_cfg_without_norm_df, dffix, trial, plots_dir=plots_dir)
    loader_with_norm, _ = prep_data_for_dist(model_cfg_with_norm_df, dffix, trial, plots_dir=plots_dir)
    batch_without_norm = next(iter(loader_without_norm))
    batch_with_norm = next(iter(loader_with_norm))
    seq_len = int(batch_without_norm[0].shape[1])
    max_seq_len_cfg = model_cfg_without_norm_df.get("max_seq_length")
    if max_seq_len_cfg is not None and seq_len > int(max_seq_len_cfg):
        reason = (
            f"Too many fixations for DIST-Ensemble: sequence length {seq_len} exceeds model limit "
            f"{int(max_seq_len_cfg)}. Try stronger cleaning or select a non-DIST algorithm for this trial."
        )
        LOGGER.warning("Skipping DIST-Ensemble for trial %s: %s", trial.get("trial_id", "unknown"), reason)
        _set_algorithm_status(trial, algo_choice, "failed", reason)
        return _set_algo_outputs_to_nan(dffix, algo_choice)

    try:
        with t.inference_mode():
            out = ensemble_model_avg((batch_without_norm, batch_with_norm))
        preds, _ = logits_to_pred(out[0]["out_avg"], y=None)
        y_char_unique = (
            pd.DataFrame(trial["chars_list"]).char_y_center.sort_values().unique()
            if len(trial.get("y_char_unique", [])) < 1
            else trial["y_char_unique"]
        )
        num_lines = trial["num_char_lines"] - 1
        preds_np = np.atleast_1d(t.clamp(preds, 0, num_lines).squeeze().cpu().numpy())
        y_pred_dist = [y_char_unique[idx] for idx in preds_np]

        dffix[f"line_num_{algo_choice}"] = preds_np
        dffix[f"y_{algo_choice}"] = np.round(y_pred_dist, decimals=0).astype(int).tolist()
        dffix[f"y_{algo_choice}_correction"] = (dffix[f"y_{algo_choice}"] - dffix["y"]).round(1)
    except Exception as err:
        LOGGER.warning("DIST-Ensemble inference failed for trial %s: %s", trial.get("trial_id", "unknown"), err)
        _set_algorithm_status(trial, algo_choice, "failed", f"DIST-Ensemble inference failed: {err}")
        dffix = _set_algo_outputs_to_nan(dffix, algo_choice)
    return dffix


def get_EDIST_preds_with_model_check(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    models_dict: dict[str, Any],
    *,
    plots_dir: Path | None = None,
) -> pd.DataFrame:
    return get_DIST_ensemble_preds(
        dffix,
        trial,
        models_dict["model_cfg_without_norm_df"],
        models_dict["model_cfg_with_norm_df"],
        models_dict["ensemble_model_avg"],
        plots_dir=plots_dir,
    )
