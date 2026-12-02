"""Headless matplotlib and Plotly visualization helpers (no Streamlit dependencies)."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from PIL import Image

mpl.use("agg")

LOGGER = logging.getLogger(__name__)
AVAILABLE_FONTS: list[str] = [x.name for x in font_manager.fontManager.ttflist]
COLORS: list[str] = px.colors.qualitative.Alphabet


def sigmoid(x: Any) -> Any:
    return 1 / (1 + np.exp(-1 * x))


def set_font_from_chars_list(trial: dict[str, Any]) -> float:
    if "chars_list" in trial:
        chars_df = pd.DataFrame(trial["chars_list"])
        line_diffs = np.diff(chars_df.char_y_center.unique())
        y_diffs = np.unique(line_diffs)
        y_diff = y_diffs[0] if len(y_diffs) == 1 else np.min(y_diffs)
        y_diff = round(y_diff * 2) / 2
    else:
        y_diff = 1 / 0.333 * 18
    font_size = y_diff * 0.333
    return round(font_size * 4, ndigits=0) / 4


def get_plot_props(
    trial: dict[str, Any],
    available_fonts: list[str] | None = None,
) -> tuple[str, float, int, tuple[int | float, int | float]]:
    fonts = available_fonts if available_fonts is not None else AVAILABLE_FONTS
    if "font" in trial:
        font = trial["font"]
        font_size = trial["font_size"]
        if font not in fonts:
            font = "DejaVu Sans Mono"
    else:
        font = "DejaVu Sans Mono"
        font_size = 21
    dpi = 96
    if trial.get("display_coords") is not None:
        screen_res = (trial["display_coords"][2], trial["display_coords"][3])
    else:
        screen_res = (1920, 1080)
    return font, font_size, dpi, screen_res


def get_font_and_font_size_from_trial(trial: dict[str, Any]) -> tuple[str, float]:
    font_face, font_size, _dpi, _screen_res = get_plot_props(trial, AVAILABLE_FONTS)
    if font_size is None and "font_size" in trial:
        font_size = trial["font_size"]
    elif font_size is None:
        font_size = set_font_from_chars_list(trial)
    return font_face, font_size


def add_default_font_and_character_props_to_state(
    trial: dict[str, Any],
) -> tuple[float, float, float, str, float, float]:
    chars_list = trial["chars_list"]
    chars_df = pd.DataFrame(chars_list)
    y_diffs = np.unique(np.diff(chars_df.char_y_center.unique()))
    y_diff = float(np.min(y_diffs)) if len(y_diffs) > 1 else float(y_diffs[0])
    y_diff = round(y_diff * 2) / 2
    x_txt_start = chars_list[0]["char_xmin"]
    y_txt_start = chars_list[0]["char_y_center"]
    font_face, font_size = get_font_and_font_size_from_trial(trial)
    return y_diff, x_txt_start, y_txt_start, font_face, font_size, y_diff


def add_boxes_to_ax(
    chars_list: list[dict[str, Any]],
    ax: plt.Axes,
    font_to_use: str = "DejaVu Sans Mono",
    fontsize: float = 21,
    prefix: str = "char",
    box_annotations: list[Any] | None = None,
    edgecolor: str = "grey",
    linewidth: float = 0.8,
) -> None:
    enum = chars_list if box_annotations is None else zip(chars_list, box_annotations, strict=False)
    for v in enum:
        if box_annotations is not None:
            v, annot_text = v
        x0, y0 = v[f"{prefix}_xmin"], v[f"{prefix}_ymin"]
        xdiff, ydiff = v[f"{prefix}_xmax"] - v[f"{prefix}_xmin"], v[f"{prefix}_ymax"] - v[f"{prefix}_ymin"]
        ax.add_patch(Rectangle((x0, y0), xdiff, ydiff, edgecolor=edgecolor, facecolor="none", lw=linewidth, alpha=0.4))
        if box_annotations is not None:
            ax.annotate(
                str(annot_text),
                (x0 + xdiff / 2, y0),
                horizontalalignment="center",
                verticalalignment="center",
                fontproperties=FontProperties(family=font_to_use, style="normal", size=fontsize / 1.5),
            )


def add_text_to_ax(
    chars_list: list[dict[str, Any]],
    ax: plt.Axes,
    font_to_use: str = "DejaVu Sans Mono",
    fontsize: float = 21,
    prefix: str = "char",
) -> None:
    font_props = FontProperties(family=font_to_use, style="normal", size=fontsize)
    for v in chars_list:
        ax.text(
            v[f"{prefix}_x_center"],
            v[f"{prefix}_y_center"],
            v[prefix],
            horizontalalignment="center",
            verticalalignment="center",
            fontproperties=font_props,
        )


def add_arrow_annotations(dffix: pd.DataFrame, y_col: str, ax: plt.Axes, color: str, size: Any) -> None:
    x = dffix.x.values[:-1]
    y = dffix.loc[:, y_col].values[:-1]
    dX = -(x[1:] - x[:-1])
    dY = -(y[1:] - y[:-1])
    xpos = x[1:]
    ypos = y[1:]
    use_size_idx = isinstance(size, Iterable)
    for fidx, (X, Y, dx, dy) in enumerate(zip(xpos, ypos, dX, dY, strict=False)):
        s = size[fidx] if use_size_idx else size
        ax.annotate(
            "",
            xytext=(X + 0.001 * dx, Y + 0.001 * dy),
            xy=(X, Y),
            arrowprops=dict(arrowstyle="fancy", color=color),
            size=s,
            alpha=0.3,
        )


def matplotlib_plot_df(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    algo_choice: str | list[str] | None,
    dffix_no_clean: pd.DataFrame | None = None,
    desired_dpi: int = 300,
    fix_to_plot: list[str] = (),
    stim_info_to_plot: list[str] = ("Characters", "Word boxes"),
    box_annotations: list[Any] | None = None,
    font: str | None = None,
    use_duration_arrow_sizes: bool = True,
) -> tuple[plt.Figure, int | float, int | float]:
    chars_df = pd.DataFrame(trial["chars_list"]) if "chars_list" in trial else None
    if chars_df is not None:
        _font_face, font_size = get_font_and_font_size_from_trial(trial)
        font_size = font_size * 0.65
    else:
        LOGGER.debug("No character or word information available to plot")

    if "display_coords" in trial and trial["display_coords"] is not None:
        desired_width_in_pixels = trial["display_coords"][2] + 1
        desired_height_in_pixels = trial["display_coords"][3] + 1
    else:
        desired_width_in_pixels = 1920
        desired_height_in_pixels = 1080

    fig = plt.figure(
        figsize=(desired_width_in_pixels / desired_dpi, desired_height_in_pixels / desired_dpi),
        dpi=desired_dpi,
    )
    ax = fig.add_subplot(1, 1, 1)
    fig.subplots_adjust(bottom=0, top=1, right=1, left=0)

    if font is None:
        font_to_use = trial["font"] if ("font" in trial and trial["font"] in AVAILABLE_FONTS) else "DejaVu Sans Mono"
    else:
        font_to_use = font
    font_size = trial["font_size"] if "font_size" in trial else 20

    if "Words" in stim_info_to_plot and "words_list" in trial:
        add_text_to_ax(trial["words_list"], ax, font_to_use, prefix="word", fontsize=font_size / 3.89)
    if "Word boxes" in stim_info_to_plot and "words_list" in trial:
        add_boxes_to_ax(
            trial["words_list"],
            ax,
            font_to_use,
            prefix="word",
            fontsize=font_size / 3.89,
            box_annotations=box_annotations,
            edgecolor="black",
            linewidth=0.9,
        )
    if "Characters" in stim_info_to_plot and "chars_list" in trial:
        add_text_to_ax(trial["chars_list"], ax, font_to_use, prefix="char", fontsize=font_size / 3.89)
    if "Character boxes" in stim_info_to_plot and "chars_list" in trial:
        add_boxes_to_ax(
            trial["chars_list"],
            ax,
            font_to_use,
            prefix="char",
            fontsize=font_size / 3.89,
            box_annotations=box_annotations,
        )

    if "Uncorrected Fixations" in fix_to_plot and dffix_no_clean is None:
        if use_duration_arrow_sizes and "duration" in dffix.columns:
            duration_scaled = dffix.duration - dffix.duration.min()
            duration_scaled = (((duration_scaled / duration_scaled.max()) - 0.5) * 3).values
            durations = sigmoid(duration_scaled) * 50 * 0.5
            ax.plot(dffix.x, dffix.y, label="Raw fixations", color="blue", alpha=0.5)
            add_arrow_annotations(dffix, "y", ax, "blue", durations[:-1])
        else:
            ax.plot(dffix.x, dffix.y, label="Remaining fixations", color="blue", alpha=0.5)
            add_arrow_annotations(dffix, "y", ax, "blue", 4)

    if dffix_no_clean is not None and "Uncorrected Fixations" in fix_to_plot:
        ax.plot(dffix_no_clean.x, dffix_no_clean.y, label="All fixations", color="k", alpha=0.5, lw=1)
        add_arrow_annotations(dffix_no_clean, "y", ax, "k", 4)
        scatter_specs = [
            ("was_discarded_due_blinks", 12, "Discarded due to blinks", 1.5, "orange"),
            ("was_discarded_due_to_long_duration", 18, "Overly long fixations", 0.8, "purple"),
            ("was_merged", 7, "Merged short fixations", 1.0, "red"),
            ("was_discarded_outside_text", 8, "Outside text fixations", 1.2, "blue"),
            ("was_discarded_short_fix", 9, "Discarded short fixations", 1.5, "green"),
        ]
        for col, size, label, lw, color in scatter_specs:
            if col in dffix_no_clean.columns and dffix_no_clean[col].any():
                sub = dffix_no_clean.loc[dffix_no_clean[col], :]
                ax.scatter(sub.x, sub.y, s=size, label=label, lw=lw, edgecolors=color, facecolors="none")

    if "Corrected Fixations" in fix_to_plot and algo_choice is not None:
        algo_choices = algo_choice if isinstance(algo_choice, list) else [algo_choice]
        for algo_idx, algo in enumerate(algo_choices):
            if f"y_{algo}" in dffix.columns:
                ax.plot(
                    dffix.x,
                    dffix.loc[:, f"y_{algo}"],
                    label=algo,
                    color=COLORS[algo_idx],
                    alpha=0.6,
                    linewidth=0.6,
                )
                add_arrow_annotations(dffix, f"y_{algo}", ax, COLORS[algo_idx], 6)

    ax.set_xlim((0, desired_width_in_pixels))
    ax.set_ylim((0, desired_height_in_pixels))
    ax.invert_yaxis()
    if "Corrected Fixations" in fix_to_plot or "Uncorrected Fixations" in fix_to_plot:
        ax.legend(prop={"size": 5})

    return fig, desired_width_in_pixels, desired_height_in_pixels


def plot_saccade_df(
    fix_df: pd.DataFrame,
    sac_df: pd.DataFrame,
    trial: dict[str, Any],
    show_numbers: bool = False,
    add_lines_to_fix_df: bool = False,
) -> plt.Figure:
    stim_only_fig, _, _ = matplotlib_plot_df(
        fix_df,
        trial,
        None,
        dffix_no_clean=None,
        desired_dpi=300,
        fix_to_plot=[],
        stim_info_to_plot=["Characters", "Word boxes"],
        box_annotations=None,
        font=None,
    )
    fig = stim_only_fig
    ax = fig.axes[0]

    xs, ys, xe, ye = sac_df["xs"].values, sac_df["ys"].values, sac_df["xe"].values, sac_df["ye"].values
    extent = np.sqrt((xs.min() - xe.max()) ** 2 + (ys.min() - ye.max()) ** 2)
    scale_factor = 0.0005 * extent
    for i in range(len(xs)):
        ax.arrow(
            xs[i],
            ys[i],
            xe[i] - xs[i],
            ye[i] - ys[i],
            color="k",
            alpha=0.7,
            length_includes_head=True,
            width=3 * scale_factor,
            head_width=15 * scale_factor,
            head_length=15 * scale_factor,
        )
    plotfunc = ax.plot if add_lines_to_fix_df else ax.scatter
    if "x" in fix_df.columns:
        plotfunc(fix_df["x"], fix_df["y"], marker=".")
    else:
        plotfunc(fix_df["xs"], fix_df["ys"], marker=".")

    if show_numbers:
        size = 8 * scale_factor
        for index, row in fix_df.iterrows():
            ax.annotate(index, xy=(row["x"], row["y"]), textcoords="offset points", ha="center", xytext=(1, -1), va="bottom", color="k", size=size)
        for index, row in sac_df.iterrows():
            ax.annotate(index, xy=(row["xs"], row["ys"]), textcoords="offset points", ha="center", xytext=(1, -1), va="top", color="r", size=size)
    return fig


def get_fig_ax(
    screen_res: tuple[int | float, int | float],
    dpi: int,
    words_df: pd.DataFrame,
    x_margin: float,
    y_margin: float,
    dffix: pd.DataFrame | None = None,
    prefix: str = "word",
) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(screen_res[0] / dpi, screen_res[1] / dpi), dpi=dpi)
    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    if dffix is not None:
        ax.set_ylim((dffix.y.min(), dffix.y.max()))
        ax.set_xlim((dffix.x.min(), dffix.x.max()))
    else:
        ax.set_ylim((words_df[f"{prefix}_y_center"].min() - y_margin, words_df[f"{prefix}_y_center"].max() + y_margin))
        ax.set_xlim((words_df[f"{prefix}_x_center"].min() - x_margin, words_df[f"{prefix}_x_center"].max() + x_margin))
    ax.invert_yaxis()
    fig.add_axes(ax)
    return fig, ax


def plot_text_boxes_fixations(
    fpath: str | Path,
    dpi: int,
    screen_res: tuple[int | float, int | float],
    set_font_size: bool,
    font_size: int,
    dffix: pd.DataFrame | None = None,
    trial: dict[str, Any] | None = None,
    *,
    temp_dir: Path | None = None,
) -> Image.Image:
    """Render 3-channel grayscale (text, char boxes, fixation scatter) image for DIST."""
    fpath = Path(fpath)
    prefix = "char"
    if dffix is None:
        dffix = pd.read_csv(fpath)
    if trial is None:
        json_fpath = str(fpath).replace("_fixations.csv", "_trial.json")
        with open(json_fpath, encoding="utf-8") as f:
            trial = json.load(f)

    words_df = pd.DataFrame(trial[f"{prefix}s_list"])
    x_right = words_df[f"{prefix}_xmin"]
    x_left = words_df[f"{prefix}_xmax"]
    y_top = words_df[f"{prefix}_ymax"]
    y_bottom = words_df[f"{prefix}_ymin"]

    if f"{prefix}_x_center" not in words_df.columns:
        words_df[f"{prefix}_x_center"] = (words_df[f"{prefix}_xmax"] - words_df[f"{prefix}_xmin"]) / 2 + words_df[f"{prefix}_xmin"]
        words_df[f"{prefix}_y_center"] = (words_df[f"{prefix}_ymax"] - words_df[f"{prefix}_ymin"]) / 2 + words_df[f"{prefix}_ymin"]

    x_margin = words_df[f"{prefix}_x_center"].mean() / 8
    y_margin = words_df[f"{prefix}_y_center"].mean() / 4
    times = dffix.corrected_start_time - dffix.corrected_start_time.min()
    times = times / times.max()
    times = np.linspace(0.25, 1, len(times))

    font = "monospace" if set_font_size else "DejaVu Sans Mono"
    if not set_font_size:
        font_size = trial["font_size"] * 27 // dpi
    font_props = FontProperties(family=font, style="normal", size=font_size)

    def _save_and_load_l(fig: plt.Figure, save_path: Path) -> Image.Image:
        fig.savefig(save_path)
        im = Image.open(save_path).convert("L")
        im.load()
        return im

    with tempfile.TemporaryDirectory(dir=str(temp_dir) if temp_dir else None) as tmp:
        tmp_dir = Path(tmp)

        fig, ax = get_fig_ax(screen_res, dpi, words_df, x_margin, y_margin, prefix=prefix)
        ax.scatter(words_df[f"{prefix}_x_center"], words_df[f"{prefix}_y_center"], s=1, facecolor="k", alpha=0.01)
        for idx in range(len(x_left)):
            ax.text(
                words_df[f"{prefix}_x_center"][idx],
                words_df[f"{prefix}_y_center"][idx],
                words_df[prefix][idx],
                horizontalalignment="center",
                verticalalignment="center",
                fontproperties=font_props,
            )
        words_grey_im = _save_and_load_l(fig, tmp_dir / f"{fpath.stem}_{prefix}s_grey.png")
        plt.close("all")

        fig, ax = get_fig_ax(screen_res, dpi, words_df, x_margin, y_margin, prefix=prefix)
        ax.scatter(words_df[f"{prefix}_x_center"], words_df[f"{prefix}_y_center"], s=1, facecolor="k", alpha=0.1)
        for idx in range(len(x_left)):
            xdiff = x_right[idx] - x_left[idx]
            ydiff = y_top[idx] - y_bottom[idx]
            rect = patches.Rectangle(
                (x_left[idx] - 1, y_bottom[idx] - 1), xdiff, ydiff, alpha=0.9, linewidth=1, edgecolor="k", facecolor="grey"
            )
            ax.add_patch(rect)
        word_boxes_grey_im = _save_and_load_l(fig, tmp_dir / f"{fpath.stem}_{prefix}_boxes_grey.png")
        plt.close("all")

        fig, ax = get_fig_ax(screen_res, dpi, words_df, x_margin, y_margin, prefix=prefix)
        ax.scatter(dffix.x, dffix.y, facecolor="k", alpha=times)
        fix_scatter_grey_im = _save_and_load_l(fig, tmp_dir / f"{fpath.stem}_fix_scatter_grey.png")
        plt.close("all")

    arr_combo = np.stack(
        [np.asarray(words_grey_im), np.asarray(word_boxes_grey_im), np.asarray(fix_scatter_grey_im)],
        axis=2,
    )
    im_combo = Image.fromarray(arr_combo)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    im_combo.save(fpath)
    return im_combo


def plotly_plot_with_image(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    algo_choice: str | list[str],
    saccade_df: pd.DataFrame | None = None,
    to_plot_list: list[str] = ("Uncorrected Fixations", "Corrected Fixations", "Word boxes"),
    lines_in_plot: str = "Uncorrected",
    scale_factor: float = 0.5,
    font: str = "DejaVu Sans Mono",
    box_annotations: list[Any] | None = None,
) -> go.Figure:
    mpl_fig, img_width, img_height = matplotlib_plot_df(
        dffix,
        trial,
        algo_choice,
        None,
        desired_dpi=300,
        fix_to_plot=[],
        stim_info_to_plot=list(to_plot_list),
        font=font,
        box_annotations=box_annotations,
    )
    buf = BytesIO()
    mpl_fig.savefig(buf, format="png")
    plt.close(mpl_fig)
    buf.seek(0)

    uncorrected_plot_mode = "markers+lines+text" if lines_in_plot in ("Uncorrected", "Both") else "markers+text"
    corrected_plot_mode = "markers+lines+text" if lines_in_plot == "Corrected" else "markers+text"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, img_width * scale_factor],
            y=[img_height * scale_factor, 0],
            mode="markers",
            marker_opacity=0,
            name="scale_helper",
        )
    )
    fig.update_xaxes(visible=False, range=[0, img_width * scale_factor])
    fig.update_yaxes(visible=False, range=[img_height * scale_factor, 0], scaleanchor="x")

    if any(k in to_plot_list for k in ("Words", "Word boxes", "Character boxes", "Characters")):
        imsource = Image.open(buf)
        imsource.load()
        fig.add_layout_image(
            dict(
                x=0,
                sizex=img_width * scale_factor,
                y=0,
                sizey=img_height * scale_factor,
                xref="x",
                yref="y",
                opacity=1.0,
                layer="below",
                sizing="stretch",
                source=imsource,
            )
        )

    duration_scaled = dffix.duration - dffix.duration.min()
    duration_scaled = ((duration_scaled / duration_scaled.max()) - 0.5) * 3
    duration = sigmoid(duration_scaled) * 50 * scale_factor

    if "Uncorrected Fixations" in to_plot_list:
        fig.add_trace(
            go.Scatter(
                x=dffix.x * scale_factor,
                y=dffix.y * scale_factor,
                mode=uncorrected_plot_mode,
                name="Raw fixations",
                marker=dict(color=COLORS[-1], symbol="arrow", size=duration.values, angleref="previous"),
                line=dict(color=COLORS[-1], width=2 * scale_factor),
                text=np.arange(dffix.shape[0]),
                textposition="top right",
                textfont=dict(family="sans serif", size=23 * scale_factor, color=COLORS[-1]),
                hovertext=[f"x:{x}, y:{y}, n:{num}" for x, y, num in zip(dffix.x, dffix.y, range(dffix.shape[0]), strict=False)],
                opacity=0.9,
            )
        )

    if "Corrected Fixations" in to_plot_list:
        algo_choices = algo_choice if isinstance(algo_choice, list) else [algo_choice]
        for algo_idx, algo in enumerate(algo_choices):
            if f"y_{algo}" in dffix.columns:
                fig.add_trace(
                    go.Scatter(
                        x=dffix.x * scale_factor,
                        y=dffix.loc[:, f"y_{algo}"] * scale_factor,
                        mode=corrected_plot_mode,
                        name=algo,
                        marker=dict(color=COLORS[algo_idx], symbol="arrow", size=duration.values, angleref="previous"),
                        line=dict(color=COLORS[algo_idx], width=1.5 * scale_factor),
                        text=np.arange(dffix.shape[0]),
                        textposition="top center",
                        textfont=dict(family="sans serif", size=22 * scale_factor, color=COLORS[algo_idx]),
                        hovertext=[
                            f"x:{x}, y:{y}, n:{num}"
                            for x, y, num in zip(dffix.x, dffix[f"y_{algo}"], range(dffix.shape[0]), strict=False)
                        ],
                        opacity=0.9,
                    )
                )

    if "Saccades" in to_plot_list and saccade_df is not None:
        dur_s = saccade_df.duration - saccade_df.duration.min()
        dur_s = sigmoid(((dur_s / dur_s.max()) - 0.5) * 3) * 65 * scale_factor
        starts = [tuple(row * scale_factor) for row in saccade_df.loc[:, ["xs", "ys"]].values]
        ends = [tuple(row * scale_factor) for row in saccade_df.loc[:, ["xe", "ye"]].values]
        for sidx, (start, end) in enumerate(zip(starts, ends, strict=False)):
            fig.add_trace(
                go.Scatter(
                    x=[start[0], end[0]],
                    y=[start[1], end[1]],
                    mode="markers+lines+text",
                    line=dict(color=COLORS[-1], width=1.5 * scale_factor, dash="dash"),
                    showlegend=(sidx == 0),
                    legendgroup="1",
                    name="Saccades",
                    text=sidx,
                    textposition="top center",
                    textfont=dict(family="sans serif", size=22 * scale_factor, color=COLORS[-1]),
                    marker=dict(color=COLORS[-1], symbol="arrow", size=dur_s.values, angleref="previous"),
                )
            )

    fig.update_layout(
        plot_bgcolor=None,
        width=img_width * scale_factor,
        height=img_height * scale_factor,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="right", x=0.8),
    )
    for trace in fig["data"]:
        if trace["name"] == "scale_helper":
            trace["showlegend"] = False
    return fig


def plot_fix_measure(
    dffix: pd.DataFrame,
    plot_choices: list[str],
    x_axis_selection: str,
    margin: dict[str, int] = None,
    label_start: str = "Fixation",
) -> go.Figure:
    if margin is None:
        margin = dict(t=40, l=10, r=10, b=1)
    y_label = f"{label_start} Feature"
    if x_axis_selection == "Index":
        x_label = f"{label_start} Number"
        x_nums = np.arange(dffix.shape[0])
    else:
        x_label = f"{label_start} Start Time"
        x_nums = dffix["start_time"]

    layout = dict(
        plot_bgcolor="white",
        autosize=True,
        margin=margin,
        xaxis=dict(title=x_label, linecolor="black", range=[x_nums.min() - 1, x_nums.max() + 1], showgrid=False, mirror="all", showline=True),
        yaxis=dict(title=y_label, side="left", linecolor="black", showgrid=False, mirror="all", showline=True),
        legend=dict(orientation="v", yanchor="middle", y=0.95, xanchor="left", x=1.05),
    )
    fig = go.Figure(layout=layout)
    for pidx, plot_choice in enumerate(plot_choices):
        fig.add_trace(
            go.Scatter(
                x=x_nums,
                y=dffix.loc[:, plot_choice],
                mode="markers",
                name=plot_choice,
                marker_color=COLORS[pidx],
                marker_size=3,
                showlegend=True,
            )
        )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="black")
    return fig


def plot_y_corr(
    dffix: pd.DataFrame,
    algo_choice: str | list[str],
    margin: dict[str, int] = None,
) -> go.Figure:
    if margin is None:
        margin = dict(t=40, l=10, r=10, b=1)
    num_datapoints = len(dffix.x)
    layout = dict(
        plot_bgcolor="white",
        autosize=True,
        margin=margin,
        xaxis=dict(title="Fixation Index", linecolor="black", range=[-1, num_datapoints + 1], showgrid=False, mirror="all", showline=True),
        yaxis=dict(title="y correction", side="left", linecolor="black", showgrid=False, mirror="all", showline=True),
        legend=dict(orientation="v", yanchor="middle", y=0.95, xanchor="left", x=1.05),
    )
    if isinstance(dffix, dict):
        dffix = dffix["value"]
    algo_string = algo_choice[0] if isinstance(algo_choice, list) else algo_choice
    if f"y_{algo_string}_correction" not in dffix.columns:
        return go.Figure(layout=layout)

    fig = go.Figure(layout=layout)
    algo_choices = algo_choice if isinstance(algo_choice, list) else [algo_choice]
    for algo_idx, algo in enumerate(algo_choices):
        fig.add_trace(
            go.Scatter(
                x=np.arange(num_datapoints),
                y=dffix.loc[:, f"y_{algo}_correction"],
                mode="markers",
                name=f"{algo} y correction",
                marker_color=COLORS[algo_idx],
                marker_size=3,
                showlegend=True,
            )
        )
    fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="black")
    return fig
