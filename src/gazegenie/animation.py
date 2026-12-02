"""Headless real-time trial animation and per-step rendering (no Streamlit dependencies)."""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cairo
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from PIL import Image

from gazegenie.constants import ALGO_CHOICES
from gazegenie.io.asc import close_gaps_in_words_list
from gazegenie.plotting import matplotlib_plot_df

LOGGER = logging.getLogger(__name__)

# Browsers and viewers clamp GIF frame delays < 20ms up to 100ms, breaking real-time speed.
MIN_FRAME_DURATION_MS = 20


@dataclass
class TrialCanvas:
    """Pre-rendered static stimulus + HUD background buffer for fast per-step drawing."""

    bg_bgra: np.ndarray
    scale: float
    stim_width: int
    stim_height: int
    hud_height: int
    total_width: int
    total_height: int


def render_stimulus_canvas(
    trial: dict[str, Any],
    *,
    target_width: int = 1280,
    hud_height: int | None = None,
    stim_info_to_plot: tuple[str, ...] | list[str] = ("Characters", "Word boxes"),
    font: str | None = None,
) -> TrialCanvas:
    """Render the static stimulus text/boxes once into a reusable BGRA Cairo canvas."""
    mpl_fig, orig_w, orig_h = matplotlib_plot_df(
        pd.DataFrame(),
        trial,
        None,
        dffix_no_clean=None,
        desired_dpi=300,
        fix_to_plot=[],
        stim_info_to_plot=list(stim_info_to_plot),
        font=font,
    )
    buf = BytesIO()
    mpl_fig.savefig(buf, format="png", dpi=300)
    plt.close(mpl_fig)
    buf.seek(0)

    stim_img = Image.open(buf).convert("RGBA")
    stim_img.load()

    scale = float(target_width) / float(orig_w)
    stim_w = int(round(float(orig_w) * scale))
    stim_h = int(round(float(orig_h) * scale))
    if stim_img.size != (stim_w, stim_h):
        stim_img = stim_img.resize((stim_w, stim_h), Image.Resampling.LANCZOS)

    hud_h = int(hud_height) if hud_height is not None else max(52, int(round(stim_w * 0.05)))
    total_h = stim_h + hud_h

    canvas_img = Image.new("RGBA", (stim_w, total_h), (255, 255, 255, 255))
    # Opaque dark-slate HUD background at the top
    hud_patch = Image.new("RGBA", (stim_w, hud_h), (28, 34, 46, 255))
    canvas_img.paste(hud_patch, (0, 0))
    canvas_img.paste(stim_img, (0, hud_h))

    rgba = np.asarray(canvas_img, dtype=np.uint8)
    # Cairo FORMAT_ARGB32 on little-endian stores pixels as BGRA
    bg_bgra = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]])

    return TrialCanvas(
        bg_bgra=bg_bgra,
        scale=scale,
        stim_width=stim_w,
        stim_height=stim_h,
        hud_height=hud_h,
        total_width=stim_w,
        total_height=total_h,
    )


def extract_fixation_timings(dffix: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return monotonic (starts_ms, ends_ms, durations_ms) normalized so ``starts_ms[0] == 0.0``."""
    n = len(dffix)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    starts: np.ndarray | None = None
    ends: np.ndarray | None = None

    for s_col, e_col in (
        ("corrected_start_time", "corrected_end_time"),
        ("start_time", "end_time"),
        ("start_uncorrected", "stop_uncorrected"),
    ):
        if s_col in dffix.columns and e_col in dffix.columns:
            s_vals = pd.to_numeric(dffix[s_col], errors="coerce").to_numpy(dtype=np.float64)
            e_vals = pd.to_numeric(dffix[e_col], errors="coerce").to_numpy(dtype=np.float64)
            if not (np.isnan(s_vals).any() or np.isnan(e_vals).any()):
                starts = s_vals
                ends = e_vals
                break

    if starts is None or ends is None:
        if "duration" in dffix.columns:
            d_vals = pd.to_numeric(dffix["duration"], errors="coerce").to_numpy(dtype=np.float64)
            if np.isnan(d_vals).any():
                d_vals = np.where(np.isnan(d_vals), 250.0, d_vals)
        else:
            d_vals = np.full(n, 250.0, dtype=np.float64)
        d_vals = np.maximum(d_vals, 1.0)
        starts = np.zeros(n, dtype=np.float64)
        ends = np.zeros(n, dtype=np.float64)
        t = 0.0
        for i in range(n):
            starts[i] = t
            ends[i] = t + d_vals[i]
            t = ends[i] + 30.0
    else:
        t0 = float(starts[0])
        starts = starts - t0
        ends = ends - t0

    for i in range(1, n):
        if starts[i] < starts[i - 1]:
            shift = starts[i - 1] - starts[i]
            starts[i] = starts[i - 1]
            ends[i] = ends[i] + shift

    ends = np.maximum(ends, starts + 1.0)
    durations = ends - starts
    return starts, ends, durations


def _duration_radii_px(dffix: pd.DataFrame, scale: float) -> np.ndarray:
    n = len(dffix)
    if n == 0:
        return np.array([], dtype=np.float64)
    if "duration" in dffix.columns:
        d = pd.to_numeric(dffix["duration"], errors="coerce").fillna(250.0).to_numpy(dtype=np.float64)
    else:
        d = np.full(n, 250.0, dtype=np.float64)
    # Smoothly map 80..600 ms -> 5..14 px (scaled gently with canvas width)
    norm = np.clip((d - 80.0) / 520.0, 0.0, 1.0)
    base_scale = max(0.75, min(1.5, scale * 1.5))
    return (5.0 + 9.0 * np.sqrt(norm)) * base_scale


def _draw_arrowhead(
    ctx: cairo.Context,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    size: float = 7.0,
) -> None:
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip_x, tip_y = x1, y1
    left_x = tip_x - size * ux + 0.45 * size * px
    left_y = tip_y - size * uy + 0.45 * size * py
    right_x = tip_x - size * ux - 0.45 * size * px
    right_y = tip_y - size * uy - 0.45 * size * py
    ctx.move_to(tip_x, tip_y)
    ctx.line_to(left_x, left_y)
    ctx.line_to(right_x, right_y)
    ctx.close_path()
    ctx.fill()


def render_fixation_step(
    canvas: TrialCanvas,
    dffix: pd.DataFrame,
    algo_choice: str,
    step_idx: int,
    *,
    active: bool = True,
    current_time_ms: float | None = None,
    total_duration_ms: float | None = None,
    trail_length: int | None = None,
    speed: float = 1.0,
    subject: str | None = None,
    trial_id: str | None = None,
    status_label: str | None = None,
) -> Image.Image:
    """Render a single fixation step (or overview/saccade frame) onto ``canvas``."""
    n = len(dffix)
    if not (0 <= step_idx < n):
        raise IndexError(f"step_idx {step_idx} out of range for {n} fixations.")
    y_col = f"y_{algo_choice}"
    if y_col not in dffix.columns:
        raise KeyError(f"Column '{y_col}' not found in fixation dataframe.")

    buf = canvas.bg_bgra.copy()
    surface = cairo.ImageSurface.create_for_data(
        buf,
        cairo.FORMAT_ARGB32,
        canvas.total_width,
        canvas.total_height,
    )
    ctx = cairo.Context(surface)

    px = dffix["x"].to_numpy(dtype=np.float64) * canvas.scale
    py_orig = dffix["y"].to_numpy(dtype=np.float64) * canvas.scale + canvas.hud_height
    py_corr = dffix[y_col].to_numpy(dtype=np.float64) * canvas.scale + canvas.hud_height
    radii = _duration_radii_px(dffix, canvas.scale)
    starts, ends, durations = extract_fixation_timings(dffix)

    # Colors (RGB 0..1)
    orig_rgb = (0.12, 0.39, 0.86)
    corr_rgb = (0.86, 0.22, 0.14)
    trail_shift_rgb = (0.45, 0.45, 0.50)
    active_shift_rgb = (0.92, 0.52, 0.0)

    is_complete = status_label == "Complete"
    start_idx = 0 if (trail_length is None or is_complete) else max(0, step_idx - trail_length + 1)
    last_trail_idx = n - 1 if is_complete else (step_idx - 1 if active else step_idx)

    # 1. Past scanpath lines
    if last_trail_idx > start_idx:
        span = max(1, last_trail_idx - start_idx)
        for i in range(start_idx, last_trail_idx):
            alpha = 0.32 if is_complete else (0.18 + 0.37 * ((i - start_idx) / span))
            ctx.set_line_width(1.6)
            ctx.set_source_rgba(*orig_rgb, alpha)
            ctx.move_to(px[i], py_orig[i])
            ctx.line_to(px[i + 1], py_orig[i + 1])
            ctx.stroke()

            ctx.set_source_rgba(*corr_rgb, alpha)
            ctx.move_to(px[i], py_corr[i])
            ctx.line_to(px[i + 1], py_corr[i + 1])
            ctx.stroke()

    # 2. Past vertical shift connectors & circles
    for i in range(start_idx, last_trail_idx + 1):
        if abs(py_corr[i] - py_orig[i]) > 1.0:
            ctx.save()
            ctx.set_dash([3.0, 3.0])
            ctx.set_line_width(1.1)
            ctx.set_source_rgba(*trail_shift_rgb, 0.40)
            ctx.move_to(px[i], py_orig[i])
            ctx.line_to(px[i], py_corr[i])
            ctx.stroke()
            ctx.restore()

        r_past = max(3.5, radii[i] * 0.72)
        alpha_pt = 0.50 if is_complete else 0.42
        ctx.set_source_rgba(*orig_rgb, alpha_pt)
        ctx.arc(px[i], py_orig[i], r_past, 0, 2 * math.pi)
        ctx.fill()

        ctx.set_source_rgba(*corr_rgb, alpha_pt)
        ctx.arc(px[i], py_corr[i], r_past, 0, 2 * math.pi)
        ctx.fill()

    # 3. Active fixation highlight
    if active and not is_complete:
        if step_idx > start_idx:
            # Incoming saccade lines + arrowheads
            ctx.set_line_width(2.2)
            ctx.set_source_rgba(*orig_rgb, 0.85)
            ctx.move_to(px[step_idx - 1], py_orig[step_idx - 1])
            ctx.line_to(px[step_idx], py_orig[step_idx])
            ctx.stroke()
            _draw_arrowhead(ctx, px[step_idx - 1], py_orig[step_idx - 1], px[step_idx], py_orig[step_idx], size=8.0)

            ctx.set_source_rgba(*corr_rgb, 0.85)
            ctx.move_to(px[step_idx - 1], py_corr[step_idx - 1])
            ctx.line_to(px[step_idx], py_corr[step_idx])
            ctx.stroke()
            _draw_arrowhead(ctx, px[step_idx - 1], py_corr[step_idx - 1], px[step_idx], py_corr[step_idx], size=8.0)

        # Bold amber shift vector
        if abs(py_corr[step_idx] - py_orig[step_idx]) > 1.0:
            ctx.save()
            ctx.set_dash([5.0, 3.0])
            ctx.set_line_width(2.2)
            ctx.set_source_rgba(*active_shift_rgb, 0.95)
            ctx.move_to(px[step_idx], py_orig[step_idx])
            ctx.line_to(px[step_idx], py_corr[step_idx])
            ctx.stroke()
            ctx.restore()
            ctx.set_source_rgba(*active_shift_rgb, 0.95)
            _draw_arrowhead(ctx, px[step_idx], py_orig[step_idx], px[step_idx], py_corr[step_idx], size=8.0)

        # Prominent original & corrected circles with crisp halos
        r_cur = radii[step_idx]
        for py_val, rgb in ((py_orig[step_idx], orig_rgb), (py_corr[step_idx], corr_rgb)):
            ctx.set_source_rgba(1.0, 1.0, 1.0, 0.92)
            ctx.arc(px[step_idx], py_val, r_cur + 2.5, 0, 2 * math.pi)
            ctx.fill()

            ctx.set_source_rgba(*rgb, 0.92)
            ctx.arc(px[step_idx], py_val, r_cur, 0, 2 * math.pi)
            ctx.fill()

            ctx.set_line_width(1.5)
            ctx.set_source_rgba(1.0, 1.0, 1.0, 0.95)
            ctx.arc(px[step_idx], py_val, r_cur, 0, 2 * math.pi)
            ctx.stroke()

            # Fixation index label
            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(max(10.0, r_cur * 0.95))
            label = str(step_idx + 1)
            ext = ctx.text_extents(label)
            ctx.set_source_rgba(1.0, 1.0, 1.0, 1.0)
            ctx.move_to(px[step_idx] - ext.width / 2 - ext.x_bearing, py_val - ext.height / 2 - ext.y_bearing)
            ctx.show_text(label)

    # 4. HUD bar
    hud_h = canvas.hud_height
    w = canvas.total_width
    bar_h = 7.0
    cur_t = float(current_time_ms) if current_time_ms is not None else float(starts[step_idx])
    tot_t = float(total_duration_ms) if total_duration_ms is not None else float(ends[-1])
    tot_t = max(tot_t, 1.0)
    dy_eyelink = float(dffix[y_col].iloc[step_idx] - dffix["y"].iloc[step_idx])

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    font_sz = max(12.0, min(16.0, hud_h * 0.27))
    ctx.set_font_size(font_sz)

    subj_str = subject or "Subject"
    tid_str = trial_id or "Trial"
    left_title = f"{subj_str}  |  {tid_str}  |  {algo_choice}"
    ctx.set_source_rgba(0.95, 0.97, 1.0, 1.0)
    ctx.move_to(14.0, hud_h * 0.38)
    ctx.show_text(left_title)

    right_parts = [
        f"Fix {step_idx + 1}/{n}",
        f"{durations[step_idx]:.0f} ms",
        f"t = {cur_t / 1000.0:.2f} / {tot_t / 1000.0:.2f} s",
        f"dy = {dy_eyelink:+.1f} px",
    ]
    if abs(speed - 1.0) > 1e-3:
        right_parts.append(f"{speed:g}x")
    if status_label:
        right_parts.append(f"[{status_label}]")
    right_text = "  |  ".join(right_parts)
    r_ext = ctx.text_extents(right_text)
    ctx.set_source_rgba(0.88, 0.93, 1.0, 1.0)
    ctx.move_to(max(14.0, w - r_ext.width - 16.0), hud_h * 0.38)
    ctx.show_text(right_text)

    # Compact legend on second row
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    leg_sz = max(10.5, font_sz * 0.80)
    ctx.set_font_size(leg_sz)
    leg_y = hud_h * 0.72
    lx = 16.0
    for rgb, text in (
        (orig_rgb, "Original"),
        (corr_rgb, "Corrected"),
        (active_shift_rgb, "Vertical shift"),
    ):
        ctx.set_source_rgba(*rgb, 1.0)
        ctx.arc(lx, leg_y - 4.0, 4.5, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgba(0.82, 0.86, 0.92, 1.0)
        ctx.move_to(lx + 9.0, leg_y)
        ctx.show_text(text)
        lx += 16.0 + ctx.text_extents(text).width + 14.0

    ctx.set_source_rgba(0.68, 0.74, 0.82, 1.0)
    ctx.move_to(lx, leg_y)
    ctx.show_text("Circle size = fixation duration")

    # Timeline progress bar at bottom of HUD
    bar_y = hud_h - bar_h
    ctx.set_source_rgba(0.18, 0.22, 0.30, 1.0)
    ctx.rectangle(0.0, bar_y, float(w), bar_h)
    ctx.fill()

    frac = max(0.0, min(1.0, cur_t / tot_t))
    ctx.set_source_rgba(0.28, 0.62, 0.96, 1.0)
    ctx.rectangle(0.0, bar_y, float(w) * frac, bar_h)
    ctx.fill()

    # Fixation start ticks
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.35)
    ctx.set_line_width(1.0)
    for st_ms in starts:
        tx = (float(st_ms) / tot_t) * float(w)
        ctx.move_to(tx, bar_y)
        ctx.line_to(tx, hud_h)
        ctx.stroke()

    surface.flush()
    rgb_arr = buf[:, :, [2, 1, 0]].copy()
    return Image.fromarray(rgb_arr, mode="RGB")


def build_trial_animation_frames(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    algo_choice: str,
    *,
    speed: float = 1.0,
    target_width: int = 1280,
    trail_length: int | None = None,
    show_gaps: bool = True,
    end_pause_ms: int = 1500,
    stim_info_to_plot: tuple[str, ...] | list[str] = ("Characters", "Word boxes"),
    font: str | None = None,
) -> tuple[list[Image.Image], list[int]]:
    """Build real-time animation frames and per-frame durations (ms) for a single trial."""
    if dffix.empty:
        raise ValueError("Cannot animate an empty fixation dataframe.")
    if speed <= 0:
        raise ValueError("Animation speed must be positive.")

    canvas = render_stimulus_canvas(
        trial,
        target_width=target_width,
        stim_info_to_plot=stim_info_to_plot,
        font=font,
    )
    starts, ends, durations = extract_fixation_timings(dffix)
    total_dur_ms = float(ends[-1])
    n = len(dffix)
    subject = str(trial.get("subject") or (Path(trial["filename"]).stem if trial.get("filename") else "Subject"))
    trial_id = str(trial.get("trial_id") or "Trial")

    frames: list[Image.Image] = []
    frame_durations: list[int] = []

    for i in range(n):
        fix_ms = float(durations[i]) / speed
        gap_ms = max(0.0, float(starts[i + 1] - ends[i])) / speed if i < n - 1 else 0.0

        if show_gaps and i < n - 1 and gap_ms >= MIN_FRAME_DURATION_MS:
            frames.append(
                render_fixation_step(
                    canvas,
                    dffix,
                    algo_choice,
                    i,
                    active=True,
                    current_time_ms=float(starts[i]),
                    total_duration_ms=total_dur_ms,
                    trail_length=trail_length,
                    speed=speed,
                    subject=subject,
                    trial_id=trial_id,
                )
            )
            frame_durations.append(max(MIN_FRAME_DURATION_MS, int(round(fix_ms))))

            frames.append(
                render_fixation_step(
                    canvas,
                    dffix,
                    algo_choice,
                    i,
                    active=False,
                    current_time_ms=float(ends[i]),
                    total_duration_ms=total_dur_ms,
                    trail_length=trail_length,
                    speed=speed,
                    subject=subject,
                    trial_id=trial_id,
                    status_label="Saccade",
                )
            )
            frame_durations.append(int(round(gap_ms)))
        else:
            hold_ms = fix_ms + (gap_ms if i < n - 1 else 0.0)
            frames.append(
                render_fixation_step(
                    canvas,
                    dffix,
                    algo_choice,
                    i,
                    active=True,
                    current_time_ms=float(starts[i]),
                    total_duration_ms=total_dur_ms,
                    trail_length=trail_length,
                    speed=speed,
                    subject=subject,
                    trial_id=trial_id,
                )
            )
            frame_durations.append(max(MIN_FRAME_DURATION_MS, int(round(hold_ms))))

    if end_pause_ms > 0:
        frames.append(
            render_fixation_step(
                canvas,
                dffix,
                algo_choice,
                n - 1,
                active=False,
                current_time_ms=total_dur_ms,
                total_duration_ms=total_dur_ms,
                trail_length=None,
                speed=speed,
                subject=subject,
                trial_id=trial_id,
                status_label="Complete",
            )
        )
        frame_durations.append(max(MIN_FRAME_DURATION_MS, int(round(end_pause_ms))))

    return frames, frame_durations


def save_trial_animation(
    dffix: pd.DataFrame,
    trial: dict[str, Any],
    algo_choice: str,
    output_path: str | Path,
    *,
    fmt: str | None = None,
    speed: float = 1.0,
    target_width: int = 1280,
    trail_length: int | None = None,
    show_gaps: bool = True,
    end_pause_ms: int = 1500,
    stim_info_to_plot: tuple[str, ...] | list[str] = ("Characters", "Word boxes"),
    font: str | None = None,
) -> Path:
    """Render and save a real-time animated GIF or APNG for ``dffix``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    resolved_fmt = fmt.lower() if fmt else ("apng" if out.suffix.lower() in (".png", ".apng") else "gif")
    if resolved_fmt not in ("gif", "apng"):
        raise ValueError(f"Unsupported animation format '{resolved_fmt}'. Expected 'gif' or 'apng'.")

    frames, durations = build_trial_animation_frames(
        dffix,
        trial,
        algo_choice,
        speed=speed,
        target_width=target_width,
        trail_length=trail_length,
        show_gaps=show_gaps,
        end_pause_ms=end_pause_ms,
        stim_info_to_plot=stim_info_to_plot,
        font=font,
    )

    if resolved_fmt == "apng":
        frames[0].save(
            out,
            format="PNG",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return out

    # Shared 256-color palette across all frames to prevent background flicker/shimmer
    mid_frame = frames[len(frames) // 2]
    last_frame = frames[-1]
    w, h = mid_frame.size
    palette_sample = Image.new("RGB", (w, h * 2))
    palette_sample.paste(mid_frame, (0, 0))
    palette_sample.paste(last_frame, (0, h))
    palette_img = palette_sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    qframes = [f.quantize(palette=palette_img, dither=Image.Dither.NONE) for f in frames]
    qframes[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=qframes[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out


def reconstruct_trial_from_results(
    subject: str,
    trial_id: str,
    trial_chars_df: pd.DataFrame,
    meta_entry: dict[str, Any] | None = None,
    *,
    close_gap_between_words: bool = True,
) -> dict[str, Any]:
    """Reconstruct a minimal ``trial`` dict from ``chars.csv`` + optional ``metadata.json``."""
    chars_df = trial_chars_df.sort_values("index").reset_index(drop=True) if "index" in trial_chars_df.columns else trial_chars_df.reset_index(drop=True)
    chars_list = chars_df.to_dict(orient="records")

    words_list: list[dict[str, Any]] = []
    if "in_word_number" in chars_df.columns and "in_word" in chars_df.columns:
        for w_num, w_df in chars_df.groupby("in_word_number", sort=True):
            if pd.isna(w_num) or int(w_num) < 0:
                continue
            w_xmin = float(w_df["char_xmin"].min())
            w_xmax = float(w_df["char_xmax"].max())
            w_ymin = float(w_df["char_ymin"].min())
            w_ymax = float(w_df["char_ymax"].max())
            words_list.append(
                {
                    "word_number": int(w_num),
                    "word": str(w_df["in_word"].iloc[0]),
                    "word_xmin": w_xmin,
                    "word_xmax": w_xmax,
                    "word_ymin": w_ymin,
                    "word_ymax": w_ymax,
                    "word_x_center": (w_xmin + w_xmax) / 2.0,
                    "word_y_center": (w_ymin + w_ymax) / 2.0,
                    "assigned_line": int(w_df["assigned_line"].iloc[0]) if "assigned_line" in w_df.columns else 0,
                }
            )
        if close_gap_between_words and words_list:
            words_list = close_gaps_in_words_list(words_list)

    trial: dict[str, Any] = {
        "subject": subject,
        "trial_id": trial_id,
        "chars_list": chars_list,
        "words_list": words_list,
    }
    if meta_entry:
        for key in ("display_coords", "font", "font_size"):
            if key in meta_entry and meta_entry[key] is not None:
                trial[key] = meta_entry[key]
    return trial


def _animate_task(task: tuple[Any, ...]) -> Path:
    (
        dffix,
        trial,
        algo,
        out_path,
        fmt,
        speed,
        target_width,
        trail_length,
        show_gaps,
        end_pause_ms,
    ) = task
    return save_trial_animation(
        dffix,
        trial,
        algo,
        out_path,
        fmt=fmt,
        speed=speed,
        target_width=target_width,
        trail_length=trail_length,
        show_gaps=show_gaps,
        end_pause_ms=end_pause_ms,
    )


def animate_from_results_dir(
    results_dir: str | Path,
    *,
    algorithms: list[str] | None = None,
    trial_filter: set[str] | None = None,
    subject_filter: set[str] | None = None,
    output_dir: str | Path | None = None,
    fmt: str = "gif",
    speed: float = 1.0,
    target_width: int = 1280,
    trail_length: int | None = None,
    show_gaps: bool = True,
    end_pause_ms: int = 1500,
    workers: int = 1,
) -> list[Path]:
    """Generate animations for trials in an existing GazeGenie results directory."""
    res_dir = Path(results_dir)
    fix_path = res_dir / "fixations.csv"
    chars_path = res_dir / "chars.csv"
    if not fix_path.exists():
        raise FileNotFoundError(f"Missing fixations.csv in {res_dir}")
    if not chars_path.exists():
        raise FileNotFoundError(f"Missing chars.csv in {res_dir}")

    fix_df = pd.read_csv(fix_path)
    chars_df = pd.read_csv(chars_path)

    meta: dict[str, Any] = {}
    meta_path = res_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    cfg_data: dict[str, Any] = {}
    cfg_path = res_dir / "config.json"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            cfg_data = json.load(f)

    if algorithms:
        resolved_algos = [a for a in algorithms if f"y_{a}" in fix_df.columns]
    elif cfg_data.get("plot_algorithms"):
        resolved_algos = [a for a in cfg_data["plot_algorithms"] if f"y_{a}" in fix_df.columns]
    else:
        resolved_algos = [a for a in ALGO_CHOICES if f"y_{a}" in fix_df.columns]

    if not resolved_algos:
        raise ValueError("No matching y_<algorithm> columns found in fixations.csv.")

    out_dir = Path(output_dir) if output_dir is not None else (res_dir / "plots" / "animations")
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "png" if fmt.lower() in ("apng", "png") else "gif"
    close_words = bool(cfg_data.get("close_gap_between_words", True))

    tasks: list[tuple[Any, ...]] = []
    for (subj, tid), trial_fix in fix_df.groupby(["subject", "trial_id"], sort=False):
        subj_s, tid_s = str(subj), str(tid)
        if subject_filter is not None and subj_s not in subject_filter:
            continue
        if trial_filter is not None and tid_s not in trial_filter:
            continue

        t_chars = chars_df[(chars_df["subject"].astype(str) == subj_s) & (chars_df["trial_id"].astype(str) == tid_s)]
        if t_chars.empty:
            LOGGER.warning("Skipping %s / %s: no rows in chars.csv", subj_s, tid_s)
            continue

        meta_entry = meta.get(subj_s, {}).get(tid_s) if isinstance(meta.get(subj_s), dict) else None
        trial = reconstruct_trial_from_results(
            subj_s, tid_s, t_chars, meta_entry=meta_entry, close_gap_between_words=close_words
        )
        t_fix = trial_fix.reset_index(drop=True)

        for algo in resolved_algos:
            if t_fix[f"y_{algo}"].isna().all():
                continue
            out_path = out_dir / f"{subj_s}_{tid_s}_corr_{algo}_anim.{ext}"
            tasks.append(
                (t_fix, trial, algo, out_path, fmt, speed, target_width, trail_length, show_gaps, end_pause_ms)
            )

    if not tasks:
        return []

    if workers > 1 and len(tasks) > 1:
        with multiprocessing.Pool(processes=min(workers, len(tasks))) as pool:
            return pool.map(_animate_task, tasks)
    return [_animate_task(t) for t in tasks]
