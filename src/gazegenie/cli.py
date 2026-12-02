"""Command-line interface for GazeGenie (``gazegenie``)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from gazegenie.animation import animate_from_results_dir
from gazegenie.config import PipelineConfig
from gazegenie.pipeline import inspect_input, run_asc_pipeline, run_csv_pipeline
from gazegenie.serialization import make_json_serializable


def _detect_input_mode(inputs: list[str]) -> str:
    asc_exts = {".asc", ".zip", ".tar"}
    csv_exts = {".csv", ".txt", ".dat"}
    modes: set[str] = set()
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            if any(p.glob("*.asc")):
                modes.add("asc")
            if any(p.glob(f"*{ext}") for ext in csv_exts):
                modes.add("csv")
        else:
            ext = p.suffix.lower()
            if ext in asc_exts:
                modes.add("asc")
            elif ext in csv_exts:
                modes.add("csv")
            else:
                raise ValueError(f"Unsupported input file extension: {p}")
    if len(modes) != 1:
        raise ValueError(f"Could not uniquely determine input mode (found: {sorted(modes)}).")
    return next(iter(modes))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gazegenie",
        description="GazeGenie eye-movement fixation alignment and reading-measure analysis CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # gazegenie run
    run_p = subparsers.add_parser("run", help="Run the GazeGenie pipeline on ASC or custom CSV inputs.")
    run_p.add_argument("--input", "-i", nargs="+", required=True, help="Input .asc/.zip/.tar/.csv/.txt/.dat or directory.")
    run_p.add_argument("--ias", nargs="*", default=None, help="Optional .ias file(s) or directory for ASC inputs.")
    run_p.add_argument(
        "--stimuli",
        "-s",
        nargs="*",
        default=None,
        help="Stimulus .json, .csv/.txt/.dat, image file(s), or directory of images (for custom CSV inputs).",
    )
    run_p.add_argument("--config", "-c", default=None, help="Path to PipelineConfig or legacy GUI JSON file.")
    run_p.add_argument("--output", "-o", required=True, help="Output directory.")
    run_p.add_argument("--algorithms", "--algo", default=None, help="Comma-separated line-assignment algorithms.")
    run_p.add_argument("--trial-start-keyword", default=None, help="Override ASC trial start keyword (e.g. DISPLAY_STIM).")
    run_p.add_argument("--trial-end-keyword", default=None, help="Override ASC trial end keyword (e.g. KEY_STIM_READ).")
    run_p.add_argument(
        "--allow-missing-keywords",
        action="store_false",
        dest="skip_trials_missing_keywords",
        default=None,
        help="Fall back to full trial if start/end keywords are missing instead of skipping.",
    )
    run_p.add_argument("--plot-algorithms", default=None, help="Comma-separated algorithms to render per-trial PNGs for.")
    run_p.add_argument("--trials", default=None, help="Optional comma-separated trial_id filter.")
    run_p.add_argument("--subjects", default=None, help="Optional comma-separated subject filter (CSV mode).")
    run_p.add_argument("--workers", type=int, default=None, help="Number of parallel workers (0=auto, 1=sequential).")
    plot_grp = run_p.add_mutually_exclusive_group()
    plot_grp.add_argument("--save-plots", action="store_true", default=None, help="Save per-trial matplotlib PNG plots.")
    plot_grp.add_argument("--no-plots", action="store_false", dest="save_plots", help="Disable per-trial PNG plots.")
    anim_grp = run_p.add_mutually_exclusive_group()
    anim_grp.add_argument(
        "--save-animations",
        action="store_true",
        default=None,
        help="Save per-trial real-time animated GIF/APNG playback.",
    )
    anim_grp.add_argument(
        "--no-animations",
        action="store_false",
        dest="save_animations",
        help="Disable per-trial animated playback.",
    )
    run_p.add_argument(
        "--animation-format",
        choices=("gif", "apng"),
        default=None,
        help="Animation format: gif or apng.",
    )
    run_p.add_argument("--animation-speed", type=float, default=None, help="Playback speed multiplier (e.g. 1.0, 2.0).")
    run_p.add_argument("--animation-width", type=int, default=None, help="Target animation width in pixels.")
    run_p.add_argument("--animation-trail", type=int, default=None, help="Number of past fixations in trail.")
    run_p.add_argument(
        "--no-animation-gaps",
        action="store_false",
        dest="animation_show_gaps",
        default=None,
        help="Do not emit separate inter-fixation saccade frames.",
    )
    run_p.add_argument("--animation-end-pause-ms", type=int, default=None, help="Pause duration at end of loop (ms).")
    run_p.add_argument("--save-per-trial", action="store_true", default=None, help="Save per-trial CSV/JSON files.")
    run_p.add_argument("--eyekit", action="store_true", default=None, help="Enable eyekit JSON export.")
    run_p.add_argument("--zip", action="store_true", help="Also write a zip archive of all outputs.")
    run_p.add_argument("--ocr-config", default=None, help="Override Tesseract OCR config string.")
    run_p.add_argument("--ocr-cache-dir", default=None, help="Override OCR disk cache directory.")
    run_p.add_argument("--models-dir", default=None, help="Override DIST models directory.")

    # gazegenie config
    cfg_p = subparsers.add_parser("config", help="Initialize or validate GazeGenie JSON configurations.")
    cfg_sub = cfg_p.add_subparsers(dest="config_command", required=True)

    init_p = cfg_sub.add_parser("init", help="Write a default PipelineConfig JSON.")
    init_p.add_argument("--output", "-o", default=None, help="Output JSON path (prints to stdout if omitted).")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing output file.")

    val_p = cfg_sub.add_parser("validate", help="Validate a PipelineConfig or legacy GUI JSON file.")
    val_p.add_argument("config_file", help="Path to JSON configuration file.")
    val_p.add_argument("--show-resolved", action="store_true", help="Print resolved canonical JSON.")

    # gazegenie inspect
    insp_p = subparsers.add_parser("inspect", help="Inspect trial metadata, stimuli, and fixation counts.")
    insp_p.add_argument("--input", "-i", required=True, help="Input .asc or .csv/.txt/.dat file.")
    insp_p.add_argument("--ias", nargs="*", default=None, help="Optional .ias file(s) or directory.")
    insp_p.add_argument("--stimuli", "-s", nargs="*", default=None, help="Optional stimulus file(s) or directory.")
    insp_p.add_argument("--config", "-c", default=None, help="Optional config JSON.")
    insp_p.add_argument("--trial", default=None, help="Trial ID to inspect.")
    insp_p.add_argument("--subject", default=None, help="Subject ID filter (CSV mode).")
    insp_p.add_argument("--json", action="store_true", dest="as_json", help="Print output as JSON.")

    # gazegenie animate
    anim_p = subparsers.add_parser("animate", help="Generate real-time animated GIF/APNGs from a results directory.")
    anim_p.add_argument("--results", "-r", required=True, help="Existing GazeGenie results directory.")
    anim_p.add_argument("--output", "-o", default=None, help="Output directory (defaults to <results>/plots/animations).")
    anim_p.add_argument("--algorithms", "--algo", default=None, help="Comma-separated algorithms to animate.")
    anim_p.add_argument("--trials", default=None, help="Optional comma-separated trial_id filter.")
    anim_p.add_argument("--subjects", default=None, help="Optional comma-separated subject filter.")
    anim_p.add_argument("--format", "-f", choices=("gif", "apng"), default="gif", help="Animation format (gif or apng).")
    anim_p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default 1.0).")
    anim_p.add_argument("--width", type=int, default=1280, help="Target width in pixels (default 1280).")
    anim_p.add_argument("--trail", type=int, default=None, help="Optional number of past fixations in trail.")
    anim_p.add_argument("--no-gaps", action="store_true", help="Do not emit separate inter-fixation saccade frames.")
    anim_p.add_argument("--end-pause-ms", type=int, default=1500, help="Pause duration at end of loop in ms (default 1500).")
    anim_p.add_argument("--workers", type=int, default=1, help="Number of parallel workers (default 1).")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "config":
        if args.config_command == "init":
            cfg = PipelineConfig()
            if args.output:
                out_path = Path(args.output)
                if out_path.exists() and not args.force:
                    print(f"Error: {out_path} already exists. Use --force to overwrite.", file=sys.stderr)
                    return 1
                cfg.to_json_file(out_path)
                print(f"Wrote default config to {out_path}")
            else:
                print(cfg.model_dump_json(indent=2))
            return 0

        if args.config_command == "validate":
            try:
                cfg = PipelineConfig.from_json_file(args.config_file)
            except Exception as err:
                print(f"Invalid configuration ({args.config_file}): {err}", file=sys.stderr)
                return 1
            if args.show_resolved:
                print(cfg.model_dump_json(indent=2))
            else:
                print(
                    f"Valid config: algorithms={cfg.algorithms}, "
                    f"cleaning={cfg.choice_handle_short_and_close_fix}, "
                    f"workers={cfg.parallel_workers}"
                )
            return 0

    if args.command == "inspect":
        cfg = PipelineConfig.from_json_file(args.config) if args.config else PipelineConfig()
        summary = inspect_input(
            args.input,
            cfg,
            ias_inputs=args.ias,
            stimulus_inputs=args.stimuli,
            trial_id=args.trial,
            subject=args.subject,
        )
        if args.as_json:
            print(json.dumps(make_json_serializable(summary), indent=2))
        else:
            print(f"Input: {summary['file']} ({summary['input_type']})")
            print(f"Trials ({summary['trial_count']}): {', '.join(map(str, summary['trial_ids'][:10]))}")
            if "selected_trial" in summary:
                st_info = summary["selected_trial"]
                print(f"Selected trial: {st_info.get('trial_id')}")
                if "raw_fixations" in st_info:
                    print(
                        f"  Fixations: raw={st_info['raw_fixations']}"
                        + (f", cleaned={st_info['cleaned_fixations']}" if "cleaned_fixations" in st_info else "")
                    )
                if st_info.get("line_list"):
                    print(f"  Stimulus lines ({len(st_info['line_list'])}):")
                    for idx, line in enumerate(st_info["line_list"]):
                        print(f"    [{idx}] {line}")
        return 0

    if args.command == "run":
        cfg = PipelineConfig.from_json_file(args.config) if args.config else PipelineConfig()
        updates: dict[str, object] = {}
        if args.algorithms:
            updates["algorithms"] = [a.strip() for a in args.algorithms.split(",") if a.strip()]
        if args.trial_start_keyword:
            updates["trial_start_keyword"] = args.trial_start_keyword
        if args.trial_end_keyword:
            updates["trial_end_keyword"] = args.trial_end_keyword
        if args.skip_trials_missing_keywords is not None:
            updates["skip_trials_missing_keywords"] = args.skip_trials_missing_keywords
        if args.plot_algorithms:
            updates["plot_algorithms"] = [a.strip() for a in args.plot_algorithms.split(",") if a.strip()]
        if args.workers is not None:
            updates["parallel_workers"] = args.workers
        if args.save_plots is not None:
            updates["save_plots"] = args.save_plots
        if args.save_animations is not None:
            updates["save_animations"] = args.save_animations
        if args.animation_format is not None:
            updates["animation_format"] = args.animation_format
        if args.animation_speed is not None:
            updates["animation_speed"] = args.animation_speed
        if args.animation_width is not None:
            updates["animation_width"] = args.animation_width
        if args.animation_trail is not None:
            updates["animation_trail_length"] = args.animation_trail
        if args.animation_show_gaps is not None:
            updates["animation_show_gaps"] = args.animation_show_gaps
        if args.animation_end_pause_ms is not None:
            updates["animation_end_pause_ms"] = args.animation_end_pause_ms
        if args.save_per_trial is not None:
            updates["save_per_trial"] = args.save_per_trial
        if args.ocr_config is not None:
            updates["ocr_config"] = args.ocr_config
        if args.ocr_cache_dir is not None:
            updates["ocr_cache_dir"] = args.ocr_cache_dir
        if args.models_dir is not None:
            updates["models_dir"] = args.models_dir
        if updates:
            cfg = cfg.model_copy(update=updates)
        if args.eyekit:
            cfg = cfg.model_copy(update={"eyekit_params": cfg.eyekit_params.model_copy(update={"enabled": True})})

        mode = _detect_input_mode(args.input)
        trial_filter = {t.strip() for t in args.trials.split(",") if t.strip()} if args.trials else None
        subject_filter = {s.strip() for s in args.subjects.split(",") if s.strip()} if args.subjects else None
        out_dir = Path(args.output)

        if mode == "asc":
            result = run_asc_pipeline(
                args.input,
                cfg,
                ias_inputs=args.ias,
                output_dir=out_dir,
                trial_filter=trial_filter,
                create_zip=args.zip,
            )
        else:
            if not args.stimuli:
                parser.error("--stimuli is required when running on custom CSV/TXT/DAT inputs.")
            result = run_csv_pipeline(
                args.input,
                args.stimuli,
                cfg,
                output_dir=out_dir,
                trial_filter=trial_filter,
                subject_filter=subject_filter,
                create_zip=args.zip,
            )

        for w in result.warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        print(
            f"Completed: {len(result.per_trial_results)} trial(s), "
            f"{len(result.fixations)} fixation(s) -> {out_dir}"
        )
        return 0

    if args.command == "animate":
        algos = [a.strip() for a in args.algorithms.split(",") if a.strip()] if args.algorithms else None
        trial_filter = {t.strip() for t in args.trials.split(",") if t.strip()} if args.trials else None
        subject_filter = {s.strip() for s in args.subjects.split(",") if s.strip()} if args.subjects else None
        written = animate_from_results_dir(
            args.results,
            algorithms=algos,
            trial_filter=trial_filter,
            subject_filter=subject_filter,
            output_dir=args.output,
            fmt=args.format,
            speed=args.speed,
            target_width=args.width,
            trail_length=args.trail,
            show_gaps=not args.no_gaps,
            end_pause_ms=args.end_pause_ms,
            workers=args.workers,
        )
        print(f"Generated {len(written)} animation(s).")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
