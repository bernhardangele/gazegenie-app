"""Unified Pydantic v2 configuration schema for GazeGenie CLI and GUI."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from gazegenie.constants import (
    ALGO_CHOICES,
    ALL_FIX_MEASURES,
    ALL_SENT_MEASURES,
    ALL_WORD_MEASURES,
    DEFAULT_ALGO_CHOICE,
    DEFAULT_FIX_MEASURES,
    DEFAULT_LONG_FIX_THRESHOLD,
    DEFAULT_MERGE_DISTANCE_THRESHOLD,
    DEFAULT_OCR_CONFIG,
    DEFAULT_SENT_MEASURES,
    DEFAULT_SHORT_FIX_THRESHOLD,
    DEFAULT_WORD_MEASURES,
    DIST_ALGOS,
    DIST_ENSEMBLE_ALGOS,
    get_project_root,
    load_default_classic_algo_configs,
)


class FixationColumnMapping(BaseModel):
    """Column mapping for custom fixation CSV/TXT/DAT files."""

    x: str = "x"
    y: str = "y"
    subject: str = "subject"
    trial_id: str = "trial_id"
    start_time: str = "start"
    end_time: str = "stop"


class StimulusColumnMapping(BaseModel):
    """Column mapping for custom stimulus CSV/JSON files."""

    char_x_center: str = "char_x_center"
    char_y_center: str = "char_y_center"
    char_xmin: str = "char_xmin"
    char_xmax: str = "char_xmax"
    char_ymin: str = "char_ymin"
    char_ymax: str = "char_ymax"
    char: str = "char"
    trial_id: str = "trial_id"
    assigned_line: str = "assigned_line"


class EyekitParams(BaseModel):
    """Optional Eyekit text-block alignment and export parameters."""

    enabled: bool = False
    font_face: str | None = None
    font_size: float | None = None
    x_txt_start: float | None = None
    y_txt_start: float | None = None
    line_height: float | None = None


class PipelineConfig(BaseModel):
    """Single source of truth configuration for CLI and Streamlit GUI."""

    # Input & parsing
    trial_start_keyword: str = "SYNCTIME"
    custom_trial_start_keyword: str = ""
    trial_end_keyword: str = "ENDBUTTON"
    custom_trial_end_keyword: str = ""
    close_gap_between_words: bool = True
    close_gap_between_lines: bool = True
    paragraph_trials_only: bool = True
    skip_trials_missing_keywords: bool = True
    asc_encoding: str = "ISO-8859-15"
    ocr_config: str = DEFAULT_OCR_CONFIG
    ocr_cache_dir: str | None = None
    fixation_columns: FixationColumnMapping = Field(default_factory=FixationColumnMapping)
    stimulus_columns: StimulusColumnMapping = Field(default_factory=StimulusColumnMapping)

    # Cleaning
    discard_fixations_without_sfix: bool = True
    discard_blinks: bool = True
    discard_far_out_of_text_fix: bool = True
    x_thresh_in_chars: float = Field(2.0, ge=0.0, le=20.0)
    y_thresh_in_heights: float = Field(0.5, ge=0.0, le=5.0)
    discard_long_fix: bool = True
    discard_long_fix_threshold: int = Field(DEFAULT_LONG_FIX_THRESHOLD, ge=20, le=10000)
    choice_handle_short_and_close_fix: Literal[
        "Merge", "Merge then discard", "Discard", "Leave unchanged"
    ] = "Merge then discard"
    short_fix_threshold: int = Field(DEFAULT_SHORT_FIX_THRESHOLD, ge=1, le=500)
    merge_distance_threshold: float = Field(DEFAULT_MERGE_DISTANCE_THRESHOLD, ge=0.0, le=20.0)

    # Line assignment
    algorithms: list[str] = Field(default_factory=lambda: list(DEFAULT_ALGO_CHOICE))
    classic_algo_params: dict[str, dict[str, Any]] = Field(
        default_factory=load_default_classic_algo_configs
    )
    models_dir: str = "models"

    # Measures & output
    fixation_measures: list[str] = Field(default_factory=lambda: list(DEFAULT_FIX_MEASURES))
    word_measures: list[str] = Field(default_factory=lambda: list(DEFAULT_WORD_MEASURES))
    sentence_measures: list[str] = Field(default_factory=lambda: list(DEFAULT_SENT_MEASURES))
    include_word_coords: bool = False
    eyekit_params: EyekitParams = Field(default_factory=EyekitParams)
    save_per_trial: bool = False
    save_plots: bool = False
    plot_algorithms: list[str] | None = None
    save_animations: bool = False
    animation_format: Literal["gif", "apng"] = "gif"
    animation_speed: float = Field(1.0, gt=0.05, le=20.0)
    animation_width: int = Field(1280, ge=320, le=3840)
    animation_trail_length: int | None = Field(None, ge=1)
    animation_show_gaps: bool = True
    animation_end_pause_ms: int = Field(1500, ge=0, le=10000)
    parallel_workers: int = Field(1, ge=0, le=64)

    @field_validator("algorithms")
    @classmethod
    def _validate_algorithms(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one line-assignment algorithm must be selected.")
        invalid = [a for a in value if a not in ALGO_CHOICES]
        if invalid:
            raise ValueError(f"Unknown algorithm(s): {invalid}. Valid options: {ALGO_CHOICES}")
        return list(dict.fromkeys(value))

    @field_validator("plot_algorithms")
    @classmethod
    def _validate_plot_algorithms(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        invalid = [a for a in value if a not in ALGO_CHOICES]
        if invalid:
            raise ValueError(f"Unknown plot algorithm(s): {invalid}. Valid options: {ALGO_CHOICES}")
        return list(dict.fromkeys(value))

    @field_validator("fixation_measures")
    @classmethod
    def _validate_fix_measures(cls, value: list[str]) -> list[str]:
        invalid = [m for m in value if m not in ALL_FIX_MEASURES]
        if invalid:
            raise ValueError(f"Unknown fixation measure(s): {invalid}")
        return list(dict.fromkeys(value))

    @field_validator("word_measures")
    @classmethod
    def _validate_word_measures(cls, value: list[str]) -> list[str]:
        invalid = [m for m in value if m not in ALL_WORD_MEASURES]
        if invalid:
            raise ValueError(f"Unknown word measure(s): {invalid}")
        return list(dict.fromkeys(value))

    @field_validator("sentence_measures")
    @classmethod
    def _validate_sentence_measures(cls, value: list[str]) -> list[str]:
        invalid = [m for m in value if m not in ALL_SENT_MEASURES]
        if invalid:
            raise ValueError(f"Unknown sentence measure(s): {invalid}")
        return list(dict.fromkeys(value))

    @property
    def resolved_trial_start_keyword(self) -> str:
        if self.trial_start_keyword == "custom":
            kw = self.custom_trial_start_keyword.strip()
            return kw if kw else "START"
        return self.trial_start_keyword

    @property
    def resolved_trial_end_keyword(self) -> str:
        if self.trial_end_keyword == "custom":
            kw = self.custom_trial_end_keyword.strip()
            return kw if kw else "END"
        return self.trial_end_keyword

    @property
    def requires_dist_models(self) -> bool:
        return any(a in DIST_ALGOS for a in self.algorithms)

    @property
    def requires_dist_ensemble(self) -> bool:
        return any(a in DIST_ENSEMBLE_ALGOS for a in self.algorithms)

    def resolve_models_dir(self) -> Path:
        candidate = Path(self.models_dir)
        if candidate.exists():
            return candidate
        return get_project_root() / self.models_dir

    @classmethod
    def from_legacy_gui_json(cls, raw: Mapping[str, Any]) -> PipelineConfig:
        """Load either a canonical ``PipelineConfig`` dict or a legacy GUI settings JSON."""
        canonical_keys = {
            "algorithms",
            "x_thresh_in_chars",
            "y_thresh_in_heights",
            "word_measures",
            "sentence_measures",
            "fixation_measures",
            "include_word_coords",
        }
        if any(k in raw for k in canonical_keys):
            return cls.model_validate(dict(raw))

        # Normalize optional _single_asc / _multi_asc / _multi_csv suffixes
        normalized: dict[str, Any] = {}
        for k, v in raw.items():
            clean_k = k
            for suffix in ("_single_asc", "_multi_asc", "_multi_csv", "_single_csv"):
                if clean_k.endswith(suffix):
                    clean_k = clean_k[: -len(suffix)]
                    break
            normalized[clean_k] = v

        data: dict[str, Any] = {}
        direct_map = {
            "trial_start_keyword": "trial_start_keyword",
            "trial_custom_start_keyword": "custom_trial_start_keyword",
            "custom_trial_start_keyword": "custom_trial_start_keyword",
            "trial_end_keyword": "trial_end_keyword",
            "trial_custom_end_keyword": "custom_trial_end_keyword",
            "custom_trial_end_keyword": "custom_trial_end_keyword",
            "close_gap_between_words": "close_gap_between_words",
            "close_gap_between_lines": "close_gap_between_lines",
            "paragraph_trials_only": "paragraph_trials_only",
            "skip_trials_missing_keywords": "skip_trials_missing_keywords",
            "save_animations": "save_animations",
            "animation_format": "animation_format",
            "animation_speed": "animation_speed",
            "animation_width": "animation_width",
            "animation_trail_length": "animation_trail_length",
            "animation_show_gaps": "animation_show_gaps",
            "animation_end_pause_ms": "animation_end_pause_ms",
            "discard_fixations_without_sfix": "discard_fixations_without_sfix",
            "discard_blinks_fix": "discard_blinks",
            "discard_blinks": "discard_blinks",
            "discard_far_out_of_text_fix": "discard_far_out_of_text_fix",
            "outlier_crit_x_threshold": "x_thresh_in_chars",
            "outlier_crit_y_threshold": "y_thresh_in_heights",
            "discard_long_fix": "discard_long_fix",
            "discard_long_fix_threshold": "discard_long_fix_threshold",
            "choice_handle_short_and_close_fix": "choice_handle_short_and_close_fix",
            "short_fix_threshold": "short_fix_threshold",
            "merge_distance_threshold": "merge_distance_threshold",
            "algo_choice": "algorithms",
            "fix_cols_to_add": "fixation_measures",
            "measures_to_calculate": "word_measures",
            "include_word_coords_in_output": "include_word_coords",
            "sent_measures_to_calculate": "sentence_measures",
            "save_files_for_each_trial_individually": "save_per_trial",
        }
        for src_key, dst_key in direct_map.items():
            if src_key in normalized and normalized[src_key] is not None:
                val = normalized[src_key]
                if dst_key == "algorithms" and isinstance(val, str):
                    val = [val]
                data[dst_key] = val

        if "parallel_workers" in normalized and normalized["parallel_workers"] is not None:
            data["parallel_workers"] = int(normalized["parallel_workers"])
        elif normalized.get("use_multiprocessing") is True:
            data["parallel_workers"] = 0
        elif normalized.get("use_multiprocessing") is False:
            data["parallel_workers"] = 1

        eyekit_data: dict[str, Any] = {}
        eyekit_map = {
            "font_face_for_eyekit": "font_face",
            "font_size_for_eyekit": "font_size",
            "x_txt_start_for_eyekit": "x_txt_start",
            "y_txt_start_for_eyekit": "y_txt_start",
            "line_height_for_eyekit": "line_height",
        }
        for src_key, dst_key in eyekit_map.items():
            if src_key in normalized and normalized[src_key] is not None:
                eyekit_data[dst_key] = normalized[src_key]
        if eyekit_data:
            data["eyekit_params"] = EyekitParams(**eyekit_data)

        return cls.model_validate(data)

    @classmethod
    def from_json_str(cls, text: str) -> PipelineConfig:
        raw = json.loads(text)
        if not isinstance(raw, Mapping):
            raise ValueError("Configuration JSON must be a JSON object.")
        return cls.from_legacy_gui_json(raw)

    @classmethod
    def from_json_file(cls, path: str | Path) -> PipelineConfig:
        with open(path, encoding="utf-8") as f:
            return cls.from_json_str(f.read())

    def to_json_file(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    def to_gui_state(self, suffix: str) -> dict[str, Any]:
        """Convert this config into Streamlit session_state key/value pairs for ``suffix``."""
        state: dict[str, Any] = {
            f"trial_start_keyword{suffix}": self.trial_start_keyword,
            f"trial_custom_start_keyword{suffix}": self.custom_trial_start_keyword,
            f"trial_end_keyword{suffix}": self.trial_end_keyword,
            f"trial_custom_end_keyword{suffix}": self.custom_trial_end_keyword,
            f"close_gap_between_words{suffix}": self.close_gap_between_words,
            f"close_gap_between_lines{suffix}": self.close_gap_between_lines,
            f"paragraph_trials_only{suffix}": self.paragraph_trials_only,
            f"skip_trials_missing_keywords{suffix}": self.skip_trials_missing_keywords,
            f"save_animations{suffix}": self.save_animations,
            f"animation_format{suffix}": self.animation_format,
            f"animation_speed{suffix}": float(self.animation_speed),
            f"animation_width{suffix}": int(self.animation_width),
            f"animation_show_gaps{suffix}": self.animation_show_gaps,
            f"animation_end_pause_ms{suffix}": int(self.animation_end_pause_ms),
            f"discard_fixations_without_sfix{suffix}": self.discard_fixations_without_sfix,
            f"discard_blinks_fix{suffix}": self.discard_blinks,
            f"discard_far_out_of_text_fix{suffix}": self.discard_far_out_of_text_fix,
            f"outlier_crit_x_threshold{suffix}": float(self.x_thresh_in_chars),
            f"outlier_crit_y_threshold{suffix}": float(self.y_thresh_in_heights),
            f"discard_long_fix{suffix}": self.discard_long_fix,
            f"discard_long_fix_threshold{suffix}": int(self.discard_long_fix_threshold),
            f"choice_handle_short_and_close_fix{suffix}": self.choice_handle_short_and_close_fix,
            f"short_fix_threshold{suffix}": int(self.short_fix_threshold),
            f"merge_distance_threshold{suffix}": int(self.merge_distance_threshold),
            f"algo_choice{suffix}": list(self.algorithms),
            f"fix_cols_to_add{suffix}": list(self.fixation_measures),
            f"measures_to_calculate{suffix}": list(self.word_measures),
            f"include_word_coords_in_output{suffix}": self.include_word_coords,
            f"sent_measures_to_calculate{suffix}": list(self.sentence_measures),
            f"use_multiprocessing{suffix}": self.parallel_workers != 1,
            f"save_files_for_each_trial_individually{suffix}": self.save_per_trial,
        }
        if self.eyekit_params.font_face is not None:
            state[f"font_face_for_eyekit{suffix}"] = self.eyekit_params.font_face
        if self.eyekit_params.font_size is not None:
            state[f"font_size_for_eyekit{suffix}"] = self.eyekit_params.font_size
        if self.eyekit_params.x_txt_start is not None:
            state[f"x_txt_start_for_eyekit{suffix}"] = self.eyekit_params.x_txt_start
        if self.eyekit_params.y_txt_start is not None:
            state[f"y_txt_start_for_eyekit{suffix}"] = self.eyekit_params.y_txt_start
        if self.eyekit_params.line_height is not None:
            state[f"line_height_for_eyekit{suffix}"] = self.eyekit_params.line_height
        return state

    @classmethod
    def from_gui_state(cls, state: Mapping[str, Any], suffix: str) -> PipelineConfig:
        """Build a ``PipelineConfig`` from Streamlit ``session_state`` for ``suffix``."""
        subset = {k: v for k, v in state.items() if k.endswith(suffix)}
        return cls.from_legacy_gui_json(subset)
