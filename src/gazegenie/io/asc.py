"""ASC and IAS file parsing, stimulus geometry reconstruction, and event extraction."""

from __future__ import annotations

import collections
import io
import logging
import re
import shutil
import statistics
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gazegenie.measures import emreading as emf
from gazegenie.measures import popeye as pf
from gazegenie.serialization import reorder_columns, save_trial_to_json

LOGGER = logging.getLogger(__name__)

EVENT_STRS: list[str] = [
    "EFIX",
    "EFIX R",
    "EFIX L",
    "SSACC",
    "ESACC",
    "SFIX",
    "MSG",
    "SBLINK",
    "EBLINK",
    "BUTTON",
    "INPUT",
    "END",
    "START",
    "DISPLAY ON",
]
METADATA_STRS: list[str] = ["DISPLAY COORDS", "GAZE_COORDS", "FRAMERATE"]

def _extract_msg_timestamp(line: str) -> int:
    return int(re.split(r"[\t ]+", line.strip())[1])


def _msg_payload(line: str) -> str:
    tokens = re.split(r"[\t ]+", line.strip(), maxsplit=3)
    if len(tokens) <= 2:
        return ""
    if len(tokens) >= 4 and re.fullmatch(r"[+-]?\d+", tokens[2]):
        return tokens[3]
    return " ".join(tokens[2:])


def _msg_matches_keyword(line: str, keyword: str) -> bool:
    payload = _msg_payload(line)
    return bool(re.search(rf"(?:^|\s){re.escape(keyword)}(?:\s|$)", payload))


def get_lines_from_file(uploaded_file: Any, asc_encoding: str = "ISO-8859-15") -> list[str]:
    """Read lines from a file path or in-memory file-like object."""
    if isinstance(uploaded_file, (str, Path)):
        with open(uploaded_file, encoding=asc_encoding) as f:
            return f.readlines()
    if hasattr(uploaded_file, "getvalue"):
        raw = uploaded_file.getvalue()
        text = raw.decode(asc_encoding) if isinstance(raw, (bytes, bytearray)) else str(raw)
        return text.split("\n")
    if hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw = uploaded_file.read()
        text = raw.decode(asc_encoding) if isinstance(raw, (bytes, bytearray)) else str(raw)
        return text.split("\n")
    raise TypeError(f"Unsupported ASC input type: {type(uploaded_file)}")


def calc_xdiff_ydiff(
    line_xcoords_no_pad: np.ndarray,
    line_ycoords_no_pad: np.ndarray,
    line_heights: list[float],
    allow_multiple_values: bool = False,
) -> tuple[Any, Any]:
    """Compute horizontal character spacing and vertical line spacing."""
    x_diffs = np.unique(np.diff(line_xcoords_no_pad))
    if len(x_diffs) == 1:
        x_diff = x_diffs[0]
    elif len(x_diffs) == 0:
        x_diff = 0
    elif not allow_multiple_values:
        x_diff = np.min(x_diffs)
    else:
        x_diff = x_diffs

    if np.unique(line_ycoords_no_pad).shape[0] == 1:
        return x_diff, line_heights[0]
    y_diffs = np.unique(np.diff(line_ycoords_no_pad))
    if len(y_diffs) == 1:
        y_diff = y_diffs[0]
    elif len(y_diffs) == 0:
        y_diff = 0
    elif not allow_multiple_values:
        y_diff = np.min(y_diffs)
    else:
        y_diff = y_diffs
    return np.round(x_diff, decimals=2), np.round(y_diff, decimals=2)


def close_gaps_in_words_list(words_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand consecutive words on the same line to meet at their midpoint."""
    for widx in range(1, len(words_list)):
        if words_list[widx]["assigned_line"] == words_list[widx - 1]["assigned_line"]:
            word_sep_half_width = (words_list[widx]["word_xmin"] - words_list[widx - 1]["word_xmax"]) / 2
            words_list[widx - 1]["word_xmax"] = words_list[widx - 1]["word_xmax"] + word_sep_half_width
            words_list[widx]["word_xmin"] = words_list[widx]["word_xmin"] - word_sep_half_width
    return words_list


def close_gaps_between_lines(data: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """Adjust ``{prefix}_ymin`` and ``{prefix}_ymax`` so adjacent lines meet without gaps."""
    if not data:
        return []

    line_centers: dict[Any, list[float]] = collections.defaultdict(list)
    for item in data:
        if f"{prefix}_ymin" in item and f"{prefix}_ymax" in item:
            ycenter = (item[f"{prefix}_ymin"] + item[f"{prefix}_ymax"]) / 2
            line_centers[item["assigned_line"]].append(ycenter)

    avg_centers = {line_num: statistics.mean(centers) for line_num, centers in line_centers.items() if centers}
    if len(avg_centers) <= 1:
        return data

    sorted_lines = sorted(avg_centers.items(), key=lambda item: item[1])
    sorted_line_nums = [item[0] for item in sorted_lines]
    sorted_avg_centers = [item[1] for item in sorted_lines]

    num_lines = len(sorted_avg_centers)
    boundaries = {i: (sorted_avg_centers[i] + sorted_avg_centers[i + 1]) / 2 for i in range(num_lines - 1)}

    new_coords: dict[Any, dict[str, int]] = {}
    first_line_num = sorted_line_nums[0]
    extrapolated_start = max(0, sorted_avg_centers[0] - (sorted_avg_centers[1] - sorted_avg_centers[0]) / 2)
    new_ymin_first = round(extrapolated_start) + 1
    new_ymax_first = round(boundaries[0])
    if new_ymin_first > new_ymax_first:
        new_ymin_first = new_ymax_first
    new_coords[first_line_num] = {f"{prefix}_ymin": new_ymin_first, f"{prefix}_ymax": new_ymax_first}

    for i in range(1, num_lines - 1):
        line_num = sorted_line_nums[i]
        new_ymin = round(boundaries[i - 1]) + 1
        new_ymax = round(boundaries[i])
        if new_ymin > new_ymax:
            new_ymin = new_ymax
        new_coords[line_num] = {f"{prefix}_ymin": new_ymin, f"{prefix}_ymax": new_ymax}

    last_line_num = sorted_line_nums[-1]
    extrapolated_end = sorted_avg_centers[-1] + (sorted_avg_centers[-1] - sorted_avg_centers[-2]) / 2
    new_ymin_last = round(boundaries[num_lines - 2]) + 1
    new_ymax_last = round(extrapolated_end)
    if new_ymin_last > new_ymax_last:
        new_ymax_last = new_ymin_last
    new_coords[last_line_num] = {f"{prefix}_ymin": new_ymin_last, f"{prefix}_ymax": new_ymax_last}

    adjusted_data = []
    for item in data:
        new_item = item.copy()
        line_num = new_item.get("assigned_line")
        if line_num in new_coords:
            new_item[f"{prefix}_ymin"] = new_coords[line_num][f"{prefix}_ymin"]
            new_item[f"{prefix}_ymax"] = new_coords[line_num][f"{prefix}_ymax"]
        adjusted_data.append(new_item)
    return adjusted_data


def add_words(chars_list: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group character boxes into words and sentences."""
    if not chars_list:
        return [], []

    chars_list_reconstructed: list[dict[str, Any]] = []
    words_list: list[dict[str, Any]] = []
    sentence_list: list[dict[str, Any]] = []
    sentence_start_idx = 0
    sentence_num = 0
    word_start_idx = 0
    word_dict = None
    num_chars = len(chars_list)

    def is_sentence_boundary(idx: int) -> bool:
        c = chars_list_reconstructed[idx]["char"]
        if c not in ".!?":
            return False
        prev_c = chars_list_reconstructed[idx - 1]["char"] if idx > 0 else None
        next_c = chars_list[idx + 1]["char"] if idx + 1 < len(chars_list) else None
        if prev_c and prev_c.isdigit() and next_c and next_c.isdigit():
            return False
        if next_c and next_c not in [None, " ", "\n"] and not (next_c.isupper() and next_c.isalpha()):
            return False
        return True

    assigned_line = 0
    char_dict: dict[str, Any] = {}
    for idx, char_dict in enumerate(chars_list):
        on_line_num = char_dict["assigned_line"]
        line_change_on_next_char = (
            on_line_num != chars_list[idx + 1]["assigned_line"] if idx < num_chars - 1 else False
        )
        chars_list_reconstructed.append(char_dict)
        if char_dict["char"] in [" "] or len(chars_list_reconstructed) == len(chars_list) or line_change_on_next_char:
            word_xmin = chars_list_reconstructed[word_start_idx]["char_xmin"]
            if chars_list_reconstructed[-1]["char"] == " " and len(chars_list_reconstructed) != 1:
                word_xmax = chars_list_reconstructed[-2]["char_xmax"]
                word = "".join(
                    chars_list_reconstructed[i]["char"] for i in range(word_start_idx, len(chars_list_reconstructed) - 1)
                )
            elif len(chars_list_reconstructed) == 1:
                word_xmax = chars_list_reconstructed[-1]["char_xmax"]
                word = " "
            else:
                word = "".join(
                    chars_list_reconstructed[i]["char"] for i in range(word_start_idx, len(chars_list_reconstructed))
                )
                word_xmax = chars_list_reconstructed[-1]["char_xmax"]
            word_ymin = chars_list_reconstructed[word_start_idx]["char_ymin"]
            word_ymax = chars_list_reconstructed[word_start_idx]["char_ymax"]
            word_x_center = int(round((word_xmax - word_xmin) / 2 + word_xmin))
            word_y_center = int(round((word_ymax - word_ymin) / 2 + word_ymin))
            assigned_line = int(chars_list_reconstructed[word_start_idx]["assigned_line"])
            word_dict = dict(
                word_number=len(words_list),
                word=word,
                word_length=len(word),
                word_xmin=word_xmin,
                word_xmax=word_xmax,
                word_ymin=word_ymin,
                word_ymax=word_ymax,
                word_x_center=word_x_center,
                word_y_center=word_y_center,
                assigned_line=assigned_line,
            )
            if len(word) > 0 and word != " ":
                words_list.append(word_dict)
            for cidx, cdict in enumerate(chars_list_reconstructed[word_start_idx:]):
                if cdict["char"] == " ":
                    cdict["in_word_number"] = len(words_list)
                    cdict["in_word"] = " "
                    cdict["num_letters_from_start_of_word"] = 0
                else:
                    cdict["in_word_number"] = len(words_list) - 1
                    cdict["in_word"] = word
                    cdict["num_letters_from_start_of_word"] = cidx
            word_start_idx = idx + 1

        if is_sentence_boundary(len(chars_list_reconstructed) - 1) or idx == (len(chars_list) - 1):
            if idx != sentence_start_idx:
                chars_df_temp = pd.DataFrame(chars_list_reconstructed[sentence_start_idx:])
                line_texts = []
                for _sidx, subdf in chars_df_temp.groupby("assigned_line"):
                    line_text = "_".join(subdf.char.values)
                    line_text = line_text.replace("_ _", " ").replace("_", "")
                    line_texts.append(line_text.strip())
                sentence_text = " ".join(line_texts)
                sentence_list.append(dict(sentence_num=sentence_num, sentence_text=sentence_text))
                for c in chars_list_reconstructed[sentence_start_idx:]:
                    c["in_sentence_number"] = sentence_num
                    c["in_sentence"] = sentence_text
                sentence_start_idx = len(chars_list_reconstructed)
                sentence_num += 1
            elif sentence_list:
                sentence_list[-1]["sentence_text"] += chars_list_reconstructed[sentence_start_idx]["char"]
                chars_list_reconstructed[idx]["in_sentence_number"] = sentence_list[-1]["sentence_num"]
                chars_list_reconstructed[idx]["in_sentence"] = sentence_list[-1]["sentence_text"]

    for cidx, cdict in enumerate(chars_list_reconstructed):
        if (
            cdict["char"] == " "
            and (cidx + 1) < len(chars_list_reconstructed)
            and cdict["assigned_line"] == chars_list_reconstructed[cidx + 1]["assigned_line"]
        ):
            cdict["in_word_number"] = chars_list_reconstructed[cidx + 1]["in_word_number"]
            cdict["in_word"] = chars_list_reconstructed[cidx + 1]["in_word"]

    if words_list and chars_list_reconstructed:
        last_letter_in_word = words_list[-1]["word"][-1]
        last_letter_in_chars = char_dict["char"]
        if last_letter_in_word != last_letter_in_chars:
            if last_letter_in_chars in [".", "!", "?"]:
                words_list[-1] = dict(
                    word_number=len(words_list),
                    word=words_list[-1]["word"] + char_dict["char"],
                    word_length=len(words_list[-1]["word"] + char_dict["char"]),
                    word_xmin=words_list[-1]["word_xmin"],
                    word_xmax=char_dict["char_xmax"],
                    word_ymin=words_list[-1]["word_ymin"],
                    word_ymax=words_list[-1]["word_ymax"],
                    assigned_line=assigned_line,
                )
                words_list[-1]["word_x_center"] = int(
                    round((words_list[-1]["word_xmax"] - words_list[-1]["word_xmin"]) / 2 + words_list[-1]["word_xmin"])
                )
                words_list[-1]["word_y_center"] = int(
                    round((words_list[-1]["word_ymax"] - words_list[-1]["word_ymin"]) / 2 + words_list[-1]["word_ymin"])
                )
            else:
                word_dict = dict(
                    word_number=len(words_list),
                    word=char_dict["char"],
                    word_length=1,
                    word_xmin=char_dict["char_xmin"],
                    word_xmax=char_dict["char_xmax"],
                    word_ymin=char_dict["char_ymin"],
                    word_ymax=char_dict["char_ymax"],
                    word_x_center=char_dict["char_x_center"],
                    word_y_center=char_dict["char_y_center"],
                    assigned_line=assigned_line,
                )
                words_list.append(word_dict)
            chars_list_reconstructed[-1]["in_word_number"] = len(words_list) - 1
            chars_list_reconstructed[-1]["in_word"] = word_dict["word"]
            chars_list_reconstructed[-1]["num_letters_from_start_of_word"] = 0
            if sentence_list:
                chars_list_reconstructed[-1]["in_sentence_number"] = sentence_num - 1
                chars_list_reconstructed[-1]["in_sentence"] = sentence_list[-1]["sentence_text"]

    word_to_sentence: dict[Any, str] = {}
    word_to_sentence_number: dict[Any, int] = {}
    for char in chars_list_reconstructed:
        if "in_word_number" in char and "in_sentence" in char and "in_sentence_number" in char:
            word_to_sentence[char["in_word_number"]] = char["in_sentence"]
            word_to_sentence_number[char["in_word_number"]] = char["in_sentence_number"]
    for word in words_list:
        word_num = word.get("word_number")
        word["in_sentence"] = word_to_sentence.get(word_num)
        word["in_sentence_number"] = word_to_sentence_number.get(word_num)
    return words_list, chars_list_reconstructed


def read_ias_file(
    ias_file: Any,
    prefix: str = "word",
    target_offset_ms: int | None = None,
) -> pd.DataFrame:
    """Read an SR Research ``.ias`` interest-area file (single- or multi-period)."""
    if isinstance(ias_file, (str, Path)):
        raw_lines = Path(ias_file).read_text(encoding="utf-8", errors="replace").splitlines()
    elif hasattr(ias_file, "getvalue"):
        raw = ias_file.getvalue()
        raw_text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        raw_lines = raw_text.splitlines()
    else:
        raw_lines = Path(str(ias_file)).read_text(encoding="utf-8", errors="replace").splitlines()

    parsed_rows: list[tuple[int | None, str, dict[str, Any]]] = []
    has_offsets = False
    for line in raw_lines:
        if not line.strip():
            continue
        lsplit = line.rstrip("\r\n").split("\t")
        if len(lsplit) < 7:
            continue
        col0 = lsplit[0].strip()
        m_off = re.fullmatch(r"([+-]?\d+)\s+([A-Za-z_]+)", col0)
        if m_off:
            offset: int | None = int(m_off.group(1))
            shape = m_off.group(2).upper()
            has_offsets = True
        else:
            offset = None
            shape = col0.upper()
        try:
            row_dict = {
                f"{prefix}_number": float(lsplit[1]),
                f"{prefix}_xmin": float(lsplit[2]),
                f"{prefix}_ymin": float(lsplit[3]),
                f"{prefix}_xmax": float(lsplit[4]),
                f"{prefix}_ymax": float(lsplit[5]),
                prefix: lsplit[6],
            }
        except ValueError:
            continue
        parsed_rows.append((offset, shape, row_dict))

    if has_offsets:
        rect_rows = [
            (off, r)
            for off, shape, r in parsed_rows
            if shape == "RECTANGLE"
            and not str(r[prefix]).startswith(("RECTANGLE_INTERESTAREA", "RECT_IA_"))
        ]
        if rect_rows:
            offsets = sorted({off for off, _ in rect_rows if off is not None}, reverse=True)
            chosen_offset = offsets[0]
            if target_offset_ms is not None and offsets:
                best_off = min(offsets, key=lambda o: abs(o - target_offset_ms))
                if abs(best_off - target_offset_ms) <= 500:
                    chosen_offset = best_off
                else:
                    neg_offsets = [o for o in offsets if o < 0]
                    if neg_offsets:
                        chosen_offset = neg_offsets[0]
            ias_dicts = [r for off, r in rect_rows if off == chosen_offset]
        else:
            ias_dicts = [r for _, _, r in parsed_rows]
    else:
        ias_dicts = [r for _, _, r in parsed_rows]

    ias_df = pd.DataFrame(ias_dicts)
    if ias_df.empty:
        return ias_df

    first_line_df = ias_df[ias_df[f"{prefix}_ymin"] == ias_df.loc[0, f"{prefix}_ymin"]]
    words_include_spaces = (
        first_line_df[f"{prefix}_xmax"].values == first_line_df[f"{prefix}_xmin"].shift(-1).values
    ).any()
    ias_df[f"{prefix}_width"] = ias_df[f"{prefix}_xmax"] - ias_df[f"{prefix}_xmin"]
    if words_include_spaces:
        ias_df[f"{prefix}_length"] = ias_df[prefix].map(lambda x: len(x) + 1)
        ias_df[f"{prefix}_width_per_length"] = ias_df[f"{prefix}_width"] / ias_df[f"{prefix}_length"]
        ias_df[f"{prefix}_xmax"] = [
            int(x) for x in (ias_df[f"{prefix}_xmax"] - ias_df[f"{prefix}_width_per_length"]).round(0)
        ]

    ias_df[f"{prefix}_x_center"] = [
        int(x) for x in ((ias_df[f"{prefix}_xmax"] - ias_df[f"{prefix}_xmin"]) / 2 + ias_df[f"{prefix}_xmin"]).round(0)
    ]
    ias_df[f"{prefix}_y_center"] = [
        int(x) for x in ((ias_df[f"{prefix}_ymax"] - ias_df[f"{prefix}_ymin"]) / 2 + ias_df[f"{prefix}_ymin"]).round(0)
    ]
    ias_df = ias_df.sort_values([f"{prefix}_y_center", f"{prefix}_xmin"]).reset_index(drop=True)
    unique_midlines = list(np.unique(ias_df[f"{prefix}_y_center"]))
    ias_df["assigned_line"] = [unique_midlines.index(x) for x in ias_df[f"{prefix}_y_center"]]
    ias_df[f"{prefix}_number"] = np.arange(ias_df.shape[0])
    return ias_df


def get_chars_list_from_words_list(ias_df: pd.DataFrame, prefix: str = "word") -> list[dict[str, Any]]:
    """Expand word-level IAS boxes into character-level boxes."""
    ias_df = ias_df.reset_index(drop=True)
    unique_midlines = list(np.unique(ias_df[f"{prefix}_y_center"]))
    chars_list: list[dict[str, Any]] = []
    for (idx, row), (_next_idx, next_row) in zip(ias_df.iterrows(), ias_df.shift(-1).iterrows(), strict=False):
        word = str(row[prefix])
        letter_width = (row[f"{prefix}_xmax"] - row[f"{prefix}_xmin"]) / len(word)
        for i_w, letter in enumerate(word):
            char_dict: dict[str, Any] = dict(
                in_word_number=idx,
                in_word=word,
                char_xmin=round(row[f"{prefix}_xmin"] + i_w * letter_width, 0),
                char_xmax=round(row[f"{prefix}_xmin"] + (i_w + 1) * letter_width, 0),
                char_ymin=row[f"{prefix}_ymin"],
                char_ymax=row[f"{prefix}_ymax"],
                char=letter,
            )
            char_dict["char_x_center"] = int(
                round((char_dict["char_xmax"] - char_dict["char_xmin"]) / 2 + char_dict["char_xmin"])
            )
            char_dict["char_y_center"] = int(
                round((row[f"{prefix}_ymax"] - row[f"{prefix}_ymin"]) / 2 + row[f"{prefix}_ymin"])
            )
            try:
                char_dict["assigned_line"] = unique_midlines.index(char_dict["char_y_center"])
            except Exception as err:
                LOGGER.debug("Error assigning line for char: %s", err)
            chars_list.append(char_dict)

        if chars_list and chars_list[-1]["char"] != " " and row.assigned_line == next_row.assigned_line:
            space_dict: dict[str, Any] = dict(
                char_xmin=chars_list[-1]["char_xmax"],
                char_xmax=round(chars_list[-1]["char_xmax"] + letter_width, 0),
                char_ymin=row[f"{prefix}_ymin"],
                char_ymax=row[f"{prefix}_ymax"],
                char=" ",
            )
            space_dict["char_x_center"] = int(
                round((space_dict["char_xmax"] - space_dict["char_xmin"]) / 2 + space_dict["char_xmin"])
            )
            space_dict["char_y_center"] = int(
                round((row[f"{prefix}_ymax"] - row[f"{prefix}_ymin"]) / 2 + row[f"{prefix}_ymin"])
            )
            try:
                space_dict["assigned_line"] = unique_midlines.index(space_dict["char_y_center"])
            except Exception as err:
                LOGGER.debug("Error assigning line for space char: %s", err)
            chars_list.append(space_dict)

    chars_df = pd.DataFrame(chars_list)
    if not chars_df.empty:
        chars_df.loc[:, ["in_word_number", "in_word"]] = (
            chars_df.loc[:, ["in_word_number", "in_word"]].copy().ffill(axis=0)
        )
    return chars_df.to_dict("records")




def get_chars_list_from_multiline_ias(ias_df: pd.DataFrame, prefix: str = "word") -> list[dict[str, Any]]:
    """Expand multi-word / line-level Experiment Builder IAS regions into character boxes."""
    if ias_df.empty:
        return []
    df = ias_df.copy().reset_index(drop=True)
    # Group regions into visual lines by vertical overlap / (ymin, ymax)
    df = df.sort_values([f"{prefix}_ymin", f"{prefix}_xmin"]).reset_index(drop=True)
    lines_rows: list[list[pd.Series]] = []
    line_bounds: list[tuple[float, float]] = []
    for _, row in df.iterrows():
        ymin, ymax = float(row[f"{prefix}_ymin"]), float(row[f"{prefix}_ymax"])
        placed = False
        for l_idx, (ly0, ly1) in enumerate(line_bounds):
            overlap = min(ymax, ly1) - max(ymin, ly0)
            min_h = max(1.0, min(ymax - ymin, ly1 - ly0))
            if overlap / min_h > 0.5:
                lines_rows[l_idx].append(row)
                line_bounds[l_idx] = (min(ly0, ymin), max(ly1, ymax))
                placed = True
                break
        if not placed:
            lines_rows.append([row])
            line_bounds.append((ymin, ymax))

    attached_punct = (".", ",", ";", ":", "!", "?", "\u201d", "\u2019", "\"")
    cw_samples: list[float] = []
    line_records: list[tuple[int, float, float, float, float, str]] = []

    for l_idx, row_rects in enumerate(lines_rows):
        row_rects.sort(key=lambda r: float(r[f"{prefix}_xmin"]))
        xmin_line = float(row_rects[0][f"{prefix}_xmin"])
        xmax_line = float(row_rects[-1][f"{prefix}_xmax"])
        ymin_line = min(float(r[f"{prefix}_ymin"]) for r in row_rects)
        ymax_line = max(float(r[f"{prefix}_ymax"]) for r in row_rects)
        full_txt = ""
        for idx_r, r in enumerate(row_rects):
            t = str(r[prefix])
            if idx_r > 0 and not t.startswith(attached_punct) and not full_txt.endswith(" "):
                full_txt += " "
            full_txt += t
            if 0 < idx_r < len(row_rects) - 1:
                w = float(r[f"{prefix}_xmax"]) - float(r[f"{prefix}_xmin"])
                next_t = str(row_rects[idx_r + 1][prefix])
                has_left_sp = not t.startswith(attached_punct)
                has_right_sp = not next_t.startswith(attached_punct)
                n_chars = len(t) + 0.5 * has_left_sp + 0.5 * has_right_sp
                if n_chars > 0:
                    cw_samples.append(w / n_chars)
        line_records.append((l_idx, xmin_line, xmax_line, ymin_line, ymax_line, full_txt))

    if cw_samples:
        cw = float(np.median(cw_samples))
        pads = [((xm - xn) - len(txt) * cw) / 2.0 for _, xn, xm, _, _, txt in line_records if len(txt) > 0]
        pad = float(np.median(pads)) if pads else 0.0
    else:
        lens = np.array([len(txt) for *_, txt in line_records if len(txt) > 0], dtype=float)
        ws = np.array([xm - xn for _, xn, xm, _, _, txt in line_records if len(txt) > 0], dtype=float)
        if len(lens) >= 2 and np.ptp(lens) > 0:
            cw, intercept = np.polyfit(lens, ws, 1)
            cw = float(cw)
            pad = float(intercept / 2.0)
        elif len(lens) >= 1 and lens[0] > 0:
            cw = float(ws[0] / lens[0])
            pad = 0.0
        else:
            cw, pad = 12.0, 0.0

    use_per_line_cw = cw <= 0 or pad < 0 or pad > 5.0 * cw
    chars_list: list[dict[str, Any]] = []
    for l_idx, xmin_line, xmax_line, ymin_line, ymax_line, full_txt in line_records:
        if not full_txt:
            continue
        line_cw = (xmax_line - xmin_line) / len(full_txt) if use_per_line_cw else cw
        line_pad = 0.0 if use_per_line_cw else pad
        x_start = xmin_line + line_pad
        y_center = int(round((ymin_line + ymax_line) / 2.0))
        for i_c, ch in enumerate(full_txt):
            c_xmin = round(x_start + i_c * line_cw, 0)
            c_xmax = round(x_start + (i_c + 1) * line_cw, 0)
            chars_list.append(
                {
                    "char": ch,
                    "char_xmin": c_xmin,
                    "char_xmax": c_xmax,
                    "char_ymin": ymin_line,
                    "char_ymax": ymax_line,
                    "char_x_center": int(round((c_xmin + c_xmax) / 2.0)),
                    "char_y_center": y_center,
                    "assigned_line": l_idx,
                }
            )
    return chars_list


def check_values(v1: Any, v2: Any) -> bool | None:
    """Compare two values for equality, returning ``None`` if either is missing."""
    if v1 is None or v2 is None or pd.isna(v1) or pd.isna(v2):
        return None
    return v1 == v2


def _ias_stem(ias_item: Any) -> str:
    if hasattr(ias_item, "name"):
        return Path(ias_item.name).stem
    return Path(str(ias_item)).stem


def asc_lines_to_trials_by_trial_id(
    lines: list[str],
    paragraph_trials_only: bool = True,
    filename: str | Path = "",
    close_gap_between_words: bool = True,
    close_gap_between_lines: bool = True,
    ias_files: list[Any] | dict[str, Any] = (),
    start_trial_at_keyword: str = "START",
    end_trial_at_keyword: str = "END",
    skip_trials_missing_keywords: bool = True,
) -> dict[Any, Any]:
    """Parse raw ASC lines into a structured trials dictionary keyed by trial index."""
    if isinstance(ias_files, dict):
        ias_files_dict = {Path(str(k)).stem.lower(): v for k, v in ias_files.items()}
    elif len(ias_files) > 0:
        ias_files_dict = {_ias_stem(f).lower(): f for f in ias_files}
    else:
        ias_files_dict = {}

    source_dir = Path(filename).parent if isinstance(filename, (str, Path)) and Path(str(filename)).exists() else None
    if hasattr(filename, "name"):
        filename = filename.name
    subject = Path(str(filename)).stem

    y_px: list[float] = []
    x_px: list[float] = []
    calibration_offset: list[float] = []
    calibration_max_error: list[float] = []
    calibration_time: list[float] = []
    calibration_avg_error: list[float] = []
    calibration_method = ""
    trial_var_block_lines = None
    question_answer = None
    question_correct = None
    condition = "UNKNOWN"
    item = "UNKNOWN"
    depend = "UNKNOWN"
    trial_index = None
    fps = None
    display_coords = None
    trial_var_block_idx = -1
    trials_dict: dict[Any, Any] = dict(paragraph_trials=[], paragraph_trial_IDs=[])
    trial_idx = -1
    trial_var_block_start_idx = -1
    removed_trial_ids: list[str] = []
    trial_var_block_lines_list: list[list[str]] = []
    trial_id = ""
    trial_is = "paragraph"
    last_trial_skipped = False

    if "\n".join(map(str.strip, lines)).find("TRIAL_VAR") != -1:
        for idx, line in enumerate(lines):
            if trial_var_block_start_idx == -1 and "MSG" not in line:
                continue
            if "TRIAL_VAR" in line:
                if trial_var_block_start_idx == -1:
                    trial_var_block_start_idx = idx
                continue
            if trial_var_block_start_idx != -1:
                trial_var_block_lines = [x.strip() for x in lines[trial_var_block_start_idx:idx]]
                trial_var_block_lines_list.append(trial_var_block_lines)
            trial_var_block_start_idx = -1
        has_trial_var_lines = len(trial_var_block_lines_list) > 0
    else:
        has_trial_var_lines = False

    for idx, line in enumerate(lines):
        if "MSG" not in line:
            continue
        parts = line.strip().split(" ")
        if "TRIALID" in line:
            trial_id = re.split(r"[ :\t]+", line.strip())[-1]
            trial_id_timestamp = parts[1]
            trial_idx += 1
            if trial_id[0] in ["F", "P", "E"]:
                parse_dict = emf.parse_itemID(trial_id)
                condition = parse_dict["condition"]
                item = parse_dict["item"]
                depend = parse_dict["depend"]
            else:
                parse_dict = {}
            if trial_id[0] == "F":
                trial_is = "question"
            elif trial_id[0] == "P":
                trial_is = "practice"
            else:
                if has_trial_var_lines:
                    trial_var_block_idx += 1
                    trial_var_block_lines = (
                        trial_var_block_lines_list[trial_var_block_idx]
                        if trial_var_block_idx < len(trial_var_block_lines_list)
                        else []
                    )
                    trial_vars: dict[str, str] = {}
                    for tv_line in trial_var_block_lines:
                        if "!V TRIAL_VAR " in tv_line:
                            tv_k, _, tv_v = tv_line.split("!V TRIAL_VAR ", 1)[1].strip().partition(" ")
                            trial_vars[tv_k.strip()] = tv_v.strip()
                    image_lines = [s for s in trial_var_block_lines if "img" in s]
                    if image_lines:
                        item = image_lines[0].split(" ")[-1]
                    cond_lines = [s for s in trial_var_block_lines if "cond" in s]
                    if cond_lines:
                        condition = cond_lines[0].split(" ")[-1]
                    item_lines = [s for s in trial_var_block_lines if "item" in s]
                    if item_lines:
                        item = item_lines[0].split(" ")[-1]
                    trial_index_lines = [s for s in trial_var_block_lines if "Trial_Index" in s]
                    if trial_index_lines:
                        trial_index = trial_index_lines[0].split(" ")[-1]
                    question_key_lines = [s for s in trial_var_block_lines if "QUESTION_KEY_PRESSED" in s]
                    if question_key_lines:
                        question_answer = question_key_lines[0].split(" ")[-1]
                    question_response_lines = [s for s in trial_var_block_lines if " RESPONSE" in s]
                    if question_response_lines:
                        question_answer = question_response_lines[0].split(" ")[-1]
                    question_correct_lines = [
                        s for s in trial_var_block_lines if ("QUESTION_ACCURACY" in s) | (" ACCURACY" in s)
                    ]
                    if question_correct_lines:
                        question_correct = question_correct_lines[0].split(" ")[-1]
                    if trial_vars.get("exp") and trial_vars.get("stim_id"):
                        item = f"{trial_vars['exp']}_{trial_vars['stim_id']}"
                    if trial_vars.get("cond"):
                        condition = trial_vars["cond"]
                    if trial_vars.get("COMP_Q_ACCURACY") in ("0", "1"):
                        question_correct = int(trial_vars["COMP_Q_ACCURACY"])
                    elif trial_vars.get("COMP_Q_ACCURACY") == "-1":
                        question_correct = None

                    trial_is_lines = [s for s in trial_var_block_lines if "trial" in s]
                    is_recycled = trial_vars.get("Trial_Recycled_", "").lower() == "true"
                    is_practice_var = (
                        trial_vars.get("practice", "").lower() in ("1", "true")
                        or trial_vars.get("cond", "").lower().startswith("prac")
                    )
                    if is_recycled:
                        trial_is = "recycled"
                        trial_id = f"recycled_{trial_vars.get('identifier', trial_id)}_{trial_idx}"
                    elif is_practice_var:
                        trial_is = "practice"
                        trial_id = trial_vars.get("identifier", f"practice_{trial_id}")
                    elif trial_vars.get("identifier"):
                        trial_is = "paragraph"
                        cand_id = trial_vars["identifier"]
                        trial_id = f"{cand_id}_{trial_idx}" if cand_id in trials_dict["paragraph_trial_IDs"] else cand_id
                        trials_dict["paragraph_trials"].append(trial_idx)
                        trials_dict["paragraph_trial_IDs"].append(trial_id)
                    elif trial_is_lines:
                        trial_is_line = trial_is_lines[0].split(" ")[-1]
                        if "pract" in trial_is_line or "end" in trial_is_line:
                            trial_is = "practice"
                            trial_id = f"{trial_is}_{trial_id}"
                        else:
                            trial_is = "paragraph"
                            trial_id = f"{condition}_{trial_is}_{trial_id}"
                            trials_dict["paragraph_trials"].append(trial_idx)
                            trials_dict["paragraph_trial_IDs"].append(trial_id)
                    else:
                        trial_is = "paragraph"
                        trial_id = f"{condition}_{trial_is}_{trial_id}_{trial_idx}"
                        trials_dict["paragraph_trials"].append(trial_idx)
                        trials_dict["paragraph_trial_IDs"].append(trial_id)
                else:
                    if len(trial_id) > 1:
                        condition = trial_id[1]
                    trial_is = "paragraph"
                    trials_dict["paragraph_trials"].append(trial_idx)
                    trials_dict["paragraph_trial_IDs"].append(trial_id)

            trials_dict[trial_idx] = dict(
                subject=subject,
                filename=str(filename),
                trial_idx=trial_idx,
                trial_id=trial_id,
                trial_id_idx=idx,
                trial_id_timestamp=trial_id_timestamp,
                trial_is=trial_is,
                trial_var_block_lines=trial_var_block_lines,
                seq=trial_idx,
                item=item,
                depend=depend,
                condition=condition,
                parse_dict=parse_dict,
            )
            if question_answer is not None:
                trials_dict[trial_idx]["question_answer"] = question_answer
            if question_correct is not None:
                trials_dict[trial_idx]["question_correct"] = question_correct
            if trial_index is not None:
                trials_dict[trial_idx]["trial_index"] = trial_index
            last_trial_skipped = False

        elif "TRIAL_RESULT" in line or "stop_trial" in line:
            trials_dict[trial_idx]["trial_result_idx"] = idx
            trials_dict[trial_idx]["trial_result_timestamp"] = int(parts[0].split("\t")[1])
            if len(parts) > 2:
                trials_dict[trial_idx]["trial_result_number"] = int(parts[2])
        elif "QUESTION_ANSWER" in line and not has_trial_var_lines:
            trials_dict[trial_idx]["question_answer_idx"] = idx
            trials_dict[trial_idx]["question_answer_timestamp"] = int(parts[0].split("\t")[1])
            if len(parts) > 2:
                trials_dict[trial_idx]["question_answer_question_trial"] = int(
                    pd.to_numeric(line.strip().split(" ")[-1].strip(), errors="coerce")
                )
        elif "KEYBOARD" in line:
            trials_dict[trial_idx]["keyboard_press_idx"] = idx
            trials_dict[trial_idx]["keyboard_press_timestamp"] = int(parts[0].split("\t")[1])
        elif ("DISPLAY COORDS" in line or "DISPLAY_COORDS" in line) and display_coords is None:
            display_coords = (float(parts[-4]), float(parts[-3]), float(parts[-2]), float(parts[-1]))
        elif "GAZE_COORDS" in line and display_coords is None:
            display_coords = (float(parts[-4]), float(parts[-3]), float(parts[-2]), float(parts[-1]))
        elif "FRAMERATE" in line:
            l_idx = parts.index(METADATA_STRS[2])
            fps = float(parts[l_idx + 1])
        elif "TRIAL ABORTED" in line or "TRIAL REPEATED" in line:
            if not last_trial_skipped:
                if trial_is == "paragraph" and trial_idx in trials_dict["paragraph_trials"]:
                    trials_dict["paragraph_trials"].remove(trial_idx)
                trial_idx -= 1
                removed_trial_ids.append(trial_id)
                last_trial_skipped = True
        elif "IAREA FILE" in line:
            ias_file_ref = parts[-1]
            ias_file_stem = ias_file_ref.split("/")[-1].split("\\")[-1].split(".")[0]
            trials_dict[trial_idx]["ias_file_from_asc"] = ias_file_ref
            trials_dict[trial_idx]["ias_file"] = ias_file_stem
            if item == "UNKNOWN":
                trials_dict[trial_idx]["item"] = ias_file_stem
            trials_dict[trial_idx]["iarea_msg_time"] = _extract_msg_timestamp(line)
        elif "CALIBRATION" in line and "MSG" in line and len(parts) > 3:
            calibration_method = parts[3].strip()
            if trial_idx > -1:
                trials_dict[trial_idx]["calibration_method"] = calibration_method
        elif "VALIDATION" in line and "MSG" in line and "ABORTED" not in line:
            try:
                cal_parts = re.split(r"[ :\t]+", line.strip())
                calibration_time.append(float(cal_parts[1]))
                calibration_avg_error.append(float(cal_parts[9]))
                calibration_max_error.append(float(cal_parts[11]))
                calibration_offset.append(float(cal_parts[14]))
                x_px.append(float(cal_parts[-2].split(",")[0]))
                y_px.append(float(cal_parts[-2].split(",")[1]))
            except Exception:
                LOGGER.debug("Parsing VALIDATION failed for line: %s", line.strip())

    trials_df = pd.DataFrame([trials_dict[i] for i in range(trial_idx) if i in trials_dict])
    if (
        question_correct is None
        and "trial_result_number" in trials_df.columns
        and "question_answer_question_trial" in trials_df.columns
    ):
        trials_df["question_answer_selection"] = trials_df["trial_result_number"].shift(-1).values
        trials_df["correct_trial_answer_would_be"] = trials_df["question_answer_question_trial"].shift(-1).values
        trials_df["question_correct"] = [
            check_values(a, b)
            for a, b in zip(trials_df["question_answer_selection"], trials_df["correct_trial_answer_would_be"], strict=False)
        ]
        for pidx, prow in trials_df.loc[trials_df.trial_is == "paragraph", :].iterrows():
            trials_dict[pidx]["question_correct"] = prow["question_correct"]
            if prow["question_correct"] is not None:
                trials_dict[pidx]["question_answer_selection"] = prow["question_answer_selection"]
                trials_dict[pidx]["correct_trial_answer_would_be"] = prow["correct_trial_answer_would_be"]
            else:
                trials_dict[pidx]["question_answer_selection"] = None
                trials_dict[pidx]["correct_trial_answer_would_be"] = None

    if "question_correct" in trials_df.columns:
        paragraph_trials_df = trials_df.loc[trials_df.trial_is == "paragraph", :]
        overall_qa_counts = paragraph_trials_df["question_correct"].dropna().map(int).value_counts().to_dict()
        overall_qa_normed = (
            paragraph_trials_df["question_correct"].dropna().map(int).value_counts(normalize=True).to_dict()
        )
    else:
        overall_qa_counts = None
        overall_qa_normed = None

    if paragraph_trials_only:
        trials_dict_temp = trials_dict.copy()
        for k in list(trials_dict_temp.keys()):
            if k not in ["paragraph_trials"] + trials_dict_temp["paragraph_trials"]:
                trials_dict.pop(k, None)
        if len(trials_dict_temp["paragraph_trials"]):
            trial_idx = trials_dict_temp["paragraph_trials"][-1]
        else:
            return trials_dict

    trials_dict["display_coords"] = display_coords
    trials_dict["fps"] = fps
    trials_dict["max_trial_idx"] = trial_idx
    trials_dict["overall_question_answer_value_counts"] = overall_qa_counts
    trials_dict["overall_question_answer_value_counts_normed"] = overall_qa_normed

    enum = (
        list(trials_dict["paragraph_trials"])
        if ("paragraph_trials" in trials_dict and paragraph_trials_only)
        else range(trials_dict.get("max_trial_idx", -1) + 1)
    )
    for t_idx in enum:
        if t_idx not in trials_dict:
            continue
        chars_list = list(trials_dict[t_idx].get("chars_list", []))
        if "display_coords" not in trials_dict[t_idx]:
            trials_dict[t_idx]["display_coords"] = trials_dict["display_coords"]
        trials_dict[t_idx]["overall_question_answer_value_counts"] = overall_qa_counts
        trials_dict[t_idx]["overall_question_answer_value_counts_normed"] = overall_qa_normed

        trial_start_idx = trials_dict[t_idx]["trial_id_idx"]
        trial_end_idx = trials_dict[t_idx]["trial_result_idx"]
        trial_lines = lines[trial_start_idx:trial_end_idx]

        if y_px:
            trials_dict[t_idx]["y_px"] = y_px
            trials_dict[t_idx]["x_px"] = x_px
            if "calibration_method" not in trials_dict[t_idx]:
                trials_dict[t_idx]["calibration_method"] = calibration_method
            trials_dict[t_idx]["calibration_offset"] = calibration_offset
            trials_dict[t_idx]["calibration_max_error"] = calibration_max_error
            trials_dict[t_idx]["calibration_time"] = calibration_time
            trials_dict[t_idx]["calibration_avg_error"] = calibration_avg_error

        for idx, line in enumerate(trial_lines):
            parts = line.strip().split(" ")
            if "START" in line and " MSG" not in line:
                trials_dict[t_idx]["text_end_idx"] = trial_start_idx + idx
                trials_dict[t_idx]["start_idx"] = trial_start_idx + idx + 7
                trials_dict[t_idx]["start_time"] = int(parts[0].split("\t")[1])
            elif "END" in line and "ENDBUTTON" not in line and " MSG" not in line:
                trials_dict[t_idx]["end_idx"] = trial_start_idx + idx - 2
                trials_dict[t_idx]["end_time"] = int(parts[0].split("\t")[1])
            elif "MSG" not in line:
                continue
            elif "ENDBUTTON" in line:
                trials_dict[t_idx]["endbutton_idx"] = trial_start_idx + idx
                trials_dict[t_idx]["endbutton_time"] = int(parts[0].split("\t")[1])
            elif "SYNCTIME" in line:
                trials_dict[t_idx]["synctime"] = trial_start_idx + idx
                trials_dict[t_idx]["synctime_time"] = int(parts[0].split("\t")[1])
            elif start_trial_at_keyword not in ("SYNCTIME", "GAZE TARGET ON", "START") and _msg_matches_keyword(line, start_trial_at_keyword):
                if f"{start_trial_at_keyword}_line_idx" not in trials_dict[t_idx]:
                    trials_dict[t_idx][f"{start_trial_at_keyword}_line_idx"] = trial_start_idx + idx
                    trials_dict[t_idx][f"{start_trial_at_keyword}_time"] = _extract_msg_timestamp(line)
            elif end_trial_at_keyword not in ("ENDBUTTON", "END", "KEYBOARD") and _msg_matches_keyword(line, end_trial_at_keyword):
                if f"{end_trial_at_keyword}_line_idx" not in trials_dict[t_idx]:
                    trials_dict[t_idx][f"{end_trial_at_keyword}_line_idx"] = trial_start_idx + idx
                    trials_dict[t_idx][f"{end_trial_at_keyword}_time"] = _extract_msg_timestamp(line)
            elif "GAZE TARGET OFF" in line:
                trials_dict[t_idx]["gaze_targ_off_time"] = int(parts[0].split("\t")[1])
            elif "GAZE TARGET ON" in line:
                trials_dict[t_idx]["gaze_targ_on_time"] = int(parts[0].split("\t")[1])
                trials_dict[t_idx]["gaze_targ_on_time_idx"] = trial_start_idx + idx
            elif "DISPLAY_SENTENCE" in line:
                trials_dict[t_idx]["gaze_targ_on_time"] = int(parts[0].split("\t")[1])
                trials_dict[t_idx]["gaze_targ_on_time_idx"] = trial_start_idx + idx
            elif "DISPLAY TEXT" in line:
                trials_dict[t_idx]["text_start_idx"] = trial_start_idx + idx
            elif "REGION CHAR" in line:
                rg_idx = parts.index("CHAR")
                idx_correction = 0
                if len(parts[rg_idx:]) > 8:
                    char = " "
                    idx_correction = 1
                elif len(parts[rg_idx:]) == 3:
                    char = " "
                    if "REGION CHAR" not in trial_lines[idx + 1]:
                        parts = trial_lines[idx + 1].strip().split(" ")
                        idx_correction = -rg_idx - 4
                else:
                    char = parts[rg_idx + 3]
                try:
                    char_dict = {
                        "char": char,
                        "char_xmin": float(parts[rg_idx + 4 + idx_correction]),
                        "char_ymin": float(parts[rg_idx + 5 + idx_correction]),
                        "char_xmax": float(parts[rg_idx + 6 + idx_correction]),
                        "char_ymax": float(parts[rg_idx + 7 + idx_correction]),
                    }
                    char_dict["char_y_center"] = int(
                        round((char_dict["char_ymax"] - char_dict["char_ymin"]) / 2 + char_dict["char_ymin"])
                    )
                    char_dict["char_x_center"] = int(
                        round((char_dict["char_xmax"] - char_dict["char_xmin"]) / 2 + char_dict["char_xmin"])
                    )
                    chars_list.append(char_dict)
                except Exception as err:
                    LOGGER.debug("char_dict creation failed for parts %s: %s", parts, err)

        missing_start = False
        if start_trial_at_keyword == "SYNCTIME" and "synctime_time" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_start_time"] = trials_dict[t_idx]["synctime_time"]
            trials_dict[t_idx]["trial_start_idx"] = trials_dict[t_idx]["synctime"]
        elif start_trial_at_keyword == "GAZE TARGET ON" and "gaze_targ_on_time" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_start_time"] = trials_dict[t_idx]["gaze_targ_on_time"]
            trials_dict[t_idx]["trial_start_idx"] = trials_dict[t_idx]["gaze_targ_on_time_idx"]
        elif start_trial_at_keyword == "START":
            trials_dict[t_idx]["trial_start_time"] = trials_dict[t_idx]["start_time"]
            trials_dict[t_idx]["trial_start_idx"] = trials_dict[t_idx]["start_idx"]
        elif f"{start_trial_at_keyword}_time" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_start_time"] = trials_dict[t_idx][f"{start_trial_at_keyword}_time"]
            trials_dict[t_idx]["trial_start_idx"] = trials_dict[t_idx][f"{start_trial_at_keyword}_line_idx"]
        else:
            missing_start = True
            trials_dict[t_idx]["trial_start_time"] = trials_dict[t_idx]["start_time"]
            trials_dict[t_idx]["trial_start_idx"] = trials_dict[t_idx]["start_idx"]

        missing_end = False
        if end_trial_at_keyword == "ENDBUTTON" and "endbutton_time" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_end_time"] = trials_dict[t_idx]["endbutton_time"]
            trials_dict[t_idx]["trial_end_idx"] = trials_dict[t_idx]["endbutton_idx"]
        elif end_trial_at_keyword == "END" and "end_idx" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_end_time"] = trials_dict[t_idx]["end_time"]
            trials_dict[t_idx]["trial_end_idx"] = trials_dict[t_idx]["end_idx"]
        elif end_trial_at_keyword == "KEYBOARD" and "keyboard_press_idx" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_end_idx"] = trials_dict[t_idx]["keyboard_press_idx"]
        elif f"{end_trial_at_keyword}_line_idx" in trials_dict[t_idx]:
            trials_dict[t_idx]["trial_end_time"] = trials_dict[t_idx][f"{end_trial_at_keyword}_time"]
            trials_dict[t_idx]["trial_end_idx"] = trials_dict[t_idx][f"{end_trial_at_keyword}_line_idx"]
        else:
            missing_end = True
            trials_dict[t_idx]["trial_end_idx"] = trials_dict[t_idx]["trial_result_idx"]

        if trials_dict[t_idx].get("trial_is") == "recycled" or (
            skip_trials_missing_keywords and (missing_start or missing_end)
        ):
            trials_dict.pop(t_idx, None)
            if t_idx in trials_dict.get("paragraph_trials", []):
                trials_dict["paragraph_trials"].remove(t_idx)
            continue

        if trials_dict[t_idx]["trial_end_idx"] < trials_dict[t_idx]["trial_start_idx"]:
            raise ValueError(f"trial_start_idx is larger than trial_end_idx for trial_idx {t_idx}")

        # Deferred IAS loading (supports multi-period Experiment Builder .ias files and auto-discovery)
        if not chars_list and "ias_file" in trials_dict[t_idx]:
            ias_stem_l = str(trials_dict[t_idx]["ias_file"]).lower()
            ias_source = ias_files_dict.get(ias_stem_l)
            if ias_source is None and source_dir is not None:
                rel_ref = str(trials_dict[t_idx].get("ias_file_from_asc", "")).replace("\\", "/")
                cand_path = source_dir / rel_ref
                if cand_path.exists():
                    ias_source = cand_path
            if ias_source is not None:
                try:
                    target_off = None
                    if "iarea_msg_time" in trials_dict[t_idx] and "trial_start_time" in trials_dict[t_idx]:
                        target_off = int(trials_dict[t_idx]["iarea_msg_time"]) - int(trials_dict[t_idx]["trial_start_time"])
                    ias_df = read_ias_file(ias_source, prefix="word", target_offset_ms=target_off)
                    if not ias_df.empty:
                        trials_dict[t_idx]["words_list"] = ias_df.to_dict("records")
                        is_multiline = ias_df["word"].astype(str).str.contains(r"\s").any()
                        chars_list = (
                            get_chars_list_from_multiline_ias(ias_df, prefix="word")
                            if is_multiline
                            else get_chars_list_from_words_list(ias_df, prefix="word")
                        )
                        trials_dict[t_idx]["chars_list"] = chars_list
                except Exception as err:
                    LOGGER.warning("Reading IAS file %s failed: %s", ias_stem_l, err)

        if chars_list:
            line_ycoords: list[float] = []
            for c_i in range(len(chars_list)):
                chars_list[c_i]["char_y_center"] = round(
                    (chars_list[c_i]["char_ymax"] - chars_list[c_i]["char_ymin"]) / 2 + chars_list[c_i]["char_ymin"],
                    ndigits=0,
                )
                if chars_list[c_i]["char_y_center"] not in line_ycoords:
                    line_ycoords.append(chars_list[c_i]["char_y_center"])
            for c_i in range(len(chars_list)):
                chars_list[c_i]["assigned_line"] = line_ycoords.index(chars_list[c_i]["char_y_center"])

            letter_width_avg = float(
                np.mean([x["char_xmax"] - x["char_xmin"] for x in chars_list if x["char_xmax"] > x["char_xmin"]])
            )
            line_heights = [round(abs(x["char_ymax"] - x["char_ymin"]), 3) for x in chars_list]
            line_xcoords_no_pad = np.unique([x["char_x_center"] for x in chars_list])
            line_ycoords_no_pad = np.unique([x["char_y_center"] for x in chars_list])

            trials_dict[t_idx]["x_char_unique"] = list(line_xcoords_no_pad)
            trials_dict[t_idx]["y_char_unique"] = list(line_ycoords_no_pad)
            x_diff, y_diff = calc_xdiff_ydiff(
                line_xcoords_no_pad, line_ycoords_no_pad, line_heights, allow_multiple_values=False
            )
            trials_dict[t_idx]["x_diff"] = float(x_diff)
            trials_dict[t_idx]["y_diff"] = float(y_diff)
            trials_dict[t_idx]["num_char_lines"] = len(line_ycoords_no_pad)
            trials_dict[t_idx]["letter_width_avg"] = letter_width_avg
            trials_dict[t_idx]["line_heights"] = line_heights

            words_list, chars_list_reconstructed = add_words(chars_list)
            if close_gap_between_words:
                words_list = close_gaps_in_words_list(words_list)
            else:
                chars_df_tmp = pd.DataFrame(chars_list_reconstructed)
                chars_df_tmp.loc[
                    chars_df_tmp["char"] == " ", ["in_word", "in_word_number", "num_letters_from_start_of_word"]
                ] = pd.NA
                chars_list_reconstructed = chars_df_tmp.to_dict("records")
            if close_gap_between_lines:
                chars_list_reconstructed = close_gaps_between_lines(chars_list_reconstructed, prefix="char")
                words_list = close_gaps_between_lines(words_list, prefix="word")
            trials_dict[t_idx]["words_list"] = words_list
            trials_dict[t_idx]["chars_list"] = chars_list_reconstructed

    return trials_dict


asc_lines_to_trials_by_trail_id = asc_lines_to_trials_by_trial_id


def file_to_trials_and_lines(
    uploaded_file: Any,
    asc_encoding: str = "ISO-8859-15",
    close_gap_between_words: bool = True,
    close_gap_between_lines: bool = True,
    paragraph_trials_only: bool = True,
    uploaded_ias_files: list[Any] | dict[str, Any] = (),
    trial_start_keyword: str = "START",
    end_trial_at_keyword: str = "END",
    skip_trials_missing_keywords: bool = True,
) -> tuple[dict[Any, Any], list[str]]:
    """Parse an ASC file into ``(trials_dict, lines)``."""
    lines = get_lines_from_file(uploaded_file, asc_encoding=asc_encoding)
    trials_dict = asc_lines_to_trials_by_trial_id(
        lines,
        paragraph_trials_only=paragraph_trials_only,
        filename=uploaded_file,
        close_gap_between_words=close_gap_between_words,
        close_gap_between_lines=close_gap_between_lines,
        ias_files=uploaded_ias_files,
        start_trial_at_keyword=trial_start_keyword,
        end_trial_at_keyword=end_trial_at_keyword,
        skip_trials_missing_keywords=skip_trials_missing_keywords,
    )

    if "paragraph_trials" not in trials_dict and 0 in trials_dict and "trial_is" in trials_dict[0]:
        trials_dict["paragraph_trials"] = [
            k for k in range(trials_dict["max_trial_idx"]) if trials_dict[k]["trial_is"] == "paragraph"
        ]

    enum = (
        trials_dict["paragraph_trials"]
        if paragraph_trials_only and "paragraph_trials" in trials_dict
        else range(trials_dict.get("max_trial_idx", -1) + 1)
    )
    for k in enum:
        if k in trials_dict and "chars_list" in trials_dict[k]:
            max_line = trials_dict[k]["chars_list"][-1]["assigned_line"]
            words_on_lines: dict[int, list[str]] = {x: [] for x in range(max_line + 1)}
            for x in trials_dict[k]["chars_list"]:
                words_on_lines[x["assigned_line"]].append(x["char"])
            line_list = ["".join(v) for v in words_on_lines.values()]
            sentences_temp = "".join(x["char"] for x in trials_dict[k]["chars_list"])
            sentences = re.split(r"(?<!\w\.\w.)(?<![A-Z]\.)(?<![A-Z][a-z]\.)(?<=\.|\?)", sentences_temp)
            trials_dict[k]["sentence_list"] = [s for s in sentences if len(s) > 0]
            trials_dict[k]["line_list"] = line_list
            trials_dict[k]["text"] = "\n".join(line_list)
            trials_dict[k]["max_line"] = max_line

    return trials_dict, lines


def asc_to_trial_ids(
    asc_file: Any,
    close_gap_between_words: bool,
    close_gap_between_lines: bool,
    paragraph_trials_only: bool,
    ias_files: list[Any] | dict[str, Any],
    trial_start_keyword: str,
    end_trial_at_keyword: str,
    asc_encoding: str = "ISO-8859-15",
    skip_trials_missing_keywords: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str], dict[Any, Any]]:
    """Return ``(trials_by_ids, lines, trials_dict)`` for an ASC file."""
    trials_dict, lines = file_to_trials_and_lines(
        asc_file,
        asc_encoding=asc_encoding,
        close_gap_between_words=close_gap_between_words,
        close_gap_between_lines=close_gap_between_lines,
        paragraph_trials_only=paragraph_trials_only,
        uploaded_ias_files=ias_files,
        trial_start_keyword=trial_start_keyword,
        end_trial_at_keyword=end_trial_at_keyword,
        skip_trials_missing_keywords=skip_trials_missing_keywords,
    )
    enum = (
        trials_dict["paragraph_trials"]
        if paragraph_trials_only and "paragraph_trials" in trials_dict
        else range(trials_dict.get("max_trial_idx", -1) + 1)
    )
    trials_by_ids = {trials_dict[idx]["trial_id"]: trials_dict[idx] for idx in enum if idx in trials_dict}
    return trials_by_ids, lines, trials_dict


def get_trials_list(
    asc_file: Any,
    close_gap_between_words: bool,
    close_gap_between_lines: bool,
    paragraph_trials_only: bool,
    ias_files: list[Any] | dict[str, Any],
    trial_start_keyword: str,
    end_trial_at_keyword: str,
    *,
    skip_trials_missing_keywords: bool = True,
    asc_encoding: str = "ISO-8859-15",
    metadata_output_dir: Path | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]], list[str], Any, dict[Any, Any]]:
    """Parse an ASC file and optionally write a compact metadata overview JSON."""
    stem = Path(asc_file.name).stem if hasattr(asc_file, "name") else Path(str(asc_file)).stem
    trials_by_ids, lines, trials_dict = asc_to_trial_ids(
        asc_file,
        close_gap_between_words=close_gap_between_words,
        close_gap_between_lines=close_gap_between_lines,
        paragraph_trials_only=paragraph_trials_only,
        ias_files=ias_files,
        trial_start_keyword=trial_start_keyword,
        end_trial_at_keyword=end_trial_at_keyword,
        asc_encoding=asc_encoding,
        skip_trials_missing_keywords=skip_trials_missing_keywords,
    )
    trial_keys = list(trials_by_ids.keys())
    if metadata_output_dir is not None:
        offload_list = {
            "gaze_df",
            "dffix",
            "chars_df",
            "saccade_df",
            "x_char_unique",
            "line_heights",
            "chars_list",
            "words_list",
            "dffix_sacdf_popEye",
            "fixdf_popEye",
            "sacdf_popEye",
            "combined_df",
            "events_df",
        }
        trials_dict_cut_down: dict[Any, Any] = {}
        for k_outer, v_outer in trials_dict.items():
            if isinstance(v_outer, dict):
                trials_dict_cut_down[k_outer] = {
                    prop: val for prop, val in v_outer.items() if prop not in offload_list
                }
            else:
                trials_dict_cut_down[k_outer] = v_outer
        save_trial_to_json(trials_dict_cut_down, savename=Path(metadata_output_dir) / f"{stem}_metadata_overview.json")
    return trial_keys, trials_by_ids, lines, asc_file, trials_dict


def get_events_df_from_lines_and_trial_selection(
    trial: dict[str, Any],
    trial_lines: list[str],
    discard_fixations_without_sfix: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Extract raw gaze samples, fixations, saccades, and blinks for a single trial."""
    line_dicts: list[dict[str, Any]] = []
    fixations_dicts: list[dict[str, Any]] = []
    events_dicts: list[dict[str, Any]] = []
    blink_started = False
    fixation_started = False
    esac_count = 0
    efix_count = 0
    sfix_count = 0
    sblink_count = 0
    eblink_times: list[float] = []

    eye_to_use = "R"
    for line in trial_lines:
        if "EFIX R" in line:
            eye_to_use = "R"
            break
        if "EFIX L" in line:
            eye_to_use = "L"
            break

    for line in trial_lines:
        parts = [x.strip() for x in line.split("\t")]
        if f"EFIX {eye_to_use}" in line:
            efix_count += 1
            if fixation_started:
                had_sfix = True
                if parts[1] == "." and parts[2] == ".":
                    continue
                fixation_started = False
            else:
                had_sfix = False
            fix_dict = {
                "fixation_number": efix_count,
                "start_time": float(pd.to_numeric(parts[0].split()[-1].strip(), errors="coerce")),
                "end_time": float(pd.to_numeric(parts[1].strip(), errors="coerce")),
                "duration": float(pd.to_numeric(parts[2].strip(), errors="coerce")),
                "x": float(pd.to_numeric(parts[3].strip(), errors="coerce")),
                "y": float(pd.to_numeric(parts[4].strip(), errors="coerce")),
                "pupil_size": float(pd.to_numeric(parts[5].strip(), errors="coerce")),
                "had_SFIX_before_it": had_sfix,
                "msg": "FIX",
            }
            if not discard_fixations_without_sfix or had_sfix:
                fixations_dicts.append(fix_dict)
                events_dicts.append(
                    {
                        "num": efix_count - 1,
                        "start": fix_dict["start_time"],
                        "stop": fix_dict["end_time"],
                        "duration": fix_dict["duration"],
                        "xs": fix_dict["x"],
                        "xe": None,
                        "ys": fix_dict["y"],
                        "ye": None,
                        "ampl": None,
                        "pv": None,
                        "pupil_size": fix_dict["pupil_size"],
                        "msg": "FIX",
                    }
                )
            if len(fixations_dicts) >= 2:
                assert fixations_dicts[-1]["start_time"] > fixations_dicts[-2]["start_time"], "start times not in order"
        elif f"SFIX {eye_to_use}" in line:
            sfix_count += 1
            fixation_started = True
        elif f"SBLINK {eye_to_use}" in line:
            sblink_count += 1
            blink_started = True
        elif f"EBLINK {eye_to_use}" in line:
            blink_started = False
            events_dicts.append(
                {
                    "num": len(eblink_times),
                    "start": float(pd.to_numeric(parts[0].split()[-1].strip(), errors="coerce")),
                    "stop": float(pd.to_numeric(parts[1].strip(), errors="coerce")),
                    "duration": float(pd.to_numeric(parts[2].strip(), errors="coerce")),
                    "xs": None,
                    "xe": None,
                    "ys": None,
                    "ye": None,
                    "ampl": None,
                    "pv": None,
                    "pupil_size": None,
                    "msg": "BLINK",
                }
            )
            eblink_times.append(float(pd.to_numeric(parts[-1], errors="coerce")))
        elif "ESACC" in line:
            events_dicts.append(
                {
                    "num": esac_count,
                    "start": float(pd.to_numeric(parts[0].split()[-1].strip(), errors="coerce")),
                    "stop": float(pd.to_numeric(parts[1].strip(), errors="coerce")),
                    "duration": float(pd.to_numeric(parts[2].strip(), errors="coerce")),
                    "xs": float(pd.to_numeric(parts[3].strip(), errors="coerce")),
                    "ys": float(pd.to_numeric(parts[4].strip(), errors="coerce")),
                    "xe": float(pd.to_numeric(parts[5].strip(), errors="coerce")),
                    "ye": float(pd.to_numeric(parts[6].strip(), errors="coerce")),
                    "ampl": float(pd.to_numeric(parts[7].strip(), errors="coerce")),
                    "pv": float(pd.to_numeric(parts[8].strip(), errors="coerce")),
                    "pupil_size": None,
                    "msg": "SAC",
                }
            )
            esac_count += 1

        if not blink_started and not any(x in line for x in EVENT_STRS):
            if len(parts) < 3 or (parts[1] == "." and parts[2] == "."):
                continue
            line_dicts.append(
                {
                    "idx": float(pd.to_numeric(parts[0].strip(), errors="coerce")),
                    "x": float(pd.to_numeric(parts[1].strip(), errors="coerce")),
                    "y": float(pd.to_numeric(parts[2].strip(), errors="coerce")),
                    "p": float(pd.to_numeric(parts[3].strip(), errors="coerce")),
                    "part_of_fixation": fixation_started,
                    "fixation_number": sfix_count,
                    "part_of_blink": blink_started,
                    "blink_number": sblink_count,
                }
            )

    trial["eblink_times"] = eblink_times
    df = pd.DataFrame(line_dicts)
    df["x_smoothed"] = np.convolve(df.x, np.ones((5,)) / 5, mode="same")
    df["y_smoothed"] = np.convolve(df.y, np.ones((5,)) / 5, mode="same")
    df["time"] = df["idx"] - df["idx"].iloc[0]
    df = pf.compute_velocity(df)

    events_df = pd.DataFrame(events_dicts)
    events_df["start_uncorrected"] = events_df.start
    events_df["stop_uncorrected"] = events_df.stop
    events_df["start"] = events_df.start - trial["trial_start_time"]
    events_df["stop"] = events_df.stop - trial["trial_start_time"]
    events_df["start"] = events_df["start"].clip(0, events_df["start"].max())
    events_df.sort_values(by="start", inplace=True)
    events_df.reset_index(drop=True, inplace=True)
    events_df = pf.event_long(events_df)
    events_df["duration"] = events_df["stop"] - events_df["start"]

    trial["efix_count"] = efix_count
    trial["eye_to_use"] = eye_to_use
    trial["sfix_count"] = sfix_count
    trial["sblink_count"] = sblink_count
    return trial, df, events_df


def get_raw_events_df_and_trial(
    trial: dict[str, Any],
    discard_fixations_without_sfix: bool,
    *,
    plots_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build raw events and character stimulus DataFrames for a parsed ASC trial."""
    from gazegenie.measures.aggregate import add_popEye_cols_to_chars_df
    from gazegenie.plotting import get_plot_props

    fname = Path(str(trial["filename"])).stem
    trial_id = trial["trial_id"]
    trial_lines = trial.pop("trial_lines")

    base_plots = Path(plots_dir) if plots_dir is not None else Path("plots")
    trial["plot_file"] = str(base_plots / f"{fname}_{trial_id}_2ndInput_chars_channel_sep.png")

    trial, df, events_df = get_events_df_from_lines_and_trial_selection(
        trial, trial_lines, discard_fixations_without_sfix
    )
    trial["gaze_df"] = df
    font, font_size, dpi, screen_res = get_plot_props(trial)
    trial["font"] = font
    trial["font_size"] = font_size
    trial["dpi"] = dpi
    trial["screen_res"] = screen_res

    if "chars_list" in trial:
        chars_df = add_popEye_cols_to_chars_df(pd.DataFrame(trial["chars_list"]))
        if "index" not in chars_df.columns:
            chars_df.reset_index(inplace=True)
        trial["chars_df"] = chars_df
        trial["y_char_unique"] = list(chars_df.char_y_center.sort_values().unique())
    return reorder_columns(events_df), trial


def collect_asc_inputs(inputs: Any, extract_dir: Path | None = None) -> list[Any]:
    """Expand paths, directories, and zip/tar archives into a list of ASC sources."""
    items = inputs if isinstance(inputs, (list, tuple)) else [inputs]
    asc_files: list[Any] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = Path(item)
            if p.is_dir():
                asc_files.extend(sorted(p.glob("*.asc")))
            elif p.suffix.lower() == ".zip":
                target = (extract_dir or p.parent) / p.stem
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(target)
                asc_files.extend(sorted(target.rglob("*.asc")))
            elif p.suffix.lower() == ".tar":
                target = (extract_dir or p.parent) / p.stem
                target.mkdir(parents=True, exist_ok=True)
                shutil.unpack_archive(p, target, "tar")
                asc_files.extend(sorted(target.rglob("*.asc")))
            elif p.suffix.lower() == ".asc":
                asc_files.append(p)
            else:
                LOGGER.warning("Unsupported ASC input file: %s", p)
        elif hasattr(item, "name"):
            name = str(item.name).lower()
            if name.endswith(".zip"):
                target = (extract_dir or Path("unzipped")) / Path(item.name).stem
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(item, "r") as zf:
                    zf.extractall(target)
                asc_files.extend(sorted(target.rglob("*.asc")))
            elif name.endswith(".tar"):
                target = (extract_dir or Path("unzipped")) / Path(item.name).stem
                target.mkdir(parents=True, exist_ok=True)
                shutil.unpack_archive(item, target, "tar")
                asc_files.extend(sorted(target.rglob("*.asc")))
            elif name.endswith(".asc"):
                asc_files.append(item)
            else:
                LOGGER.warning("Unsupported ASC stream: %s", item.name)
    return asc_files


def collect_ias_inputs(
    ias_inputs: Any,
    *,
    extract_dir: Path | None = None,
) -> list[Any]:
    """Expand paths, directories, archives (.zip/.tar), or file-like streams into a list of IAS sources."""
    if not ias_inputs:
        return []
    items = ias_inputs if isinstance(ias_inputs, (list, tuple)) else [ias_inputs]
    ias_files: list[Any] = []
    for item in items:
        if isinstance(item, (str, Path)):
            p = Path(item)
            if p.is_dir():
                ias_files.extend(sorted(p.rglob("*.ias")))
            elif p.suffix.lower() == ".zip":
                target = (extract_dir or p.parent) / p.stem
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(target)
                ias_files.extend(sorted(target.rglob("*.ias")))
            elif p.suffix.lower() == ".tar":
                target = (extract_dir or p.parent) / p.stem
                target.mkdir(parents=True, exist_ok=True)
                shutil.unpack_archive(p, target, "tar")
                ias_files.extend(sorted(target.rglob("*.ias")))
            elif p.suffix.lower() == ".ias":
                ias_files.append(p)
        elif hasattr(item, "name"):
            name = str(item.name).lower()
            if name.endswith(".zip"):
                target = (extract_dir or Path("unzipped_ias")) / Path(item.name).stem
                target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(item, "r") as zf:
                    zf.extractall(target)
                ias_files.extend(sorted(target.rglob("*.ias")))
            elif name.endswith(".tar"):
                target = (extract_dir or Path("unzipped_ias")) / Path(item.name).stem
                target.mkdir(parents=True, exist_ok=True)
                shutil.unpack_archive(item, target, "tar")
                ias_files.extend(sorted(target.rglob("*.ias")))
            else:
                ias_files.append(item)
        else:
            ias_files.append(item)
    return ias_files


def resolve_asc_and_ias_bundle(
    asc_source: Any,
    ias_inputs: Any = None,
    *,
    extract_dir: Path,
) -> tuple[Any, list[Any]]:
    """Resolve a single ASC path/stream (or .zip/.tar bundle) and any accompanying IAS files."""
    ias_list = collect_ias_inputs(ias_inputs, extract_dir=extract_dir / "ias_bundle")
    is_archive = False
    if isinstance(asc_source, (str, Path)):
        is_archive = Path(asc_source).suffix.lower() in (".zip", ".tar")
    elif hasattr(asc_source, "name"):
        is_archive = str(asc_source.name).lower().endswith((".zip", ".tar"))

    if not is_archive:
        return asc_source, ias_list

    bundle_dir = extract_dir / "asc_bundle"
    asc_files = collect_asc_inputs(asc_source, extract_dir=bundle_dir)
    if not asc_files:
        raise FileNotFoundError("No .asc file found inside the uploaded archive.")
    bundled_ias = sorted(bundle_dir.rglob("*.ias"))
    return asc_files[0], [*bundled_ias, *ias_list]


_SYSTEM_MSG_PREFIXES: tuple[str, ...] = (
    "!V",
    "!MODE",
    "!CAL",
    "RECCFG",
    "ELCLCFG",
    "GAZE_COORDS",
    "THRESHOLDS",
    "ELCL_",
    "CAMERA_",
    "PUPIL_",
    "DISPLAY_COORDS",
    "DISPLAY COORDS",
    "REGION CHAR",
    "TRIALID",
    "TRIAL_RESULT",
    "FRAMERATE",
    "CALIBRATION",
    "VALIDATE",
    "DRIFTCORRECT",
    "IAREA",
    "DRAW_LIST",
    "TRIAL_VAR",
    "TRIAL ABORTED",
    "TRIAL REPEATED",
    "NULL_CLEAR_INPUT",
    "Prepare_sequence",
)


def _read_asc_lines_for_discovery(asc_source: Any, asc_encoding: str = "ISO-8859-15") -> list[str]:
    if isinstance(asc_source, (str, Path)):
        p = Path(asc_source)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                asc_names = sorted(n for n in zf.namelist() if n.lower().endswith(".asc"))
                if not asc_names:
                    return []
                return zf.read(asc_names[0]).decode(asc_encoding, errors="replace").splitlines()
        return p.read_text(encoding=asc_encoding, errors="replace").splitlines()

    if hasattr(asc_source, "name") and str(asc_source.name).lower().endswith(".zip"):
        raw_bytes = asc_source.getvalue() if hasattr(asc_source, "getvalue") else asc_source.read()
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            asc_names = sorted(n for n in zf.namelist() if n.lower().endswith(".asc"))
            if not asc_names:
                return []
            return zf.read(asc_names[0]).decode(asc_encoding, errors="replace").splitlines()

    if hasattr(asc_source, "getvalue"):
        raw = asc_source.getvalue()
        text = raw.decode(asc_encoding, errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        return text.splitlines()

    if hasattr(asc_source, "read"):
        pos = asc_source.tell() if hasattr(asc_source, "tell") else None
        raw = asc_source.read()
        if pos is not None and hasattr(asc_source, "seek"):
            asc_source.seek(pos)
        text = raw.decode(asc_encoding, errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        return text.splitlines()

    return []


def discover_asc_messages(asc_source: Any, *, asc_encoding: str = "ISO-8859-15") -> dict[str, Any]:
    """Scan an ASC file/stream/zip for event ``MSG`` keywords and suggest start/end interest periods."""
    lines = _read_asc_lines_for_discovery(asc_source, asc_encoding=asc_encoding)
    if not lines:
        return {"total_trials": 0, "messages": [], "suggested_periods": []}

    trial_blocks: list[list[str]] = []
    cur_block: list[str] = []
    in_trial = False
    for line in lines:
        if "TRIALID " in line or "\tTRIALID" in line:
            if cur_block:
                trial_blocks.append(cur_block)
            cur_block = [line]
            in_trial = True
        elif in_trial:
            cur_block.append(line)
            if "TRIAL_RESULT" in line or "stop_trial" in line:
                trial_blocks.append(cur_block)
                cur_block = []
                in_trial = False
    if cur_block:
        trial_blocks.append(cur_block)

    total_trials = len(trial_blocks)
    if total_trials == 0:
        return {"total_trials": 0, "messages": [], "suggested_periods": []}

    kw_trials: dict[str, set[int]] = collections.defaultdict(set)
    kw_positions: dict[str, list[float]] = collections.defaultdict(list)

    for t_idx, block in enumerate(trial_blocks):
        b_len = max(1, len(block) - 1)
        for l_idx, line in enumerate(block):
            if not line.startswith("MSG"):
                continue
            payload = _msg_payload(line)
            if not payload or payload.isdigit():
                continue
            if len(payload.split()) > 5:
                continue
            if any(payload.startswith(pref) for pref in _SYSTEM_MSG_PREFIXES):
                continue
            kw_trials[payload].add(t_idx)
            kw_positions[payload].append(l_idx / b_len)

    messages: list[dict[str, Any]] = []
    for kw, t_set in kw_trials.items():
        med_pos = float(statistics.median(kw_positions[kw]))
        cnt = len(t_set)
        messages.append(
            {
                "keyword": kw,
                "trial_count": cnt,
                "total_trials": total_trials,
                "median_pos": med_pos,
                "label": f"{kw} ({cnt}/{total_trials} trials)",
            }
        )
    messages.sort(key=lambda m: (m["median_pos"], -m["trial_count"], m["keyword"]))

    kw_set = {m["keyword"] for m in messages}
    pos_map = {m["keyword"]: m["median_pos"] for m in messages}
    suggested_periods: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(s_kw: str, e_kw: str) -> None:
        if s_kw in kw_set and e_kw in kw_set and (s_kw, e_kw) not in seen_pairs:
            both = len(kw_trials[s_kw] & kw_trials[e_kw])
            if both > 0:
                seen_pairs.add((s_kw, e_kw))
                suggested_periods.append(
                    {
                        "start": s_kw,
                        "end": e_kw,
                        "trial_count": both,
                        "total_trials": total_trials,
                        "label": f"{s_kw} → {e_kw} ({both}/{total_trials} trials)",
                    }
                )

    for s_kw in ("SYNCTIME", "GAZE TARGET ON"):
        for e_kw in ("ENDBUTTON", "KEYBOARD"):
            _add_pair(s_kw, e_kw)

    display_kws = [m["keyword"] for m in messages if m["keyword"].startswith("DISPLAY_") and not m["keyword"].endswith("_DRIFTCHECK")]
    key_kws = [m["keyword"] for m in messages if m["keyword"].startswith("KEY_")]
    for d_kw in display_kws:
        stem = d_kw[len("DISPLAY_") :]
        stem_tokens = [tok for tok in stem.split("_") if tok]
        following_keys = [k for k in key_kws if pos_map[k] >= pos_map[d_kw]]
        if not following_keys:
            continue
        best_key = max(
            following_keys,
            key=lambda k: (
                sum(1 for tok in stem_tokens if tok in k.split("_")) + (1 if stem_tokens and stem_tokens[-1] in k.split("_") else 0),
                -abs(pos_map[k] - pos_map[d_kw]),
            ),
        )
        _add_pair(d_kw, best_key)

    return {
        "total_trials": total_trials,
        "messages": messages,
        "suggested_periods": suggested_periods,
    }
