"""Tesseract OCR stimulus extraction and SHA-256 disk caching (no Streamlit dependencies)."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import pytesseract
from PIL import Image, ImageDraw

from gazegenie.constants import DEFAULT_OCR_CONFIG

LOGGER = logging.getLogger(__name__)

if os.name == "nt":
    if os.environ.get("TESSDATA_PREFIX") is None:
        _win_tessdata = "C:/Program Files/Tesseract-OCR/tessdata/"
        if Path(_win_tessdata).exists():
            os.environ["TESSDATA_PREFIX"] = _win_tessdata
    _win_cmd = r"c:/Program Files/Tesseract-OCR/tesseract.exe"
    if Path(_win_cmd).exists():
        pytesseract.pytesseract.tesseract_cmd = _win_cmd
else:
    if Path("/usr/bin/tesseract").exists():
        pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"


def recognize_text(
    image_path: str | Path | BytesIO | Any,
    tesseract_config: str = DEFAULT_OCR_CONFIG,
) -> pd.DataFrame:
    """Perform OCR on an image and return a character-level bounding box DataFrame."""
    image = Image.open(image_path).convert("RGB")
    if hasattr(image_path, "name"):
        im_name = image_path.name
    else:
        im_name = str(image_path)
    image_height = image.height
    trial_id = os.path.splitext(os.path.basename(im_name))[0]

    data_words = pytesseract.image_to_data(image, config=tesseract_config)
    data_chars = pytesseract.image_to_boxes(image, config=tesseract_config)

    df_words = pd.read_csv(io.StringIO(data_words), sep="\t", quoting=csv.QUOTE_NONE)
    df_chars = pd.read_csv(
        io.StringIO(data_chars),
        sep=" ",
        header=None,
        names=["char", "left", "top", "right", "bottom", "unknown"],
    )

    for index, row in df_chars.iterrows():
        original_top = int(row["top"])
        original_bottom = int(row["bottom"])
        df_chars.at[index, "top"] = image_height - original_bottom
        df_chars.at[index, "bottom"] = image_height - original_top

    space_rows: list[dict[str, Any]] = []
    grouped_lines = df_words.groupby(["block_num", "par_num", "line_num"])
    for (_block_num, _par_num, _line_num), line_words_df in grouped_lines:
        sorted_words = line_words_df.sort_values(by="left")
        previous_word = None
        for _index, current_word in sorted_words.iterrows():
            if previous_word is not None:
                space_left = int(previous_word["left"]) + int(previous_word["width"])
                space_width = int(current_word["left"]) - space_left
                if space_width > 0:
                    space_rows.append(
                        {
                            "level": 5,
                            "page_num": int(current_word["page_num"]),
                            "block_num": int(current_word["block_num"]),
                            "par_num": int(current_word["par_num"]),
                            "line_num": int(current_word["line_num"]),
                            "word_num": int(previous_word["word_num"]),
                            "left": space_left,
                            "top": int(previous_word["top"]),
                            "width": space_width,
                            "height": int(previous_word["height"]),
                            "conf": 0,
                            "text": " ",
                        }
                    )
            previous_word = current_word

    df_spaces = pd.DataFrame(
        space_rows,
        columns=[
            "level",
            "page_num",
            "block_num",
            "par_num",
            "line_num",
            "word_num",
            "left",
            "top",
            "width",
            "height",
            "conf",
            "text",
        ],
    )

    word_char_rows: list[dict[str, Any]] = []
    for _index_word, row_word in df_words.iterrows():
        if isinstance(row_word["text"], str) and row_word["text"].strip() and row_word["level"] == 5:
            word_left = int(row_word["left"])
            word_top = int(row_word["top"])
            word_width = int(row_word["width"])
            word_height = int(row_word["height"])
            word_right = word_left + word_width
            word_bottom = word_top + word_height
            word_text = row_word["text"]

            char_index_in_word = 0
            relevant_chars = df_chars[
                (df_chars["left"] >= word_left)
                & (df_chars["right"] <= word_right)
                & (df_chars["top"] >= word_top)
                & (df_chars["bottom"] <= word_bottom)
            ].sort_values(by="left")
            previous_char_right = word_left

            for _index_char, row_char in relevant_chars.iterrows():
                char_text = row_char["char"]
                char_left = previous_char_right
                char_right = min(int(row_char["right"]), word_right)
                if char_left > char_right:
                    char_right = int(row_char["right"])
                char_top = word_top
                char_bottom = word_bottom

                word_char_rows.append(
                    {
                        "char": char_text,
                        "char_xmin": int(round(char_left)),
                        "char_ymin": int(round(char_top)),
                        "char_xmax": int(round(char_right)),
                        "char_ymax": int(round(char_bottom)),
                        "block": int(row_word["block_num"]),
                        "paragraph": int(row_word["par_num"]),
                        "line_number": int(row_word["line_num"]),
                        "word_nr": int(row_word["word_num"]),
                        "letter_nr": int(char_index_in_word),
                        "word": word_text,
                        "char_x_center": int(round((char_left + char_right) / 2)),
                        "char_y_center": int(round((char_top + char_bottom) / 2)),
                        "assigned_line": None,
                        "trial_id": trial_id,
                    }
                )
                char_index_in_word += 1
                previous_char_right = char_right

            spaces_following_word = df_spaces[
                (df_spaces["word_num"] == int(row_word["word_num"]))
                & (df_spaces["line_num"] == int(row_word["line_num"]))
                & (df_spaces["block_num"] == int(row_word["block_num"]))
                & (df_spaces["par_num"] == int(row_word["par_num"]))
            ]
            for _index_space, row_space in spaces_following_word.iterrows():
                word_char_rows.append(
                    {
                        "char": " ",
                        "char_xmin": int(round(row_space["left"])),
                        "char_ymin": int(round(row_space["top"])),
                        "char_xmax": int(round(row_space["left"] + row_space["width"])),
                        "char_ymax": int(round(row_space["top"] + row_space["height"])),
                        "block": int(row_space["block_num"]),
                        "paragraph": int(row_space["par_num"]),
                        "line_number": int(row_space["line_num"]),
                        "word_nr": int(row_space["word_num"]),
                        "letter_nr": int(char_index_in_word),
                        "word": word_text,
                        "char_x_center": int(round((row_space["left"] + row_space["left"] + row_space["width"]) / 2)),
                        "char_y_center": int(round((row_space["top"] + row_space["top"] + row_space["height"]) / 2)),
                        "assigned_line": None,
                        "trial_id": trial_id,
                    }
                )
                char_index_in_word += 1

    df_word_chars = pd.DataFrame(
        word_char_rows,
        columns=[
            "char",
            "char_xmin",
            "char_ymin",
            "char_xmax",
            "char_ymax",
            "block",
            "paragraph",
            "line_number",
            "word_nr",
            "letter_nr",
            "word",
            "char_x_center",
            "char_y_center",
            "assigned_line",
            "trial_id",
        ],
    )
    if df_word_chars.empty:
        return df_word_chars

    df_word_chars["assigned_line"] = 0
    line_counter = 1
    for block_num in sorted(df_word_chars["block"].unique()):
        for par_num in sorted(df_word_chars.loc[df_word_chars["block"] == block_num, "paragraph"].unique()):
            for line_num in sorted(
                df_word_chars.loc[
                    (df_word_chars["block"] == block_num) & (df_word_chars["paragraph"] == par_num),
                    "line_number",
                ].unique()
            ):
                line_mask = (
                    (df_word_chars["line_number"] == line_num)
                    & (df_word_chars["paragraph"] == par_num)
                    & (df_word_chars["block"] == block_num)
                )
                df_word_chars.loc[line_mask, "assigned_line"] = line_counter
                line_counter += 1

    for assigned_line in df_word_chars["assigned_line"].unique():
        line_mask = df_word_chars["assigned_line"] == assigned_line
        min_top = df_word_chars.loc[line_mask, "char_ymin"].min()
        max_bottom = df_word_chars.loc[line_mask, "char_ymax"].max()
        new_y_center = (min_top + max_bottom) / 2
        df_word_chars.loc[line_mask, "char_ymin"] = int(round(min_top))
        df_word_chars.loc[line_mask, "char_ymax"] = int(round(max_bottom))
        df_word_chars.loc[line_mask, "char_y_center"] = int(round(new_y_center))

    int_columns = [
        "char_xmin",
        "char_ymin",
        "char_xmax",
        "char_ymax",
        "block",
        "paragraph",
        "line_number",
        "word_nr",
        "letter_nr",
        "char_x_center",
        "char_y_center",
        "assigned_line",
    ]
    for col in int_columns:
        df_word_chars[col] = df_word_chars[col].astype(int)

    return df_word_chars


def draw_char_boxes(
    image_path: str | Path,
    df_word_chars: pd.DataFrame,
    output_path: str | Path = "output_boxes_combined.png",
) -> None:
    """Draw bounding boxes around characters on an image and save to ``output_path``."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for _index, row in df_word_chars.iterrows():
        draw.rectangle(
            [(int(row["char_xmin"]), int(row["char_ymin"])), (int(row["char_xmax"]), int(row["char_ymax"]))],
            outline="purple",
            width=1,
        )
    image.save(output_path)


def read_image_bytes(image_obj: Any) -> bytes:
    """Read raw bytes from a path, UploadedFile, or binary stream."""
    if hasattr(image_obj, "getvalue"):
        image_bytes = image_obj.getvalue()
    elif isinstance(image_obj, (str, Path)):
        image_bytes = Path(image_obj).read_bytes()
    elif hasattr(image_obj, "read"):
        previous_pos = image_obj.tell() if hasattr(image_obj, "tell") else None
        if hasattr(image_obj, "seek"):
            image_obj.seek(0)
        image_bytes = image_obj.read()
        if previous_pos is not None and hasattr(image_obj, "seek"):
            image_obj.seek(previous_pos)
    else:
        raise TypeError(f"Unsupported image object type for OCR: {type(image_obj)}")

    if hasattr(image_obj, "seek"):
        image_obj.seek(0)

    if not isinstance(image_bytes, (bytes, bytearray)):
        raise ValueError("Could not read image as bytes for OCR caching")
    return bytes(image_bytes)


def get_cached_or_run_ocr(
    image_obj: Any,
    *,
    cache_dir: Path | None = None,
    tesseract_config: str = DEFAULT_OCR_CONFIG,
    image_name: str | None = None,
    trial_label: str | None = None,
) -> pd.DataFrame:
    """Return cached OCR character boxes for ``image_obj`` or run Tesseract and cache atomically."""
    image_bytes = read_image_bytes(image_obj)
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    target_cache_dir = Path(cache_dir) if cache_dir is not None else Path("results/ocr_cache")
    target_cache_dir.mkdir(parents=True, exist_ok=True)

    if tesseract_config == DEFAULT_OCR_CONFIG:
        cache_name = f"{image_hash}.csv"
    else:
        cfg_hash = hashlib.sha256(tesseract_config.encode("utf-8")).hexdigest()[:8]
        cache_name = f"{image_hash}_{cfg_hash}.csv"
    cache_file = target_cache_dir / cache_name

    if cache_file.exists():
        LOGGER.info("OCR cache hit for %s (%s)", trial_label or image_name or image_hash[:12], cache_file.name)
        return pd.read_csv(cache_file)

    start_time_ocr = time.time()
    image_stream = BytesIO(image_bytes)
    image_stream.name = image_name or getattr(image_obj, "name", f"{image_hash}.png")
    stim_df_raw = recognize_text(image_stream, tesseract_config=tesseract_config)

    tmp_cache = target_cache_dir / f".{cache_name}.{os.getpid()}.tmp"
    stim_df_raw.to_csv(tmp_cache, index=False)
    os.replace(tmp_cache, cache_file)

    LOGGER.info(
        "OCR cache miss for %s; computed in %.2fs and cached to %s",
        trial_label or image_stream.name,
        time.time() - start_time_ocr,
        cache_file.name,
    )
    return stim_df_raw
