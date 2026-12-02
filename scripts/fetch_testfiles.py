#!/usr/bin/env python3
"""Download and extract GazeGenie's OSF example testfiles into ./testfiles/."""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request
import zipfile

DEFAULT_OSF_URL = "https://osf.io/download/us97f/"
DEFAULT_ZIP_NAME = "asc_files.zip"


def fetch_testfiles(target_dir: pathlib.Path, url: str, if_missing: bool) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / DEFAULT_ZIP_NAME

    existing_data = [
        p for p in target_dir.iterdir() if p.name not in {".gitkeep", DEFAULT_ZIP_NAME}
    ]
    if if_missing and (existing_data or zip_path.exists()):
        print(f"[fetch_testfiles] Testfiles already present in {target_dir}; skipping download.")
        return 0

    print(f"[fetch_testfiles] Downloading GazeGenie example dataset from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GazeGenie-Next/0.2"})
        with urllib.request.urlopen(req, timeout=60) as resp, zip_path.open("wb") as out:
            out.write(resp.read())
    except Exception as exc:
        print(f"[fetch_testfiles] Download failed: {exc}", file=sys.stderr)
        return 1

    print(f"[fetch_testfiles] Extracting {zip_path.name} into {target_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
    except zipfile.BadZipFile as exc:
        print(f"[fetch_testfiles] Downloaded file is not a valid zip archive: {exc}", file=sys.stderr)
        zip_path.unlink(missing_ok=True)
        return 1

    print(f"[fetch_testfiles] Done. Files extracted to {target_dir}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "testfiles",
        help="Destination directory for example testfiles (default: <repo>/testfiles).",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_OSF_URL,
        help=f"Download URL for the example zip archive (default: {DEFAULT_OSF_URL}).",
    )
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Skip downloading if files already exist in target-dir.",
    )
    args = parser.parse_args()
    return fetch_testfiles(args.target_dir, args.url, args.if_missing)


if __name__ == "__main__":
    raise SystemExit(main())
