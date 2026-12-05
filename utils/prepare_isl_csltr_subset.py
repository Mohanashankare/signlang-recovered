"""
prepare_isl_csltr_subset.py
-----------------------------
Converts a chosen subset of the ISL-CSLTR (Indian Sign Language) dataset
into this project's training format: dataset/<sentence>/sample_XXX.npy

This version searches flexibly (ignoring exact spelling/spacing of
filenames, and no matter how deeply your zip extracted things) for:

  1. The corpus-level details spreadsheet -- an .xlsx file whose name
     contains "details" but NOT "frame" or "word" (those are two OTHER,
     unrelated spreadsheets that ship alongside it: image/frame-level
     data, not the sentence/video-level mapping we need). Handles both
     "ISL_CSLRT_Corpus_details.xlsx" and "ISL_CSLRT_Corpus details.xlsx"
     style naming.
  2. A folder named "Videos_Sentence_Level" -- the real root that the
     spreadsheet's "File location" column is relative to.

Usage (run from the project root, inside your PyCharm terminal / venv):

    python -m utils.prepare_isl_csltr_subset --isl-root "D:/isl_csltr" --list-sentences

    python -m utils.prepare_isl_csltr_subset \
        --isl-root "D:/isl_csltr" \
        --sentences "help me" "how are you" "thank you" "are you free today"

--isl-root can be ANY folder above where the real files ended up -- point
it at the top-level folder you extracted and this script searches down
from there automatically.
"""

import argparse
import os

import numpy as np
import pandas as pd

from utils.video_processing import extract_landmark_sequence_from_video, SEQUENCE_LENGTH

VIDEOS_FOLDER_NAME = "Videos_Sentence_Level"


def normalize_sentence(s) -> str:
    if not isinstance(s, str):
        return ""
    return " ".join(s.strip().lower().split())


def slugify(s: str) -> str:
    return normalize_sentence(s).replace(" ", "_")


def is_corpus_details_file(filename: str) -> bool:
    """
    Matches the corpus-level "Sentences" / "File location" spreadsheet
    regardless of exact spacing/underscores in its name, while excluding
    the two OTHER spreadsheets that ship in the same folder
    (*_frame_details.xlsx and *_word_details.xlsx, which have a different,
    unrelated structure).
    """
    lower = filename.lower()
    return (
        lower.endswith(".xlsx")
        and "details" in lower
        and "frame" not in lower
        and "word" not in lower
    )


def find_details_file(root: str) -> str:
    """Search `root` (any depth) for the corpus-level details spreadsheet."""
    candidates = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            if is_corpus_details_file(fname):
                candidates.append(os.path.join(dirpath, fname))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find the corpus details spreadsheet (an .xlsx file with "
            f"'details' in its name, but not 'frame' or 'word') anywhere under {root}. "
            "Double-check --isl-root points at (or above) your extracted ISL-CSLTR folder."
        )
    if len(candidates) > 1:
        print(f"NOTE: found multiple matching spreadsheets, using the first: {candidates}")

    return candidates[0]


def find_dir_recursive(root: str, dirname: str) -> str:
    """Search `root` (any depth) for a directory named exactly `dirname`."""
    for dirpath, dirnames, _filenames in os.walk(root):
        if dirname in dirnames:
            return os.path.join(dirpath, dirname)
    raise FileNotFoundError(
        f"Could not find a folder named '{dirname}' anywhere under {root}. "
        "Double-check --isl-root points at (or above) your extracted ISL-CSLTR folder."
    )


def resolve_video_path(videos_root: str, file_location: str) -> str:
    """
    `file_location` looks like:
        ISL_CSLRT_Corpus\\Videos_Sentence_Level\\are you free today\\free.MP4
    `videos_root` is the real, on-disk path to the "Videos_Sentence_Level"
    folder we already located. We strip everything up to and including
    "Videos_Sentence_Level" from file_location, then join what's left
    (sentence subfolder + filename) onto videos_root.
    """
    parts = file_location.replace("\\", "/").split("/")
    if VIDEOS_FOLDER_NAME in parts:
        idx = parts.index(VIDEOS_FOLDER_NAME)
        remainder = parts[idx + 1:]
    else:
        remainder = parts  # fallback: use as-is
    return os.path.join(videos_root, *remainder)


def main():
    parser = argparse.ArgumentParser(description="Build a project-ready dataset subset from ISL-CSLTR.")
    parser.add_argument("--isl-root", required=True,
                         help="Any folder at or above your extracted ISL-CSLTR files -- "
                              "this script searches recursively to find what it needs.")
    parser.add_argument("--sentences", nargs="+",
                         help='Sentences to include, e.g. --sentences "help me" "how are you"')
    parser.add_argument("--list-sentences", action="store_true",
                         help="Print every available sentence and exit (no conversion).")
    parser.add_argument("--dataset-dir", default="dataset", help="Output dataset directory (project's dataset/ folder).")
    parser.add_argument("--max-per-sentence", type=int, default=30,
                         help="Cap how many video samples to convert per sentence.")
    args = parser.parse_args()

    print(f"Searching under {args.isl_root} for the corpus details spreadsheet ...")
    details_path = find_details_file(args.isl_root)
    print(f"Found: {details_path}")

    print(f"Searching under {args.isl_root} for a '{VIDEOS_FOLDER_NAME}' folder ...")
    videos_root = find_dir_recursive(args.isl_root, VIDEOS_FOLDER_NAME)
    print(f"Found: {videos_root}")

    df = pd.read_excel(details_path)
    if "Sentences" not in df.columns or "File location" not in df.columns:
        raise RuntimeError(
            f"Expected columns 'Sentences' and 'File location' in {details_path}, "
            f"but found: {list(df.columns)}. This may not be the right spreadsheet."
        )

    df["_norm_sentence"] = df["Sentences"].apply(normalize_sentence)

    # Some spreadsheet rows have blank/missing Sentences or File location
    # values (data-entry gaps in the source dataset) -- drop those rather
    # than crashing on them.
    before = len(df)
    df = df[(df["_norm_sentence"] != "") & (df["File location"].apply(lambda x: isinstance(x, str)))]
    dropped = before - len(df)
    if dropped:
        print(f"NOTE: skipped {dropped} spreadsheet row(s) with missing Sentence/File location data.")

    if args.list_sentences:
        for s in sorted(df["Sentences"].unique()):
            print(s)
        return

    if not args.sentences:
        parser.error("Provide --sentences (or use --list-sentences to see available options first).")

    wanted = {normalize_sentence(s) for s in args.sentences}
    print(f"\nLooking for these sentences: {sorted(wanted)}")

    missing = wanted - set(df["_norm_sentence"].unique())
    if missing:
        print(f"WARNING: not found in the spreadsheet: {sorted(missing)}")
        print("Run with --list-sentences to see the exact available sentence text.")

    total_converted = 0
    total_skipped = 0

    for sentence_norm in wanted:
        rows = df[df["_norm_sentence"] == sentence_norm]
        if rows.empty:
            continue

        slug = slugify(sentence_norm)
        out_dir = os.path.join(args.dataset_dir, slug)
        os.makedirs(out_dir, exist_ok=True)
        existing = len([f for f in os.listdir(out_dir) if f.endswith(".npy")])

        print(f"\n=== {sentence_norm} ({len(rows)} video row(s) in spreadsheet) ===")
        converted_for_sentence = 0

        for _, row in rows.iterrows():
            if converted_for_sentence >= args.max_per_sentence:
                break

            video_path = resolve_video_path(videos_root, row["File location"])
            if not os.path.exists(video_path):
                print(f"  [skip] file not found on disk: {video_path}")
                total_skipped += 1
                continue

            try:
                sequence, _ = extract_landmark_sequence_from_video(video_path, SEQUENCE_LENGTH)
            except ValueError as exc:
                print(f"  [skip] {os.path.basename(video_path)}: {exc}")
                total_skipped += 1
                continue

            sample_index = existing + converted_for_sentence + 1
            out_path = os.path.join(out_dir, f"sample_{sample_index:03d}.npy")
            np.save(out_path, sequence)
            converted_for_sentence += 1
            total_converted += 1
            print(f"  [ok] {os.path.basename(video_path)} -> {out_path}")

        if converted_for_sentence == 0:
            print(f"  WARNING: no usable videos converted for '{sentence_norm}'.")

    print(f"\nDone. Converted {total_converted} video(s) into .npy samples ({total_skipped} skipped).")
    print("Next step:")
    print("  python -m utils.train_model --dataset dataset/ --epochs 100")


if __name__ == "__main__":
    main()