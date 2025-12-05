"""
Master script for schema extraction.

Pipeline:
1. Load ROCStories -> StoryUnit list.
2. Extract predicate–argument "schemas" from ROC using:
      - POS-based
      - Dependency-based
      - SRL-based
   and save them to JSON.

3. Optionally, load a novel text, do the same, and save separately.

Usage:
    python schema_extraction.py <roc_path> <novel_txt_path> <output_dir>

If you don't want to process a novel yet, you can pass "-" as novel_txt_path.
"""

import os
import sys
import json
from typing import List

from preprocessing import (
    StoryUnit,
    load_rocstories,
    load_novel_as_story_units,
)

# from pos_extraction import extract_pos_from_story_units
# from dep_extraction import extract_dep_from_story_units
from srl_extraction import extract_srl_from_story_units


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  -> wrote {path}")


def extract_schemas_from_roc(roc_path: str, out_dir: str):
    print(f"[ROC] Loading ROCStories from: {roc_path}")
    roc_units_all: List[StoryUnit] = load_rocstories(roc_path)
    roc_units = roc_units_all[:10000]  # or 500, etc.
    print(f"[ROC] Loaded {len(roc_units)} ROC story units.")

    # print("[ROC] POS-based extraction...")
    # roc_pos = extract_pos_from_story_units(roc_units)
    # save_json(roc_pos, os.path.join(out_dir, "roc_pos_schemas.json"))

    # print("[ROC] Dependency-based extraction...")
    # roc_dep = extract_dep_from_story_units(roc_units)
    # save_json(roc_dep, os.path.join(out_dir, "roc_dep_schemas.json"))

    print("[ROC] SRL-based extraction...")
    roc_srl = extract_srl_from_story_units(roc_units)
    save_json(roc_srl, os.path.join(out_dir, "roc_srl_schemas.json"))

    print("[ROC] Done.\n")


def extract_schemas_from_novel(novel_path: str, out_dir: str):
    print(f"[NOVEL] Loading novel units from: {novel_path}")
    novel_units: List[StoryUnit] = load_novel_as_story_units(
        novel_path,
        unit_size=5,
        overlap=2,
    )
    print(f"[NOVEL] Loaded {len(novel_units)} novel story units.")

    # print("[NOVEL] POS-based extraction...")
    # novel_pos = extract_pos_from_story_units(novel_units)
    # save_json(novel_pos, os.path.join(out_dir, "novel_pos_schemas.json"))

    # print("[NOVEL] Dependency-based extraction...")
    # novel_dep = extract_dep_from_story_units(novel_units)
    # save_json(novel_dep, os.path.join(out_dir, "novel_dep_schemas.json"))

    print("[NOVEL] SRL-based extraction...")
    novel_srl = extract_srl_from_story_units(novel_units)
    save_json(novel_srl, os.path.join(out_dir, "novel_srl_schemas.json"))

    print("[NOVEL] Done.\n")


if __name__ == "__main__":
    # if len(sys.argv) != 4:
    #     print(
    #         "Usage: python schema_extraction.py "
    #         "<roc_path> <novel_txt_path or '-'> <output_dir>"
    #     )
    #     sys.exit(1)

    roc_path = sys.argv[1]
    # novel_path = sys.argv[2]
    out_dir = sys.argv[2]

    ensure_dir(out_dir)

    # 1. FIRST: extract schemas from ROCStories
    extract_schemas_from_roc(roc_path, out_dir)

    # 2. THEN: optionally extract schemas from a novel
    # if novel_path != "-":
    #     extract_schemas_from_novel(novel_path, out_dir)
    # else:
    #     print("[NOVEL] Skipped (novel_txt_path = '-')")
