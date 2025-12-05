# roc_schema_induction.py
"""
Build simple event schemas per ROC story from predicate extraction,
and produce TWO sorted output files:

1. <output_basename>_sorted.json
      - Sorted by schema length (DESC), lexicographic schema, then story_id

2. <output_basename>_by_frequency.json
      - Sorted by frequency (DESC), then schema length (DESC), then lexicographic

Usage:
    python roc_schema_induction.py roc_pos_schemas.json roc_pos_story_schemas
"""

import sys
import json
from collections import defaultdict
from typing import List, Dict, Any


def load_predicate_entries(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_predicate_token(frame: Dict[str, Any], method: str) -> str:
    """Return predicate lemma or text depending on extraction method."""
    if method == "srl":
        return frame.get("predicate_text", "").strip().lower()
    lemma = frame.get("predicate_lemma")
    if lemma:
        return lemma.strip().lower()
    return frame.get("predicate_text", "").strip().lower()


def build_schemas(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Returns:
        story_schemas_raw: {story_id: [predicate1, predicate2...]}

        freq_counter: {tuple(schema): frequency}
    """
    methods = {e.get("method") for e in entries if "method" in e}
    if len(methods) != 1:
        raise ValueError(f"Expected single extraction method, found {methods}")
    method = methods.pop()

    # Group by ROC story ID
    by_story = defaultdict(list)
    for e in entries:
        sid = e.get("unit_id")
        if sid:
            by_story[sid].append(e)

    story_schemas_raw = {}

    for sid, sent_entries in by_story.items():
        sent_entries_sorted = sorted(
            sent_entries, key=lambda x: x.get("sentence_index", 0)
        )

        seq = []
        for sent in sent_entries_sorted:
            for frame in sent.get("predicate_frames", []):
                pred = extract_predicate_token(frame, method)
                if pred:
                    seq.append(pred)

        # collapse consecutive duplicates
        collapsed = []
        for p in seq:
            if not collapsed or collapsed[-1] != p:
                collapsed.append(p)

        if collapsed:
            story_schemas_raw[sid] = collapsed

    # Build global frequency table
    freq_counter = defaultdict(int)
    for schema in story_schemas_raw.values():
        freq_counter[tuple(schema)] += 1

    return story_schemas_raw, freq_counter


def build_schema_groups(story_schemas_raw, freq_counter):
    """
    Input:
        story_schemas_raw: {story_id: [schema_list]}
        freq_counter: {tuple(schema): frequency}

    Output:
        grouped: {
          (schema_tuple): {
              "schema": [...],
              "story_ids": [...],
              "length": int,
              "frequency": int
          }
        }
    """
    grouped = {}

    for sid, schema in story_schemas_raw.items():
        key = tuple(schema)
        if key not in grouped:
            grouped[key] = {
                "schema": list(key),
                "story_ids": [],
                "length": len(key),
                "frequency": freq_counter[key],
            }
        grouped[key]["story_ids"].append(sid)

    return grouped


def make_schema_list_sorted(grouped):
    """
    Sort by:
      1. length (DESC)
      2. schema lexicographically
    """
    out = list(grouped.values())

    out.sort(
        key=lambda x: (
            -x["length"],             # longest schemas first
            tuple(x["schema"])        # alphabetical
        )
    )

    return out


def make_schema_list_by_frequency(grouped):
    """
    Sort by:
      1. frequency (DESC)
      2. length (DESC)
      3. lexicographically
    """
    out = list(grouped.values())

    out.sort(
        key=lambda x: (
            -x["frequency"],          # most common schemas first
            -x["length"],             # longer ones first within freq tier
            tuple(x["schema"])        # alphabetical
        )
    )

    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python roc_schema_induction.py <roc_predicate_json> <output_basename>")
        sys.exit(1)

    in_path = sys.argv[1]
    out_base = sys.argv[2]

    entries = load_predicate_entries(in_path)
    story_schemas_raw, freq_counter = build_schemas(entries)

    # NEW: Group schemas so they are not repeated per story
    grouped = build_schema_groups(story_schemas_raw, freq_counter)

    # --- File 1: sorted by length + alphabetic ---
    sorted_schemas = make_schema_list_sorted(grouped)
    with open(out_base + "_schemas_sorted.json", "w", encoding="utf-8") as f:
        json.dump(sorted_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote schema-length-sorted file → {out_base}_schemas_sorted.json")

    # --- File 2: sorted by frequency ---
    freq_schemas = make_schema_list_by_frequency(grouped)
    with open(out_base + "_schemas_by_frequency.json", "w", encoding="utf-8") as f:
        json.dump(freq_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote schema-frequency-sorted file → {out_base}_schemas_by_frequency.json")
