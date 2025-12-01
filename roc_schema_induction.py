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


def make_sorted_list(story_schemas_raw, freq_counter):
    """Sort by length desc, then lexicographically, then by story_id."""
    out = []
    for sid, schema in story_schemas_raw.items():
        out.append({
            "story_id": sid,
            "schema": schema,
            "length": len(schema),
            "frequency": freq_counter[tuple(schema)]
        })

    out.sort(
        key=lambda x: (
            -x["length"],               # longer first
            tuple(x["schema"]),         # alphabetically
            x["story_id"]              # tie-break
        )
    )
    return out


def make_frequency_sorted_list(story_schemas_raw, freq_counter):
    """Sort by frequency desc, then length desc, then lexicographically."""
    out = []
    for sid, schema in story_schemas_raw.items():
        out.append({
            "story_id": sid,
            "schema": schema,
            "length": len(schema),
            "frequency": freq_counter[tuple(schema)]
        })

    out.sort(
        key=lambda x: (
            -x["frequency"],            # most frequent first
            -x["length"],               # longer schemas first
            tuple(x["schema"]),         # alphabetical
            x["story_id"]               # tie-break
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

    # --- File 1: sorted by length + alphabetic ---
    sorted_schemas = make_sorted_list(story_schemas_raw, freq_counter)
    with open(out_base + "_sorted.json", "w", encoding="utf-8") as f:
        json.dump(sorted_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote length+alphabetically sorted file → {out_base}_sorted.json")

    # --- File 2: sorted by frequency ---
    freq_schemas = make_frequency_sorted_list(story_schemas_raw, freq_counter)
    with open(out_base + "_by_frequency.json", "w", encoding="utf-8") as f:
        json.dump(freq_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote frequency-sorted file → {out_base}_by_frequency.json")
