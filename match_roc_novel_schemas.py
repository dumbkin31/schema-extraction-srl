# match_roc_novel_schemas.py
"""
Given:
  1) ROC n-gram schemas (from roc_schema_induction.py, *_ngrams_by_schema.json)
  2) Novel schemas (from novel_schema_induction.py, novel_schemas.json)

Find schemas (k-length subsequences) that appear in BOTH:
  - ROC (as learned schema patterns)
  - the novel (as character-based predicate n-grams)

and output a JSON file with combined stats.

Usage:
    python match_roc_novel_schemas.py \
        roc_ngrams_by_schema.json \
        novel_schemas.json \
        matched_schemas.json
"""

import sys
import json
from typing import Dict, Any, Tuple, List


def load_roc_ngrams(path: str) -> Dict[Tuple[str, ...], Dict[str, Any]]:
    """
    Expect format:
      [
        {"schema": [...], "length": n, "frequency": f},
        ...
      ]
    Return:
      { (schema_tuple): {"length": n, "roc_frequency": f} }
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    roc_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for entry in data:
        schema_list = entry.get("schema", [])
        key = tuple(schema_list)
        roc_map[key] = {
            "length": entry.get("length", len(schema_list)),
            "roc_frequency": entry.get("frequency", 0),
        }
    return roc_map


def load_novel_schemas(path: str) -> List[Dict[str, Any]]:
    """
    Expect novel_schemas.json as produced by novel_schema_induction.py:
      {
        "character_schemas": {...},
        "top_schemas": [
          {
            "schema": [...],
            "length": n,
            "frequency": f,
            "characters": [
              {"name": "...", "count": c}, ...
            ]
          },
          ...
        ],
        ...
      }

    We return the 'top_schemas' list.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data.get("top_schemas", [])


def match_schemas(
    roc_map: Dict[Tuple[str, ...], Dict[str, Any]],
    novel_top: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    For each novel schema, check if it exists in the ROC schema inventory.

    If yes, create a combined record:
      {
        "schema": [...],
        "length": n,
        "roc_frequency": f_roc,
        "novel_frequency": f_novel,
        "characters": [...],
      }
    """
    matched: List[Dict[str, Any]] = []

    for entry in novel_top:
        schema_list = entry.get("schema", [])
        key = tuple(schema_list)
        if key not in roc_map:
            continue

        roc_info = roc_map[key]

        combined = {
            "schema": schema_list,
            "length": roc_info.get("length", len(schema_list)),
            "roc_frequency": roc_info.get("roc_frequency", 0),
            "novel_frequency": entry.get("frequency", 0),
            "characters": entry.get("characters", []),
        }
        matched.append(combined)

    # Sort by:
    #   1. novel_frequency DESC
    #   2. roc_frequency DESC
    #   3. length DESC
    #   4. lexicographic schema
    matched.sort(
        key=lambda x: (
            -x["novel_frequency"],
            -x["roc_frequency"],
            -x["length"],
            tuple(x["schema"]),
        )
    )

    return matched


def main():
    if len(sys.argv) != 4:
        print(
            "Usage: python match_roc_novel_schemas.py "
            "<roc_ngrams_by_schema.json> <novel_schemas.json> <output_json>"
        )
        sys.exit(1)

    roc_path = sys.argv[1]
    novel_path = sys.argv[2]
    out_path = sys.argv[3]

    print(f"[MATCH] Loading ROC n-grams from: {roc_path}")
    roc_map = load_roc_ngrams(roc_path)
    print(f"[MATCH] ROC schemas loaded: {len(roc_map)}")

    print(f"[MATCH] Loading novel schemas from: {novel_path}")
    novel_top = load_novel_schemas(novel_path)
    print(f"[MATCH] Novel top schemas loaded: {len(novel_top)}")

    print("[MATCH] Matching schemas...")
    matched = match_schemas(roc_map, novel_top)
    print(f"[MATCH] Overlapping schemas: {len(matched)}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(matched, f, indent=2, ensure_ascii=False)

    print(f"[MATCH] Wrote matched schemas → {out_path}")


if __name__ == "__main__":
    main()
