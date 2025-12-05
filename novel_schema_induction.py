"""
novel_schema_induction.py

Identify important event schemas from a single novel using SRL output.

Given:
    - SRL-based predicate-argument structures for each sentence in a novel
      (as produced by srl_extraction.py on StoryUnit objects),

We:

1. Build per-"character" timelines:
      - Treat each SRL predicate frame as an event.
      - Extract its core arguments (ARG0, ARG1, ARG2, ...).
      - Normalize each argument text into a simple "character" key
        (surface-based heuristic, no full coref).
      - **Remove generic "stop" predicates (be, have, go, etc.) by lemma.**
      - For each character, append the predicate token to that character's
        event sequence in the order it appears in the novel.

   Predicates DO NOT need to be contiguous in text; they are just ordered
   along the timeline of each character.

2. From each character's timeline, extract all n-grams of predicates for
   n = 1..MAX_N, and collect global statistics:
      - frequency of each n-gram across all characters
      - which characters instantiate it, and how many times per character.

3. Rank schemas globally (across the whole novel) by:
      - frequency (DESC),
      - length (DESC),
      - lexicographic order of the predicate sequence.

4. Output a JSON file with:
      {
        "character_schemas": {
          "<character>": {
             "predicates": ["meet.v.01", "talk.v.01", ...],
             "length": <int>
          },
          ...
        },
        "top_schemas": [
          {
            "schema": ["meet.v.01", "talk.v.01", "apologize.v.01"],
            "length": 3,
            "frequency": 12,
            "characters": [
              {"name": "dorian gray", "count": 5},
              {"name": "lord henry",  "count": 4}
            ]
          },
          ...
        ]
      }

Usage:
    python novel_schema_induction.py novel_srl.json novel_schemas.json [MAX_N] [TOP_K]

    - novel_srl.json : output of srl_extraction.py run on a single novel
    - novel_schemas.json : where to write the resulting schemas
    - MAX_N (optional) : maximum n-gram length (default: 4)
    - TOP_K (optional) : number of top schemas to keep (default: 200)
"""

import sys
import json
import re
from collections import defaultdict, Counter
from typing import Dict, List, Any, Tuple


# ------------------------------------------------------------
# Generic verb stoplist (on lemmas)
# ------------------------------------------------------------

GENERIC_VERBS = {
    "be", "have", "do", "get", "go", "come", "make", "say",
    "think", "know", "see", "want", "need", "can", "could",
    "would", "will", "shall", "may", "might", "must"
}


# ------------------------------------------------------------
# Helpers for loading + predicate token extraction
# ------------------------------------------------------------

def load_srl_entries(path: str) -> List[Dict[str, Any]]:
    """
    Load SRL output JSON.
    Expected format per entry:
        {
          "unit_id": ...,
          "source": ...,
          "sentence_index": int,
          "sentence_text": str,
          "method": "srl",
          "predicate_frames": [
              {
                "predicate_text": str,
                "predicate_index": int or None,
                "predicate_lemma": optional str,
                "predicate_sense": optional str,
                "arguments": [
                    {"role": "ARG0", "text": "..."},
                    {"role": "ARG1", "text": "..."},
                    ...
                ]
              },
              ...
          ]
        }
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_predicate_token(frame: Dict[str, Any]) -> str:
    """
    Choose a canonical token for the predicate/event.

    Priority:
      1) predicate_sense (e.g., "meet.v.01")
      2) predicate_lemma (e.g., "meet")
      3) predicate_text (surface, lowercased)
    """
    sense = frame.get("predicate_sense")
    if sense:
        return sense.strip().lower()

    lemma = frame.get("predicate_lemma")
    if lemma:
        return lemma.strip().lower()

    return frame.get("predicate_text", "").strip().lower()


def extract_predicate_lemma(frame: Dict[str, Any]) -> str:
    """
    Lemma used for stop-predicate filtering.

    Prefer predicate_lemma; fallback to lowercase predicate_text.
    """
    lemma = frame.get("predicate_lemma")
    if lemma:
        return lemma.strip().lower()
    return frame.get("predicate_text", "").strip().lower()


# ------------------------------------------------------------
# Character / argument handling
# ------------------------------------------------------------

ARG_CORE_PREFIX = "ARG"  # we treat ARG0, ARG1, ARG2, ... as core


def normalize_argument_text(text: str) -> str:
    """
    Normalize an argument span into a rough "character" key.
    This is a deliberately simple heuristic; it doesn't try to do full coref.

    Steps:
      - strip whitespace
      - lowercase
      - remove leading determiners / possessives
      - collapse internal whitespace
      - strip trailing punctuation

    E.g.:
      "Dorian" -> "dorian"
      "Lord Henry" -> "lord henry"
      "the man" -> "man"
      "her friend" -> "friend"
    """
    if not text:
        return ""

    s = text.strip().lower()

    # Remove some leading determiners/possessives
    s = re.sub(r"^(the|a|an|this|that|these|those|my|your|his|her|their|our)\s+", "", s)

    # Strip trailing punctuation
    s = s.strip(" .,!?:;\"'()[]{}")

    # Collapse internal whitespace
    s = re.sub(r"\s+", " ", s)

    return s


def extract_core_arguments(frame: Dict[str, Any]) -> List[str]:
    """
    From a predicate frame, extract core argument texts (ARG0, ARG1, ARG2, ...),
    ignoring ARGM-* adjuncts.

    Returns a list of raw argument strings.
    """
    args = frame.get("arguments", [])
    core_args = []

    for arg in args:
        role = arg.get("role", "")
        text = arg.get("text", "")

        # We consider roles like ARG0, ARG1, ARG2, ... but NOT ARGM-*
        if role.startswith(ARG_CORE_PREFIX) and not role.startswith("ARGM"):
            if text and text.strip():
                core_args.append(text)

    return core_args


# ------------------------------------------------------------
# Build character timelines (GLOBAL only, with stop-predicate removal)
# ------------------------------------------------------------

def build_character_timelines(entries: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Build per-character predicate sequences (global across the novel).

    For each SRL predicate frame:
      - skip if the lemma is a generic "stop" verb (be, have, etc.)
      - extract predicate token (sense/lemma/text)
      - extract its core arguments
      - for each core argument, normalize to a character key
        and append the predicate token to that character's sequence

    A single predicate may update multiple characters' sequences
    if it links them (e.g., "John met Mary").

    Returns:
        character_timelines: {character: [pred1, pred2, ...]}
    """
    character_timelines: Dict[str, List[str]] = defaultdict(list)

    for e in entries:
        frames = e.get("predicate_frames", [])
        if not frames:
            continue

        for frame in frames:
            lemma = extract_predicate_lemma(frame)
            if not lemma:
                continue

            # Stop predicate removal (generic verbs)
            if lemma in GENERIC_VERBS:
                continue

            pred_token = extract_predicate_token(frame)
            if not pred_token:
                continue

            arg_texts = extract_core_arguments(frame)
            if not arg_texts:
                continue

            for raw_arg in arg_texts:
                char_key = normalize_argument_text(raw_arg)
                if not char_key:
                    continue

                character_timelines[char_key].append(pred_token)

    # Optional: collapse consecutive duplicate predicates in each character timeline
    for char, seq in character_timelines.items():
        collapsed = []
        for p in seq:
            if not collapsed or collapsed[-1] != p:
                collapsed.append(p)
        character_timelines[char] = collapsed

    return character_timelines


# ------------------------------------------------------------
# N-gram schema stats
# ------------------------------------------------------------

def collect_schema_ngrams_for_character(
    seq: List[str],
    max_n: int
) -> List[Tuple[Tuple[str, ...], int]]:
    """
    From a single character's predicate sequence, produce all n-grams
    for n = 1..max_n and count their frequency in that sequence.

    Returns:
        list of (ngram_tuple, count) for this character.
    """
    counts = Counter()
    L = len(seq)
    if L == 0:
        return []

    for n in range(1, min(max_n, L) + 1):
        for i in range(0, L - n + 1):
            ng = tuple(seq[i:i + n])
            counts[ng] += 1

    return list(counts.items())


def aggregate_global_schemas(
    character_timelines: Dict[str, List[str]],
    max_n: int = 4
):
    """
    Aggregate schema n-grams globally across all characters.

    Returns:
        schema_stats: {
          schema_tuple: {
            "frequency": total_count_across_characters,
            "characters": {char_name: count_for_that_char, ...},
            "length": len(schema_tuple)
          },
          ...
        }
    """
    schema_stats: Dict[Tuple[str, ...], Dict[str, Any]] = {}

    for char, seq in character_timelines.items():
        char_ngrams = collect_schema_ngrams_for_character(seq, max_n=max_n)
        for ng, c in char_ngrams:
            if ng not in schema_stats:
                schema_stats[ng] = {
                    "frequency": 0,
                    "characters": defaultdict(int),
                    "length": len(ng),
                }
            schema_stats[ng]["frequency"] += c
            schema_stats[ng]["characters"][char] += c

    return schema_stats


def rank_schemas(
    schema_stats: Dict[Tuple[str, ...], Dict[str, Any]],
    top_k: int = 200
) -> List[Dict[str, Any]]:
    """
    Convert schema_stats into a sorted list.

    Sorting:
      1. frequency (DESC)
      2. length (DESC)
      3. lexicographic schema tuple

    Only top_k are returned.
    """
    items: List[Tuple[Tuple[str, ...], Dict[str, Any]]] = list(schema_stats.items())

    items.sort(
        key=lambda x: (
            -x[1]["frequency"],
            -x[1]["length"],
            x[0]
        )
    )

    top_items = items[:top_k]

    result: List[Dict[str, Any]] = []
    for schema_tuple, stats in top_items:
        # Convert character counts from defaultdict to normal list
        char_counts = [
            {"name": char, "count": cnt}
            for char, cnt in sorted(
                stats["characters"].items(),
                key=lambda x: (-x[1], x[0])  # sort chars by count desc, then name
            )
        ]
        result.append({
            "schema": list(schema_tuple),
            "length": stats["length"],
            "frequency": stats["frequency"],
            "characters": char_counts,
        })

    return result


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main():
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        print(
            "Usage: python novel_schema_induction.py "
            "<novel_srl_json> <output_json> [MAX_N] [TOP_K]"
        )
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2]

    max_n = int(sys.argv[3]) if len(sys.argv) >= 4 else 4
    top_k = int(sys.argv[4]) if len(sys.argv) >= 5 else 200

    print(f"[NOVEL] Loading SRL entries from: {in_path}")
    entries = load_srl_entries(in_path)
    print(f"[NOVEL] Loaded {len(entries)} SRL sentence entries.")

    print("[NOVEL] Building character timelines with stop-predicate removal...")
    character_timelines = build_character_timelines(entries)
    print(f"[NOVEL] Identified {len(character_timelines)} character/entity timelines.")

    print("[NOVEL] Aggregating schema n-grams...")
    schema_stats = aggregate_global_schemas(character_timelines, max_n=max_n)

    print(f"[NOVEL] Total unique schemas (1..{max_n}-grams): {len(schema_stats)}")

    print("[NOVEL] Ranking schemas...")
    top_schemas = rank_schemas(schema_stats, top_k=top_k)

    # Prepare character_schemas block
    character_schemas = {
        char: {
            "predicates": seq,
            "length": len(seq),
        }
        for char, seq in sorted(character_timelines.items(), key=lambda x: -len(x[1]))
    }

    output = {
        "character_schemas": character_schemas,
        "top_schemas": top_schemas,
        "max_n": max_n,
        "top_k": top_k,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[NOVEL] Wrote novel schemas → {out_path}")


if __name__ == "__main__":
    main()
