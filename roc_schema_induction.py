# roc_schema_induction.py
"""
Build simple event schemas per ROC story from predicate extraction,
and produce THREE sorted output files:

1. <output_basename>_schemas_sorted.json
      - Per-story schemas, sorted by schema length (DESC),
        then lexicographically.

2. <output_basename>_schemas_by_frequency.json
      - Per-story schemas, grouped and sorted by frequency (DESC),
        then length (DESC), then lexicographically.

3. <output_basename>_ngrams_by_frequency.json
      - Global 1..N-grams over schema tokens across all stories,
        sorted by frequency (DESC), then length (DESC), then lexicographically.

Enhancements:
- For SRL, use predicate_sense (if available) as the schema token.
- Remove only "generic" verbs based on a manually curated lemma stop list
  (be, have, do, get, go, come, make, say, think, know, see, want, etc.).

Usage:
    python roc_schema_induction.py roc_srl_schemas.json roc_srl_story
"""

import sys
import json
from collections import defaultdict
from typing import List, Dict, Any, Tuple

# --------------------------------------------------------------------
#  Generic verb stoplist (on LEMMAS)
# --------------------------------------------------------------------
GENERIC_VERBS = {
    "be", "have", "do", "get", "go", "come", "make", "say",
    "think", "know", "see", "want", "need", "can", "could",
    "would", "will", "shall", "may", "might", "must"
}

# Max n for n-grams (1..MAX_N)
MAX_N = 4


def load_predicate_entries(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------
#  Predicate token helpers
# --------------------------------------------------------------------

def extract_predicate_token_for_schema(frame: Dict[str, Any], method: str) -> str:
    """
    Return the token used inside schemas.

    For SRL:
      Prefer predicate_sense (WordNet MFS like "meet.v.01") if present,
      else predicate_lemma, else surface predicate_text.

    For other methods:
      Prefer predicate_lemma, else surface predicate_text.
    """
    if method == "srl":
        sense = frame.get("predicate_sense")
        if sense:
            return sense.strip().lower()
        lemma = frame.get("predicate_lemma")
        if lemma:
            return lemma.strip().lower()
        return frame.get("predicate_text", "").strip().lower()

    # Non-SRL fallback
    lemma = frame.get("predicate_lemma")
    if lemma:
        return lemma.strip().lower()
    return frame.get("predicate_text", "").strip().lower()


def extract_predicate_lemma(frame: Dict[str, Any], method: str) -> str:
    """
    Return the lemma used for generic-verb filtering.

    For SRL:
      Use predicate_lemma if available, else lowercase predicate_text.

    For other methods:
      Same: prefer predicate_lemma, else predicate_text.
    """
    lemma = frame.get("predicate_lemma")
    if lemma:
        return lemma.strip().lower()
    return frame.get("predicate_text", "").strip().lower()


# --------------------------------------------------------------------
#  Main schema builder (per-story sequences)
# --------------------------------------------------------------------

def build_schemas(
    entries: List[Dict[str, Any]]
) -> Tuple[Dict[str, List[str]], Dict[Tuple[str, ...], int]]:
    """
    Build schemas with manual generic-verb removal.

    We:
      - Group predicates per story.
      - For each predicate:
          * compute its lemma,
          * skip it if lemma is in GENERIC_VERBS,
          * otherwise use a schema token (sense/lemma/text).
      - Collapse consecutive duplicate schema tokens.
      - Treat the remaining sequence for each story as its schema.

    Returns:
        story_schemas_raw: {story_id: [schema_token1, schema_token2, ...]}
        freq_counter: {tuple(schema_tokens): frequency across stories}
    """
    methods = {e.get("method") for e in entries if "method" in e}
    if len(methods) != 1:
        raise ValueError(f"Expected single extraction method, found {methods}")
    method = methods.pop()

    # Group entries by ROC story ID
    by_story = defaultdict(list)
    for e in entries:
        sid = e.get("unit_id")
        if sid:
            by_story[sid].append(e)

    story_schemas_raw: Dict[str, List[str]] = {}

    for sid, sent_entries in by_story.items():
        sent_entries_sorted = sorted(
            sent_entries, key=lambda x: x.get("sentence_index", 0)
        )

        seq: List[str] = []
        for sent in sent_entries_sorted:
            for frame in sent.get("predicate_frames", []):
                lemma = extract_predicate_lemma(frame, method)
                if not lemma:
                    continue

                # Skip generic verbs by lemma
                if lemma in GENERIC_VERBS:
                    continue

                schema_token = extract_predicate_token_for_schema(frame, method)
                if schema_token:
                    seq.append(schema_token)

        # Collapse consecutive duplicates
        collapsed: List[str] = []
        for p in seq:
            if not collapsed or collapsed[-1] != p:
                collapsed.append(p)

        if collapsed:
            story_schemas_raw[sid] = collapsed

    # Build global frequency table over final per-story schemas
    freq_counter = defaultdict(int)
    for schema in story_schemas_raw.values():
        freq_counter[tuple(schema)] += 1

    return story_schemas_raw, freq_counter


# --------------------------------------------------------------------
#  N-gram extraction over schemas
# --------------------------------------------------------------------

def build_ngram_frequencies(
    story_schemas_raw: Dict[str, List[str]],
    max_n: int = MAX_N,
) -> Dict[Tuple[str, ...], int]:
    """
    Given per-story schema sequences, compute global frequencies of all
    n-grams for n = 1..max_n.

    Returns:
        ngram_freqs: { (token1, ..., token_n): frequency_across_stories }
    """
    ngram_freqs: Dict[Tuple[str, ...], int] = defaultdict(int)

    for schema in story_schemas_raw.values():
        L = len(schema)
        if L == 0:
            continue
        for n in range(1, min(max_n, L) + 1):
            for i in range(0, L - n + 1):
                ng = tuple(schema[i:i + n])
                ngram_freqs[ng] += 1

    return ngram_freqs


def make_ngram_list_by_schema(
    ngram_freqs: Dict[Tuple[str, ...], int]
) -> List[Dict[str, Any]]:
    """
    Convert ngram frequency dict into a sorted list of dicts:

        {
          "schema": [...],
          "length": n,
          "frequency": f
        }

    Sorted *lexicographically* by the schema tuple, so that
    families like:
        ["meet"],
        ["meet", "talk"],
        ["meet", "talk", "apologize"],
        ["meet", "win"],
        ["meet", "win", "gloat"]
    appear in that exact order.
    """
    out: List[Dict[str, Any]] = []

    for ng, freq in ngram_freqs.items():
        out.append({
            "schema": list(ng),
            "length": len(ng),
            "frequency": freq,
        })

    # Lexicographic sort by schema tuple.
    # This naturally puts shorter prefixes before their extensions.
    out.sort(key=lambda x: tuple(x["schema"]))

    return out

# --------------------------------------------------------------------
#  Grouping & sorting per-story schemas
# --------------------------------------------------------------------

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
    Sort per-story schemas by:
      1. length (DESC)
      2. schema lexicographically
    """
    out = list(grouped.values())

    out.sort(
        key=lambda x: (
            -x["length"],
            tuple(x["schema"])
        )
    )

    return out


def make_schema_list_by_frequency(grouped):
    """
    Sort per-story schemas by:
      1. frequency (DESC)
      2. length (DESC)
      3. lexicographically
    """
    out = list(grouped.values())

    out.sort(
        key=lambda x: (
            -x["frequency"],
            -x["length"],
            tuple(x["schema"])
        )
    )

    return out


# --------------------------------------------------------------------
#  CLI
# --------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python roc_schema_induction.py <roc_predicate_json> <output_basename>")
        sys.exit(1)

    in_path = sys.argv[1]
    out_base = sys.argv[2]

    entries = load_predicate_entries(in_path)
    story_schemas_raw, freq_counter = build_schemas(entries)

    # --- Per-story schema stats ---
    grouped = build_schema_groups(story_schemas_raw, freq_counter)

    # File 1: per-story schemas sorted by length
    sorted_schemas = make_schema_list_sorted(grouped)
    with open(out_base + "_schemas_sorted.json", "w", encoding="utf-8") as f:
        json.dump(sorted_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote schema-length-sorted file → {out_base}_schemas_sorted.json")

    # File 2: per-story schemas sorted by frequency
    freq_schemas = make_schema_list_by_frequency(grouped)
    with open(out_base + "_schemas_by_frequency.json", "w", encoding="utf-8") as f:
        json.dump(freq_schemas, f, indent=2, ensure_ascii=False)
    print(f"Wrote schema-frequency-sorted file → {out_base}_schemas_by_frequency.json")

    # --- Global n-gram stats (1..MAX_N) ---
    ngram_freqs = build_ngram_frequencies(story_schemas_raw, max_n=MAX_N)
    ngram_list = make_ngram_list_by_schema(ngram_freqs)
    with open(out_base + "_ngrams_by_frequency.json", "w", encoding="utf-8") as f:
        json.dump(ngram_list, f, indent=2, ensure_ascii=False)
    print(f"Wrote n-gram-frequency file → {out_base}_ngrams_by_frequency.json")
