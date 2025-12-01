# pos_extraction.py
"""
POS-based predicate-argument extraction over StoryUnit objects,
optimized with spaCy's nlp.pipe() batching.

Usage as a library:
    from preprocessing import load_rocstories
    from pos_extraction import extract_pos_from_story_units

    roc_units = load_rocstories("rocstories.csv")
    pos_results = extract_pos_from_story_units(roc_units)

You can also still run it as a script on a novel if you want:
    from preprocessing import load_novel_as_story_units
    novel_units = load_novel_as_story_units("dorian-gray.txt", unit_size=5, overlap=2)
    pos_results = extract_pos_from_story_units(novel_units)
"""

import json
from typing import List, Dict, Any, Iterable, Tuple

from preprocessing import StoryUnit, get_nlp

# ------------------------------------------------------------
# Global spaCy object (shared, loaded once)
# ------------------------------------------------------------
nlp = get_nlp()

WINDOW = 5  # how many tokens before/after a verb to search for noun arguments


def extract_pos_from_sentence(sent_doc) -> List[Dict[str, Any]]:
    """
    POS-based heuristic predicate-argument extraction for a single spaCy Span.

    - predicates: verbs
    - ARG0_POS: nearest noun/pronoun BEFORE the verb (within WINDOW)
    - ARG1_POS: nearest noun/pronoun AFTER the verb (within WINDOW)
    """
    predicate_frames: List[Dict[str, Any]] = []
    tokens = list(sent_doc)

    for i, tok in enumerate(tokens):
        if tok.pos_ != "VERB":
            continue

        frame: Dict[str, Any] = {
            "predicate_lemma": tok.lemma_,
            "predicate_text": tok.text,
            "predicate_i": tok.i,
            "predicate_char_span": (tok.idx, tok.idx + len(tok.text)),
            "arguments": [],
        }

        # Look backwards for ARG0 (subject-ish)
        arg0 = None
        for j in range(i - 1, max(i - WINDOW - 1, -1), -1):
            t = tokens[j]
            if t.pos_ in {"NOUN", "PROPN", "PRON"}:
                arg0 = t
                break
        if arg0 is not None:
            frame["arguments"].append({
                "role": "ARG0_POS",
                "pos": arg0.pos_,
                "text": arg0.text,
                "span": (arg0.idx, arg0.idx + len(arg0.text)),
            })

        # Look forwards for ARG1 (object-ish)
        arg1 = None
        for j in range(i + 1, min(i + WINDOW + 1, len(tokens))):
            t = tokens[j]
            if t.pos_ in {"NOUN", "PROPN", "PRON"}:
                arg1 = t
                break
        if arg1 is not None:
            frame["arguments"].append({
                "role": "ARG1_POS",
                "pos": arg1.pos_,
                "text": arg1.text,
                "span": (arg1.idx, arg1.idx + len(arg1.text)),
            })

        if frame["arguments"]:
            predicate_frames.append(frame)

    return predicate_frames


def extract_pos_from_story_units(
    story_units: Iterable[StoryUnit],
    batch_size: int = 2000,
) -> List[Dict[str, Any]]:
    """
    Run POS-based extraction over a collection of StoryUnit objects,
    using spaCy's nlp.pipe() for batching.

    Returns a list of dictionaries with:
        {
          "unit_id": <StoryUnit.id>,
          "source": <StoryUnit.source>,
          "sentence_index": <int>,
          "sentence_text": <str>,
          "method": "pos",
          "predicate_frames": [...],
        }
    """
    # --------------------------------------------------------
    # 1. Flatten all sentences into a list with metadata
    # --------------------------------------------------------
    sentence_meta: List[Tuple[str, str, int, str]] = []
    # each item: (unit_id, source, sentence_index, sentence_text)

    for unit in story_units:
        for sent_idx, sent_text in enumerate(unit.sentences):
            sent_text_stripped = sent_text.strip()
            if not sent_text_stripped:
                continue
            sentence_meta.append((unit.id, unit.source, sent_idx, sent_text_stripped))

    # If there are no sentences, nothing to do
    if not sentence_meta:
        return []

    all_texts = [m[3] for m in sentence_meta]

    # --------------------------------------------------------
    # 2. Process all sentences in batches with nlp.pipe()
    # --------------------------------------------------------
    results: List[Dict[str, Any]] = []

    # nlp.pipe yields Doc objects in the same order as input texts
    for (unit_id, source, sent_idx, sent_text), doc in zip(
        sentence_meta,
        nlp.pipe(all_texts, batch_size=batch_size)
    ):
        # Each doc might contain multiple sentence spans (usually 1 in your case)
        for sent in doc.sents:
            frames = extract_pos_from_sentence(sent)
            if not frames:
                continue

            results.append({
                "unit_id": unit_id,
                "source": source,
                "sentence_index": sent_idx,
                "sentence_text": sent.text,
                "method": "pos",
                "predicate_frames": frames,
            })

    return results
