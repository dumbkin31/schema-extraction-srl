# dep_extraction.py
"""
Dependency-based predicate-argument extraction over StoryUnit objects,
optimized with spaCy's nlp.pipe() batching.

Usage as a library:
    from preprocessing import load_rocstories
    from dep_extraction import extract_dep_from_story_units

    roc_units = load_rocstories("rocstories.csv")
    dep_results = extract_dep_from_story_units(roc_units)

You can also still use it for novels:
    from preprocessing import load_novel_as_story_units
    novel_units = load_novel_as_story_units("dorian-gray.txt", unit_size=5, overlap=2)
    dep_results = extract_dep_from_story_units(novel_units)
"""

from typing import List, Dict, Any, Iterable, Tuple

from preprocessing import StoryUnit, get_nlp

# ------------------------------------------------------------
# Global spaCy object (shared, loaded once)
# ------------------------------------------------------------
nlp = get_nlp()

SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj"}
OBJ_DEPS = {"dobj", "obj", "iobj", "attr", "oprd"}
OBL_DEPS = {"obl", "pobj"}
CLAUSAL_DEPS = {"ccomp", "xcomp"}


def extract_dep_from_sentence(sent_doc) -> List[Dict[str, Any]]:
    """
    Dependency-based predicate-argument extraction for a single spaCy Span:

    - predicates: verbs
    - ARG0_DEP: subjects
    - ARG1_DEP: objects/attributes
    - ARG2_DEP: obliques / PP objects
    - ARG_CL_DEP: clausal complements
    """
    predicate_frames: List[Dict[str, Any]] = []

    for pred in sent_doc:
        if pred.pos_ != "VERB":
            continue

        frame: Dict[str, Any] = {
            "predicate_lemma": pred.lemma_,
            "predicate_text": pred.text,
            "predicate_i": pred.i,
            "predicate_char_span": (pred.idx, pred.idx + len(pred.text)),
            "arguments": [],
        }

        for child in pred.children:
            dep = child.dep_

            if dep in SUBJ_DEPS:
                frame["arguments"].append({
                    "role": "ARG0_DEP",
                    "dep": dep,
                    "text": child.text,
                    "span": (child.idx, child.idx + len(child.text)),
                })

            elif dep in OBJ_DEPS:
                frame["arguments"].append({
                    "role": "ARG1_DEP",
                    "dep": dep,
                    "text": child.text,
                    "span": (child.idx, child.idx + len(child.text)),
                })

            elif dep in OBL_DEPS:
                phrase = child.text
                head = child.head
                if head.dep_ == "prep":
                    phrase = head.text + " " + phrase
                frame["arguments"].append({
                    "role": "ARG2_DEP",
                    "dep": dep,
                    "text": phrase,
                    "span": (child.idx, child.idx + len(child.text)),
                })

            elif dep in CLAUSAL_DEPS:
                frame["arguments"].append({
                    "role": "ARG_CL_DEP",
                    "dep": dep,
                    "text": child.text,
                    "span": (child.idx, child.idx + len(child.text)),
                })

        if frame["arguments"]:
            predicate_frames.append(frame)

    return predicate_frames


def extract_dep_from_story_units(
    story_units: Iterable[StoryUnit],
    batch_size: int = 2000,
) -> List[Dict[str, Any]]:
    """
    Run dependency-based extraction over a collection of StoryUnit objects,
    using spaCy's nlp.pipe() for batching.

    Returns a list of dictionaries with:
        {
          "unit_id": <StoryUnit.id>,
          "source": <StoryUnit.source>,
          "sentence_index": <int>,
          "sentence_text": <str>,
          "method": "dependency",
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

    if not sentence_meta:
        return []

    all_texts = [m[3] for m in sentence_meta]

    # --------------------------------------------------------
    # 2. Process all sentences in batches with nlp.pipe()
    # --------------------------------------------------------
    results: List[Dict[str, Any]] = []

    for (unit_id, source, sent_idx, sent_text), doc in zip(
        sentence_meta,
        nlp.pipe(all_texts, batch_size=batch_size)
    ):
        for sent in doc.sents:
            frames = extract_dep_from_sentence(sent)
            if not frames:
                continue

            results.append({
                "unit_id": unit_id,
                "source": source,
                "sentence_index": sent_idx,
                "sentence_text": sent.text,
                "method": "dependency",
                "predicate_frames": frames,
            })

    return results
