# srl_extraction.py
"""
SRL-based predicate-argument extraction over StoryUnit objects
using the AllenNLP SRL (PropBank-style) model.

Optimized version:
- Uses batched SRL calls (predict_batch_json) instead of one call per sentence.
- Normalizes predicates with WordNet Most Frequent Sense (MFS).
- NEW: Automatically uses CUDA (GPU) if available, else CPU.

Usage as a library:
    from preprocessing import load_novel_as_story_units
    from srl_extraction import extract_srl_from_story_units

    units = load_novel_as_story_units("dorian-gray.txt", unit_size=5, overlap=2)
    results = extract_srl_from_story_units(units)

Usage as a script:
    python srl_extraction.py dorian-gray.txt srl_results.json
"""

import sys
import json
from typing import List, Dict, Any, Iterable, Tuple

from allennlp.predictors.predictor import Predictor
import allennlp_models.tagging  # registers SRL models

from preprocessing import StoryUnit, load_novel_as_story_units, get_nlp

# NEW: WordNet for most frequent sense
import nltk
from nltk.corpus import wordnet as wn

# NEW: Torch for GPU detection
import torch

# Make sure you've done this once in your environment:
# >>> import nltk
# >>> nltk.download('wordnet')

SRL_MODEL_URL = (
    "https://storage.googleapis.com/allennlp-public-models/"
    "structured-prediction-srl-bert.2020.12.15.tar.gz"
)

_predictor: Predictor | None = None
_nlp = None  # spaCy nlp for lemmatization


def _get_cuda_device() -> int:
    """
    Return the appropriate cuda_device index for AllenNLP Predictor:

    - 0 if CUDA is available
    - -1 if CUDA is not available or torch is misconfigured
    """
    try:
        if torch.cuda.is_available():
            return 0
    except Exception:
        # If something goes wrong with CUDA detection, fall back to CPU.
        pass
    return -1


def get_srl_predictor() -> Predictor:
    """
    Lazily load the SRL predictor.

    NEW: Automatically chooses GPU if available (cuda_device=0),
    otherwise runs on CPU (cuda_device=-1).
    """
    global _predictor
    if _predictor is None:
        cuda_device = _get_cuda_device()
        _predictor = Predictor.from_path(SRL_MODEL_URL, cuda_device=cuda_device)
    return _predictor


def get_lemmatizer():
    """
    Use the shared spaCy pipeline from preprocessing for lemmatization.
    """
    global _nlp
    if _nlp is None:
        _nlp = get_nlp()
    return _nlp


def get_mfs_for_verb(lemma: str) -> str:
    """
    Get the WordNet Most Frequent Sense (MFS) for a verb lemma.

    Returns:
        synset.name() if found, e.g. "meet.v.01"
        otherwise falls back to the lowercase lemma itself.
    """
    if not lemma:
        return ""
    lemma = lemma.lower()
    try:
        synsets = wn.synsets(lemma, pos=wn.VERB)
    except LookupError:
        # WordNet not downloaded; fall back to lemma
        return lemma
    if not synsets:
        return lemma
    # synset.name() looks like "meet.v.01"
    return synsets[0].name()


# ============================================================
#  Core SRL parsing helpers
# ============================================================

def _parse_srl_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Parse a single SRL prediction result from AllenNLP into
    a list of frames:
        [
          {
            "predicate_text": str,    # surface form, e.g. "walking"
            "predicate_lemma": str,   # lemma, e.g. "walk"
            "predicate_sense": str,   # WordNet MFS, e.g. "walk.v.01"
            "predicate_index": int or None,
            "arguments": [{"role": str, "text": str}, ...]
          },
          ...
        ]
    """
    tokens = result["words"]
    frames_out: List[Dict[str, Any]] = []

    # --- get lemmas for tokens via spaCy ---
    nlp = get_lemmatizer()
    doc = nlp(" ".join(tokens))

    if len(doc) == len(tokens):
        lemmas = [t.lemma_ for t in doc]
    else:
        # fallback: crude normalization by lowercase
        lemmas = [t.lower() for t in tokens]

    for verb_frame in result["verbs"]:
        tags = verb_frame["tags"]  # BIO tags like B-ARG0, I-ARG0, B-V, O, ...
        verb_surface = verb_frame["verb"]

        # find predicate index (first B-V)
        pred_index = None
        for i, tag in enumerate(tags):
            if tag == "B-V":
                pred_index = i
                break

        # choose lemma for predicate
        if pred_index is not None and 0 <= pred_index < len(lemmas):
            predicate_lemma = lemmas[pred_index]
        else:
            predicate_lemma = verb_surface.lower()

        # NEW: map lemma to WordNet MFS sense
        predicate_sense = get_mfs_for_verb(predicate_lemma)

        # collect argument spans
        arguments: Dict[str, List[str]] = {}
        current_role = None
        current_tokens: List[str] = []

        def flush_current():
            nonlocal current_role, current_tokens
            if current_role is not None and current_tokens:
                span_text = " ".join(current_tokens)
                arguments.setdefault(current_role, []).append(span_text)
            current_role = None
            current_tokens = []

        for tok, tag in zip(tokens, tags):
            if tag in {"O", "B-V", "I-V"}:
                flush_current()
                continue

            if "-" in tag:
                prefix, role = tag.split("-", 1)
            else:
                prefix, role = "O", None

            if prefix == "B":
                flush_current()
                current_role = role
                current_tokens = [tok]
            elif prefix == "I" and current_role == role:
                current_tokens.append(tok)
            else:
                flush_current()

        flush_current()

        args_list = []
        for role, spans in arguments.items():
            for span_text in spans:
                args_list.append({"role": role, "text": span_text})

        frame = {
            # surface form (for readability / debugging)
            "predicate_text": verb_surface,
            # lemma (still useful if you need it)
            "predicate_lemma": predicate_lemma,
            # WordNet MFS sense ID for grouping
            "predicate_sense": predicate_sense,
            "predicate_index": pred_index,
            "arguments": args_list,
        }
        frames_out.append(frame)

    return frames_out


def extract_srl_from_sentence(sent_text: str) -> List[Dict[str, Any]]:
    """
    Use SRL predictor to get predicate-argument structures for a single sentence.
    (Still available for one-off calls; internally not used by the batched version.)
    """
    predictor = get_srl_predictor()
    result = predictor.predict(sentence=sent_text)
    return _parse_srl_result(result)


# ============================================================
#  Batched extraction over StoryUnits
# ============================================================

def extract_srl_from_story_units(
    story_units: Iterable[StoryUnit],
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    predictor = get_srl_predictor()

    sentence_meta: List[Tuple[str, str, int, str]] = []
    # each item: (unit_id, source, sentence_index, sentence_text)

    MAX_TOKENS = 400  # safety margin under BERT’s 512

    for unit in story_units:
        for sent_idx, sent_text in enumerate(unit.sentences):
            text = sent_text.strip()
            if not text:
                continue

            # NEW: skip sentences that are too long
            if len(text.split()) > MAX_TOKENS:
                # optionally print/log once in a while
                # print(f"[SRL] Skipping overlong sentence ({len(text.split())} tokens) in {unit.id}")
                continue

            sentence_meta.append((unit.id, unit.source, sent_idx, text))

    if not sentence_meta:
        return []

    results: List[Dict[str, Any]] = []

    for batch_start in range(0, len(sentence_meta), batch_size):
        batch_meta = sentence_meta[batch_start: batch_start + batch_size]
        batch_sentences = [m[3] for m in batch_meta]

        batch_inputs = [{"sentence": s} for s in batch_sentences]
        batch_outputs = predictor.predict_batch_json(batch_inputs)

        for (unit_id, source, sent_idx, sent_text), srl_result in zip(
            batch_meta, batch_outputs
        ):
            frames = _parse_srl_result(srl_result)
            if not frames:
                continue

            results.append({
                "unit_id": unit_id,
                "source": source,
                "sentence_index": sent_idx,
                "sentence_text": sent_text,
                "method": "srl",
                "predicate_frames": frames,
            })

    return results



# ============================================================
#  CLI entrypoint (still novel-focused)
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python srl_extraction.py <novel_txt_path> <output_json>")
        sys.exit(1)

    novel_path = sys.argv[1]
    out_path = sys.argv[2]

    units = load_novel_as_story_units(novel_path, unit_size=5, overlap=2)
    results = extract_srl_from_story_units(units)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[SRL] Extracted predicate-arguments for {len(results)} sentences → {out_path}")
