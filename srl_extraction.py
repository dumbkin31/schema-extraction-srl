# srl_extraction.py
"""
SRL-based predicate-argument extraction over StoryUnit objects
using the AllenNLP SRL (PropBank-style) model.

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
from typing import List, Dict, Any, Iterable

from allennlp.predictors.predictor import Predictor
import allennlp_models.tagging  # registers SRL models

from preprocessing import StoryUnit, load_novel_as_story_units


SRL_MODEL_URL = (
    "https://storage.googleapis.com/allennlp-public-models/"
    "structured-prediction-srl-bert.2020.12.15.tar.gz"
)

_predictor: Predictor | None = None


def get_srl_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor.from_path(SRL_MODEL_URL)
    return _predictor


def extract_srl_from_sentence(sent_text: str) -> List[Dict[str, Any]]:
    """
    Use SRL predictor to get predicate-argument structures.
    Returns a list of frames, each with:
        - predicate_text
        - predicate_index
        - arguments: [{role, text}]
    """
    predictor = get_srl_predictor()
    result = predictor.predict(sentence=sent_text)
    tokens = result["words"]
    frames_out: List[Dict[str, Any]] = []

    for verb_frame in result["verbs"]:
        tags = verb_frame["tags"]  # BIO tags like B-ARG0, I-ARG0, B-V, O, ...
        verb = verb_frame["verb"]

        # find predicate index (first B-V)
        pred_index = None
        for i, tag in enumerate(tags):
            if tag == "B-V":
                pred_index = i
                break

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
            "predicate_text": verb,
            "predicate_index": pred_index,
            "arguments": args_list,
        }
        frames_out.append(frame)

    return frames_out


def extract_srl_from_story_units(
    story_units: Iterable[StoryUnit],
) -> List[Dict[str, Any]]:
    """
    Run SRL-based extraction over a collection of StoryUnit objects.
    Returns a list of dictionaries with:
        unit_id, source, sentence_index, sentence_text, method, predicate_frames
    """
    results: List[Dict[str, Any]] = []

    for unit in story_units:
        for sent_idx, sent_text in enumerate(unit.sentences):
            text = sent_text.strip()
            if not text:
                continue

            frames = extract_srl_from_sentence(text)
            if not frames:
                continue

            results.append({
                "unit_id": unit.id,
                "source": unit.source,
                "sentence_index": sent_idx,
                "sentence_text": text,
                "method": "srl",
                "predicate_frames": frames,
            })

    return results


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
