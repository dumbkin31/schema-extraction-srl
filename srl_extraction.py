# srl_extraction.py
"""
SRL-based predicate-argument extraction over StoryUnit objects
using a HuggingFace SRL (PropBank-style) model.

This is a drop-in replacement for the previous AllenNLP-based
implementation. The external API is preserved:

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
from typing import List, Dict, Any, Iterable, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from preprocessing import StoryUnit, load_novel_as_story_units


# You can change this to another SRL model if you prefer
SRL_MODEL_NAME = "dannashao/bert-base-uncased-finetuned-srl_arg"


_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForTokenClassification] = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_srl_model_and_tokenizer():
    """
    Lazy-load the tokenizer and model once and reuse.
    """
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(SRL_MODEL_NAME)
        _model = AutoModelForTokenClassification.from_pretrained(SRL_MODEL_NAME)
        _model.to(_DEVICE)
        _model.eval()
    return _tokenizer, _model


# ============================================================
#  Core SRL parsing helpers
# ============================================================

def _token_labels_for_batch(sentences: List[str]) -> List[Dict[str, Any]]:
    """
    Run the SRL model on a batch of sentences and return a structure:

        {
          "words": [...],
          "verbs": [
             {"verb": <predicate_text>, "tags": [tag_1, ..., tag_n]}
          ]
        }

    We are deliberately *lenient* about how predicates are encoded:
    - We don't require tags like B-V.
    - We always create exactly ONE frame per sentence.
    """
    tokenizer, model = _get_srl_model_and_tokenizer()

    enc = tokenizer(
        sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    enc = {k: v.to(_DEVICE) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
        logits = outputs.logits  # (batch, seq_len, num_labels)

    id2label = model.config.id2label
    batch_token_results: List[Dict[str, Any]] = []

    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    for b_idx, sent in enumerate(sentences):
        token_ids = input_ids[b_idx]
        mask = attention_mask[b_idx]

        pred_ids = logits[b_idx].argmax(-1)

        words: List[str] = []
        tags: List[str] = []

        # Filter out special tokens and padding
        for tid, mid, pid in zip(token_ids, mask, pred_ids):
            if mid.item() == 0:
                continue  # padding
            tok = tokenizer.convert_ids_to_tokens(int(tid))

            if tok in tokenizer.all_special_tokens:
                continue  # [CLS], [SEP], etc.

            label = id2label[int(pid)]

            # Normalize token text (strip BPE prefixes if any)
            if tok.startswith("##"):
                tok = tok[2:]

            words.append(tok)
            tags.append(label)

        # We no longer require any specific predicate tag here.
        # We ALWAYS create a single "verb frame" per sentence.
        verb_frame = {
            "verb": "",   # will fill in later in _parse_srl_result
            "tags": tags,
        }

        batch_token_results.append({
            "words": words,
            "verbs": [verb_frame],
        })

    return batch_token_results


def _parse_srl_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Parse a single SRL prediction result into a list of frames:

        [
          {
            "predicate_text": str,
            "predicate_index": int or None,
            "arguments": [{"role": str, "text": str}, ...]
          },
          ...
        ]

    This is made robust to different label schemes:
    - Works with "B-ARG0"/"I-ARG0" style tags.
    - Also works if labels are just "ARG0" / "ARG1" / "PRED" / etc.
    """
    tokens = result["words"]
    frames_out: List[Dict[str, Any]] = []

    for verb_frame in result["verbs"]:
        tags = verb_frame["tags"]

        # ---------- 1) Find predicate index heuristically ----------
        pred_index = None

        # Prefer explicit "V" / "PRED" style labels if they exist
        for i, tag in enumerate(tags):
            t_lower = tag.lower()
            if "v" in t_lower or "pred" in t_lower or "root" in t_lower:
                pred_index = i
                break

        # Fallback: first non-"O" tag
        if pred_index is None:
            for i, tag in enumerate(tags):
                if tag != "O":
                    pred_index = i
                    break

        # Fallback: just pick the middle token if all else fails
        if pred_index is None and tokens:
            pred_index = len(tokens) // 2

        predicate_text = tokens[pred_index] if (pred_index is not None and tokens) else ""

        # ---------- 2) Collect arguments ----------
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
            # Skip purely "outside" tokens that are clearly not arguments
            if tag == "O":
                flush_current()
                continue

            # Try to interpret BIO-style tags ("B-ARG0" / "I-ARG0")
            role = None
            prefix = None

            if "-" in tag:
                maybe_prefix, maybe_role = tag.split("-", 1)
                if maybe_prefix in {"B", "I"}:
                    prefix = maybe_prefix
                    role = maybe_role
                else:
                    # Not a BIO prefix; treat whole tag as role
                    prefix = "B"
                    role = tag
            else:
                # No "-", so treat the whole tag as a role
                prefix = "B"
                role = tag

            if role is None:
                flush_current()
                continue

            # We *also* don't want to treat predicate labels as arguments,
            # so ignore tags that look like "V" or "PRED" when collecting args.
            if "v" in role.lower() or "pred" in role.lower() or "root" in role.lower():
                flush_current()
                continue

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

        # If there are literally no arguments, we can still keep the frame,
        # but your schema code might choose to drop it.
        frame = {
            "predicate_text": predicate_text,
            "predicate_index": pred_index,
            "arguments": args_list,
        }
        frames_out.append(frame)

    return frames_out

# ============================================================
#  Public SRL API
# ============================================================

def extract_srl_from_sentence(sent_text: str) -> List[Dict[str, Any]]:
    """
    Get predicate-argument structures for a single sentence.

    Returns:
        List of frames in the format produced by _parse_srl_result.
    """
    results = _token_labels_for_batch([sent_text])
    if not results:
        return []
    return _parse_srl_result(results[0])


def extract_srl_from_story_units(
    story_units: Iterable[StoryUnit],
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """
    Run SRL-based extraction over a collection of StoryUnit objects.

    Returns a list of dictionaries with:
        {
          "unit_id": <StoryUnit.id>,
          "source": <StoryUnit.source>,
          "sentence_index": <int>,
          "sentence_text": <str>,
          "method": "srl",
          "predicate_frames": [...],
        }
    """
    # 1) Flatten all sentences into a list with metadata
    sentence_meta: List[Tuple[str, str, int, str]] = []
    # each item: (unit_id, source, sentence_index, sentence_text)

    for unit in story_units:
        for sent_idx, sent_text in enumerate(unit.sentences):
            text = sent_text.strip()
            if not text:
                continue
            sentence_meta.append((unit.id, unit.source, sent_idx, text))

    if not sentence_meta:
        return []

    results: List[Dict[str, Any]] = []

    # 2) Process in batches
    for batch_start in range(0, len(sentence_meta), batch_size):
        batch_meta = sentence_meta[batch_start: batch_start + batch_size]
        batch_sentences = [m[3] for m in batch_meta]

        batch_token_results = _token_labels_for_batch(batch_sentences)

        for (unit_id, source, sent_idx, sent_text), srl_result in zip(
            batch_meta, batch_token_results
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
