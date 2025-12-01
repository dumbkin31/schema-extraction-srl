"""
preprocessing.py

Utilities for:
1. Loading and preprocessing ROCStories.
2. Loading and preprocessing novels from Project Gutenberg.
3. Splitting everything into sentence-based story units with a common interface.

Dependencies:
    pip install spacy pandas
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Iterable
import re
import os

import pandas as pd
import spacy


# ============================================================
#  Data structures
# ============================================================

@dataclass
class StoryUnit:
    """
    A generic story 'chunk' that we will later feed into
    predicate extraction / schema induction.

    For ROCStories: 1 story = 5 sentences.
    For novels: 1 unit = N consecutive sentences (e.g., 5).
    """
    id: str                   # unique identifier: "roc_1234" or "novel_PnP_0001"
    source: str               # e.g., "rocstories" or "novel:pride_and_prejudice"
    sentences: List[str]      # the raw sentences in order

    def text(self) -> str:
        """Return the full text of the unit as a single string."""
        return " ".join(self.sentences)


# ============================================================
#  spaCy loader (shared)
# ============================================================

_NLP = None


def get_nlp(model_name: str = "en_core_web_sm"):
    """
    Load spaCy model once and reuse.
    """
    global _NLP
    if _NLP is None:
        _NLP = spacy.load(model_name)
    return _NLP


# ============================================================
#  ROCStories preprocessing
# ============================================================

def load_rocstories(
    path: str,
    story_id_col: Optional[str] = None,
    sentence_cols: Optional[List[str]] = None,
    sep: Optional[str] = None,
) -> List[StoryUnit]:
    """
    Load ROCStories from a CSV/TSV file and convert each row into a StoryUnit.

    Assumptions (but you can tweak):
    - File has 5 sentence columns (e.g., 'sentence1'...'sentence5' or 'sentence_1'...)
    - Optional story ID column (e.g., 'storyid', 'story_id'); if missing, we auto-generate.
    - sep: if None, we guess based on file extension.

    Parameters
    ----------
    path : str
        Path to ROCStories CSV/TSV.
    story_id_col : Optional[str]
        Name of the story ID column (if known). If None, auto-detect or auto-generate.
    sentence_cols : Optional[List[str]]
        Names of sentence columns. If None, we try to auto-detect.
    sep : Optional[str]
        Column separator: ',' or '\t'. If None, guessed from file extension.

    Returns
    -------
    List[StoryUnit]
    """
    if sep is None:
        if path.endswith(".tsv"):
            sep = "\t"
        else:
            sep = ","

    df = pd.read_csv(path, sep=sep)

    # Auto-detect sentence columns if not provided
    if sentence_cols is None:
        # heuristic: columns that contain 'sentence' or 'sent' in their name
        candidate_cols = [
            c for c in df.columns
            if re.search(r"sent", c, re.IGNORECASE)
        ]
        if not candidate_cols:
            raise ValueError(
                "Could not auto-detect sentence columns. "
                "Pass sentence_cols explicitly."
            )
        # sort them so sentence1..sentence5 is in order
        sentence_cols = sorted(candidate_cols)

    # Detect story id column if not given
    if story_id_col is None:
        candidates = [
            c for c in df.columns
            if re.search(r"story", c, re.IGNORECASE)
        ]
        story_id_col = candidates[0] if candidates else None

    story_units: List[StoryUnit] = []
    for idx, row in df.iterrows():
        if story_id_col is not None:
            sid = f"roc_{row[story_id_col]}"
        else:
            sid = f"roc_{idx}"

        sentences = []
        for col in sentence_cols:
            s = str(row[col]).strip()
            if s:
                sentences.append(s)

        if not sentences:
            continue

        story_units.append(
            StoryUnit(
                id=sid,
                source="rocstories",
                sentences=sentences,
            )
        )

    return story_units


# ============================================================
#  Gutenberg / novel preprocessing
# ============================================================

GUTENBERG_START_RE = re.compile(r"\*\*\*\s*START OF .*?PROJECT GUTENBERG", re.IGNORECASE)
GUTENBERG_END_RE = re.compile(r"\*\*\*\s*END OF .*?PROJECT GUTENBERG", re.IGNORECASE)

CHAPTER_RE = re.compile(r"^\s*chapter\s+([0-9ivxlcdm]+)\s*$", re.IGNORECASE | re.MULTILINE)

def split_into_chapters(text: str) -> List[str]:
    """
    Split a novel text into chapters using common Gutenberg chapter headings.
    If nothing matches, return the entire text as one chapter.
    """
    chapters = []
    matches = list(CHAPTER_RE.finditer(text))

    if not matches:
        return [text]  # fallback: whole book = 1 chapter

    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chapter_text = text[start:end].strip()
        chapters.append(chapter_text)

    return chapters

def strip_gutenberg_header_footer(text: str) -> str:
    """
    Remove the standard Project Gutenberg header and footer
    using the *** START OF ... and *** END OF ... markers.
    If markers are not found, returns the original text.
    """
    lines = text.splitlines()
    start_idx = 0
    end_idx = len(lines)

    # Find start marker
    for i, line in enumerate(lines):
        if GUTENBERG_START_RE.search(line):
            start_idx = i + 1
            break

    # Find end marker
    for i in range(len(lines) - 1, -1, -1):
        if GUTENBERG_END_RE.search(lines[i]):
            end_idx = i
            break

    core_lines = lines[start_idx:end_idx]
    return "\n".join(core_lines)


def load_novel_raw_text(path: str, strip_gutenberg: bool = True) -> str:
    """
    Load raw text for a novel from a .txt file and optionally strip
    Project Gutenberg header/footer.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    if strip_gutenberg:
        raw = strip_gutenberg_header_footer(raw)

    return raw


def novel_to_sentences(text: str) -> List[str]:
    """
    Use spaCy to split a novel into clean sentences.
    """
    nlp = get_nlp()
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    return sentences


def segment_sentences_into_units(
    sentences: List[str],
    unit_size: int = 5,
    overlap: int = 0,
    source_name: str = "novel:unknown",
) -> List[StoryUnit]:
    """
    Group sentences into sliding windows to create story units.

    Example:
        unit_size=5, overlap=0:
            [0-4], [5-9], [10-14], ...

        unit_size=5, overlap=2:
            [0-4], [3-7], [6-10], ...

    Parameters
    ----------
    sentences : List[str]
        List of sentence strings.
    unit_size : int
        Number of sentences per unit.
    overlap : int
        Overlap between consecutive windows (0 = disjoint windows).
    source_name : str
        Label for StoryUnit.source, e.g., "novel:pride_and_prejudice".

    Returns
    -------
    List[StoryUnit]
    """
    if unit_size <= 0:
        raise ValueError("unit_size must be positive")
    if overlap < 0 or overlap >= unit_size:
        raise ValueError("overlap must be in [0, unit_size-1]")

    story_units: List[StoryUnit] = []
    step = unit_size - overlap
    idx = 0
    unit_id = 0

    while idx < len(sentences):
        chunk = sentences[idx:idx + unit_size]
        if len(chunk) < unit_size:
            # Decide whether to keep a short final chunk.
            # Here we keep it if it's at least half-size.
            if len(chunk) < max(1, unit_size // 2):
                break
        sid = f"{source_name}_{unit_id:04d}"
        story_units.append(
            StoryUnit(
                id=sid,
                source=source_name,
                sentences=chunk,
            )
        )
        unit_id += 1
        idx += step

    return story_units

import re

def strip_novel_metadata(raw_text: str) -> str:
    """
    Remove front/back Project Gutenberg boilerplate + title/contents/chapter headings.
    Adapted for The Picture of Dorian Gray but works reasonably for other novels too.
    """
    # 1) Strip Gutenberg header/footer if present
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    start_idx = raw_text.find(start_marker)
    end_idx = raw_text.find(end_marker)

    if start_idx != -1:
        # skip the marker line itself
        raw_text = raw_text[start_idx + len(start_marker):]
    if end_idx != -1:
        raw_text = raw_text[:end_idx]

    # 2) Line-based filtering for title, contents, chapter headings, etc.
    cleaned_lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            # keep blank lines minimally (or skip if you want)
            continue

        upper = s.upper()

        # Skip obvious metadata
        if s == "The Picture of Dorian Gray":
            continue
        if s == "by Oscar Wilde":
            continue
        if upper.startswith("CONTENTS"):
            continue
        if upper in {"THE PREFACE", "PREFACE"}:
            continue
        # Skip lines that are purely chapter headings like "CHAPTER I."
        if re.fullmatch(r"CHAPTER\s+[IVXLCDM]+\.?", upper):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)

def load_novel_as_story_units(
    path: str,
    unit_size: int = 5,
    overlap: int = 0,
) -> List[StoryUnit]:
    """
    High-level convenience function:
        .txt file -> cleaned text -> sentences -> StoryUnits.
    """
    filename = os.path.basename(path)
    novel_name = os.path.splitext(filename)[0]

    raw = load_novel_raw_text(path)
    raw = strip_novel_metadata(raw)
    chapters = split_into_chapters(raw)

    all_units = []
    for cid, chapter_text in enumerate(chapters):
        sentences = novel_to_sentences(chapter_text)
        units = segment_sentences_into_units(
            sentences,
            unit_size=5,
            overlap=overlap,
            source_name=f"novel:{novel_name}:chapter_{cid}"
        )
        all_units.extend(units)

    return all_units


# ============================================================
#  Small demo / sanity check
# ============================================================

if __name__ == "__main__":
    # Example usage (you can comment this out once integrated)

    # 1) ROCStories example (you must set a real path)
    # roc_path = "rocstories-and-story-cloze-test-corpora/ROCStories/dataset_2016.csv"
    # roc_stories = load_rocstories(roc_path)
    # print(f"Loaded {len(roc_stories)} ROCStories.")
    # print("Example ROC story:")
    # print(roc_stories[0].id, roc_stories[0].sentences)

    # 2) Novel example (you must set a real path)
    # novel_path = "dorian-gray.txt"
    # novel_units = load_novel_as_story_units(novel_path, unit_size=5, overlap=2)
    # print(f"Loaded {len(novel_units)} story units from novel.")
    # print("Example novel unit:")
    # for i in range(10):
    #     print(novel_units[i].id, novel_units[i].sentences)
    pass
