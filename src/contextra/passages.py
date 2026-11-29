"""Paragraph-v1 segmentation shared by retrieval and evidence validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset import Corpus


@dataclass(frozen=True)
class Passage:
    document_id: str
    position: int
    char_start: int
    char_end: int
    text: str

    @property
    def passage_id(self) -> str:
        return f"{self.document_id}#{self.position}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def segment(corpus: Corpus) -> tuple[Passage, ...]:
    passages = []
    for doc in corpus:
        offset = 0
        position = 0
        for chunk in re.split(r"\r?\n[ \t]*\r?\n", doc.text):
            start = doc.text.find(chunk, offset)
            offset = start + len(chunk)
            text = chunk.strip()
            if text:
                position += 1
                left = start + len(chunk) - len(chunk.lstrip())
                passages.append(Passage(doc.id, position, left, left + len(text), text))
    return tuple(passages)
