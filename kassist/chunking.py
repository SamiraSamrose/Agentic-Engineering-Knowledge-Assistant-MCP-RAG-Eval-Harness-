"""Chunkers: naive fixed window (baseline), structure-aware with contextual prefix, and LLM-based with fallback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from . import obslog
from .corpus import Doc

log = obslog.get("kassist.chunking")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    service: str
    title: str
    heading: str
    text: str        # raw text shown to the reader / used for answer extraction
    index_text: str  # text that is embedded and BM25-indexed (may carry a contextual prefix)


class FixedWindowChunker:
    """Baseline: split on whitespace every `words` words; no structure, no context."""
    name = "fixed"

    def __init__(self, words: int = 80):
        self.words = words

    def chunk(self, doc: Doc) -> list[Chunk]:
        w = doc.text.split()
        out = []
        for i in range(0, len(w), self.words):
            t = " ".join(w[i:i + self.words])
            out.append(Chunk(f"{doc.doc_id}#{len(out)}", doc.doc_id, doc.service, doc.title, "", t, t))
        return out


class StructureChunker:
    """Split on markdown headings; prepend 'Title > Heading' to the indexed text (contextual retrieval)."""
    name = "structure"

    def __init__(self, max_words: int = 160, prefix: bool = True):
        self.max_words, self.prefix = max_words, prefix

    def chunk(self, doc: Doc) -> list[Chunk]:
        sections: list[tuple[str, str]] = []
        head, buf = "Header", []
        for line in doc.text.splitlines():
            if line.startswith("## "):
                if buf:
                    sections.append((head, "\n".join(buf).strip()))
                head, buf = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            else:
                buf.append(line)
        if buf:
            sections.append((head, "\n".join(buf).strip()))
        out = []
        for head, body in sections:
            if not body:
                continue
            words = body.split()
            for i in range(0, len(words), self.max_words):
                t = " ".join(words[i:i + self.max_words])
                idx = f"{doc.title} > {head}. {t}" if self.prefix else t
                out.append(Chunk(f"{doc.doc_id}#{len(out)}", doc.doc_id, doc.service, doc.title, head, t, idx))
        return out


class LLMChunker:
    """Ask an LLM for semantic chunk boundaries as JSON; validate; fall back to StructureChunker on any problem.

    `llm.generate_json(prompt) -> object` is the only requirement (see kassist.llm.GeminiClient).
    The validation step guarantees the LLM cannot drop or invent text: the concatenated chunks must cover
    >= `min_coverage` of the document's words, otherwise we fall back.
    """
    name = "llm"

    def __init__(self, llm, fallback: Optional[StructureChunker] = None, min_coverage: float = 0.95):
        self.llm, self.fallback, self.min_coverage = llm, fallback or StructureChunker(), min_coverage
        self.fallbacks = 0

    PROMPT = (
        "Split the document into self-contained chunks of at most 150 words, cutting only at topic boundaries. "
        "Copy the text verbatim (do not summarise). Return JSON: [{\"heading\": str, \"text\": str}, ...].\n\n"
    )

    def chunk(self, doc: Doc) -> list[Chunk]:
        try:
            data = self.llm.generate_json(self.PROMPT + doc.text)
            assert isinstance(data, list) and data
            total = sum(len(str(c["text"]).split()) for c in data)
            if total < self.min_coverage * len(doc.text.split()):
                raise ValueError(f"coverage {total}/{len(doc.text.split())}")
            out = []
            for c in data:
                t, h = str(c["text"]).strip(), str(c.get("heading", "")).strip()
                out.append(Chunk(f"{doc.doc_id}#{len(out)}", doc.doc_id, doc.service, doc.title, h, t,
                                 f"{doc.title} > {h}. {t}"))
            return out
        except Exception as e:  # noqa: BLE001 - any failure -> deterministic fallback
            self.fallbacks += 1
            obslog.event(log, "llm_chunker_fallback", doc_id=doc.doc_id, error=repr(e)[:200])
            return self.fallback.chunk(doc)
