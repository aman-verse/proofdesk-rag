import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np
from pypdf import PdfReader

from inference import embed, generate


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    section: int
    text: str
    fingerprint: str


def ingest(name, data):
    if not 0 < len(data) <= 5_000_000:
        raise ValueError("Each document must be between 1 byte and 5 MB.")
    if name.lower().endswith(".pdf") and data.startswith(b"%PDF-"):
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 60:
            raise ValueError("Use unencrypted PDFs up to 60 pages.")
        pages = [p.extract_text() for p in reader.pages]
    elif name.lower().endswith((".txt", ".md")):
        pages = [data.decode("utf-8-sig")]
    else:
        raise ValueError("Expected a text PDF, TXT or MD file.")
    if not pages or any(not p.strip() for p in pages):
        raise ValueError("Empty or scanned page detected. Run OCR first.")
    if sum(map(len, pages)) > 300000:
        raise ValueError("Document exceeds 300,000 characters.")
    chunks = []
    for page, body in enumerate(pages, 1):
        part = 0
        for para in re.split(r"\n\s*\n", body.replace("\r\n", "\n")):
            words = para.split()
            for i in range(0, len(words), 100):
                part += 1
                chunks.append(
                    Chunk(
                        name,
                        page,
                        part,
                        " ".join(words[i : i + 120]),
                        sha256(data).hexdigest()[:12],
                    )
                )
                if i + 120 >= len(words):
                    break
    return chunks


STOP = {
    "a",
    "an",
    "the",
    "on",
    "of",
    "to",
    "and",
    "or",
    "you",
    "your",
    "our",
    "how",
    "when",
    "where",
    "why",
    "which",
    "what",
    "do",
    "does",
    "is",
    "are",
    "we",
    "can",
    "will",
    "for",
    "in",
    "from",
    "by",
    "with",
    "it",
    "be",
    "there",
    "have",
    "has",
    "at",
    "any",
    "who",
}


def terms(s):
    return set(re.findall(r"\w+", s.lower())) - STOP


def bm25(query, docs):
    avg = sum(map(len, docs)) / len(docs) or 1
    scores = np.zeros(len(docs))
    for term in query:
        freq = np.array([d.count(term) for d in docs])
        idf = math.log(
            1
            + (len(docs) - np.count_nonzero(freq) + 0.5)
            / (np.count_nonzero(freq) + 0.5)
        )
        scores += (
            idf
            * freq
            * 2.5
            / (freq + 1.5 * (0.25 + 0.75 * np.array(list(map(len, docs))) / avg))
        )
    return scores


def fuse(*scores):
    result = Counter()
    for row in scores:
        for rank, i in enumerate(np.argsort(-np.asarray(row))[:10], 1):
            if row[i] > 0:
                result[int(i)] += 1 / (60 + rank)
    return result


def conflict(a, b):
    # Restrict alerts to very similar clauses with different quantities or polarity.
    number = r"\b\d+(?:\.\d+)?\s*(?:hours?|days?|months?|years?|weeks?|minutes?)\b"
    neg = r"\b(?:never|not|no|cannot|don't|doesn't)\b"
    a, b = a.lower(), b.lower()
    similarity = len(terms(a) & terms(b)) / max(1, len(terms(a) | terms(b)))
    left, right = set(re.findall(number, a)), set(re.findall(number, b))
    return similarity >= 0.55 and (
        bool(left and right and left != right)
        or bool(re.search(neg, a)) != bool(re.search(neg, b))
    )


def draft(q, context):
    candidate = generate(q, context)
    sentences = re.split(r"(?<=[.!?])\s+", context)
    if candidate in sentences:
        return candidate, "FLAN-T5 · sentence verified"
    return context, "Source quote · generation rejected"


class Index:
    def __init__(self, chunks, dense_search=None):
        if not 1 <= len(chunks) <= 500:
            raise ValueError("Use 1–500 passages from current sources.")
        self.chunks = chunks
        self.docs = [
            [t for t in re.findall(r"\w+", c.text.lower()) if t not in STOP]
            for c in chunks
        ]
        self.dense_search = dense_search
        self.vectors = None if dense_search else embed([c.text for c in chunks])

    def search(self, q, mode="hybrid"):
        query = terms(q)
        sparse = bm25(query, self.docs)
        vector = embed([q])[0]
        dense = (
            self.dense_search(vector) if self.dense_search else self.vectors @ vector
        )
        fused = fuse(sparse, dense)
        hits = []
        for i in range(len(self.docs)):
            coverage = len(query & set(self.docs[i])) / max(len(query), 1)
            score = {
                "bm25": sparse[i],
                "dense": dense[i],
                "rrf": fused[i],
                "hybrid": 0.65 * dense[i] + 0.25 * coverage + 3 * fused[i],
            }[mode]
            hits.append(
                dict(
                    **asdict(self.chunks[i]),
                    bm25=round(float(sparse[i]), 3),
                    cosine=round(float(dense[i]), 3),
                    coverage=round(coverage, 3),
                    rrf=round(fused[i], 5),
                    score=round(float(score), 5),
                )
            )
        return sorted(hits, key=lambda x: -x["score"])[:5]

    def answer(self, q, generate_text=True):
        hits = self.search(q)
        best = hits[0]
        result = {
            "question": q,
            "hits": hits,
            "answer": "",
            "status": "Gap",
            "reason": "No sufficiently close source",
            "citations": [],
        }
        if best["cosine"] < 0.46:
            return result
        # A topical match alone does not support a specific place, number or protocol.
        required = set(re.findall(r"\b(?:[A-Z][\w-]*|\d+)\b", q))
        if q.split()[0].istitle():
            required.discard(q.split()[0])
        aliases = {
            "sso": "single sign-on",
            "mfa": "multi-factor authentication",
            "ai": "artificial intelligence",
        }
        text = best["text"].lower()
        found = set(re.findall(r"[\w-]+", text))
        if any(
            term.lower() not in found and aliases.get(term.lower(), "\x00") not in text
            for term in required
        ):
            result.update(reason="A named term or number is missing from the source")
            return result
        for j, other in enumerate(hits[1:], 1):
            if other["cosine"] >= 0.42 and conflict(best["text"], other["text"]):
                result.update(
                    status="Conflict",
                    citations=[0, j],
                    reason="Similar clauses disagree on a quantity or negation",
                )
                return result
        if best["coverage"] < 0.25 and best["cosine"] < 0.67:
            return result
        answer, reason = (
            draft(q, best["text"]) if generate_text else (best["text"], "Source quote")
        )
        result.update(status="Draft", answer=answer, citations=[0], reason=reason)
        return result
