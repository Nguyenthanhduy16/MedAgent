import math
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List


DEFAULT_MIN_KEYWORD_COVERAGE = 0.35

VIETNAMESE_STOPWORDS = {
    "anh",
    "ban",
    "bang",
    "bi",
    "biet",
    "cac",
    "can",
    "cho",
    "co",
    "cua",
    "den",
    "duoc",
    "dung",
    "gi",
    "hay",
    "hoi",
    "khac",
    "khi",
    "khong",
    "la",
    "loai",
    "mot",
    "nao",
    "nay",
    "nen",
    "nhung",
    "sau",
    "the",
    "thi",
    "thuoc",
    "toi",
    "trong",
    "truoc",
    "tu",
    "va",
    "ve",
    "voi",
    "xin",
}


@dataclass
class RagContextSelection:
    contexts: List[str]
    sources: List[str]
    top_score: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    keyword_coverage: float
    reason: str

    @property
    def accepted(self) -> bool:
        return bool(self.contexts)


def get_min_keyword_coverage() -> float:
    raw_value = os.getenv("RAG_MIN_KEYWORD_COVERAGE", str(DEFAULT_MIN_KEYWORD_COVERAGE))
    try:
        value = float(raw_value)
    except ValueError:
        return DEFAULT_MIN_KEYWORD_COVERAGE
    return min(max(value, 0.0), 1.0)


def extract_payload_text(point) -> str:
    payload = getattr(point, "payload", None) or {}
    for key in ("text", "page_content", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def extract_source_label(point, index: int) -> str:
    payload = getattr(point, "payload", None) or {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}

    for key in ("source", "file_name", "id", "chunk_id"):
        value = payload.get(key) or metadata.get(key)
        if value:
            return str(value)

    category = metadata.get("category") or payload.get("category")
    file_name = metadata.get("file_name") or payload.get("file_name")
    if category and file_name:
        return f"{category}/{file_name}"
    if file_name:
        return str(file_name)

    point_id = getattr(point, "id", None)
    if point_id is not None:
        return f"RAG:{point_id}"
    return f"RAG:{index}"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.replace("đ", "d")


def tokenize(text: str) -> List[str]:
    normalized = normalize_text(text)
    return re.findall(r"[a-z0-9]+", normalized)


def query_keywords(query: str) -> List[str]:
    keywords = []
    seen = set()
    for token in tokenize(query):
        if len(token) < 2 or token in VIETNAMESE_STOPWORDS:
            continue
        if token not in seen:
            seen.add(token)
            keywords.append(token)
    return keywords


def keyword_coverage(query: str, context: str) -> tuple[float, List[str], List[str]]:
    keywords = query_keywords(query)
    if not keywords:
        return 1.0, [], []

    context_tokens = set(tokenize(context))
    matched = [keyword for keyword in keywords if keyword in context_tokens]
    missing = [keyword for keyword in keywords if keyword not in context_tokens]
    return len(matched) / len(keywords), matched, missing


def has_enough_keyword_coverage(
    query: str,
    context: str,
    min_coverage: float = DEFAULT_MIN_KEYWORD_COVERAGE,
) -> tuple[bool, float, List[str], List[str]]:
    coverage, matched, missing = keyword_coverage(query, context)
    keyword_count = len(matched) + len(missing)

    if keyword_count == 0:
        return True, coverage, matched, missing

    required_matches = max(1, math.ceil(keyword_count * min_coverage))
    return len(matched) >= required_matches, coverage, matched, missing


def select_relevant_context(
    points: Iterable,
    query: str,
    similarity_threshold: float,
    min_keyword_coverage: float | None = None,
) -> RagContextSelection:
    if min_keyword_coverage is None:
        min_keyword_coverage = get_min_keyword_coverage()

    points = list(points)
    top_score = max((getattr(point, "score", 0.0) for point in points), default=0.0)
    thresholded = [
        point for point in points
        if getattr(point, "score", 0.0) >= similarity_threshold and extract_payload_text(point)
    ]

    if not thresholded:
        return RagContextSelection(
            contexts=[],
            sources=[],
            top_score=top_score,
            matched_keywords=[],
            missing_keywords=query_keywords(query),
            keyword_coverage=0.0,
            reason="No RAG result passed the similarity threshold.",
        )

    contexts = [extract_payload_text(point) for point in thresholded]
    combined_context = "\n\n".join(contexts)
    enough, coverage, matched, missing = has_enough_keyword_coverage(
        query,
        combined_context,
        min_keyword_coverage,
    )

    if not enough:
        return RagContextSelection(
            contexts=[],
            sources=[],
            top_score=top_score,
            matched_keywords=matched,
            missing_keywords=missing,
            keyword_coverage=coverage,
            reason="RAG context does not contain enough query keywords.",
        )

    sources = [extract_source_label(point, idx) for idx, point in enumerate(thresholded, 1)]
    return RagContextSelection(
        contexts=contexts,
        sources=sources,
        top_score=top_score,
        matched_keywords=matched,
        missing_keywords=missing,
        keyword_coverage=coverage,
        reason="RAG context accepted.",
    )
