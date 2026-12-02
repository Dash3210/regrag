"""Extractive-first, citation-grounded answering module (Phase P3)."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

import requests

from regrag.retrieve import HybridRetriever, RetrievalConfig, RetrievalHit, RetrievalResult

AnswerMode = Literal["extractive", "local", "hosted"]

VALID_ANSWER_MODES: tuple[str, ...] = ("extractive", "local", "hosted")

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_HOSTED_BASE_URL = "https://api.openai.com/v1"
DEFAULT_HOSTED_MODEL = "gpt-4o-mini"

_ABSTAIN_UNVERIFIED_MSG = (
    "Abstained (unverified_citations). Generated response lacked verified corpus citations."
)
_LOCAL_HTTP_HOSTS = frozenset({"127.0.0.1", "localhost"})
_UNIT_SCORE_CONFIGS = frozenset({"dense_clause", "hybrid_rrf"})
_LEXICAL_OR_RERANK_CONFIGS = frozenset({"bm25_fixed", "bm25_clause", "hybrid_rerank"})

_ARTICLE_PREFIX_RE = re.compile(r"^(?:article|clause)\s+", re.IGNORECASE)
_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]\n]+)\](?!\()")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bArt)(?<!\bNo)(?<!\bApp)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+(?=[A-Z0-9(\[])"
)
_TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"abstain(?:ed)?"
    r"|cannot answer"
    r"|unable to answer"
    r"|insufficient (?:information|evidence|context)"
    r"|not enough information"
    r"|cannot determine from the provided"
    r"|does not (?:specify|mention|contain) (?:this|the)"
    r"|no verified regulatory support"
    r")\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "many",
        "may",
        "much",
        "must",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)
_BOILERPLATE_SUBJECT_TERMS = frozenset(
    {
        "formula",
        "technical",
        "sporting",
        "regulations",
        "championship",
        "world",
        "grand",
        "prix",
        "fia",
        "testing",
        "promotional",
        "sprint",
        "race",
        "monaco",
    }
)
_FUNCTION_STARTER_WORDS = _STOPWORDS | frozenset(
    {
        "according",
        "after",
        "although",
        "around",
        "assuming",
        "because",
        "before",
        "between",
        "beyond",
        "despite",
        "during",
        "following",
        "given",
        "if",
        "regarding",
        "since",
        "suppose",
        "supposing",
        "though",
        "throughout",
        "under",
        "unless",
        "until",
        "whereas",
        "while",
        "within",
        "without",
    }
)
_CAPITALIZED_PHRASE_RE = re.compile(r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*)+")


class AnswerError(RuntimeError):
    """Raised when answer configuration, LLM transport, or input validation fails."""


class MissingCredentialsError(AnswerError):
    """Raised when hosted API credentials are missing or empty."""


class CitationVerificationError(AnswerError):
    """Raised when citations fail provenance, verbatim text, or isolation checks."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized completion payload returned by an LLM client adapter."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for local or hosted LLM generation backends."""

    @property
    def provider(self) -> str:
        """Identifier of the model provider."""

    @property
    def model_name(self) -> str:
        """Identifier of the configured model."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a response from system and user prompts."""


@dataclass(frozen=True)
class Citation:
    """Verified citation referencing a retrieved regulatory clause or chunk."""

    doc_id: str
    year: int
    clause_id: str
    chunk_id: str
    text: str
    score: float
    page_start: int
    page_end: int
    section_kind: str
    tables_markdown: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerResult:
    """Citation-grounded answer response including abstention and cost telemetry."""

    question: str
    mode: str
    config: str
    answer: str
    citations: tuple[Citation, ...]
    abstained: bool
    abstention_reason: str | None
    latency_ms: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    requested_year: int | None
    effective_year: int | None
    verification_passed: bool
    retrieval_result: RetrievalResult | None = None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_timeout(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, int | float):
        raise AnswerError(f"timeout_s must be a positive number, got {timeout_s!r}")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise AnswerError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    return val


def _validate_non_empty_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnswerError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_http_url(url: str, *, require_https_unless_local: bool) -> str:
    cleaned = _validate_non_empty_str(url, "base_url")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if not parsed.netloc or not hostname:
        raise AnswerError(f"Invalid base_url {url!r}: missing host")
    if require_https_unless_local:
        if scheme != "https" and not (scheme == "http" and hostname in _LOCAL_HTTP_HOSTS):
            raise AnswerError(
                f"Hosted base_url must use https:// (or http:// for localhost/127.0.0.1), "
                f"got {url!r}"
            )
    elif scheme not in {"http", "https"}:
        raise AnswerError(f"base_url must use http:// or https://, got {url!r}")
    return cleaned.rstrip("/")


def _redact_secret(message: str, secret: str) -> str:
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _strip_article_prefix(text: str) -> str:
    return _ARTICLE_PREFIX_RE.sub("", text.strip()).strip()


def _hit_to_citation(hit: RetrievalHit) -> Citation:
    return Citation(
        doc_id=hit.doc_id,
        year=hit.year,
        clause_id=hit.clause_id,
        chunk_id=hit.chunk_id,
        text=hit.text,
        score=hit.score,
        page_start=hit.page_start,
        page_end=hit.page_end,
        section_kind=hit.section_kind,
        tables_markdown=hit.tables_markdown,
    )


class OllamaClient:
    """HTTP client adapter for a local Ollama `/api/generate` server."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_s: float = 60.0,
        session: Any | None = None,
    ) -> None:
        self._base_url = _validate_http_url(base_url, require_https_unless_local=False)
        self._model = _validate_non_empty_str(model, "model")
        self._timeout_s = _validate_positive_timeout(timeout_s)
        self._session: Any | None = session

    @property
    def provider(self) -> str:
        """Identifier of the local Ollama provider."""
        return "ollama"

    @property
    def model_name(self) -> str:
        """Configured Ollama model identifier."""
        return self._model

    def _get_session(self) -> Any:
        if self._session is None:
            self._session = requests.Session()
        return self._session

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a non-streaming completion from Ollama `/api/generate`."""
        endpoint = f"{self._base_url}/api/generate"
        payload = {
            "model": self._model,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            response = self._get_session().post(
                endpoint,
                json=payload,
                timeout=self._timeout_s,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise AnswerError(f"Ollama generation request failed: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("response"), str):
            raise AnswerError("Invalid Ollama response payload: missing 'response' text")

        try:
            prompt_tokens = int(data.get("prompt_eval_count") or 0)
            completion_tokens = int(data.get("eval_count") or 0)
        except (TypeError, ValueError) as exc:
            raise AnswerError(f"Invalid Ollama token count metadata: {exc}") from exc

        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        return LLMResponse(
            text=data["response"],
            prompt_tokens=max(0, prompt_tokens),
            completion_tokens=max(0, completion_tokens),
            cost_usd=0.0,
            latency_ms=latency_ms,
        )


class HostedAPIClient:
    """HTTP client adapter for OpenAI-compatible hosted chat completion APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_HOSTED_BASE_URL,
        model: str = DEFAULT_HOSTED_MODEL,
        timeout_s: float = 60.0,
        session: Any | None = None,
        input_cost_per_1m: float = 0.15,
        output_cost_per_1m: float = 0.60,
    ) -> None:
        if api_key is not None:
            if not isinstance(api_key, str) or not api_key.strip():
                raise MissingCredentialsError("Hosted API key must not be empty.")
            self._api_key: str | None = api_key.strip()
        else:
            self._api_key = None

        self._base_url = _validate_http_url(base_url, require_https_unless_local=True)
        self._model = _validate_non_empty_str(model, "model")
        self._timeout_s = _validate_positive_timeout(timeout_s)
        self._session: Any | None = session

        if input_cost_per_1m < 0.0 or output_cost_per_1m < 0.0:
            raise AnswerError("Token cost rates must be non-negative")
        self._input_cost_per_1m = float(input_cost_per_1m)
        self._output_cost_per_1m = float(output_cost_per_1m)

    def __repr__(self) -> str:
        return (
            f"HostedAPIClient(base_url={self._base_url!r}, "
            f"model={self._model!r}, timeout_s={self._timeout_s!r})"
        )

    @property
    def provider(self) -> str:
        """Identifier of the hosted API provider."""
        return "hosted"

    @property
    def model_name(self) -> str:
        """Configured hosted model identifier."""
        return self._model

    def _resolve_api_key(self) -> str:
        if self._api_key is not None:
            if not self._api_key.strip():
                raise MissingCredentialsError("Hosted API key must not be empty.")
            return self._api_key
        env_key = os.environ.get("REGRAG_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        cleaned = env_key.strip()
        if not cleaned:
            raise MissingCredentialsError(
                "Missing hosted API credentials; set REGRAG_API_KEY or OPENAI_API_KEY."
            )
        return cleaned

    def _get_session(self) -> Any:
        if self._session is None:
            self._session = requests.Session()
        return self._session

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a chat completion via an OpenAI-compatible `/chat/completions` endpoint."""
        key = self._resolve_api_key()
        endpoint = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
        t0 = time.perf_counter()
        try:
            response = self._get_session().post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            safe_msg = _redact_secret(str(exc), key)
            raise AnswerError(f"Hosted API generation request failed: {safe_msg}") from None

        try:
            choices = data["choices"]
            text = choices[0]["message"]["content"]
            if not isinstance(text, str):
                raise TypeError("message.content must be a string")
            usage = data.get("usage") or {}
            prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
            completion_tokens = max(0, int(usage.get("completion_tokens") or 0))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise AnswerError(f"Invalid hosted API response payload: {exc}") from exc

        cost_usd = (
            prompt_tokens * self._input_cost_per_1m
            + completion_tokens * self._output_cost_per_1m
        ) / 1_000_000.0
        latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )


def select_extractive_citations(
    question: str,
    hits: Sequence[RetrievalHit],
    *,
    max_citations: int = 2,
    score_margin: float = 1.5,
) -> tuple[Citation, ...]:
    """Select high-precision citations from ranked retrieval hits.

    Always selects ``hits[0]`` when ``hits`` is non-empty, then adds subsequent hits up
    to ``max_citations`` only when close in score or structurally linked to ``hits[0]``
    via cross-references or parent/sibling clause hierarchy.
    """
    del question
    if not _is_strict_int(max_citations) or max_citations <= 0:
        raise AnswerError(f"max_citations must be a positive integer, got {max_citations!r}")
    if not hits:
        return ()

    top = hits[0]
    selected: list[Citation] = [_hit_to_citation(top)]
    seen_chunk_ids = {top.chunk_id}
    if max_citations == 1:
        return tuple(selected)

    is_unit_scale = top.config in _UNIT_SCORE_CONFIGS or (
        top.config not in _LEXICAL_OR_RERANK_CONFIGS
        and top.rerank_score is None
        and top.lexical_score is None
        and 0.0 <= top.score <= 1.0
    )
    effective_margin = min(float(score_margin), 0.03) if is_unit_scale else float(score_margin)

    top_xrefs = {
        norm
        for ref in top.cross_refs
        if (norm := _strip_article_prefix(ref))
    }

    # Pass 1: promote explicitly cross-referenced clauses across all remaining hits.
    for hit in hits[1:]:
        if len(selected) >= max_citations:
            break
        if hit.chunk_id in seen_chunk_ids:
            continue
        norm_clause = _strip_article_prefix(hit.clause_id)
        if bool(norm_clause) and norm_clause in top_xrefs:
            selected.append(_hit_to_citation(hit))
            seen_chunk_ids.add(hit.chunk_id)

    # Pass 2: fill remaining citation budget by score margin or parent/sibling relation.
    for hit in hits[1:]:
        if len(selected) >= max_citations:
            break
        if hit.chunk_id in seen_chunk_ids:
            continue

        close_score = (top.score - hit.score) <= effective_margin
        is_parent_or_sibling = (
            hit.doc_id == top.doc_id
            and bool(top.parent_clause_id)
            and (
                hit.clause_id == top.parent_clause_id
                or hit.parent_clause_id == top.parent_clause_id
            )
        )
        if close_score or is_parent_or_sibling:
            selected.append(_hit_to_citation(hit))
            seen_chunk_ids.add(hit.chunk_id)

    return tuple(selected)


def _extract_keywords(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())
    }


def _score_span(span: str, keywords: set[str]) -> float:
    if not keywords:
        return 0.0
    span_tokens = {tok.lower() for tok in _TOKEN_RE.findall(span)}
    overlap = keywords & span_tokens
    if not overlap:
        return 0.0
    score = float(len(overlap))
    for tok in overlap:
        if any(ch.isdigit() for ch in tok):
            score += 0.5
    return score


def _extract_verbatim_snippet(question: str, text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""

    keywords = _extract_keywords(question)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]

    table_header: str | None = None
    table_sep: str | None = None
    table_rows: list[tuple[int, str]] = []
    prose_lines: list[str] = []

    for idx, line in enumerate(lines):
        if line.startswith("|") and line.endswith("|"):
            if _TABLE_SEP_RE.match(line):
                if table_sep is None:
                    table_sep = line
                continue
            if (
                table_header is None
                and idx + 1 < len(lines)
                and _TABLE_SEP_RE.match(lines[idx + 1])
            ):
                table_header = line
            else:
                table_rows.append((idx, line))
        else:
            prose_lines.append(line)

    prose_sentences: list[str] = []
    for line in prose_lines:
        parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(line) if part.strip()]
        prose_sentences.extend(parts)

    parts_out: list[str] = []

    if prose_sentences:
        if len(prose_sentences) <= 3 and len("\n".join(prose_lines)) <= 450 and not table_rows:
            parts_out.append("\n".join(prose_lines))
        else:
            scored_sents = [
                (idx, _score_span(sent, keywords), sent)
                for idx, sent in enumerate(prose_sentences)
            ]
            best_score = max(s for _, s, _ in scored_sents)
            if best_score > 0.0:
                chosen = sorted(
                    sorted(scored_sents, key=lambda item: (-item[1], item[0]))[:3],
                    key=lambda item: item[0],
                )
                parts_out.append(" ".join(sent for _, _, sent in chosen))
            elif not table_rows:
                parts_out.append(" ".join(prose_sentences[:2]))

    if table_rows:
        scored_rows = [
            (idx, _score_span(row, keywords), row)
            for idx, row in table_rows
        ]
        best_row_score = max(s for _, s, _ in scored_rows)
        if best_row_score > 0.0:
            top_matched = sorted(
                (item for item in scored_rows if item[1] > 0.0),
                key=lambda item: (-item[1], item[0]),
            )[:5]
            chosen_rows = sorted(top_matched, key=lambda item: item[0])
            if table_header is not None:
                parts_out.append(table_header)
            if table_sep is not None:
                parts_out.append(table_sep)
            parts_out.extend(row for _, _, row in chosen_rows)
        else:
            if table_header is not None:
                parts_out.append(table_header)
            if table_sep is not None:
                parts_out.append(table_sep)
            parts_out.extend(row for _, _, row in scored_rows[:5])

    return "\n".join(parts_out) if parts_out else cleaned


def build_extractive_answer(question: str, citations: Sequence[Citation]) -> str:
    """Deterministically build a grounded verbatim extractive answer from verified citations."""
    if not citations:
        return ""
    blocks: list[str] = []
    for cit in citations:
        combined = cit.text.strip()
        if cit.tables_markdown:
            tables_block = "\n".join(tbl.strip() for tbl in cit.tables_markdown if tbl.strip())
            if tables_block:
                combined = f"{combined}\n{tables_block}" if combined else tables_block
        snippet = _extract_verbatim_snippet(question, combined)
        if snippet:
            blocks.append(f"[{cit.chunk_id}] {snippet}")
    return "\n".join(blocks)


def verify_answer_citations(
    citations: Sequence[Citation],
    hits: Sequence[RetrievalHit],
    *,
    effective_year: int | None,
    allowed_section_kinds: Sequence[str],
) -> None:
    """Verify every citation matches a retrieved hit verbatim and satisfies isolation rules."""
    hit_by_id = {hit.chunk_id: hit for hit in hits}
    allowed_kinds = set(allowed_section_kinds)

    for cit in citations:
        hit = hit_by_id.get(cit.chunk_id)
        if hit is None:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} does not match any retrieved hit"
            )
        if cit.doc_id != hit.doc_id:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} doc_id mismatch: "
                f"expected {hit.doc_id!r}, got {cit.doc_id!r}"
            )
        if cit.year != hit.year:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} year mismatch: "
                f"expected {hit.year}, got {cit.year}"
            )
        if cit.clause_id != hit.clause_id:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} clause_id mismatch: "
                f"expected {hit.clause_id!r}, got {cit.clause_id!r}"
            )
        if cit.section_kind != hit.section_kind:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} section_kind mismatch: "
                f"expected {hit.section_kind!r}, got {cit.section_kind!r}"
            )
        if cit.text != hit.text:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} text does not match retrieved hit verbatim"
            )
        if cit.tables_markdown != hit.tables_markdown:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} tables_markdown does not match retrieved hit"
            )
        if effective_year is not None and cit.year != effective_year:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} violates effective_year={effective_year}: "
                f"got {cit.year}"
            )
        if cit.section_kind not in allowed_kinds:
            raise CitationVerificationError(
                f"Citation {cit.chunk_id!r} section_kind {cit.section_kind!r} "
                f"not in allowed {sorted(allowed_kinds)}"
            )


def _build_llm_prompts(question: str, hits: Sequence[RetrievalHit]) -> tuple[str, str]:
    system_prompt = (
        "You are a strict regulatory compliance assistant. Answer the user's question ONLY "
        "using the provided regulation excerpts. Preserve exact numbers, units, and clause IDs. "
        "Cite every factual statement inline using the exact bracketed chunk ID, e.g. "
        "[chunk_id]. Never cite any identifier not present in the excerpts. If the excerpts do "
        "not contain sufficient support to answer, respond with 'ABSTAIN'."
    )
    excerpt_blocks: list[str] = []
    for hit in hits:
        header = (
            f"[{hit.chunk_id}] (doc={hit.doc_id}, year={hit.year}, "
            f"clause={hit.clause_id}, pages={hit.page_start}-{hit.page_end}, "
            f"section_kind={hit.section_kind})"
        )
        body = hit.text.strip()
        if hit.tables_markdown:
            body = f"{body}\n" + "\n".join(hit.tables_markdown)
        excerpt_blocks.append(f"{header}\n{body}")
    user_prompt = f"Question: {question}\n\nExcerpts:\n" + "\n\n".join(excerpt_blocks)
    return system_prompt, user_prompt


def _extract_verified_llm_citations(
    llm_text: str,
    hits: Sequence[RetrievalHit],
) -> tuple[Citation, ...] | None:
    """Resolve bracketed citation markers against retrieved hits; return None to fail closed."""
    if not llm_text or not llm_text.strip() or _REFUSAL_RE.search(llm_text):
        return None

    hit_by_chunk = {hit.chunk_id: hit for hit in hits}
    hits_by_clause: dict[str, list[RetrievalHit]] = {}
    for hit in hits:
        norm_clause = _strip_article_prefix(hit.clause_id)
        if norm_clause:
            hits_by_clause.setdefault(norm_clause, []).append(hit)

    raw_markers = _BRACKET_CITATION_RE.findall(llm_text)
    if not raw_markers:
        return None

    tokens: list[str] = []
    for marker in raw_markers:
        if "::" in marker and ("," in marker or ";" in marker):
            parts = [part.strip() for part in re.split(r"[,;]", marker) if part.strip()]
            tokens.extend(parts)
        else:
            tokens.append(marker.strip())

    resolved: list[Citation] = []
    seen_chunk_ids: set[str] = set()
    for token in tokens:
        if not token:
            return None
        matched_hit = hit_by_chunk.get(token)
        if matched_hit is None:
            norm = _strip_article_prefix(token)
            clause_matches = hits_by_clause.get(norm, [])
            if len(clause_matches) == 1:
                matched_hit = clause_matches[0]
        if matched_hit is None:
            return None
        if matched_hit.chunk_id not in seen_chunk_ids:
            resolved.append(_hit_to_citation(matched_hit))
            seen_chunk_ids.add(matched_hit.chunk_id)

    return tuple(resolved) if resolved else None


def _has_ungrounded_subject(
    question: str,
    citations: Sequence[Citation],
    top_hit: RetrievalHit,
) -> bool:
    """Fail closed when borderline-score citations omit a proper capitalized subject phrase."""
    if not citations:
        return False

    is_unit_scale = top_hit.config in _UNIT_SCORE_CONFIGS or (
        top_hit.config not in _LEXICAL_OR_RERANK_CONFIGS
        and top_hit.rerank_score is None
        and top_hit.lexical_score is None
        and 0.0 <= top_hit.score <= 1.0
    )
    is_borderline = (top_hit.score < 0.86) if is_unit_scale else (top_hit.score < 0.75)
    if not is_borderline:
        return False

    subject_groups: list[tuple[list[str], str]] = []
    for match in _CAPITALIZED_PHRASE_RE.finditer(question):
        raw_tokens = match.group(0).split()
        non_stop = [tok for tok in raw_tokens if tok.lower() not in _FUNCTION_STARTER_WORDS]
        if len(non_stop) < 2:
            continue
        distinctive = [
            tok.lower() for tok in non_stop if tok.lower() not in _BOILERPLATE_SUBJECT_TERMS
        ]
        acronym = "".join(tok[0].lower() for tok in non_stop if tok)
        if distinctive:
            subject_groups.append((distinctive, acronym))

    if not subject_groups:
        return False

    cited_tokens = {
        tok.lower()
        for cit in citations
        for part in (cit.text, *cit.tables_markdown)
        for tok in _TOKEN_RE.findall(part)
    }
    return any(
        not (
            any(word in cited_tokens for word in distinctive)
            or (len(acronym) >= 2 and acronym in cited_tokens)
        )
        for distinctive, acronym in subject_groups
    )


class AnswerEngine:
    """Citation-grounded answering engine supporting extractive, local, and hosted modes."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        local_client: LLMClient | None = None,
        hosted_client: LLMClient | None = None,
    ) -> None:
        if local_client is not None and not isinstance(local_client, LLMClient):
            raise AnswerError("local_client must implement the LLMClient protocol")
        if hosted_client is not None and not isinstance(hosted_client, LLMClient):
            raise AnswerError("hosted_client must implement the LLMClient protocol")
        self._retriever = retriever
        self._local_client = local_client
        self._hosted_client = hosted_client

    def _get_llm_client(self, mode: Literal["local", "hosted"]) -> LLMClient:
        if mode == "local":
            return self._local_client if self._local_client is not None else OllamaClient()
        return self._hosted_client if self._hosted_client is not None else HostedAPIClient()

    def answer(
        self,
        question: str,
        *,
        mode: AnswerMode = "extractive",
        config: RetrievalConfig = "hybrid_rerank",
        top_k: int = 5,
        max_citations: int = 2,
        year: int | None = None,
        doc_type: str | None = None,
        include_amendment_preview: bool = False,
        retrieval_result: RetrievalResult | None = None,
    ) -> AnswerResult:
        """Answer a regulatory question with strict citation grounding and fail-closed guards."""
        if mode not in VALID_ANSWER_MODES:
            raise AnswerError(
                f"Unsupported answer mode {mode!r}; expected one of {VALID_ANSWER_MODES}"
            )
        if not _is_strict_int(max_citations) or max_citations <= 0:
            raise AnswerError(f"max_citations must be a positive integer, got {max_citations!r}")

        t0 = time.perf_counter()
        if retrieval_result is None:
            retrieval_result = self._retriever.retrieve(
                question,
                config=config,
                top_k=top_k,
                year=year,
                doc_type=doc_type,
                include_amendment_preview=include_amendment_preview,
            )

        effective_config = retrieval_result.config
        requested_yr = (
            retrieval_result.requested_year if retrieval_result.requested_year is not None else year
        )
        effective_yr = retrieval_result.effective_year

        if retrieval_result.abstained or not retrieval_result.hits:
            reason = retrieval_result.abstention_reason or "no_matching_clauses"
            return AnswerResult(
                question=question,
                mode=mode,
                config=effective_config,
                answer=f"Abstained ({reason}). No verified regulatory support found.",
                citations=(),
                abstained=True,
                abstention_reason=reason,
                latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                cost_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                requested_year=requested_yr,
                effective_year=effective_yr,
                verification_passed=True,
                retrieval_result=retrieval_result,
            )

        if mode == "extractive":
            citations = select_extractive_citations(
                question,
                retrieval_result.hits,
                max_citations=max_citations,
            )
            verify_answer_citations(
                citations,
                retrieval_result.hits,
                effective_year=effective_yr,
                allowed_section_kinds=retrieval_result.allowed_section_kinds,
            )
            if _has_ungrounded_subject(question, citations, retrieval_result.hits[0]):
                return AnswerResult(
                    question=question,
                    mode=mode,
                    config=effective_config,
                    answer=(
                        "Abstained (ungrounded_subject). "
                        "Retrieved clauses lacked support for the queried subject."
                    ),
                    citations=(),
                    abstained=True,
                    abstention_reason="ungrounded_subject",
                    latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                    cost_usd=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    requested_year=requested_yr,
                    effective_year=effective_yr,
                    verification_passed=True,
                    retrieval_result=retrieval_result,
                )
            answer_text = build_extractive_answer(question, citations)
            return AnswerResult(
                question=question,
                mode=mode,
                config=effective_config,
                answer=answer_text,
                citations=citations,
                abstained=False,
                abstention_reason=None,
                latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                cost_usd=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                requested_year=requested_yr,
                effective_year=effective_yr,
                verification_passed=True,
                retrieval_result=retrieval_result,
            )

        client = self._get_llm_client(mode)
        system_prompt, user_prompt = _build_llm_prompts(question, retrieval_result.hits)
        llm_resp = client.generate(system_prompt, user_prompt)

        cited = _extract_verified_llm_citations(llm_resp.text, retrieval_result.hits)
        if cited is None:
            return AnswerResult(
                question=question,
                mode=mode,
                config=effective_config,
                answer=_ABSTAIN_UNVERIFIED_MSG,
                citations=(),
                abstained=True,
                abstention_reason="unverified_citations",
                latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                cost_usd=llm_resp.cost_usd,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                requested_year=requested_yr,
                effective_year=effective_yr,
                verification_passed=False,
                retrieval_result=retrieval_result,
            )

        try:
            verify_answer_citations(
                cited,
                retrieval_result.hits,
                effective_year=effective_yr,
                allowed_section_kinds=retrieval_result.allowed_section_kinds,
            )
        except CitationVerificationError:
            return AnswerResult(
                question=question,
                mode=mode,
                config=effective_config,
                answer=_ABSTAIN_UNVERIFIED_MSG,
                citations=(),
                abstained=True,
                abstention_reason="unverified_citations",
                latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                cost_usd=llm_resp.cost_usd,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                requested_year=requested_yr,
                effective_year=effective_yr,
                verification_passed=False,
                retrieval_result=retrieval_result,
            )

        return AnswerResult(
            question=question,
            mode=mode,
            config=effective_config,
            answer=llm_resp.text.strip(),
            citations=cited,
            abstained=False,
            abstention_reason=None,
            latency_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
            cost_usd=llm_resp.cost_usd,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            requested_year=requested_yr,
            effective_year=effective_yr,
            verification_passed=True,
            retrieval_result=retrieval_result,
        )


__all__ = [
    "DEFAULT_HOSTED_BASE_URL",
    "DEFAULT_HOSTED_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "VALID_ANSWER_MODES",
    "AnswerEngine",
    "AnswerError",
    "AnswerMode",
    "AnswerResult",
    "Citation",
    "CitationVerificationError",
    "HostedAPIClient",
    "LLMClient",
    "LLMResponse",
    "MissingCredentialsError",
    "OllamaClient",
    "build_extractive_answer",
    "select_extractive_citations",
    "verify_answer_citations",
]
