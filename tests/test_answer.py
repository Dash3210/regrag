"""Unit, verification, adapter, and fail-closed tests for Phase P3 answering."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass, replace
from typing import Any

import pytest
import requests

from regrag.answer import (
    DEFAULT_HOSTED_BASE_URL,
    DEFAULT_HOSTED_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    VALID_ANSWER_MODES,
    AnswerEngine,
    AnswerError,
    AnswerMode,
    AnswerResult,
    Citation,
    CitationVerificationError,
    HostedAPIClient,
    LLMClient,
    LLMResponse,
    MissingCredentialsError,
    OllamaClient,
    build_extractive_answer,
    select_extractive_citations,
    verify_answer_citations,
)
from regrag.retrieve import RetrievalHit, RetrievalResult


def _make_hit(
    *,
    chunk_id: str = "fia_2024_technical::normative::4.1",
    doc_id: str = "fia_2024_technical",
    year: int = 2024,
    doc_type: str = "technical",
    article: str = "Article 4",
    clause_id: str = "4.1",
    parent_clause_id: str | None = "4",
    breadcrumb: str = "Article 4 > 4.1 Minimum mass",
    text: str = "4.1 The minimum mass of the car, without fuel, must not be less than 798kg.",
    tables_markdown: tuple[str, ...] = (),
    cross_refs: tuple[str, ...] = (),
    page_start: int = 12,
    page_end: int = 12,
    section_kind: str = "normative",
    has_diagram: bool = False,
    source_sha256: str = "a" * 64,
    score: float = 5.0,
    rank: int = 1,
    config: str = "hybrid_rerank",
    lexical_score: float | None = 3.2,
    dense_score: float | None = 0.91,
    rrf_score: float | None = 0.032,
    rerank_score: float | None = 5.0,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        year=year,
        doc_type=doc_type,
        article=article,
        clause_id=clause_id,
        parent_clause_id=parent_clause_id,
        breadcrumb=breadcrumb,
        text=text,
        tables_markdown=tables_markdown,
        cross_refs=cross_refs,
        page_start=page_start,
        page_end=page_end,
        section_kind=section_kind,
        has_diagram=has_diagram,
        source_sha256=source_sha256,
        score=score,
        rank=rank,
        config=config,
        lexical_score=lexical_score,
        dense_score=dense_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def _make_citation_from_hit(hit: RetrievalHit) -> Citation:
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


def _make_retrieval_result(
    hits: Sequence[RetrievalHit],
    *,
    query: str = "What is the minimum mass of a Formula 1 car in 2024?",
    config: str = "hybrid_rerank",
    top_k: int = 5,
    requested_year: int | None = 2024,
    effective_year: int | None = 2024,
    requested_doc_type: str | None = "technical",
    allowed_section_kinds: tuple[str, ...] = ("normative", "appendix"),
    abstained: bool = False,
    abstention_reason: str | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        config=config,
        top_k=top_k,
        requested_year=requested_year,
        effective_year=effective_year,
        requested_doc_type=requested_doc_type,
        allowed_section_kinds=allowed_section_kinds,
        hits=tuple(hits),
        abstained=abstained,
        abstention_reason=abstention_reason,
        candidate_count=len(hits),
        latency_ms=4.2,
    )


class _StubRetriever:
    """Offline retriever stub returning preconfigured RetrievalResult objects."""

    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        config: str = "hybrid_rerank",
        *,
        top_k: int = 5,
        year: int | None = None,
        doc_type: str | None = None,
        include_amendment_preview: bool = False,
    ) -> RetrievalResult:
        self.calls.append(
            {
                "query": query,
                "config": config,
                "top_k": top_k,
                "year": year,
                "doc_type": doc_type,
                "include_amendment_preview": include_amendment_preview,
            }
        )
        return self.result


class _StubLLMClient:
    """Offline LLMClient implementation recording prompts and returning canned responses."""

    def __init__(
        self,
        response: LLMResponse,
        *,
        provider: str = "stub",
        model_name: str = "stub-model",
    ) -> None:
        self.provider = provider
        self.model_name = model_name
        self._response = response
        self.prompts: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.prompts.append((system_prompt, user_prompt))
        return self._response


class _FakeHttpResponse:
    """Minimal mock HTTP response compatible with requests.Response."""

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        *,
        status_code: int = 200,
        text_body: str = "",
        json_exc: Exception | None = None,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = text_body or (json.dumps(payload) if payload is not None else "")
        self._json_exc = json_exc

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)  # type: ignore[arg-type]

    def json(self) -> Any:
        if self._json_exc is not None:
            raise self._json_exc
        return self._payload


class _FakeHttpSession:
    """Minimal mock HTTP session recording POST calls."""

    def __init__(
        self,
        response: _FakeHttpResponse | None = None,
        *,
        side_effect: Exception | None = None,
    ) -> None:
        self._response = response or _FakeHttpResponse({})
        self._side_effect = side_effect
        self.calls: list[dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> _FakeHttpResponse:
        self.calls.append(
            {
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
            }
        )
        if self._side_effect is not None:
            raise self._side_effect
        return self._response


def test_public_constants_and_dataclasses() -> None:
    assert VALID_ANSWER_MODES == ("extractive", "local", "hosted")
    assert DEFAULT_OLLAMA_URL == "http://127.0.0.1:11434"
    assert DEFAULT_OLLAMA_MODEL == "llama3.2:3b"
    assert DEFAULT_HOSTED_BASE_URL == "https://api.openai.com/v1"
    assert DEFAULT_HOSTED_MODEL == "gpt-4o-mini"
    assert issubclass(MissingCredentialsError, AnswerError)
    assert issubclass(CitationVerificationError, AnswerError)
    assert issubclass(AnswerError, RuntimeError)

    mode: AnswerMode = "extractive"
    assert mode in VALID_ANSWER_MODES

    assert is_dataclass(LLMResponse)
    assert is_dataclass(Citation)
    assert is_dataclass(AnswerResult)

    resp = LLMResponse(
        text="ok",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.0,
        latency_ms=12.0,
    )
    assert asdict(resp)["prompt_tokens"] == 10
    with pytest.raises(AttributeError):
        resp.text = "mutated"  # type: ignore[misc]

    stub = _StubLLMClient(resp)
    assert isinstance(stub, LLMClient)


def test_select_extractive_citations_keeps_precision_over_unrelated_tail_hits() -> None:
    hit1 = _make_hit(chunk_id="c1", clause_id="4.1", score=8.5, rank=1)
    hit2 = _make_hit(chunk_id="c2", clause_id="4.2", parent_clause_id="9", score=7.6, rank=2)
    hit3 = _make_hit(chunk_id="c3", clause_id="4.3", parent_clause_id="9", score=3.0, rank=3)
    hit4 = _make_hit(chunk_id="c4", clause_id="4.4", parent_clause_id="9", score=1.0, rank=4)

    selected = select_extractive_citations(
        "What is the minimum mass?",
        [hit1, hit2, hit3, hit4],
        max_citations=3,
        score_margin=1.5,
    )
    assert [c.chunk_id for c in selected] == ["c1", "c2"]


def test_select_extractive_citations_uses_cosine_rrf_tight_margin() -> None:
    hit1 = _make_hit(
        chunk_id="d1",
        clause_id="4.1",
        config="dense_clause",
        score=0.92,
        dense_score=0.92,
        lexical_score=None,
        rerank_score=None,
        rank=1,
    )
    hit2_close = _make_hit(
        chunk_id="d2",
        clause_id="4.2",
        parent_clause_id="9",
        config="dense_clause",
        score=0.90,
        dense_score=0.90,
        lexical_score=None,
        rerank_score=None,
        rank=2,
    )
    hit3_far = _make_hit(
        chunk_id="d3",
        clause_id="4.3",
        parent_clause_id="9",
        config="dense_clause",
        score=0.84,
        dense_score=0.84,
        lexical_score=None,
        rerank_score=None,
        rank=3,
    )

    selected = select_extractive_citations(
        "What is the minimum mass?",
        [hit1, hit2_close, hit3_far],
        max_citations=3,
    )
    assert [c.chunk_id for c in selected] == ["d1", "d2"]


def test_select_extractive_citations_includes_cross_ref_and_parent_sibling() -> None:
    hit1 = _make_hit(
        chunk_id="c1",
        clause_id="3.15.17",
        parent_clause_id="3.15",
        cross_refs=("Article 3.15.1",),
        score=9.0,
        rank=1,
    )
    hit_unrelated = _make_hit(
        chunk_id="c_unrel",
        clause_id="9.1",
        parent_clause_id="9",
        score=4.0,
        rank=2,
    )
    hit_xref = _make_hit(
        chunk_id="c_xref",
        clause_id="3.15.1",
        parent_clause_id="3.15",
        score=2.0,
        rank=3,
    )
    hit_parent = _make_hit(
        chunk_id="c_parent",
        clause_id="3.15",
        parent_clause_id="3",
        score=1.5,
        rank=4,
    )
    hit_sibling = _make_hit(
        chunk_id="c_sibling",
        clause_id="3.15.2",
        parent_clause_id="3.15",
        score=1.0,
        rank=5,
    )

    selected = select_extractive_citations(
        "Rear wing deflection",
        [hit1, hit_unrelated, hit_xref, hit_parent, hit_sibling],
        max_citations=4,
        score_margin=1.5,
    )
    assert [c.chunk_id for c in selected] == ["c1", "c_xref", "c_parent", "c_sibling"]

    assert select_extractive_citations("Empty", []) == ()
    with pytest.raises(AnswerError):
        select_extractive_citations("Bad limit", [hit1], max_citations=0)


def test_build_extractive_answer_verbatim_prose_and_table_rows() -> None:
    cit1 = Citation(
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="4.1",
        chunk_id="fia_2024_technical::normative::4.1",
        text=(
            "4.1 Minimum mass of the car.\n"
            "The minimum mass of the car, without fuel, must not be less than 798kg. "
            "Ballast may be added if secured cleanly.\n"
            "Unrelated administrative note about scrutineering forms."
        ),
        score=8.0,
        page_start=25,
        page_end=25,
        section_kind="normative",
    )
    cit2 = Citation(
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="16.3",
        chunk_id="fia_2024_technical::normative::16.3",
        text=(
            "| Property | Units | Min | Max |\n"
            "| --- | --- | --- | --- |\n"
            "| RON |  | 95.0 | 102.0 |\n"
            "| Sulfur | mg/kg |  | <= 10 |"
        ),
        score=7.5,
        page_start=110,
        page_end=110,
        section_kind="normative",
    )

    answer = build_extractive_answer(
        "What is the minimum mass and sulfur limit in mg/kg?", [cit1, cit2]
    )
    assert "[fia_2024_technical::normative::4.1]" in answer
    assert "798kg" in answer
    assert "[fia_2024_technical::normative::16.3]" in answer
    assert "| Sulfur | mg/kg |  | <= 10 |" in answer
    # Zero hallucination: deterministic repeat call produces identical output
    assert answer == build_extractive_answer(
        "What is the minimum mass and sulfur limit in mg/kg?", [cit1, cit2]
    )
    assert build_extractive_answer("No citations", []) == ""


def test_verify_answer_citations_valid_and_sabotage_mutation_preconditions() -> None:
    valid_hit = _make_hit(
        chunk_id="fia_2024_technical::normative::4.1",
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="4.1",
        text="The minimum mass of the car, without fuel, must not be less than 798kg.",
        section_kind="normative",
    )
    valid_citation = _make_citation_from_hit(valid_hit)

    # Mutation precondition: the unmutated citation passes verification cleanly.
    verify_answer_citations(
        [valid_citation],
        [valid_hit],
        effective_year=2024,
        allowed_section_kinds=("normative", "appendix"),
    )

    # Sabotage 1: fabricated chunk_id
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(valid_citation, chunk_id="fia_2024_technical::normative::99.9")],
            [valid_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )

    # Sabotage 2: wrong year (effective_year mismatch AND hit year mismatch)
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(valid_citation, year=2025)],
            [valid_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )
    hit_2025 = replace(valid_hit, year=2025)
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [_make_citation_from_hit(hit_2025)],
            [hit_2025],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )

    # Sabotage 3: tampered text
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(valid_citation, text="The minimum mass is 800kg.")],
            [valid_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )

    # Sabotage 4: disallowed section_kind (e.g. amendment_preview)
    preview_hit = replace(valid_hit, section_kind="amendment_preview")
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [_make_citation_from_hit(preview_hit)],
            [preview_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )

    # Sabotage 5: doc_id or clause_id mismatch
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(valid_citation, doc_id="fia_2024_sporting")],
            [valid_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(valid_citation, clause_id="4.2")],
            [valid_hit],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )


def test_answer_engine_extractive_and_abstention_propagation() -> None:
    hit = _make_hit()
    res_ok = _make_retrieval_result([hit])
    stub_ret = _StubRetriever(res_ok)
    engine = AnswerEngine(stub_ret)  # type: ignore[arg-type]

    ans = engine.answer(
        "What is the minimum mass of a Formula 1 car in 2024?",
        mode="extractive",
        year=2024,
        doc_type="technical",
    )
    assert ans.abstained is False
    assert ans.abstention_reason is None
    assert ans.verification_passed is True
    assert ans.cost_usd == 0.0
    assert ans.prompt_tokens == 0
    assert ans.completion_tokens == 0
    assert ans.requested_year == 2024
    assert ans.effective_year == 2024
    assert len(ans.citations) == 1
    assert "798kg" in ans.answer
    assert ans.retrieval_result is res_ok

    # Abstention propagation from RetrievalResult
    abstained_res = _make_retrieval_result(
        [],
        query="What is the minimum mass in 2026?",
        requested_year=2026,
        effective_year=2026,
        abstained=True,
        abstention_reason="unsupported_year",
    )
    ans_abstained = engine.answer(
        "What is the minimum mass in 2026?",
        mode="extractive",
        retrieval_result=abstained_res,
    )
    assert ans_abstained.abstained is True
    assert ans_abstained.abstention_reason == "unsupported_year"
    assert ans_abstained.citations == ()
    assert ans_abstained.verification_passed is True
    assert (
        ans_abstained.answer
        == "Abstained (unsupported_year). No verified regulatory support found."
    )

    # Bad mode raises AnswerError
    with pytest.raises(AnswerError):
        engine.answer("Question", mode="invalid_mode")  # type: ignore[arg-type]


def test_answer_engine_llm_modes_grounding_and_fail_closed_sabotage() -> None:
    hit1 = _make_hit(
        chunk_id="fia_2024_technical::normative::4.1",
        clause_id="4.1",
        text="4.1 The minimum mass of the car, without fuel, must not be less than 798kg.",
    )
    hit2 = _make_hit(
        chunk_id="fia_2024_technical::normative::4.2",
        clause_id="4.2",
        text="4.2 Ballast can be used provided it is secured.",
        score=4.5,
        rank=2,
    )
    retrieval_res = _make_retrieval_result([hit1, hit2])
    stub_ret = _StubRetriever(retrieval_res)

    # 1. Valid grounded response citing [chunk_id]
    good_llm = _StubLLMClient(
        LLMResponse(
            text=(
                "In 2024, the minimum mass without fuel is 798kg "
                "[fia_2024_technical::normative::4.1]."
            ),
            prompt_tokens=120,
            completion_tokens=20,
            cost_usd=0.00003,
            latency_ms=42.0,
        ),
        provider="hosted",
        model_name="gpt-4o-mini",
    )
    engine = AnswerEngine(stub_ret, hosted_client=good_llm)  # type: ignore[arg-type]
    ans_good = engine.answer(
        "What is the minimum mass in 2024?",
        mode="hosted",
        retrieval_result=retrieval_res,
    )
    assert ans_good.abstained is False
    assert ans_good.verification_passed is True
    assert [c.chunk_id for c in ans_good.citations] == ["fia_2024_technical::normative::4.1"]
    assert ans_good.prompt_tokens == 120
    assert ans_good.completion_tokens == 20
    assert ans_good.cost_usd == pytest.approx(0.00003)

    # 2. Unique clause_id fallback [4.1] resolves cleanly
    clause_llm = _StubLLMClient(
        LLMResponse(
            text="The minimum mass is 798kg [Article 4.1].",
            prompt_tokens=100,
            completion_tokens=15,
            cost_usd=0.0,
            latency_ms=20.0,
        )
    )
    engine_clause = AnswerEngine(stub_ret, local_client=clause_llm)  # type: ignore[arg-type]
    ans_clause = engine_clause.answer(
        "What is the minimum mass in 2024?",
        mode="local",
        retrieval_result=retrieval_res,
    )
    assert ans_clause.abstained is False
    assert [c.chunk_id for c in ans_clause.citations] == ["fia_2024_technical::normative::4.1"]

    # 3. Sabotage: LLM cites a fabricated chunk_id alongside a real one -> FAIL CLOSED
    sabotaged_llm = _StubLLMClient(
        LLMResponse(
            text=(
                "The minimum mass is 798kg [fia_2024_technical::normative::4.1] "
                "and fuel limit is 110kg [fia_2024_technical::normative::99.9]."
            ),
            prompt_tokens=150,
            completion_tokens=25,
            cost_usd=0.00004,
            latency_ms=30.0,
        )
    )
    engine_bad = AnswerEngine(stub_ret, hosted_client=sabotaged_llm)  # type: ignore[arg-type]
    ans_bad = engine_bad.answer(
        "What is the minimum mass in 2024?",
        mode="hosted",
        retrieval_result=retrieval_res,
    )
    assert ans_bad.abstained is True
    assert ans_bad.abstention_reason == "unverified_citations"
    assert ans_bad.citations == ()
    assert ans_bad.verification_passed is False
    assert (
        ans_bad.answer
        == "Abstained (unverified_citations). Generated response lacked verified corpus citations."
    )
    assert ans_bad.prompt_tokens == 150
    assert ans_bad.completion_tokens == 25
    assert ans_bad.cost_usd == pytest.approx(0.00004)

    # 4. LLM cites zero chunks -> FAIL CLOSED
    uncited_llm = _StubLLMClient(
        LLMResponse(
            text="The minimum mass of the car is 798kg.",
            prompt_tokens=90,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=15.0,
        )
    )
    ans_uncited = AnswerEngine(stub_ret, local_client=uncited_llm).answer(  # type: ignore[arg-type]
        "What is the minimum mass in 2024?",
        mode="local",
        retrieval_result=retrieval_res,
    )
    assert ans_uncited.abstained is True
    assert ans_uncited.abstention_reason == "unverified_citations"
    assert ans_uncited.verification_passed is False

    # 5. LLM refuses / abstains -> FAIL CLOSED
    refusal_llm = _StubLLMClient(
        LLMResponse(
            text=(
                "ABSTAIN: The provided excerpts do not answer this question "
                "[fia_2024_technical::normative::4.1]."
            ),
            prompt_tokens=80,
            completion_tokens=12,
            cost_usd=0.0,
            latency_ms=14.0,
        )
    )
    ans_refusal = AnswerEngine(stub_ret, local_client=refusal_llm).answer(  # type: ignore[arg-type]
        "What is the minimum mass in 2024?",
        mode="local",
        retrieval_result=retrieval_res,
    )
    assert ans_refusal.abstained is True
    assert ans_refusal.abstention_reason == "unverified_citations"
    assert ans_refusal.verification_passed is False


def test_ollama_client_mocked_session_and_validation() -> None:
    with pytest.raises(AnswerError):
        OllamaClient(base_url="ftp://127.0.0.1:11434")
    with pytest.raises(AnswerError):
        OllamaClient(base_url="not-a-url")

    fake_resp = _FakeHttpResponse(
        {
            "response": "Minimum mass is 798kg [fia_2024_technical::normative::4.1].",
            "prompt_eval_count": 210,
            "eval_count": 32,
        }
    )
    fake_sess = _FakeHttpSession(fake_resp)
    client = OllamaClient(
        base_url="http://127.0.0.1:11434/",
        model="llama3.2:3b",
        timeout_s=30.0,
        session=fake_sess,
    )
    assert isinstance(client, LLMClient)
    assert client.provider == "ollama"
    assert client.model_name == "llama3.2:3b"

    llm_resp = client.generate("System prompt", "User prompt")
    assert llm_resp.text == "Minimum mass is 798kg [fia_2024_technical::normative::4.1]."
    assert llm_resp.prompt_tokens == 210
    assert llm_resp.completion_tokens == 32
    assert llm_resp.cost_usd == 0.0
    assert llm_resp.latency_ms >= 0.0
    assert len(fake_sess.calls) == 1
    call = fake_sess.calls[0]
    assert call["url"] == "http://127.0.0.1:11434/api/generate"
    assert call["json"] == {
        "model": "llama3.2:3b",
        "system": "System prompt",
        "prompt": "User prompt",
        "stream": False,
    }
    assert call["timeout"] == 30.0

    # HTTP error wraps cleanly as AnswerError
    err_sess = _FakeHttpSession(_FakeHttpResponse({}, status_code=503))
    err_client = OllamaClient(session=err_sess)
    with pytest.raises(AnswerError):
        err_client.generate("sys", "usr")


def test_hosted_api_client_mocked_session_credentials_and_no_key_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reject non-HTTPS for non-local hosts, allow HTTP for localhost/127.0.0.1
    with pytest.raises(AnswerError):
        HostedAPIClient(api_key="sk-test", base_url="http://api.openai.com/v1")
    local_http_client = HostedAPIClient(api_key="sk-test", base_url="http://127.0.0.1:8080/v1")
    assert local_http_client.model_name == DEFAULT_HOSTED_MODEL

    # Explicit empty key raises MissingCredentialsError immediately
    with pytest.raises(MissingCredentialsError):
        HostedAPIClient(api_key="   ")

    # Missing env vars raise MissingCredentialsError on generate()
    monkeypatch.delenv("REGRAG_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unconfigured = HostedAPIClient()
    with pytest.raises(MissingCredentialsError):
        unconfigured.generate("sys", "usr")

    # Reads REGRAG_API_KEY from env when api_key is None, computes cost cleanly
    secret_key = "sk-super-secret-regrag-98765"
    monkeypatch.setenv("REGRAG_API_KEY", secret_key)
    fake_resp = _FakeHttpResponse(
        {
            "choices": [{"message": {"content": "798kg [fia_2024_technical::normative::4.1]"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }
    )
    fake_sess = _FakeHttpSession(fake_resp)
    hosted = HostedAPIClient(
        base_url="https://api.openai.com/v1/",
        model="gpt-4o-mini",
        session=fake_sess,
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
    )
    assert isinstance(hosted, LLMClient)
    assert hosted.provider == "hosted"
    assert secret_key not in repr(hosted)

    llm_resp = hosted.generate("System", "User")
    assert llm_resp.text == "798kg [fia_2024_technical::normative::4.1]"
    assert llm_resp.prompt_tokens == 1000
    assert llm_resp.completion_tokens == 500
    expected_cost = (1000 * 0.15 + 500 * 0.60) / 1_000_000.0
    assert llm_resp.cost_usd == pytest.approx(expected_cost)
    assert fake_sess.calls[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert fake_sess.calls[0]["headers"]["Authorization"] == f"Bearer {secret_key}"

    # Verify secret key NEVER leaks in exception text when transport fails
    leak_sess = _FakeHttpSession(
        side_effect=requests.RequestException(f"Failed request with header Bearer {secret_key}")
    )
    hosted_err = HostedAPIClient(api_key=secret_key, session=leak_sess)
    with pytest.raises(AnswerError) as exc_info:
        hosted_err.generate("sys", "usr")
    assert secret_key not in str(exc_info.value)


def test_answer_edge_cases_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    hit_2024 = _make_hit(
        chunk_id="fia_2024_technical::normative::4.1",
        year=2024,
        clause_id="4.1",
        text="4.1 Minimum mass is 798kg.",
        tables_markdown=("| Year | Mass |\n| --- | --- |\n| 2024 | 798 kg |",),
    )
    hit_2025 = _make_hit(
        chunk_id="fia_2025_technical::normative::4.1",
        doc_id="fia_2025_technical",
        year=2025,
        clause_id="4.1",
        text="4.1 Minimum mass is 800kg.",
        score=4.8,
        rank=2,
    )

    # max_citations=1 stops immediately after rank 1
    single = select_extractive_citations("mass", [hit_2024, hit_2025], max_citations=1)
    assert [c.chunk_id for c in single] == ["fia_2024_technical::normative::4.1"]

    # Ambiguous clause_id [4.1] across 2024 and 2025 hits must fail closed
    multi_year_res = _make_retrieval_result(
        [hit_2024, hit_2025],
        requested_year=None,
        effective_year=None,
    )
    ambiguous_llm = _StubLLMClient(
        LLMResponse(
            text="Minimum mass is 798kg [4.1].",
            prompt_tokens=50,
            completion_tokens=10,
            cost_usd=0.0,
            latency_ms=10.0,
        )
    )
    stub_ret = _StubRetriever(multi_year_res)
    ans_ambig = AnswerEngine(stub_ret, local_client=ambiguous_llm).answer(  # type: ignore[arg-type]
        "Minimum mass?",
        mode="local",
        retrieval_result=multi_year_res,
    )
    assert ans_ambig.abstained is True
    assert ans_ambig.abstention_reason == "unverified_citations"
    assert ans_ambig.verification_passed is False

    # Comma-separated valid chunk_ids and tables_markdown included in prompt
    multi_llm = _StubLLMClient(
        LLMResponse(
            text=(
                "Mass increased from 798kg to 800kg "
                "[fia_2024_technical::normative::4.1, fia_2025_technical::normative::4.1]."
            ),
            prompt_tokens=70,
            completion_tokens=18,
            cost_usd=0.0,
            latency_ms=11.0,
        )
    )
    ans_multi = AnswerEngine(stub_ret, local_client=multi_llm).answer(  # type: ignore[arg-type]
        "Compare mass",
        mode="local",
        retrieval_result=multi_year_res,
    )
    assert ans_multi.abstained is False
    assert [c.chunk_id for c in ans_multi.citations] == [
        "fia_2024_technical::normative::4.1",
        "fia_2025_technical::normative::4.1",
    ]
    assert "| 2024 | 798 kg |" in multi_llm.prompts[0][1]

    # AnswerEngine constructor & parameter validation
    with pytest.raises(AnswerError):
        AnswerEngine(stub_ret, local_client="not-a-client")  # type: ignore[arg-type]
    with pytest.raises(AnswerError):
        AnswerEngine(stub_ret, hosted_client="not-a-client")  # type: ignore[arg-type]
    with pytest.raises(AnswerError):
        AnswerEngine(stub_ret).answer("Q", max_citations=0)  # type: ignore[arg-type]

    # OPENAI_API_KEY fallback when REGRAG_API_KEY is unset + invalid payload guard
    monkeypatch.delenv("REGRAG_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fallback-123")
    bad_hosted_sess = _FakeHttpSession(_FakeHttpResponse({"choices": []}))
    bad_hosted = HostedAPIClient(session=bad_hosted_sess)
    with pytest.raises(AnswerError):
        bad_hosted.generate("sys", "usr")
    assert bad_hosted_sess.calls[0]["headers"]["Authorization"] == "Bearer sk-openai-fallback-123"

    # OllamaClient invalid payload guard
    bad_ollama_sess = _FakeHttpSession(_FakeHttpResponse({"response": 123}))
    with pytest.raises(AnswerError):
        OllamaClient(session=bad_ollama_sess).generate("sys", "usr")

    # Table-only fallback when question keywords don't match table rows
    tbl_cit = Citation(
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="16.3",
        chunk_id="fia_2024_technical::normative::16.3",
        text="| Property | Max |\n| --- | --- |\n| Density | 755 kg/m3 |",
        score=5.0,
        page_start=110,
        page_end=110,
        section_kind="normative",
    )
    tbl_out = build_extractive_answer("Unrelated phrasing", [tbl_cit])
    assert "| Density | 755 kg/m3 |" in tbl_out


def test_wave3a_citation_tables_markdown_and_verification() -> None:
    hit_with_table = _make_hit(
        chunk_id="fia_2024_technical::normative::16.3",
        clause_id="16.3",
        text="16.3 Fuel properties must conform to the specification limits.",
        tables_markdown=(
            "| Property | Units | Min | Max |\n"
            "| --- | --- | --- | --- |\n"
            "| Sulphur | mg/kg |  | 10 |\n"
            "| Lead | g/l |  | 0.005 |",
        ),
        score=6.4,
    )
    res = _make_retrieval_result(
        [hit_with_table],
        query="What is the maximum sulphur content of fuel in mg/kg in 2024?",
    )
    engine = AnswerEngine(_StubRetriever(res))  # type: ignore[arg-type]
    ans = engine.answer(
        "What is the maximum sulphur content of fuel in mg/kg in 2024?",
        mode="extractive",
        retrieval_result=res,
    )
    assert ans.abstained is False
    assert ans.citations[0].tables_markdown == hit_with_table.tables_markdown
    assert "| Sulphur | mg/kg |  | 10 |" in ans.answer

    # Sabotage: tampered tables_markdown raises CitationVerificationError
    cit_ok = _make_citation_from_hit(hit_with_table)
    verify_answer_citations(
        [cit_ok],
        [hit_with_table],
        effective_year=2024,
        allowed_section_kinds=("normative", "appendix"),
    )
    with pytest.raises(CitationVerificationError):
        verify_answer_citations(
            [replace(cit_ok, tables_markdown=("| Sulphur | mg/kg |  | 99 |",))],
            [hit_with_table],
            effective_year=2024,
            allowed_section_kinds=("normative", "appendix"),
        )


def test_wave3a_cross_ref_promotion_from_rank_three() -> None:
    hit_rank1 = _make_hit(
        chunk_id="fia_2024_sporting::normative::6.5.f",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="6.5(f)",
        parent_clause_id="6.5",
        cross_refs=("Article 6.4",),
        text="6.5(f) Points for shortened races follow Article 6.4.",
        score=7.5,
        rank=1,
    )
    hit_rank2_close = _make_hit(
        chunk_id="fia_2024_sporting::normative::6.5.g",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="6.5(g)",
        parent_clause_id="6.5",
        text="6.5(g) Sprint scoring follows the sprint table.",
        score=7.1,
        rank=2,
    )
    hit_rank3_xref = _make_hit(
        chunk_id="fia_2024_sporting::normative::6.4",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="6.4",
        parent_clause_id="6",
        text="6.4 Points will be awarded as 25-18-15-12-10-8-6-4-2-1.",
        score=2.2,
        rank=3,
    )

    selected = select_extractive_citations(
        "How are points awarded when a race is shortened?",
        [hit_rank1, hit_rank2_close, hit_rank3_xref],
        max_citations=2,
        score_margin=1.5,
    )
    assert [c.chunk_id for c in selected] == [
        "fia_2024_sporting::normative::6.5.f",
        "fia_2024_sporting::normative::6.4",
    ]


def test_wave3a_extractive_subject_grounding_guard() -> None:
    pit_lane_hit = _make_hit(
        chunk_id="fia_2024_sporting::normative::34.9",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="34.9",
        text="34.9 Cars must adhere to pit lane speed limits and signal lights.",
        score=0.38,
        rerank_score=0.38,
        rank=1,
    )
    res_ungrounded = _make_retrieval_result(
        [pit_lane_hit],
        query="Can a driver keep the Drag Reduction System open in the pit lane?",
        requested_doc_type="sporting",
    )
    engine = AnswerEngine(_StubRetriever(res_ungrounded))  # type: ignore[arg-type]
    ans_ungrounded = engine.answer(
        "Can a driver keep the Drag Reduction System open in the pit lane?",
        mode="extractive",
        retrieval_result=res_ungrounded,
    )
    assert ans_ungrounded.abstained is True
    assert ans_ungrounded.abstention_reason == "ungrounded_subject"
    assert ans_ungrounded.citations == ()
    assert ans_ungrounded.verification_passed is True

    # Normalized cosine score < 0.86 also triggers the subject-grounding guard
    cosine_hit = _make_hit(
        chunk_id="fia_2024_sporting::normative::34.9",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="34.9",
        text="34.9 Cars must adhere to pit lane speed limits and signal lights.",
        config="dense_clause",
        score=0.83,
        dense_score=0.83,
        lexical_score=None,
        rerank_score=None,
        rank=1,
    )
    res_cosine = _make_retrieval_result(
        [cosine_hit],
        config="dense_clause",
        query="Can a driver keep the Drag Reduction System open in the pit lane?",
    )
    ans_cosine = engine.answer(
        "Can a driver keep the Drag Reduction System open in the pit lane?",
        mode="extractive",
        retrieval_result=res_cosine,
    )
    assert ans_cosine.abstained is True
    assert ans_cosine.abstention_reason == "ungrounded_subject"

    # Boilerplate F1 terms ("FIA Technical Regulations", "Monaco Grand Prix") do NOT false-abstain
    boilerplate_hit = _make_hit(
        chunk_id="fia_2024_sporting::normative::34.7",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="34.7",
        text="34.7 A speed limit of 80 km/h will be imposed in the pit lane.",
        score=0.90,
        rerank_score=0.90,
        rank=1,
    )
    boilerplate_q = (
        "Under FIA Sporting Regulations, what is the pit lane speed at the Monaco Grand Prix?"
    )
    res_boilerplate = _make_retrieval_result(
        [boilerplate_hit],
        query=boilerplate_q,
    )
    ans_boilerplate = engine.answer(
        boilerplate_q,
        mode="extractive",
        retrieval_result=res_boilerplate,
    )
    assert ans_boilerplate.abstained is False
    assert "80 km/h" in ans_boilerplate.answer

    # High-score grounded MGU-K / TCC clauses pass cleanly even with capitalized acronyms
    mguk_hit = _make_hit(
        chunk_id="fia_2024_technical::normative::5.2.3",
        clause_id="5.2.3",
        text="5.2.3 Maximum MGU-K power must not exceed 120kW and TCC limits apply.",
        score=4.2,
        rerank_score=4.2,
        rank=1,
    )
    res_mguk = _make_retrieval_result(
        [mguk_hit],
        query="What is the maximum MGU-K power output and TCC limit in 2024?",
    )
    ans_mguk = engine.answer(
        "What is the maximum MGU-K power output and TCC limit in 2024?",
        mode="extractive",
        retrieval_result=res_mguk,
    )
    assert ans_mguk.abstained is False
    assert "120kW" in ans_mguk.answer


def test_surgical_table_row_selection_and_acronym_grounding() -> None:
    # 1. 8-row table where the matching row is row 7 -> row 7 appears verbatim
    eight_row_table = (
        "| Parameter | Unit | Limit |\n"
        "| --- | --- | --- |\n"
        "| Row1 | kg | 10 |\n"
        "| Row2 | kg | 20 |\n"
        "| Row3 | kg | 30 |\n"
        "| Row4 | kg | 40 |\n"
        "| Row5 | kg | 50 |\n"
        "| Row6 | kg | 60 |\n"
        "| Benzene | % v/v | 1.0 |\n"
        "| Row8 | kg | 80 |"
    )
    cit_eight = Citation(
        doc_id="fia_2024_technical",
        year=2024,
        clause_id="16.3",
        chunk_id="fia_2024_technical::normative::16.3",
        text="16.3 Fuel limits apply.",
        score=6.0,
        page_start=110,
        page_end=110,
        section_kind="normative",
        tables_markdown=(eight_row_table,),
    )
    ans_eight = build_extractive_answer("What is the maximum Benzene limit?", [cit_eight])
    assert "| Benzene | % v/v | 1.0 |" in ans_eight

    # 2. Matching intro prose + table rows without literal keyword overlap
    cit_points = Citation(
        doc_id="fia_2024_sporting",
        year=2024,
        clause_id="6.4",
        chunk_id="fia_2024_sporting::normative::6.4",
        text="6.4 Points for the winner and top finishers are awarded as follows.",
        score=5.0,
        page_start=8,
        page_end=8,
        section_kind="normative",
        tables_markdown=(
            "| Position | Points |\n"
            "| --- | --- |\n"
            "| 1st | 25 |\n"
            "| 2nd | 18 |\n"
            "| 3rd | 15 |",
        ),
    )
    ans_points = build_extractive_answer("How many points does the winner receive?", [cit_points])
    assert "| 1st | 25 |" in ans_points

    # 3. Acronym grounding: "Virtual Safety Car" matching "VSC" at score=0.5 does NOT abstain
    vsc_hit = _make_hit(
        chunk_id="fia_2024_sporting::normative::56.1",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="56.1",
        text="56.1 During a VSC period, all cars must reduce speed.",
        score=0.5,
        rerank_score=0.5,
        rank=1,
    )
    res_vsc = _make_retrieval_result(
        [vsc_hit],
        query="What must drivers do during a Virtual Safety Car period?",
        requested_doc_type="sporting",
    )
    engine = AnswerEngine(_StubRetriever(res_vsc))  # type: ignore[arg-type]
    ans_vsc = engine.answer(
        "What must drivers do during a Virtual Safety Car period?",
        mode="extractive",
        retrieval_result=res_vsc,
    )
    assert ans_vsc.abstained is False
    assert "VSC" in ans_vsc.answer

    # "Drag Reduction System" with neither words nor "drs" at score=0.38 DOES abstain
    drs_miss_hit = _make_hit(
        chunk_id="fia_2024_sporting::normative::34.9",
        doc_id="fia_2024_sporting",
        doc_type="sporting",
        clause_id="34.9",
        text="34.9 Cars must adhere to pit lane speed limits.",
        score=0.38,
        rerank_score=0.38,
        rank=1,
    )
    res_drs_miss = _make_retrieval_result(
        [drs_miss_hit],
        query="Can a driver use the Drag Reduction System in the pit lane?",
        requested_doc_type="sporting",
    )
    ans_drs_miss = engine.answer(
        "Can a driver use the Drag Reduction System in the pit lane?",
        mode="extractive",
        retrieval_result=res_drs_miss,
    )
    assert ans_drs_miss.abstained is True
    assert ans_drs_miss.abstention_reason == "ungrounded_subject"
