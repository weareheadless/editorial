"""Offline tests for provider finding support judgments and story narrowing.

The paired fixture is a synthetic ``market-intelligence/1`` capture in the
exact provider support shape (origin labels, issuer/original_reporting/
republication roles, verbatim quotes, code-point spans and support-aware
finding ids).  No live provider, network, credential, writer or destination is
used; the writer-prompt proof injects one bounded fake transport only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from editorial.providers import research_commissioning as rc
from editorial.providers.commission import (
    Authority,
    CoverageSnapshot,
    Scope,
)
from editorial.providers.reporting_packet import (
    build_reporting_packet,
    canonical_json,
)
from tests import document_set_comparison as dsc
from tests.dec7_bounded_transport import BoundedSingleUseTransport
from tests.test_document_set_comparison import (
    _bounded_coverage_eval,
    _config,
    _profile_file,
    _sha,
    _write_paired,
)

ROOT = Path(__file__).resolve().parents[1]
SUPPORT_FIXTURE = (
    ROOT / "tests" / "fixtures" / "research_api" / "support_paired.json"
)
TENANT = "t_api_fixture"
SITE = "s_api_fixture"
TOPIC = "cinderport:inner-harbour-berthing-fees:2027"
RUN_ID = "run_api_fixture_support_sources"
PINNED_MODEL = "recording-offline"
SUPPORT_FIELDS = (
    "ref",
    "sourceId",
    "url",
    "contentHash",
    "quote",
    "quoteDigest",
    "start",
    "end",
    "origin",
    "role",
)


def _load_support() -> dict:
    return json.loads(SUPPORT_FIXTURE.read_text(encoding="utf-8"))


def _underlying_pair(fixture: dict) -> dict:
    """Pairs keyed by provider finding id for scenario assertions."""
    return {
        row["findingId"]: row
        for row in fixture["companion"]["body"]["report"]["findings"]
    }


def _normalized_origin(value: str) -> str:
    return " ".join(value.casefold().split())


def _adapter_kwargs(fixture: dict, **overrides) -> dict:
    companion_digest = "sha256:" + hashlib.sha256(
        canonical_json(fixture["companion"]["body"]).encode("utf-8")
    ).hexdigest()
    values = {
        "tenant": TENANT,
        "site_id": SITE,
        "run_id": fixture["runId"],
        "profile_revision": 4,
        "profile_hash": fixture["companion"]["body"]["assignment"]["profile"][
            "hash"
        ],
        "assignment_id": "post_support",
        "purpose": "article",
        "topic_identity": TOPIC,
        "profile_id": "p_cinderport_desk",
        "context_expiry": datetime(2027, 4, 6, 10, 0, tzinfo=timezone.utc),
        "as_of": datetime(2027, 4, 5, 10, 0, tzinfo=timezone.utc),
        "expected_companion_digest": companion_digest,
    }
    values.update(overrides)
    return values


def _complete_empty_coverage() -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id="cov_support",
        revision="cov_r1",
        scope=Scope(TENANT, SITE),
        items=(),
        complete=True,
    )


def _run_adapter(fixture: dict, *, coverage: CoverageSnapshot | None = None):
    return rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(
            fixture,
            coverage=coverage or _complete_empty_coverage(),
        ),
    )


def _recompute_support_ids(fixture: dict) -> None:
    """Recompute support-aware companion finding ids after a test mutation."""
    companion = fixture["companion"]["body"]
    read_by_ref = {row["ref"]: row for row in companion["readSources"]}
    for finding in companion["report"]["findings"]:
        source_ids = [
            read_by_ref[ref]["sourceId"] for ref in finding["sourceRefs"]
        ]
        finding["findingId"] = rc._stable_finding_id(
            statement=finding["statement"],
            what_changed=finding["whatChanged"],
            affected_segments=finding["affectedSegments"],
            confidence=finding["confidence"],
            source_ids=source_ids,
            support=finding["support"],
        )


def _refresh_companion_digest(fixture: dict) -> None:
    legacy = fixture["legacy"]["body"]
    fixture["companion"]["body"]["researchResultDigest"] = (
        "sha256:"
        + hashlib.sha256(canonical_json(legacy).encode("utf-8")).hexdigest()
    )


def _write_support_corpus(base: Path, fixture: dict) -> Path:
    corpus = base / "corpus"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "extracted").mkdir()
    sources = []
    documents = []
    for index, source in enumerate(fixture["legacy"]["body"]["sources"], 1):
        doc_id = f"d{index}"
        data = source["excerpt"].encode("utf-8")
        rel_raw = f"raw/{doc_id}.txt"
        rel_ext = f"extracted/{doc_id}.txt"
        (corpus / rel_raw).write_bytes(data)
        (corpus / rel_ext).write_bytes(data)
        digest = _sha(data)
        documents.append((rel_raw, data))
        documents.append((rel_ext, data))
        sources.append(
            {
                "id": doc_id,
                "cited_url": source["url"],
                "usable": True,
                "exclusion_reason": None,
                "fetch": {
                    "http_status": 200,
                    "final_url": source["url"],
                    "fetched_at_utc": source["fetchedAt"],
                    "raw_path": rel_raw,
                    "raw_sha256": digest,
                },
                "source_metadata": {
                    "canonical_url": source["url"],
                    "published_at_utc": source["publishedAt"],
                    "modified_at_utc": source["publishedAt"],
                },
                "temporal_check": {"status": "pre_cutoff"},
                "extracted_body": {"path": rel_ext, "sha256": digest},
            }
        )
    manifest = {
        "cutoff_utc": "2027-04-05T09:00:00Z",
        "summary": {
            "usable_ids": [row["id"] for row in sources],
            "excluded_ids": [],
        },
        "sources": sources,
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (corpus / "manifest.json").write_bytes(manifest_bytes)
    lines = [f"{_sha(manifest_bytes)}  ./manifest.json"]
    lines += [f"{_sha(data)}  ./{rel}" for rel, data in documents]
    (corpus / "checksums.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return corpus


def _setup_support_harness(tmp_path: Path, fixture: dict | None = None):
    fixture = copy.deepcopy(fixture or _load_support())
    profile = _profile_file(tmp_path)
    fixture["companion"]["body"]["assignment"]["profile"] = {
        "revision": 1,
        "hash": "sha256:" + _sha(profile.read_bytes()),
    }
    corpus = _write_support_corpus(tmp_path, fixture)
    config, prior = _config(
        tmp_path,
        profile=profile,
        manifest_sha=_sha((corpus / "manifest.json").read_bytes()),
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    paired_path = _write_paired(tmp_path, fixture)
    return config_path, corpus, prior, paired_path, fixture


class _TrustedCounter:
    def __init__(self, bound: int = 8000):
        self.bound = bound
        self.requests: list[str] = []

    def __call__(self, canonical: str) -> int:
        parsed = json.loads(canonical)
        assert set(parsed) == {"system", "user", "payload", "model"}
        self.requests.append(canonical)
        return self.bound


class _RecordingInner:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[dict] = []

    def __call__(self, request: dict) -> dict:
        self.calls.append(copy.deepcopy(request))
        return {
            "model": PINNED_MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(self.payload)},
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 700,
                "total_tokens": 1600,
            },
        }


def _held_draft_payload(quote: str, source_id: str) -> dict:
    return {
        "title": "Cinderport berthing support verification",
        "dek": "Recorded transport response; held pending independent review.",
        "slug": "cinderport-berthing-support-verification",
        "excerpt": "Recorded transport response; held pending review.",
        "body_markdown": (
            "## What the notices state\n\n"
            + quote
            + "\n\n## Review status\n\n"
            "This synthetic recording exercises the commissioned writer only "
            "and remains held pending independent review."
        ),
        "meta_title": "Cinderport berthing support verification",
        "meta_description": "Synthetic recording for the support evidence path.",
        "claims": [
            {
                "text": "The notice states the inner-harbour berthing fee.",
                "quote": quote,
                "source_id": source_id,
            }
        ],
    }


def test_issuer_supported_finding_is_actionable_and_support_gate_narrows_story():
    fixture = _load_support()
    pairs = _underlying_pair(fixture)
    issuer_id = next(
        fid
        for fid, row in pairs.items()
        if row["support"][0]["role"] == "issuer"
    )
    repub_id = next(
        fid
        for fid, row in pairs.items()
        if row["support"][0]["role"] == "republication"
    )
    same_origin_id = next(
        fid
        for fid, row in pairs.items()
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 1
        and all(s["role"] == "original_reporting" for s in row["support"])
        and len({s["origin"] for s in row["support"]}) == 2
    )
    separate_origin_id = next(
        fid
        for fid, row in pairs.items()
        if len(row["support"]) == 2
        and len({_normalized_origin(s["origin"]) for s in row["support"]}) == 2
        and all(s["role"] == "original_reporting" for s in row["support"])
    )
    issuer_origin_shared_id = next(
        fid
        for fid, row in pairs.items()
        if fid not in {issuer_id, repub_id, same_origin_id, separate_origin_id}
    )
    assert len({issuer_id, repub_id, same_origin_id, separate_origin_id, issuer_origin_shared_id}) == 5

    result = _run_adapter(fixture)
    assert result.status == "consideration"
    assert result.inputs is not None
    assert {row.finding_id for row in result.material.findings} == {
        issuer_id,
        separate_origin_id,
    }
    assert {
        (row.finding_id, row.issue)
        for row in result.material.excluded_findings
    } == {
        (repub_id, "missing_reporting"),
        (same_origin_id, "insufficient_independent_provenance"),
        (issuer_origin_shared_id, "insufficient_independent_provenance"),
    }

    # Issuer authority belongs to that one finding only; the other supported
    # original-reporting finding remains on independent roots instead.
    expected_authority = Authority(
        scope="cinderport harbour authority",
        identity=issuer_id,
    )
    authorities = {
        fact.key: fact.controlling_authority
        for fact in result.inputs.request.required_facts
    }
    issuer_fact_key = next(
        key
        for key, authority in authorities.items()
        if authority == expected_authority
    )
    assert set(authorities.values()) == {expected_authority, None}
    assert len(authorities) == 2

    passages = [row["passageId"] for row in result.inputs.manifest["passages"]]
    assert passages == [
        "ev_issuer_notice",
        "ev_municipal_41",
        "ev_harbour_gazette",
    ]
    assert "ev_regional_wire" not in passages
    assert "ev_municipal_42" not in passages
    assert "ev_other_register" not in passages

    records = [
        record
        for entries in result.inputs.provenance.records.values()
        for record in entries
    ]
    issuer_records = [
        record
        for record in records
        if record.fact.key == issuer_fact_key
    ]
    assert [(r.eligibility, r.authority) for r in issuer_records] == [
        ("primary", expected_authority)
    ]
    assert issuer_records[0].root == (
        f"research_origin:{RUN_ID}:cinderport harbour authority"
    )
    two_origin_records = [
        record for record in records if record.fact.key != issuer_fact_key
    ]
    assert {record.eligibility for record in two_origin_records} == {"primary"}
    assert {record.authority for record in two_origin_records} == {None}
    assert {record.root for record in two_origin_records} == {
        f"research_origin:{RUN_ID}:cinderport municipal record office",
        f"research_origin:{RUN_ID}:harbour gazette",
    }

    # The real policy proceeds on the supported subset to an actionable new.
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    assert packet.decision.reason == "new_topic_uncovered"
    assert len(result.inputs.request.required_facts) == 2
    assert result.material.what_changed == tuple(
        row["statement"]
        for row in fixture["companion"]["body"]["report"]["findings"]
        if row["findingId"] in {issuer_id, separate_origin_id}
    )


@pytest.mark.parametrize(
    ("mutation", "expected_reason", "expected_ref"),
    [
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("quoteDigest", "sha256:" + "0" * 64),
            "support_invalid",
            "report.findings[0].support[0].quoteDigest",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("contentHash", "sha256:" + "1" * 64),
            "support_binding_mismatch",
            "report.findings[0].support[0]",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][0]["support"][
                0
            ].__setitem__("start", 1),
            "support_invalid",
            "report.findings[0].support[0].span",
        ),
        (
            lambda f: f["companion"]["body"]["report"]["findings"][2]["support"].pop(),
            "support_binding_mismatch",
            "report.findings[2].support",
        ),
    ],
)
def test_tampered_support_fields_fail_closed(
    mutation, expected_reason: str, expected_ref: str
):
    fixture = _load_support()
    mutation(fixture)
    result = build_result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert build_result.status == "hold"
    assert build_result.reason == expected_reason
    assert expected_ref in build_result.missing_refs
    assert build_result.inputs is None
    assert build_result.facts == ()


def test_all_excluded_findings_yield_needs_reporting_with_recorded_reasons(
    tmp_path: Path,
):
    fixture = _load_support()
    pairs = _underlying_pair(fixture)
    for index, row in enumerate(
        fixture["companion"]["body"]["report"]["findings"]
    ):
        for support in row["support"]:
            if index == 0:
                support["role"] = "republication"
                support["origin"] = "Regional Wire"
            else:
                support["role"] = "original_reporting"
                support["origin"] = "Shared Wire"
    _recompute_support_ids(fixture)
    assert {
        row["support"][0]["role"]
        for row in fixture["companion"]["body"]["report"]["findings"]
    } == {"republication", "original_reporting"}

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    assert result.material.findings == ()
    expected_excluded = {
        (fid, "missing_reporting")
        if fid == fixture["companion"]["body"]["report"]["findings"][0]["findingId"]
        else (fid, "insufficient_independent_provenance")
        for fid in _underlying_pair(fixture)
    }
    assert {
        (row.finding_id, row.issue) for row in result.material.excluded_findings
    } == expected_excluded
    assert result.inputs.request.required_facts == ()
    assert result.inputs.manifest["passages"] == []
    assert result.inputs.provenance.records == {}
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "needs_reporting"
    assert packet.decision.reason == "missing_required_facts"
    assert packet.sources == ()
    assert packet.selected_passage_ids == ()

    # Same zero-supported provider result through the document-set harness:
    # terminal needs_reporting with the recorded exclusions and no writer call.
    config_path, corpus, prior, paired_path, _ = _setup_support_harness(
        tmp_path, fixture
    )
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert report["status"] == "no_draft"
    assert report["blockers"] == []
    assert report["assessment"]["disposition"] == "needs_reporting"
    # The harness capture supplies no complete coverage snapshot; the genuine
    # decision holds before any writer/coverage call and keeps the reasons.
    assert report["assessment"]["reason"] == "unknown_coverage"
    assert report["assessment"]["terminal"] is True
    recorded = report["assessment"]["excluded_findings"]
    assert {(row["finding_id"], row["issue"]) for row in recorded} == expected_excluded
    assert report["provider_result"]["excluded_findings"] == recorded
    assert report["review_inputs"]["required_points"] == []
    assert prepared is not None
    terminal = dsc.run_prepared_draft(
        prepared, tmp_path / "zero-work", model_transport=object()
    )
    assert terminal["refusal_decision"] == "needs_reporting"
    assert terminal["refusal_reason"] == "unknown_coverage"
    assert terminal["artifact_revision"] is None
    assert terminal["model_calls"] == 0


def test_support_quote_outside_retained_excerpt_is_accepted_and_reaches_writer_passage():
    fixture = _load_support()
    legacy = fixture["legacy"]["body"]
    companion = fixture["companion"]["body"]
    issuer = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    support = issuer["support"][0]
    original_quote = support["quote"]
    source = next(
        row
        for row in legacy["sources"]
        if row["sourceId"] == support["sourceId"]
    )
    binding = next(
        row for row in companion["readSources"] if row["ref"] == support["ref"]
    )
    # The companion retains only a bounded selection (prefix) of the full
    # document; the provider verified the support quote later in that full
    # document, outside the retained excerpt.
    retained_excerpt = original_quote[:40]
    selection_start = 12
    source["excerpt"] = retained_excerpt
    binding["excerptDigest"] = (
        "sha256:" + hashlib.sha256(retained_excerpt.encode("utf-8")).hexdigest()
    )
    binding["selection"] = {
        "kind": "selected_passage",
        "unit": "unicode_code_point",
        "start": selection_start,
        "end": selection_start + len(retained_excerpt),
    }
    support["start"] = selection_start + len(retained_excerpt) + 25
    support["end"] = support["start"] + len(original_quote)
    _recompute_support_ids(fixture)
    _refresh_companion_digest(fixture)

    result = _run_adapter(fixture)
    assert result.status == "consideration" and result.inputs is not None
    assert issuer["findingId"] in {
        row.finding_id for row in result.material.findings
    }
    passage = next(
        row
        for row in result.inputs.manifest["passages"]
        if row["passageId"] == support["ref"]
    )
    assert original_quote in passage["quote"]
    assert retained_excerpt in passage["quote"]
    assert len(passage["quote"]) <= 2000
    packet = build_reporting_packet(
        result.inputs.manifest,
        expected=result.inputs.expected,
        request=result.inputs.request,
        provenance=result.inputs.provenance,
    )
    assert packet.hold is None and packet.decision is not None
    assert packet.decision.disposition == "new"
    issuer_source = next(
        row for row in packet.sources if row.id == support["sourceId"]
    )
    assert any(original_quote in text for text in issuer_source.passages)


def test_support_quote_inside_excerpt_with_wrong_text_is_rejected():
    fixture = _load_support()
    companion = fixture["companion"]["body"]
    issuer = next(
        row
        for row in companion["report"]["findings"]
        if row["support"][0]["role"] == "issuer"
    )
    support = issuer["support"][0]
    wrong_quote = support["quote"][:-1] + "!"
    assert len(wrong_quote) == len(support["quote"])
    assert wrong_quote != support["quote"]
    support["quote"] = wrong_quote
    support["quoteDigest"] = (
        "sha256:" + hashlib.sha256(wrong_quote.encode("utf-8")).hexdigest()
    )
    _recompute_support_ids(fixture)
    result = rc.build_research_commissioning_input(
        fixture["legacy"],
        fixture["companion"],
        **_adapter_kwargs(fixture),
    )
    assert result.status == "hold"
    assert result.reason == "support_binding_mismatch"
    assert "report.findings[0].support[0].span" in result.missing_refs
    assert result.inputs is None


def test_writer_prompt_and_review_inputs_contain_only_supported_findings(
    tmp_path: Path, monkeypatch
):
    from editorial.providers import llm

    def deny_live(*_args, **_kwargs):
        raise AssertionError("ambient model call must not be reached")

    monkeypatch.setattr(llm, "chat", deny_live)
    monkeypatch.setattr(llm, "chain", deny_live)
    monkeypatch.setattr(llm, "resolve_providers", deny_live)
    monkeypatch.setattr(llm, "gateway_chat_completion", deny_live)

    fixture = _load_support()
    pairs = _underlying_pair(fixture)
    supported_ids = {
        fid
        for fid, row in pairs.items()
        if any(support["role"] == "issuer" for support in row["support"])
        or (
            len(row["support"]) == 2
            and len({_normalized_origin(s["origin"]) for s in row["support"]})
            == 2
            and all(
                support["role"] == "original_reporting"
                for support in row["support"]
            )
        )
    }
    excluded_rows = [
        row for fid, row in pairs.items() if fid not in supported_ids
    ]
    assert len(supported_ids) == 2 and len(excluded_rows) == 3

    config_path, corpus, prior, paired_path, _ = _setup_support_harness(
        tmp_path, fixture
    )
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert prepared is not None
    assert report["status"] == "no_draft"
    assert {
        row["finding_id"] for row in report["excluded_findings"]
    } == {row["findingId"] for row in excluded_rows}
    assert report["review_inputs"]["required_points"] == []
    assert {
        row["statement"] for row in prepared["required_findings"]
    } == {
        pairs[fid]["statement"] for fid in supported_ids
    }

    def builder(request):
        assert {
            row["statement"] for row in request["required_findings"]
        } == {pairs[fid]["statement"] for fid in supported_ids}
        rows = []
        for finding in request["required_findings"]:
            for document in request["prior_documents"]:
                rows.append(
                    {
                        "finding_id": finding["id"],
                        "document_id": document["id"],
                        "judgment": "materially_new",
                        "reason": "The supplied prior body does not state this fee change.",
                        "prior_excerpts": [],
                        "actionable_difference": (
                            "Update the guide with the May 2027 inner-harbour fee change."
                        ),
                    }
                )
        return rows

    evaluated_report, evaluated, coverage_transport, coverage_calls = (
        _bounded_coverage_eval(tmp_path, prepared, builder)
    )
    assert coverage_transport.call_count == 1
    assert len(coverage_calls) == 1
    assert evaluated_report["blockers"] == []
    assert evaluated_report["status"] == "ready"
    assert evaluated_report["assessment"]["disposition"] == "update_existing"
    assert evaluated is not None

    points = evaluated["report"]["review_inputs"]["required_points"]
    points_text = json.dumps(points, ensure_ascii=False)
    assert {row["description"] for row in points} == {
        " ".join(pairs[fid]["statement"].split()) for fid in supported_ids
    }
    assert {row["id"] for row in points} == supported_ids
    assert evaluated["required_points"] == points
    assert evaluated["report"]["review_inputs"]["required_points_source"] == (
        "derived_from_validated_findings"
    )

    sources = evaluated["probe"]["packet"].sources
    assert len(sources) == 3
    source_ids = {
        row["sourceId"]
        for row in fixture["legacy"]["body"]["sources"]
        if row["url"] in {source.url for source in sources}
    }
    assert {source.id for source in sources} == source_ids
    quote = sources[0].passages[0] if sources[0].passages else sources[0].text
    payload = _held_draft_payload(quote, sources[0].id)
    inner = _RecordingInner(payload)
    counter = _TrustedCounter()
    transport = BoundedSingleUseTransport(
        inner=inner,
        run_record_path=tmp_path / "support-writer.jsonl",
        pinned_model=PINNED_MODEL,
        input_token_counter=counter,
        max_output_tokens=24000,
        input_rate_units_per_token=2,
        output_rate_units_per_token=10,
        approved_ceiling_units=5_000_000,
    )
    outcome = dsc.run_prepared_draft(
        evaluated, tmp_path / "support-work", model_transport=transport
    )
    assert outcome["state"] == "held"
    assert outcome["artifact_revision"] == 1
    assert outcome["model_calls"] == 1
    assert transport.call_count == 1 and len(inner.calls) == 1
    prompt_text = inner.calls[0]["system"] + "\n" + inner.calls[0]["user"]
    assert "Bounded research analysis" in prompt_text
    for fid in supported_ids:
        assert pairs[fid]["statement"] in prompt_text
        assert " ".join(pairs[fid]["statement"].split()) in points_text
    supported_refs = {
        ref
        for fid in supported_ids
        for ref in pairs[fid]["sourceRefs"]
    }
    for row in excluded_rows:
        assert row["statement"] not in prompt_text
        assert " ".join(row["statement"].split()) not in points_text
        assert row["whatChanged"] not in prompt_text
        for support in row["support"]:
            # Shared excerpts remain when they also support a kept finding;
            # excluded-only sources never reach the writer.
            if support["ref"] not in supported_refs:
                assert support["quote"] not in prompt_text
                assert support["url"] not in prompt_text
    assert "Regional Wire" not in prompt_text
    assert "Other Register" not in prompt_text
    assert "records/2027-42" not in prompt_text
    assert "regional-wire.example" not in prompt_text
    assert "other-register.example" not in prompt_text
    for excluded in excluded_rows:
        assert excluded["findingId"] not in prompt_text
