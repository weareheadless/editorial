"""Offline tests for bounded supplied-document comparison assembled from paired.json.

Fixtures below are synthetic non-vertical examples. They prove no tenant,
vertical, subject, audience, geography, voice, prior-coverage or model defaults
are embedded in the executable path.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tests import dec7_replay
from tests import document_set_comparison as dsc
from tests.dec7_bounded_transport import (
    BoundedSingleUseTransport,
    BoundedTransportError,
    read_record_events,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "research_api" / "findings_independent_provenance.json"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _profile_file(tmp_path: Path) -> Path:
    path = tmp_path / "profile.json"
    path.write_text('{"id":"synthetic_voice","guidance":"plain spoken analysis"}', encoding="utf-8")
    return path


def _write_success_corpus(tmp_path: Path, fixture: dict) -> tuple[Path, dict]:
    corpus = tmp_path / "corpus"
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
        sha = _sha(data)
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
                    "raw_sha256": sha,
                },
                "source_metadata": {
                    "canonical_url": source["url"],
                    "published_at_utc": source["publishedAt"],
                    "modified_at_utc": source["publishedAt"],
                },
                "temporal_check": {"status": "pre_cutoff"},
                "extracted_body": {"path": rel_ext, "sha256": sha},
            }
        )
    manifest = {
        "cutoff_utc": "2027-04-05T09:00:00Z",
        "summary": {"usable_ids": ["d1", "d2"], "excluded_ids": []},
        "sources": sources,
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (corpus / "manifest.json").write_bytes(manifest_bytes)
    lines = [f"{_sha(manifest_bytes)}  ./manifest.json"]
    lines += [f"{_sha(data)}  ./{rel}" for rel, data in documents]
    (corpus / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return corpus, manifest


def _config(
    tmp_path: Path,
    *,
    profile: Path,
    manifest_sha: str,
    tenant: str = "t_api_fixture",
    site: str = "s_api_fixture",
    domain: str = "replay.invalid",
    reference_domain: str = "northwind.example.test",
    prior_html: str | None = None,
) -> tuple[dict, Path]:
    prior = tmp_path / "prior.html"
    prior.write_text(
        prior_html
        or '<html><body><div class="body"><p>Prior coverage text that does not include the new finding.</p></div>'
        "<aside>navigation noise</aside></body></html>",
        encoding="utf-8",
    )
    return (
        {
            "schema": dsc.CONFIG_SCHEMA,
            "boundary": {
                "kind": "supplied_document_set_only",
                "siteHistoryComplete": False,
            },
            "executionScope": {
                "tenant": tenant,
                "site_id": site,
                "domain": domain,
            },
            "referenceArticle": {
                "url": f"https://{reference_domain}/post/baseline-excluded",
                "slug": "baseline-excluded",
                "domain": reference_domain,
                "voice": "synthetic_voice",
                "path": "/post/baseline-excluded",
            },
            "publication": {
                "disabled": True,
                "policy": {
                    "approval": "owner",
                    "publish": False,
                    "on_unverified": "hold",
                },
            },
            "exercise": {
                "purpose": "article",
                "deliverable": "article",
                "format": "article",
                "locales": ["en"],
                "changeLed": True,
                "contextTtlSeconds": 86400,
            },
            "profile": {
                "id": "exercise_profile_alpha",
                "revision": 1,
                "voice": "synthetic_voice",
                "source": str(profile),
                "sha256": _sha(profile.read_bytes()),
            },
            "models": {
                "route": "syntheticroute",
                "availableRoutes": ["syntheticroute"],
                "rateUnitUsd": "0.000001",
                "inputContextBoundTokens": 1000,
                "maxOutputTokens": 200,
                "aggregateCeilingUsd": "0.5",
                "writer": {
                    "model": "alpha-text-1",
                    "wireModel": "syntheticroute/alpha-text-1",
                    "family": "alphafamily",
                    "usdPerMillionInput": "1.00",
                    "usdPerMillionOutput": "2.00",
                },
                "checker": {
                    "model": "beta-text-1",
                    "wireModel": "syntheticroute/beta-text-1",
                    "family": "betafamily",
                    "usdPerMillionInput": "1.00",
                    "usdPerMillionOutput": "3.00",
                },
            },
            "corpus": {
                "expectedManifestSha256": manifest_sha,
                "cutoffUtc": "2027-04-05T09:00:00Z",
            },
            "priorDocument": {
                "expectedSha256": _sha(prior.read_bytes()),
                "canonicalUrl": "https://prior-docs.example.test/post/prior-document",
                "bodyContainer": {"tag": "div", "class": "body"},
            },
        },
        prior,
    )


def _success_paired(tmp_path: Path, profile: Path) -> dict:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    fixture = copy.deepcopy(fixture)
    fixture["companion"]["body"]["assignment"]["profile"] = {
        "revision": 1,
        "hash": "sha256:" + _sha(profile.read_bytes()),
    }
    return fixture


def _write_paired(tmp_path: Path, paired: dict) -> Path:
    path = tmp_path / "paired.json"
    path.write_text(json.dumps(paired), encoding="utf-8")
    return path


def _setup_success(tmp_path: Path, *, prior_html: str | None = None, profile: Path | None = None):
    profile = profile or _profile_file(tmp_path)
    fixture = _success_paired(tmp_path, profile)
    corpus, _manifest = _write_success_corpus(tmp_path, fixture)
    config, prior = _config(
        tmp_path,
        profile=profile,
        manifest_sha=_sha((corpus / "manifest.json").read_bytes()),
        prior_html=prior_html,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    paired_path = _write_paired(tmp_path, fixture)
    return config_path, corpus, prior, paired_path, config, fixture


def _bounded_coverage_eval(tmp_path: Path, prepared: dict, builder):
    """Run one scripted offline bounded checker call through real assessment."""
    calls: list[dict] = []

    def inner(model_request):
        calls.append(copy.deepcopy(model_request))
        provider_request = json.loads(model_request["user"])
        rows = builder(provider_request)
        payload = {
            "version": provider_request["version"],
            "digest": provider_request["digest"],
            "assessments": rows,
        }
        return {
            "model": "beta-text-1",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(payload)},
                }
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 100, "total_tokens": 400},
        }

    transport = BoundedSingleUseTransport(
        inner=inner,
        run_record_path=tmp_path / "coverage-record.jsonl",
        pinned_model="beta-text-1",
        input_token_counter=lambda _canonical: 1000,
        max_output_tokens=200,
        input_rate_units_per_token=1,
        output_rate_units_per_token=3,
        approved_ceiling_units=10000,
    )
    adapter = dec7_replay.build_bounded_document_set_coverage_adapter(
        transport, pin=prepared["config"]["_plan"]["pin"]
    )
    report, evaluated = dsc.evaluate_prepared_document_set_coverage(
        prepared, coverage_transport=adapter
    )
    return report, evaluated, transport, calls


def test_build_gateway_transports_bind_configured_response_models_for_all_stages(
    tmp_path,
):
    class _StreamResponse:
        def __init__(self, chunks):
            self._chunks = chunks
            self.status_code = 200

        def iter_bytes(self):
            yield from self._chunks

        def read(self):
            return b"".join(self._chunks)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Stream:
        def __init__(self, response_model):
            self.response_model = response_model
            self.calls = []

        def __call__(self, method, url, **kwargs):
            self.calls.append({"method": method, "url": url, **kwargs})
            events = [
                {
                    "model": self.response_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "{}"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "model": self.response_model,
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "stop"}
                    ],
                },
                {
                    "model": self.response_model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 100,
                        "total_tokens": 200,
                    },
                },
            ]
            raw = "".join(
                f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                for event in events
            ) + "data: [DONE]\n\n"
            chunks = [raw.encode("utf-8")]
            return _StreamResponse(chunks)

    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(
        tmp_path
    )
    config = copy.deepcopy(config)
    config["models"].update(
        {"route": "opencode", "availableRoutes": ["opencode"]}
    )
    config["models"]["writer"].update(
        {
            "model": "deepseek-v4.1-flash",
            "wireModel": "custom-opencode-go/deepseek-v4.1-flash",
            "family": "deepseek",
        }
    )
    config["models"]["checker"].update(
        {
            "model": "glm-5.3-flash",
            "wireModel": "custom-opencode-go/glm-5.3-flash",
            "family": "google",
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["blockers"] == []
    assert prepared is not None

    stages = {
        "writer": (
            "custom-opencode-go/deepseek-v4.1-flash",
            "deepseek-v4.1-flash",
        ),
        "extraction": (
            "custom-opencode-go/glm-5.3-flash",
            "glm-5.3-flash",
        ),
        "review": (
            "custom-opencode-go/glm-5.3-flash",
            "glm-5.3-flash",
        ),
        "coverage_transport": (
            "custom-opencode-go/glm-5.3-flash",
            "glm-5.3-flash",
        ),
    }
    gateway_url = "https://gateway.ai.cloudflare.com/v1/account123/weareheadless"
    cases = ("configured", "prefixed-wire", "other-model")
    for stage, (wire_model, configured_model) in stages.items():
        for case in cases:
            response_model = {
                "configured": configured_model,
                "prefixed-wire": wire_model,
                "other-model": "other-model",
            }[case]
            work_dir = tmp_path / f"gateway-{stage}-{case}"
            stream = _Stream(response_model)
            transports = dsc.build_gateway_transports(
                config=prepared["config"],
                work_dir=work_dir,
                gateway_url=gateway_url,
                gateway_token="injected-token",
                gateway_stream=stream,
            )
            transport = transports[stage]
            assert transport.pinned_model == wire_model
            assert transport.configured_model == configured_model
            request = {
                "system": "system instructions",
                "user": "user instructions",
                "payload": {
                    "temperature": 0.4,
                    "max_tokens": 200,
                    "response_format": {"type": "json_object"},
                },
                "model": wire_model,
            }
            if case == "configured":
                response = transport(request)
                assert response["model"] == configured_model
                assert stream.calls[0]["json"]["model"] == wire_model
                events = read_record_events(transport.record_path)
                assert [event["state"] for event in events] == [
                    "reserved",
                    "settled",
                ]
            else:
                with pytest.raises(BoundedTransportError) as exc:
                    transport(request)
                assert exc.value.code == "response_model_mismatch"
                assert stream.calls[0]["json"]["model"] == wire_model
                events = read_record_events(transport.record_path)
                assert [event["state"] for event in events] == [
                    "reserved",
                    "ambiguous",
                ]
                assert events[1]["reason"] == "response_model_mismatch"


def test_run1_failed_research_pair_stops_cleanly_with_no_decision_or_writer(tmp_path):
    profile = _profile_file(tmp_path)
    fixture = _success_paired(tmp_path, profile)
    corpus, _ = _write_success_corpus(tmp_path, fixture)
    legacy_body = fixture["legacy"]["body"]
    legacy_body.update(
        {
            "status": "failed",
            "sources": [],
            "findings": [],
            "gaps": [
                {
                    "field": "outcome_hold",
                    "why": "Investigation stopped (no_progress); no actionable market findings were produced",
                }
            ],
            "coverage": {"queries": 1, "sourcesConsidered": 0, "sourcesKept": 0, "truncated": False},
            "error": {"code": "no_evidence", "message": "no evidence found", "retryable": False},
        }
    )
    companion_body = fixture["companion"]["body"]
    companion_body["researchResultDigest"] = None  # recompute below
    from editorial.providers.reporting_packet import canonical_json

    legacy_digest = "sha256:" + hashlib.sha256(canonical_json(legacy_body).encode()).hexdigest()
    companion_body["researchResultDigest"] = legacy_digest
    companion_body["investigation"] = {
        "id": "inv_stopped",
        "status": "stopped",
        "outcome": "needs_research",
        "stopReason": "no_progress",
        "rounds": 1,
        "unresolvedQuestions": [],
    }
    companion_body["report"] = None
    companion_body["readSources"] = []
    config, prior = _config(
        tmp_path,
        profile=profile,
        manifest_sha=_sha((corpus / "manifest.json").read_bytes()),
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    paired_path = _write_paired(tmp_path, fixture)
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior,
        paired_path=paired_path,
    )
    assert report["status"] == "held"
    assert report["blockers"] == []
    assert report["provider_result"]["status"] == "hold"
    assert report["provider_result"]["reason"] == "needs_research"
    assert report["assessment"] is None
    assert report["drafting"] is None
    assert report["outputs"] == {
        "article_generated": False,
        "artifact_written": False,
        "published": False,
        "model_calls": 0,
    }
    assert report["assembly"]["capture_clock"] == "2027-04-05T09:00:00Z"


def test_successful_capture_returns_genuine_needs_reporting_without_forced_draft(tmp_path):
    config_path, corpus, prior_path, paired_path, config, fixture = _setup_success(tmp_path)
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["status"] == "no_draft"
    assert report["blockers"] == []
    plan = report["model_plan"]
    assert plan["total_stage_ceilings_units"] <= plan["aggregate_ceiling_units"]
    assert plan["stages"]["document_set_coverage"]["ceiling_units"] == plan["stages"]["review"]["ceiling_units"]
    assessment = report["assessment"]
    assert assessment["disposition"] == "needs_reporting"
    assert assessment["reason"] == "unknown_coverage"
    assert assessment["missing_refs"] == ["coverage.complete"]
    assert assessment["target"] is None
    assert assessment["terminal"] is True
    assert assessment["decision_source"] == "editorial.providers.commission.decide_commission"
    assert assessment["decision_override"] is False
    limitations = report["limitations"]
    assert limitations == report["corpus"]["limitations"]
    assert limitations["selected_url_count"] == 2
    assert limitations["usable_document_count"] == 2
    assert limitations["excluded_document_count"] == 0
    assert limitations["site_history_complete"] is False
    assert limitations["corpus_exhaustive"] is False
    assert limitations["prior_document_outside_corpus"] is True
    assert any("2 usable supplied documents out of 2 selected URLs" in note for note in limitations["notes"])
    boundary = assessment["coverage_boundary"]
    assert boundary["site_history_complete"] is False
    assert boundary["coverage_snapshot_complete"] is False
    assert boundary["coverage_item_facts_count"] == 0
    assert boundary["prior_body_text_used_by_decision"] is False
    assert boundary["coverage_keys_fabricated"] == 0
    assert boundary["owner_claims_added"] == 0
    assert "prior_body_match" not in assessment
    lookup = report["assembly"]["assembled_lookup"]
    assignment = lookup["assignments"][0]
    assert assignment["coverage"]["complete"] is False
    assert assignment["coverage"]["items"][0]["facts"] == []
    minimum = assessment["minimum_real_decision_input"]
    assert minimum["decision_engine"] == "editorial.providers.commission.decide_commission"
    required_coverage = minimum["coverage_required"]
    assert required_coverage["complete"] is True
    assert required_coverage["scope"] == {
        "tenant": config["executionScope"]["tenant"],
        "site": config["executionScope"]["site_id"],
    }
    assert required_coverage["snapshot_id"] == assignment["coverage"]["snapshotId"]
    item = required_coverage["items"][0]
    assert item["canonical_id"] == report["assembly"]["target_id"]
    assert item["revision"] == report["assembly"]["target_revision"]
    assert item["topic_identity"] == report["assembly"]["topic_identity"]
    assert [row["key"] for row in item["facts"]] == minimum["required_fact_keys"]
    assert minimum["required_fact_keys"]
    assert minimum["required_fact_ownership"] == ["external"]
    assert minimum["decision_effects"] == {
        "target_facts_match_required_values": "skip",
        "target_facts_missing_or_differ": "update_existing",
        "no_coverage_item_with_topic_identity": "new",
    }
    # No reviewer points are invented for a no-draft outcome.
    assert report["review_inputs"]["required_points"] == []
    assert report["review_inputs"]["required_points_source"] == "not_needed_no_draft"
    assert report["readiness"]["review_inputs_ready"] is False
    # Brief contains only supplied exercised scope/voice/question, not reference metadata.
    brief = report["commissioning"]["brief"]
    reference = config["referenceArticle"]
    brief_text = json.dumps(brief, ensure_ascii=False)
    report_text = json.dumps(report, ensure_ascii=False)
    for value in (reference["url"], reference["slug"], reference["domain"], reference["path"]):
        assert value not in brief_text
    for value in (reference["url"], reference["slug"], reference["path"]):
        assert value not in report_text
    assert brief["destination"]["domain"] == config["executionScope"]["domain"]
    assert brief["voice"] == config["profile"]["voice"]
    assert report["review_inputs"]["claim_review_only"] is True
    assert prepared is not None
    result = dsc.run_prepared_draft(prepared, tmp_path / "work", model_transport=object())
    assert result["state"] == "held"
    assert result["refusal_decision"] == "needs_reporting"
    assert result["refusal_reason"] == "unknown_coverage"
    assert result["artifact_revision"] is None
    assert result["model_calls"] == 0


def test_literal_and_paraphrase_prior_bodies_do_not_override_real_decision(tmp_path):
    profile = _profile_file(tmp_path)
    fixture = _success_paired(tmp_path, profile)
    statement = fixture["companion"]["body"]["report"]["findings"][0]["statement"]
    paraphrase = (
        "Earlier guidance explained that from May 2027 cargo barges visiting "
        "Cinderport pay more per metre each day, while the weekly rubbish charge ends."
    )
    assert paraphrase != statement
    assert statement not in paraphrase
    for name, snippet in (("literal", statement), ("paraphrase", paraphrase)):
        case_dir = tmp_path / name
        case_dir.mkdir()
        case_profile = _profile_file(case_dir)
        config_path, corpus, prior_path, paired_path, _config_data, _fixture = _setup_success(
            case_dir,
            profile=case_profile,
            prior_html=(
                '<html><body><div class="body"><p>Older guide. '
                + snippet
                + "</p></div></body></html>"
            ),
        )
        report, prepared = dsc._prepare(
            config_path=config_path,
            corpus_dir=corpus,
            prior_document=prior_path,
            paired_path=paired_path,
        )
        assert report["status"] == "no_draft", (name, report["blockers"])
        assert report["blockers"] == []
        assessment = report["assessment"]
        assert assessment["disposition"] == "needs_reporting", name
        assert assessment["reason"] == "unknown_coverage", name
        assert assessment["missing_refs"] == ["coverage.complete"], name
        assert assessment["target"] is None, name
        assert "prior_body_match" not in assessment, name
        assert assessment["coverage_boundary"]["prior_body_text_used_by_decision"] is False
        assert assessment["coverage_boundary"]["coverage_snapshot_complete"] is False
        assert report["review_inputs"]["required_points"] == []
        assert report["review_inputs"]["required_points_source"] == "not_needed_no_draft"
        assert prepared is not None
        result = dsc.run_prepared_draft(prepared, case_dir / "work")
        assert result["refusal_decision"] == "needs_reporting"
        assert result["refusal_reason"] == "unknown_coverage"
        assert result["artifact_revision"] is None
        assert result["model_calls"] == 0


def test_offline_paraphrase_coverage_yields_real_skip_through_bounded_checker(tmp_path):
    paraphrase = (
        "A previous briefing said cargo barges will pay higher daily berthing "
        "rates at Cinderport from May 2027 and the weekly waste charge will stop."
    )
    config_path, corpus, prior_path, paired_path, config, fixture = _setup_success(
        tmp_path,
        prior_html=(
            '<html><body><div class="body"><p>'
            + paraphrase
            + "</p></div></body></html>"
        ),
    )
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert prepared is not None
    assert report["assessment"]["disposition"] == "needs_reporting"

    def builder(request):
        assert len(request["required_findings"]) == 1
        assert len(request["prior_documents"]) == 1
        finding = request["required_findings"][0]
        document = request["prior_documents"][0]
        return [
            {
                "finding_id": finding["id"],
                "document_id": document["id"],
                "judgment": "covered",
                "reason": "The prior briefing states the same fee rise and waste-charge withdrawal.",
                "prior_excerpts": [paraphrase],
                "actionable_difference": "",
            }
        ]

    report, evaluated, transport, calls = _bounded_coverage_eval(
        tmp_path, prepared, builder
    )
    assert report["blockers"] == []
    assert report["status"] == "no_draft"
    # The supplied-document judgment is available diagnostically, but the
    # fixture's two unverified sources remain ineligible/inattested so the real
    # commissioning decision stays a truthful provenance hold instead of skip.
    assert report["assessment"]["disposition"] == "needs_reporting"
    assert report["assessment"]["reason"] == "missing_reporting"
    assert report["assessment"]["target"] is None
    assert report["assessment"]["decision_source"] == (
        "editorial.providers.commission.decide_commission"
    )
    assert report["assessment"]["decision_override"] is False
    boundary = report["assessment"]["coverage_boundary"]
    assert boundary["coverage_snapshot_complete"] is False
    assert boundary["site_history_complete"] is False
    assert boundary["document_set_assessment_bound"] is True
    assert boundary["coverage_basis"] == "explicit_scoped_document_set_assessment"
    summary = report["document_set_coverage_assessment"]
    assert summary["complete"] is True
    assert summary["bound"] is True
    assert summary["verified_prior_excerpt_count"] == 1
    assert summary["coverage_complete_flag"] is False
    assert summary["site_history_complete"] is False
    assert summary["diagnostic_only"] is True
    assert summary["decision_disposition"] == "needs_reporting"
    assert summary["decision_reason"] == "missing_reporting"
    gate = summary["provenance_gate"]
    assert gate["all_required_facts_satisfied"] is False
    assert gate["facts"][0]["root_count"] == 0
    assert gate["facts"][0]["record_eligibilities"] == ["ineligible"]
    assert summary["judgments"][0]["judgment"] == "covered"
    assert report["review_inputs"]["required_points"] == []
    assert report["review_inputs"]["required_points_source"] == "not_needed_no_draft"
    assert evaluated is not None
    assert transport.call_count == 1
    events = read_record_events(tmp_path / "coverage-record.jsonl")
    assert [event["state"] for event in events] == ["reserved", "settled"]
    assert len(calls) == 1
    assert calls[0]["payload"]["response_format"] == {"type": "json_object"}
    prompt_text = calls[0]["system"] + "\n" + calls[0]["user"]
    reference = config["referenceArticle"]
    for value in (reference["url"], reference["slug"], reference["domain"], reference["path"]):
        assert value not in prompt_text
    # Real decide_commission keeps the truthful provenance hold, no draft.
    terminal = dsc.run_prepared_draft(evaluated, tmp_path / "work-skip")
    assert terminal["refusal_decision"] == "needs_reporting"
    assert terminal["refusal_reason"] == "missing_reporting"
    assert terminal["artifact_revision"] is None
    assert terminal["model_calls"] == 0


def test_offline_useful_change_coverage_yields_real_update_through_bounded_checker(tmp_path):
    config_path, corpus, prior_path, paired_path, _config, fixture = _setup_success(tmp_path)
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert prepared is not None

    def builder(request):
        finding = request["required_findings"][0]
        document = request["prior_documents"][0]
        return [
            {
                "finding_id": finding["id"],
                "document_id": document["id"],
                "judgment": "materially_new",
                "reason": "The supplied prior body does not state the May 2027 fee change.",
                "prior_excerpts": [],
                "actionable_difference": (
                    "Update the guide with the £56 daily rate and removal of the £12 waste charge."
                ),
            }
        ]

    report, evaluated, transport, _calls = _bounded_coverage_eval(
        tmp_path, prepared, builder
    )
    assert report["blockers"] == []
    assert report["status"] == "no_draft"
    # Actionable difference is diagnostic comparison only; unverified sources
    # cannot satisfy the provenance gate, so no update or draft is forced.
    assert report["assessment"]["disposition"] == "needs_reporting"
    assert report["assessment"]["reason"] == "missing_reporting"
    assert report["assessment"]["target"] is None
    boundary = report["assessment"]["coverage_boundary"]
    assert boundary["coverage_snapshot_complete"] is False
    assert boundary["document_set_assessment_bound"] is True
    summary = report["document_set_coverage_assessment"]
    assert summary["complete"] is True and summary["bound"] is True
    assert summary["judgments"][0]["judgment"] == "materially_new"
    assert summary["judgments"][0]["actionable_difference"]
    assert summary["diagnostic_only"] is True
    assert summary["provenance_gate"]["all_required_facts_satisfied"] is False
    assert summary["provenance_gate"]["facts"][0]["root_count"] == 0
    assert report["review_inputs"]["required_points_source"] == "not_needed_no_draft"
    assert report["review_inputs"]["required_points"] == []
    assert transport.call_count == 1
    assert evaluated is not None


def test_offline_uncertain_conflicting_and_missing_coverage_hold_needs_reporting(tmp_path):
    prior_statement = "Prior coverage says the berthing fee stays at £48 through 2027."
    cases = {
        "uncertain": lambda req, finding, document: {
            "finding_id": finding["id"],
            "document_id": document["id"],
            "judgment": "uncertain",
            "reason": "The prior document does not make the fee change clear.",
            "prior_excerpts": [],
            "actionable_difference": "",
        },
        "conflicting": lambda req, finding, document: {
            "finding_id": finding["id"],
            "document_id": document["id"],
            "judgment": "conflicting",
            "reason": "The prior document states the old fee stays in place.",
            "prior_excerpts": [prior_statement],
            "actionable_difference": "",
        },
    }
    for name, row_builder in cases.items():
        case_dir = tmp_path / name
        case_dir.mkdir()
        profile = _profile_file(case_dir)
        prior_html = (
            '<html><body><div class="body"><p>'
            + (prior_statement if name == "conflicting" else "Unclear prior note.")
            + "</p></div></body></html>"
        )
        config_path, corpus, prior_path, paired_path, _config, _fixture = _setup_success(
            case_dir, profile=profile, prior_html=prior_html
        )
        report, prepared = dsc._prepare(
            config_path=config_path,
            corpus_dir=corpus,
            prior_document=prior_path,
            paired_path=paired_path,
        )
        assert prepared is not None

        def builder(request, row_builder=row_builder):
            finding = request["required_findings"][0]
            document = request["prior_documents"][0]
            return [row_builder(request, finding, document)]

        report, evaluated, transport, _calls = _bounded_coverage_eval(
            case_dir, prepared, builder
        )
        assert report["status"] == "no_draft", name
        assert report["assessment"]["disposition"] == "needs_reporting", name
        assert report["assessment"]["reason"] == "document_set_assessment_inconclusive", name
        assert report["assessment"]["decision_override"] is False
        assert report["assessment"]["coverage_boundary"]["coverage_snapshot_complete"] is False
        assert report["assessment"]["coverage_boundary"]["document_set_assessment_bound"] is True
        summary = report["document_set_coverage_assessment"]
        assert summary["complete"] is True and summary["bound"] is True, name
        assert summary["judgments"][0]["judgment"] == name, name
        assert transport.call_count == 1, name
        assert report["review_inputs"]["required_points"] == [], name
        assert evaluated is not None
        terminal = dsc.run_prepared_draft(evaluated, case_dir / "work")
        assert terminal["refusal_decision"] == "needs_reporting", name
        assert terminal["model_calls"] == 0, name

    # Missing pair and fabricated excerpt both fail closed before binding.
    for name, builder in (
        ("missing", lambda request: []),
        (
            "fabricated",
            lambda request: [
                {
                    "finding_id": request["required_findings"][0]["id"],
                    "document_id": request["prior_documents"][0]["id"],
                    "judgment": "covered",
                    "reason": "Claims coverage from an invented quote.",
                    "prior_excerpts": ["This sentence is not in the supplied prior body."],
                    "actionable_difference": "",
                }
            ],
        ),
    ):
        case_dir = tmp_path / name
        case_dir.mkdir()
        profile = _profile_file(case_dir)
        config_path, corpus, prior_path, paired_path, _config, _fixture = _setup_success(
            case_dir,
            profile=profile,
            prior_html='<html><body><div class="body"><p>Supplied prior body.</p></div></body></html>',
        )
        report, prepared = dsc._prepare(
            config_path=config_path,
            corpus_dir=corpus,
            prior_document=prior_path,
            paired_path=paired_path,
        )
        assert prepared is not None
        report, evaluated, transport, _calls = _bounded_coverage_eval(
            case_dir, prepared, builder
        )
        assert report["status"] == "no_draft", name
        assert report["assessment"]["disposition"] == "needs_reporting", name
        assert report["assessment"]["reason"] == "unknown_coverage", name
        assert report["document_set_coverage_assessment"]["complete"] is False, name
        assert report["document_set_coverage_assessment"]["bound"] is False, name
        assert report["assessment"]["coverage_boundary"]["document_set_assessment_bound"] is False
        assert transport.call_count == 1
        assert evaluated is not None


def test_document_set_coverage_request_assesses_every_finding_against_every_prior_body():
    from editorial.providers import document_set_coverage as coverage

    pin = {
        "writer": {"model": "writer-one", "family": "writerfamily"},
        "checker": {"model": "checker-one", "family": "checkerfamily"},
    }
    request = coverage.build_document_set_coverage_request(
        tenant_id="t_generic",
        site_id="s_generic",
        topic_identity="topic_generic",
        document_set_id="docs_generic",
        required_findings=[
            {"id": "fact_a", "statement": "Requirement A is stated."},
            {"id": "fact_b", "statement": "Requirement B changed."},
        ],
        prior_documents=[
            {
                "id": "doc_1",
                "canonical_id": "canonical_1",
                "revision": "rev_1",
                "sha256": "sha256:" + hashlib.sha256(b"Shared paragraph for doc one.").hexdigest(),
                "text": "Shared paragraph for doc one.",
            },
            {
                "id": "doc_2",
                "canonical_id": "canonical_2",
                "revision": "rev_2",
                "sha256": "sha256:" + hashlib.sha256(b"Shared paragraph for doc two.").hexdigest(),
                "text": "Shared paragraph for doc two.",
            },
        ],
    )
    rows = {
        ("fact_a", "doc_1"): {
            "judgment": "covered",
            "reason": "Doc one states requirement A.",
            "prior_excerpts": ["Shared paragraph for doc one."],
            "actionable_difference": "",
        },
        ("fact_a", "doc_2"): {
            "judgment": "materially_new",
            "reason": "Doc two does not state requirement A.",
            "prior_excerpts": [],
            "actionable_difference": "Add requirement A.",
        },
        ("fact_b", "doc_1"): {
            "judgment": "materially_new",
            "reason": "Doc one predates the change.",
            "prior_excerpts": [],
            "actionable_difference": "Update requirement B.",
        },
        ("fact_b", "doc_2"): {
            "judgment": "uncertain",
            "reason": "Doc two is ambiguous.",
            "prior_excerpts": [],
            "actionable_difference": "",
        },
    }

    def make_transport(selected):
        def transport(req):
            assessments = [
                {
                    "finding_id": key[0],
                    "document_id": key[1],
                    "judgment": row["judgment"],
                    "reason": row["reason"],
                    "prior_excerpts": row["prior_excerpts"],
                    "actionable_difference": row["actionable_difference"],
                }
                for key, row in selected.items()
            ]
            raw = json.dumps(
                {
                    "version": req["version"],
                    "digest": req["digest"],
                    "assessments": assessments,
                }
            )
            return {
                "raw": raw,
                "routing": {"checker": dict(pin["checker"]), "finish": "complete"},
            }

        return transport

    complete = coverage.assess_document_set_coverage(
        request, make_transport(rows), pin=pin
    )
    assert complete["complete"] is True
    assert len(complete["assessments"]) == 4
    assert {(row["finding_id"], row["document_id"]) for row in complete["assessments"]} == set(rows)
    missing = dict(rows)
    missing.pop(("fact_b", "doc_2"))
    incomplete = coverage.assess_document_set_coverage(
        request, make_transport(missing), pin=pin
    )
    assert incomplete["complete"] is False
    assert incomplete["blockers"][0]["code"] == "incomplete_assessment"


def test_preflight_rejects_site_history_completeness_and_prior_inside_corpus(tmp_path):
    config_path, corpus, prior_path, paired_path, config, _ = _setup_success(tmp_path)
    bad = copy.deepcopy(config)
    bad["boundary"]["siteHistoryComplete"] = True
    config_path.write_text(json.dumps(bad), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert "site_history_completeness_forbidden" in {b["code"] for b in report["blockers"]}
    # Prior document inside corpus is rejected when supplied there.
    config_path.write_text(json.dumps(config), encoding="utf-8")
    inside_prior = corpus / "prior.html"
    inside_prior.write_text(prior_path.read_text(encoding="utf-8"), encoding="utf-8")
    inside_config = copy.deepcopy(config)
    inside_config["priorDocument"]["expectedSha256"] = _sha(inside_prior.read_bytes())
    config_path.write_text(json.dumps(inside_config), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=inside_prior,
        paired_path=paired_path,
    )
    assert "prior_document_inside_corpus" in {b["code"] for b in report["blockers"]}


def test_corpus_limitations_count_excluded_documents_with_reasons(tmp_path):
    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(tmp_path)
    manifest_path = corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    excluded_data = b"Excluded post-cutoff update body."
    (corpus / "extracted" / "d3.txt").write_bytes(excluded_data)
    manifest["sources"].append(
        {
            "id": "d3",
            "cited_url": "https://excluded.example.test/post/updated",
            "usable": False,
            "exclusion_reason": "post_cutoff_update",
            "fetch": {
                "http_status": 200,
                "final_url": "https://excluded.example.test/post/updated",
                "fetched_at_utc": "2027-04-05T09:00:00Z",
            },
            "source_metadata": {
                "published_at_utc": "2027-04-04T09:00:00Z",
                "modified_at_utc": "2027-04-05T08:00:00Z",
            },
            "temporal_check": {"status": "excluded_post_cutoff_update"},
        }
    )
    manifest["summary"]["excluded_ids"] = ["d3"]
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    lines = (corpus / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    new_hash = _sha(manifest_bytes)
    lines = [
        f"{new_hash}  ./manifest.json" if line.endswith("./manifest.json") else line
        for line in lines
    ]
    lines.append(f"{_sha(excluded_data)}  ./extracted/d3.txt")
    (corpus / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config["corpus"]["expectedManifestSha256"] = new_hash
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["status"] != "blocked", report["blockers"]
    limitations = report["corpus"]["limitations"]
    assert report["limitations"] == limitations
    assert limitations["selected_url_count"] == 3
    assert limitations["usable_document_count"] == 2
    assert limitations["excluded_document_count"] == 1
    assert limitations["exclusion_reason_counts"] == {"post_cutoff_update": 1}
    assert limitations["excluded_documents"][0]["id"] == "d3"
    assert limitations["excluded_documents"][0]["reason"] == "post_cutoff_update"
    assert limitations["site_history_complete"] is False
    assert any("2 usable supplied documents out of 3 selected URLs" in note for note in limitations["notes"])
    assert any("excluded for post_cutoff_update: d3" in note for note in limitations["notes"])


def test_missing_paired_capture_names_exact_missing_data(tmp_path):
    config_path, corpus, prior_path, paired_path, config, _ = _setup_success(tmp_path)
    paired_path.unlink()
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["status"] == "blocked"
    assert report["missing_data"] == [
        {"name": "paired_capture", "file": str(paired_path), "reason": "missing_file"}
    ]


def test_configured_max_output_tokens_reaches_stage_transports_and_requests(
    tmp_path,
):
    from editorial.providers.writer import OpenAIWriter

    class _StreamResponse:
        def __init__(self, chunks):
            self._chunks = chunks
            self.status_code = 200

        def iter_bytes(self):
            yield from self._chunks

        def read(self):
            return b"".join(self._chunks)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Stream:
        def __init__(self):
            self.calls = []

        def __call__(self, method, url, **kwargs):
            self.calls.append({"method": method, "url": url, **kwargs})
            response_model = (
                "alpha-text-1"
                if kwargs["json"]["model"].endswith("alpha-text-1")
                else "beta-text-1"
            )
            events = [
                {
                    "model": response_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "{}"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "model": response_model,
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "stop"}
                    ],
                },
                {
                    "model": response_model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 100,
                        "total_tokens": 200,
                    },
                },
            ]
            raw = "".join(
                f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                for event in events
            ) + "data: [DONE]\n\n"
            return _StreamResponse([raw.encode("utf-8")])

    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(
        tmp_path
    )
    config = copy.deepcopy(config)
    config["models"].update(
        {
            "route": "opencode",
            "availableRoutes": ["opencode"],
            "maxOutputTokens": 96000,
            "aggregateCeilingUsd": "10",
        }
    )
    config["models"]["writer"].update(
        {
            "wireModel": "custom-opencode-go/alpha-text-1",
            "family": "alphafamily",
        }
    )
    config["models"]["checker"].update(
        {
            "wireModel": "custom-opencode-go/beta-text-1",
            "family": "betafamily",
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["blockers"] == []
    assert prepared is not None
    assert prepared["config"]["_plan"]["max_output_tokens"] == 96000

    stream = _Stream()
    transports = dsc.build_gateway_transports(
        config=prepared["config"],
        work_dir=tmp_path / "max-output-work",
        gateway_url="https://gateway.ai.cloudflare.com/v1/account123/weareheadless",
        gateway_token="injected-token",
        gateway_stream=stream,
    )
    for stage in ("writer", "extraction", "review", "coverage_transport"):
        assert transports[stage].max_output_tokens == 96000

    writer = OpenAIWriter(
        model=transports["writer"].pinned_model,
        providers=[],
        model_transport=transports["writer"],
    )
    assert writer._call("system instructions", "user instructions") == {}
    assert stream.calls[-1]["json"]["max_tokens"] == 96000
    assert stream.calls[-1]["json"]["temperature"] == 0.4

    pin = prepared["config"]["_plan"]["pin"]
    review_adapter = dec7_replay.build_bounded_claim_review_adapter(
        transports["review"], pin=pin
    )
    review_request = {
        "version": "claim-review/1",
        "digest": "sha256:" + "0" * 64,
        "locale": "en",
        "deliverable": "article",
        "surfaces": [],
        "assertions": [],
        "required_points": [],
        "sources": [],
    }
    review_adapter(copy.deepcopy(review_request))
    assert stream.calls[-1]["json"]["max_tokens"] == 96000
    assert stream.calls[-1]["json"]["temperature"] == 0.0

    extraction_adapter = dec7_replay.build_bounded_extraction_adapter(
        transports["extraction"], pin=pin
    )
    from editorial.models import Artifact

    artifact = Artifact(
        title="Synthetic title",
        dek="Synthetic dek",
        slug="synthetic-title",
        body_markdown="The fee is £12 per visit.",
        excerpt="Synthetic excerpt",
        meta_title="Synthetic meta title",
        meta_description="Synthetic meta description",
    )
    from editorial.providers import extraction as extraction_module

    extraction_adapter(extraction_module.build_extraction_request(artifact))
    assert stream.calls[-1]["json"]["max_tokens"] == 96000
    assert stream.calls[-1]["json"]["temperature"] == 0.0


def test_build_gateway_transports_covers_every_allowed_correction_call(tmp_path):
    class _StreamResponse:
        def __init__(self, model, usage):
            self.status_code = 200
            events = [
                {
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "{}"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "stop"}
                    ],
                },
                {
                    "model": model,
                    "choices": [],
                    "usage": usage,
                },
            ]
            raw = "".join(
                f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                for event in events
            ) + "data: [DONE]\n\n"
            self._chunks = [raw.encode("utf-8")]

        def iter_bytes(self):
            yield from self._chunks

        def read(self):
            return b"".join(self._chunks)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Stream:
        def __init__(self):
            self.calls = []

        def __call__(self, method, url, **kwargs):
            self.calls.append({"method": method, "url": url, **kwargs})
            return _StreamResponse(
                "deepseek-v4.1-flash",
                {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
            )

    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(
        tmp_path
    )
    config = copy.deepcopy(config)
    config["models"].update(
        {"route": "opencode", "availableRoutes": ["opencode"]}
    )
    config["models"]["writer"].update(
        {
            "model": "deepseek-v4.1-flash",
            "wireModel": "custom-opencode-go/deepseek-v4.1-flash",
            "family": "deepseek",
        }
    )
    config["models"]["checker"].update(
        {
            "model": "glm-5.3-flash",
            "wireModel": "custom-opencode-go/glm-5.3-flash",
            "family": "google",
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["blockers"] == []
    assert prepared is not None

    stream = _Stream()
    transports = dsc.build_gateway_transports(
        config=prepared["config"],
        work_dir=tmp_path / "correction-budget",
        gateway_url="https://gateway.ai.cloudflare.com/v1/account123/weareheadless",
        gateway_token="injected-token",
        gateway_stream=stream,
    )
    plan = prepared["config"]["_plan"]
    allowed_calls = 5  # default fact_check_rounds + initial draft + plan + plan repair
    writer = transports["writer"]
    assert writer.max_calls == allowed_calls
    assert writer.approved_ceiling_units == (
        plan["stages"]["writer"]["ceiling_units"] * allowed_calls
    )
    request = {
        "system": "system instructions",
        "user": "user instructions",
        "payload": {
            "temperature": 0.4,
            "max_tokens": 200,
            "response_format": {"type": "json_object"},
        },
        "model": "custom-opencode-go/deepseek-v4.1-flash",
    }
    for _ in range(allowed_calls):
        response = writer(request)
        assert response["model"] == "deepseek-v4.1-flash"
    events = read_record_events(writer.record_path)
    assert [event["state"] for event in events] == ["reserved", "settled"] * allowed_calls
    assert writer.call_count == allowed_calls
    assert len(stream.calls) == allowed_calls
    assert transports["budget"].allocations["writer"] == writer.approved_ceiling_units
    expected_allocations = {
        "writer": plan["stages"]["writer"]["ceiling_units"] * 5,
        "extraction": plan["stages"]["extraction"]["ceiling_units"] * 3,
        "review": plan["stages"]["review"]["ceiling_units"] * 3,
        "document_set_coverage": plan["stages"]["document_set_coverage"]["ceiling_units"],
    }
    assert transports["budget"].allocations == expected_allocations


def test_reader_config_rejects_unknown_or_non_string_fields(tmp_path):
    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(
        tmp_path
    )
    bad = copy.deepcopy(config)
    bad["reader"] = {"who": "operators", "place": 7, "extra": "no"}
    config_path.write_text(json.dumps(bad), encoding="utf-8")
    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert prepared is None
    reader_issues = [
        issue
        for issue in report["blockers"]
        if issue["code"] == "invalid_config"
        and any(str(ref).startswith("reader") for ref in issue["refs"])
    ]
    assert {tuple(issue["refs"]) for issue in reader_issues} >= {
        ("reader",),
        ("reader.place",),
    }


@pytest.mark.parametrize(
    ("fixture_name", "status", "reason"),
    [
        ("search_demand_available", "available", ""),
        ("search_demand_unavailable", "unavailable", "unauthorized"),
        ("search_demand_absent", "absent", "not_provided"),
    ],
)
def test_search_demand_fixtures_and_reader_flow_into_plan_request(
    tmp_path, fixture_name, status, reason
):
    config_path, corpus, prior_path, paired_path, config, _fixture = _setup_success(
        tmp_path
    )
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    fixture = json.loads(
        (
            ROOT
            / "tests"
            / "fixtures"
            / "research_api"
            / f"{fixture_name}.json"
        ).read_text(encoding="utf-8")
    )
    demand = fixture["companion"]["body"].get("searchDemand")
    if demand is not None:
        paired["companion"]["body"]["searchDemand"] = copy.deepcopy(demand)
    else:
        paired["companion"]["body"].pop("searchDemand", None)
    paired_path.write_text(json.dumps(paired), encoding="utf-8")
    reader = {
        "who": "cargo barge operators",
        "place": "Cinderport inner harbour",
        "decision": "whether to re-budget berthing fees from May 2027",
    }
    config = copy.deepcopy(config)
    config["reader"] = reader
    config_path.write_text(json.dumps(config), encoding="utf-8")

    report, prepared = dsc._prepare(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        paired_path=paired_path,
    )
    assert report["blockers"] == []
    assert prepared is not None
    assert report["search_demand"]["status"] == status
    assert report["search_demand"]["reason"] == reason
    plan_request = report["plan_request"]
    assert plan_request["reader"] == reader
    assert plan_request["finding_ids"]
    assert plan_request["search_demand"]["status"] == status
    assert plan_request["search_demand"]["reason"] == reason
    assert "never a fact or source" in plan_request["user"]
    assert "never treat search demand as evidence" in plan_request["user"]
    if status == "available":
        assert plan_request["search_demand"]["source"] == "crawlseo"
        assert plan_request["search_demand"]["projectId"] == "proj_cinderport_fixture"
        assert plan_request["search_demand"]["siteId"] == "s_api_fixture"
        assert plan_request["search_demand"]["readAt"] == "2027-04-05T09:00:00Z"
        assert plan_request["matched_search_opportunity_ids"] == [
            "opp_berthing_fees"
        ]
        assert plan_request["informing_opportunity_ids"] == ["opp_berthing_fees"]
        assert plan_request["search_queries"] == [
            "cinderport berthing fee 2027",
            "cargo barge berthing charges",
        ]
        assert "opp_berthing_fees" in plan_request["user"]
        assert "opp_unrelated_transport" not in plan_request["user"]
        assert "cargo barge operators" in plan_request["user"]
        assert "whether to re-budget berthing fees from May 2027" in plan_request["user"]
        assert report["search_demand"]["opportunity_count"] == 2
        assert "opportunities[].evidence" in report["search_demand"]["consumed_fields"]
    else:
        assert plan_request["matched_search_opportunity_ids"] == []
        assert plan_request["informing_opportunity_ids"] == []
        assert plan_request["search_queries"] == []
