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

from tests import document_set_comparison as dsc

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
                "canonicalUrl": "https://northwind.example.test/post/prior-document",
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
    assessment = report["assessment"]
    assert assessment["disposition"] == "needs_reporting"
    assert assessment["reason"] == "unknown_coverage"
    assert assessment["missing_refs"] == ["coverage.complete"]
    assert assessment["target"] is None
    assert assessment["terminal"] is True
    assert assessment["decision_source"] == "editorial.providers.commission.decide_commission"
    assert assessment["decision_override"] is False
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
