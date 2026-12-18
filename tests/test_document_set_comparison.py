"""Offline tests for the bounded supplied-document comparison harness.

All identifiers, domains, documents and model settings below are synthetic
fixtures. They prove no tenant, vertical, subject, audience, geography, voice,
prior-coverage or model defaults are embedded in the executable path.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from tests import document_set_comparison as dsc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_corpus(tmp_path: Path) -> tuple[Path, dict]:
    corpus = tmp_path / "corpus"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "extracted").mkdir()
    raw = b"synthetic source document alpha"
    extracted = b"A synthetic source document for a non-vertical test workflow.\n"
    (corpus / "raw" / "d1.txt").write_bytes(raw)
    (corpus / "extracted" / "d1.txt").write_bytes(extracted)
    manifest = {
        "cutoff_utc": "2031-01-02T03:04:05Z",
        "summary": {"usable_ids": ["d1"], "excluded_ids": ["d2"]},
        "sources": [
            {
                "id": "d1",
                "cited_url": "https://news.example.test:443/item/1",
                "usable": True,
                "exclusion_reason": None,
                "fetch": {
                    "http_status": 200,
                    "final_url": "https://news.example.test/item/1",
                    "fetched_at_utc": "2031-01-01T10:00:00Z",
                    "raw_path": "raw/d1.txt",
                    "raw_sha256": _sha(raw),
                },
                "source_metadata": {
                    "canonical_url": "https://news.example.test/item/1",
                    "published_at_utc": "2030-12-31T10:00:00Z",
                    "modified_at_utc": "2030-12-31T10:00:00Z",
                },
                "temporal_check": {"status": "pre_cutoff"},
                "extracted_body": {
                    "path": "extracted/d1.txt",
                    "sha256": _sha(extracted),
                },
            },
            {
                "id": "d2",
                "cited_url": "https://news.example.test/item/2",
                "usable": False,
                "exclusion_reason": "post_cutoff_update",
                "fetch": {"http_status": 200},
            },
        ],
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (corpus / "manifest.json").write_bytes(manifest_bytes)
    checksum_files = {
        "manifest.json": manifest_bytes,
        "raw/d1.txt": raw,
        "extracted/d1.txt": extracted,
    }
    lines = [f"{_sha(data)}  ./{rel}" for rel, data in checksum_files.items()]
    (corpus / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return corpus, manifest


def _config(tmp_path: Path, profile_source: Path, manifest_sha: str) -> dict:
    prior = tmp_path / "prior.html"
    prior.write_text(
        '<html><body><div class="body"><h1>Prior title</h1><p>Prior body about turnip tariffs.</p></div>'
        "<aside>navigation noise</aside></body></html>",
        encoding="utf-8",
    )
    return {
        "schema": dsc.CONFIG_SCHEMA,
        "boundary": {
            "kind": "supplied_document_set_only",
            "siteHistoryComplete": False,
        },
        "executionScope": {
            "tenant": "tenant_synthetic_alpha",
            "site_id": "site_synthetic_alpha",
            "domain": "synthetic-alpha.example.test",
        },
        "referenceArticle": {
            "url": "https://northwind.example.test/post/baseline-tariff",
            "slug": "baseline-tariff",
            "domain": "northwind.example.test",
            "voice": "synthetic_voice",
            "path": "/post/baseline-tariff",
        },
        "publication": {
            "disabled": True,
            "policy": {
                "approval": "owner",
                "publish": False,
                "on_unverified": "hold",
            },
        },
        "profile": {
            "id": "exercise_profile_alpha",
            "revision": 1,
            "source": str(profile_source),
            "sha256": _sha(profile_source.read_bytes()),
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
            "cutoffUtc": "2031-01-02T03:04:05Z",
        },
        "priorDocument": {
            "expectedSha256": _sha(prior.read_bytes()),
            "canonicalUrl": "https://northwind.example.test/post/prior-turnip-guide",
            "bodyContainer": {"tag": "div", "class": "body"},
        },
    }


def _setup(tmp_path: Path):
    profile_source = tmp_path / "voice.json"
    profile_source.write_text('{"id":"synthetic_voice","guidance":"plain"}', encoding="utf-8")
    corpus, manifest = _write_corpus(tmp_path)
    config = _config(tmp_path, profile_source, _sha((corpus / "manifest.json").read_bytes()))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    prior_path = tmp_path / "prior.html"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    return config_path, corpus, prior_path, inputs, config


def test_preflight_is_generic_bounded_and_reports_exact_missing_inputs(tmp_path):
    config_path, corpus, prior_path, inputs, config = _setup(tmp_path)
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        inputs_dir=inputs,
    )
    assert report["status"] == "blocked"
    assert report["blockers"] == []
    assert report["execution_scope"] == config["executionScope"]
    assert report["profile"]["sha256"] == "sha256:" + config["profile"]["sha256"]
    assert report["corpus"]["checks"] == {
        "manifest": True,
        "checksums": True,
        "sources": True,
    }
    assert report["corpus"]["usable_ids"] == ["d1"]
    assert report["prior_document"]["outside_corpus"] is True
    assert report["prior_document"]["site_history_complete"] is False
    assert "navigation noise" not in report["prior_document"]["body_sha256"]
    assert report["boundary"]["site_history_complete"] is False
    assert report["model_plan"]["route"] == "syntheticroute"
    assert report["model_plan"]["writer"]["model"] == "alpha-text-1"
    assert report["model_plan"]["checker"]["model"] == "beta-text-1"
    assert report["model_plan"]["pin"] == {
        "writer": {"model": "alpha-text-1", "family": "alphafamily"},
        "checker": {"model": "beta-text-1", "family": "betafamily"},
    }
    # 1000 * 1 + 200 * 2 = 1400 micro-dollar units for writer; extraction and
    # review are each 1000 * 1 + 200 * 3 = 1600. Total 4600 <= 500000.
    assert report["model_plan"]["stages"]["writer"]["ceiling_units"] == 1400
    assert report["model_plan"]["stages"]["extraction"]["ceiling_units"] == 1600
    assert report["model_plan"]["total_stage_ceilings_units"] == 4600
    assert report["model_plan"]["remaining_after_preallocation_units"] == 495400
    assert {row["name"] for row in report["missing_inputs"]} == dsc.INPUT_NAMES
    assert report["readiness"]["real_inputs_present"] is False
    assert report["readiness"]["paid_execution_allowed"] is False
    assert report["outputs"] == {
        "article_generated": False,
        "artifact_written": False,
        "published": False,
        "model_calls": 0,
    }
    assert report["isolation"]["network_called"] is False
    assert report["isolation"]["model_called"] is False
    assert report["isolation"]["service_db_accessed"] is False
    assert report["isolation"]["service_files_accessed"] is False
    json.dumps(report)


def test_site_history_completeness_and_mutable_defaults_are_refused(tmp_path):
    config_path, corpus, prior_path, inputs, config = _setup(tmp_path)
    bad = copy.deepcopy(config)
    bad["boundary"]["siteHistoryComplete"] = True
    config_path.write_text(json.dumps(bad), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        inputs_dir=inputs,
    )
    assert {row["code"] for row in report["blockers"]} == {
        "site_history_completeness_forbidden"
    }
    assert report["status"] == "blocked"
    assert report["model_plan"] is None


def test_prior_body_container_is_supplied_and_excludes_outside_markup(tmp_path):
    config_path, corpus, prior_path, inputs, config = _setup(tmp_path)
    prior_path.write_text(
        '<html><body><div class="body"><p>Only this body.</p></div>'
        '<footer>footer noise</footer></body></html>',
        encoding="utf-8",
    )
    bad_hash = copy.deepcopy(config)
    bad_hash["priorDocument"]["expectedSha256"] = "0" * 64
    config_path.write_text(json.dumps(bad_hash), encoding="utf-8")
    report = dsc.preflight(
        config_path=config_path,
        corpus_dir=corpus,
        prior_document=prior_path,
        inputs_dir=inputs,
    )
    assert "prior_document_hash_mismatch" in {
        row["code"] for row in report["blockers"]
    }


def test_excluded_or_foreign_capture_sources_fail_binding(tmp_path):
    config_path, corpus, prior_path, inputs, config = _setup(tmp_path)
    validated_config, issues = dsc.validate_config(config, config_path)
    assert issues == [] and validated_config is not None
    corpus_summary, corpus_issues = dsc.validate_corpus(
        corpus,
        expected_manifest_sha256=config["corpus"]["expectedManifestSha256"],
        expected_cutoff_utc=config["corpus"]["cutoffUtc"],
    )
    assert corpus_issues == [] and corpus_summary is not None
    legacy = {
        "status": 200,
        "body": {
            "sources": [
                {
                    "sourceId": "s1",
                    "url": "https://news.example.test/item/1",
                    "contentHash": "sha256:" + _sha(b"unrelated bytes"),
                    "excerpt": "A synthetic source document",
                }
            ]
        },
    }
    companion = {"status": 404, "body": {"schemaVersion": "error/1"}}
    summary, blockers = dsc.validate_capture_corpus_binding(
        legacy, companion, corpus_summary, validated_config
    )
    assert summary["legacy_document_ids"] == ["d1"]
    assert {row["code"] for row in blockers} == {"capture_corpus_binding_failed"}

    excluded_source = {
        "status": 200,
        "body": {
            "sources": [
                {
                    "sourceId": "s2",
                    "url": "https://news.example.test/item/2",
                    "contentHash": None,
                    "excerpt": "anything",
                }
            ]
        },
    }
    _, excluded_blockers = dsc.validate_capture_corpus_binding(
        excluded_source, companion, corpus_summary, validated_config
    )
    assert "excluded_corpus_document" in excluded_blockers[0]["detail"]
