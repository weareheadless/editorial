"""Tests for the isolated structured commissioning policy.

Structured observations only: no prose keyword matching, similarity score or
model call. Opaque ids and case-sensitive quantities are compared exactly.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from editorial.providers.commission import (
    DISPOSITION_NEEDS_REPORTING,
    DISPOSITION_NEW,
    DISPOSITION_SKIP,
    DISPOSITION_UPDATE,
    OWNERSHIP_EXTERNAL,
    OWNERSHIP_OWN,
    SOURCE_OWNER,
    SOURCE_PRIMARY,
    Authority,
    CommissionRequest,
    CoverageItem,
    CoverageSnapshot,
    FactAssertion,
    ReportingObservation,
    RequiredFact,
    Scope,
    decide_commission,
    input_digest,
)

AS_OF = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
OBSERVED_AT = AS_OF - timedelta(hours=3)
FRESH_UNTIL = AS_OF + timedelta(days=30)
SCOPE = Scope(tenant="fee-desk-demo", site="fees.example.test")
OTHER_SCOPE = Scope(tenant="other-fee-desk", site="other.example.test")
SAME_TENANT_OTHER_SITE = Scope(tenant="fee-desk-demo", site="other.example.test")
TOPIC = "trust-fees:mx-qroo:2027"
SNAPSHOT_ID = "cov_snapshot_1"
EVIDENCE_SNAPSHOT_ID = "ev_snapshot_1"
COVERAGE_REVISION = "cov_rev_7"
GUIDE_ID = "guide_trust_fees"
GUIDE_REVISION = "r7"
CONTROLLING = Authority(scope="mx-qroo", identity="enacted-fee-schedule-2027-01-01")

CURRENT_FACTS = (
    FactAssertion("trust_permit_fee", "MXN 27,000", "mx-qroo", "from 2027-01-01"),
    FactAssertion("filing_fee", "MXN 13,000", "mx-qroo", "from 2027-01-01"),
)
OLD_FACTS = (
    FactAssertion("trust_permit_fee", "MXN 21,650", "mx-qroo", "2026 schedule"),
    FactAssertion("filing_fee", "MXN 10,000", "mx-qroo", "2026 schedule"),
)


def make_obs(
    fact: FactAssertion,
    *,
    source_id: str = "src_decree",
    source_kind: str = SOURCE_PRIMARY,
    provenance_root: str | None = None,
    source_url: str = "https://fees.example.test/source",
    authority: Authority | None = None,
    scope: Scope = SCOPE,
    observation_id: str = "",
    passage_refs: tuple[str, ...] = ("p_decree_1",),
    observed_at: datetime = OBSERVED_AT,
    fresh_until: datetime = FRESH_UNTIL,
    evidence_snapshot_id: str = EVIDENCE_SNAPSHOT_ID,
    coverage_snapshot_id: str = SNAPSHOT_ID,
) -> ReportingObservation:
    return ReportingObservation(
        observation_id=observation_id or f"obs_{fact.key}_{source_id}",
        scope=scope,
        fact=fact,
        source_kind=source_kind,
        source_id=source_id,
        provenance_root=source_id if provenance_root is None else provenance_root,
        source_url=source_url,
        authority=authority,
        passage_refs=passage_refs,
        observed_at=observed_at,
        fresh_until=fresh_until,
        evidence_snapshot_id=evidence_snapshot_id,
        coverage_snapshot_id=coverage_snapshot_id,
    )


def observations_for(
    facts: tuple[FactAssertion, ...] = CURRENT_FACTS,
    *,
    source_ids: tuple[str, ...] = ("src_decree", "src_sre"),
    provenance_roots: tuple[str, ...] | None = None,
    source_kind: str = SOURCE_PRIMARY,
    scope: Scope = SCOPE,
    passage_refs: tuple[str, ...] = ("passage_1",),
    observed_at: datetime = OBSERVED_AT,
    fresh_until: datetime = FRESH_UNTIL,
    evidence_snapshot_id: str = EVIDENCE_SNAPSHOT_ID,
    coverage_snapshot_id: str = SNAPSHOT_ID,
) -> tuple[ReportingObservation, ...]:
    roots = source_ids if provenance_roots is None else provenance_roots
    return tuple(
        make_obs(
            fact,
            source_id=source_id,
            source_kind=source_kind,
            provenance_root=roots[index] if index < len(roots) else source_id,
            source_url=f"https://fees.example.test/{source_id}",
            scope=scope,
            observation_id=f"obs_{fact.key}_{source_id}_{index}",
            passage_refs=passage_refs,
            observed_at=observed_at,
            fresh_until=fresh_until,
            evidence_snapshot_id=evidence_snapshot_id,
            coverage_snapshot_id=coverage_snapshot_id,
        )
        for fact in facts
        for index, source_id in enumerate(source_ids)
    )


def item(
    *,
    canonical_id: str = GUIDE_ID,
    revision: str = GUIDE_REVISION,
    topic_identity: str = TOPIC,
    facts: tuple[FactAssertion, ...] = CURRENT_FACTS,
    aliases: tuple[str, ...] = ("Trust fees: what buyers pay",),
    locales: tuple[str, ...] = ("en",),
    adapters: tuple[str, ...] = ("filesystem",),
) -> CoverageItem:
    return CoverageItem(
        canonical_id=canonical_id,
        revision=revision,
        topic_identity=topic_identity,
        facts=facts,
        aliases=aliases,
        locales=locales,
        adapters=adapters,
    )


def snapshot(
    items: tuple[CoverageItem, ...] = (),
    *,
    snapshot_id: str = SNAPSHOT_ID,
    revision: str = COVERAGE_REVISION,
    scope: Scope = SCOPE,
    complete: bool = True,
) -> CoverageSnapshot:
    return CoverageSnapshot(
        snapshot_id=snapshot_id,
        revision=revision,
        scope=scope,
        items=items,
        complete=complete,
    )


def required_facts(
    facts: tuple[FactAssertion, ...] = CURRENT_FACTS,
) -> tuple[RequiredFact, ...]:
    return tuple(
        RequiredFact(fact.key, OWNERSHIP_EXTERNAL, scope=fact.scope) for fact in facts
    )


def make_request(
    *,
    coverage: CoverageSnapshot | None = None,
    observations: tuple[ReportingObservation, ...] | None = None,
    required: tuple[RequiredFact, ...] | None = None,
    topic_identity: str = TOPIC,
    scope: Scope = SCOPE,
    evidence_snapshot_id: str = EVIDENCE_SNAPSHOT_ID,
    coverage_snapshot_id: str = SNAPSHOT_ID,
    explicit_target_canonical_id: str = "",
    explicit_target_revision: str = "",
    as_of: datetime = AS_OF,
    reader_question: str = "Which trust permit fees change on 1 January 2027?",
) -> CommissionRequest:
    return CommissionRequest(
        scope=scope,
        reader_question=reader_question,
        topic_identity=topic_identity,
        required_facts=required if required is not None else required_facts(),
        coverage=coverage if coverage is not None else snapshot((item(),)),
        observations=observations if observations is not None else observations_for(),
        evidence_snapshot_id=evidence_snapshot_id,
        coverage_snapshot_id=coverage_snapshot_id,
        as_of=as_of,
        explicit_target_canonical_id=explicit_target_canonical_id,
        explicit_target_revision=explicit_target_revision,
    )


def assert_decision(
    decision,
    disposition: str,
    reason: str,
    *,
    target_id: str = "",
    target_revision: str = "",
    missing_refs: tuple[str, ...] | None = None,
):
    assert decision.disposition == disposition
    assert decision.reason == reason
    assert decision.input_digest.startswith("sha256:")
    assert decision.target_id == target_id
    assert decision.target_revision == target_revision
    if missing_refs is not None:
        assert decision.missing_refs == missing_refs


# -- six structured baseline cases -----------------------------------------


def test_six_baseline_cases_with_structured_observations():
    current_observations = observations_for()

    cross_destination = make_request(
        coverage=snapshot(
            (
                item(
                    facts=OLD_FACTS,
                    adapters=("wix_blog",),
                    locales=("en", "es-419"),
                    aliases=("Trust fees: what buyers pay", "Tarifas del fideicomiso"),
                ),
            )
        ),
        observations=current_observations,
    )
    assert_decision(
        decide_commission(cross_destination),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )

    positive_control = make_request(
        coverage=snapshot((item(facts=OLD_FACTS, adapters=("filesystem",)),)),
        observations=current_observations,
    )
    assert_decision(
        decide_commission(positive_control),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
    )

    accurate = make_request(
        coverage=snapshot((item(facts=CURRENT_FACTS),)),
        observations=current_observations,
    )
    assert_decision(decide_commission(accurate), DISPOSITION_SKIP, "skip_coverage_current")

    filing_only = tuple(o for o in current_observations if o.fact.key == "filing_fee")
    missing_primary = make_request(
        coverage=snapshot((item(facts=OLD_FACTS),)),
        observations=filing_only,
    )
    assert_decision(
        decide_commission(missing_primary),
        DISPOSITION_NEEDS_REPORTING,
        "missing_reporting",
        missing_refs=("fact:trust_permit_fee",),
    )

    unrelated_tenant = make_request(
        coverage=snapshot(()),
        observations=current_observations,
    )
    assert_decision(decide_commission(unrelated_tenant), DISPOSITION_NEW, "new_topic_uncovered")

    marina_facts = (
        FactAssertion("berth_contract_check", "inspect inventory and maintenance record", "mx-qroo", ""),
        FactAssertion("berth_notice_days", "30", "mx-qroo", "standard contract"),
    )
    new_story = make_request(
        coverage=snapshot((item(facts=OLD_FACTS),)),
        topic_identity="marina-berth-contract:mx-qroo",
        required=required_facts(marina_facts),
        observations=observations_for(marina_facts),
    )
    assert_decision(decide_commission(new_story), DISPOSITION_NEW, "new_topic_uncovered")


# -- authority and provenance evidence -------------------------------------


def test_one_controlling_primary_record_suffices_and_wrong_authority_holds():
    fact = FactAssertion("trust_permit_fee", "MXN 27,000", "mx-qroo", "from 2027-01-01")
    required = (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
    )
    controlling_obs = make_obs(
        fact,
        observation_id="obs_gazette",
        source_id="gazette_pdf",
        provenance_root="gazette_root",
        authority=CONTROLLING,
    )
    coverage = snapshot((item(facts=(fact,)),))
    ok = make_request(
        coverage=coverage,
        required=required,
        observations=(controlling_obs,),
    )
    assert_decision(decide_commission(ok), DISPOSITION_SKIP, "skip_coverage_current")

    for wrong in (
        Authority(scope=CONTROLLING.scope, identity="draft-bill-2026"),
        Authority(scope="mx", identity=CONTROLLING.identity),
    ):
        wrong_obs = make_obs(
            fact,
            observation_id="obs_gazette",
            source_id="gazette_pdf",
            provenance_root="gazette_root",
            authority=wrong,
        )
        bad = make_request(
            coverage=coverage,
            required=required,
            observations=(wrong_obs,),
        )
        assert_decision(
            decide_commission(bad),
            DISPOSITION_NEEDS_REPORTING,
            "incorrect_authority",
            missing_refs=("observation:obs_gazette",),
        )


def test_two_mirrors_are_not_independent_provenance_roots():
    mirrors = tuple(
        make_obs(
            fact,
            source_id=f"mirror_{index}",
            source_url=f"https://mirror{index}.example.test/trust-fees",
            provenance_root="single_syndicate_root",
            observation_id=f"obs_{fact.key}_mirror_{index}",
        )
        for fact in CURRENT_FACTS
        for index in (1, 2)
    )
    request = make_request(observations=mirrors)
    assert_decision(
        decide_commission(request),
        DISPOSITION_NEEDS_REPORTING,
        "insufficient_independent_provenance",
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )


def test_attribution_required_accepts_one_root_but_keeps_all_other_failures():
    attributed = tuple(
        RequiredFact(
            fact.key,
            OWNERSHIP_EXTERNAL,
            scope=fact.scope,
            attribution_required=True,
            attribution="Cinderport Wire (citing the register)",
        )
        for fact in CURRENT_FACTS
    )
    one_root = make_request(
        coverage=snapshot(()),
        required=attributed,
        observations=observations_for(source_ids=("src_decree",)),
    )
    assert_decision(
        decide_commission(one_root), DISPOSITION_NEW, "new_topic_uncovered"
    )

    stale = make_request(
        coverage=snapshot(()),
        required=attributed,
        observations=observations_for(
            source_ids=("src_decree",), fresh_until=AS_OF
        ),
    )
    assert_decision(
        decide_commission(stale),
        DISPOSITION_NEEDS_REPORTING,
        "stale_reporting",
    )

    unscoped = make_request(
        coverage=snapshot(()),
        required=(
            RequiredFact(
                CURRENT_FACTS[0].key,
                OWNERSHIP_EXTERNAL,
                scope="",
                attribution_required=True,
                attribution="Cinderport Wire",
            ),
        ),
        observations=observations_for((CURRENT_FACTS[0],), source_ids=("src_decree",)),
    )
    assert_decision(
        decide_commission(unscoped),
        DISPOSITION_NEEDS_REPORTING,
        "fact_scope_mismatch",
    )

    conflicting = FactAssertion(
        CURRENT_FACTS[0].key, "MXN 28,000", "mx-qroo", "from 2027-01-01"
    )
    contradictory = make_request(
        coverage=snapshot(()),
        required=attributed[:1],
        observations=(
            make_obs(CURRENT_FACTS[0], source_id="src_decree"),
            make_obs(conflicting, source_id="src_sre"),
        ),
    )
    assert_decision(
        decide_commission(contradictory),
        DISPOSITION_NEEDS_REPORTING,
        "contradictory_reporting",
    )

    for bad in (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            attribution_required=True,
            attribution="   ",
        ),
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_OWN,
            scope="site",
            attribution_required=True,
            attribution="Cinderport Wire",
        ),
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
            attribution_required=True,
            attribution="Cinderport Wire",
        ),
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            attribution="Cinderport Wire",
        ),
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            attribution_required="yes",
            attribution="Cinderport Wire",
        ),
    ):
        assert_decision(
            decide_commission(
                make_request(
                    required=(bad,),
                    observations=observations_for(source_ids=("src_decree", "src_sre")),
                )
            ),
            DISPOSITION_NEEDS_REPORTING,
            "invalid_attribution",
            missing_refs=("fact:trust_permit_fee",),
        )


def test_other_external_facts_need_two_independent_provenance_roots():
    one_root = make_request(observations=observations_for(source_ids=("src_decree",)))
    assert_decision(
        decide_commission(one_root),
        DISPOSITION_NEEDS_REPORTING,
        "insufficient_independent_provenance",
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )

    two_roots = make_request(
        coverage=snapshot(()),
        observations=observations_for(
            source_ids=("mirror_a", "mirror_b"),
            provenance_roots=("origin_one", "origin_two"),
        ),
    )
    assert_decision(decide_commission(two_roots), DISPOSITION_NEW, "new_topic_uncovered")

    owner_only = make_request(
        coverage=snapshot(()),
        observations=observations_for(
            CURRENT_FACTS,
            source_ids=("owner_service",),
            source_kind=SOURCE_OWNER,
        ),
    )
    assert_decision(
        decide_commission(owner_only),
        DISPOSITION_NEEDS_REPORTING,
        "ineligible_source",
        missing_refs=(
            "observation:obs_filing_fee_owner_service_0",
            "observation:obs_trust_permit_fee_owner_service_0",
        ),
    )


def test_own_facts_keep_owner_only_rules():
    own_fact = FactAssertion("own_consultation_fee", "USD 120", "site", "standard")
    own_required = (
        RequiredFact("own_consultation_fee", OWNERSHIP_OWN, scope="site"),
    )
    owner_obs = observations_for(
        (own_fact,),
        source_ids=("owner_records",),
        source_kind=SOURCE_OWNER,
    )
    own_ok = make_request(
        coverage=snapshot((item(facts=(own_fact,)),)),
        required=own_required,
        observations=owner_obs,
    )
    assert_decision(decide_commission(own_ok), DISPOSITION_SKIP, "skip_coverage_current")

    primary_only = make_request(
        coverage=snapshot((item(facts=(own_fact,)),)),
        required=own_required,
        observations=observations_for((own_fact,), source_ids=("src_press",)),
    )
    assert_decision(
        decide_commission(primary_only),
        DISPOSITION_NEEDS_REPORTING,
        "ineligible_source",
        missing_refs=("observation:obs_own_consultation_fee_src_press_0",),
    )


# -- targets, scope and exact identities -----------------------------------


def test_explicit_target_matches_topic_and_pinned_revision_or_holds():
    request = make_request(
        coverage=snapshot(
            (
                item(canonical_id="guide_trust_fees_a", revision="r1", facts=OLD_FACTS),
                item(canonical_id="guide_trust_fees_b", revision="r2", facts=CURRENT_FACTS),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
        explicit_target_canonical_id="guide_trust_fees_a",
        explicit_target_revision="r1",
    )
    assert_decision(
        decide_commission(request),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id="guide_trust_fees_a",
        target_revision="r1",
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )

    unrelated_target = make_request(
        coverage=snapshot(
            (
                item(
                    canonical_id="guide_other_business",
                    revision="r1",
                    topic_identity="marina-berths:mx-qroo",
                ),
                item(canonical_id="guide_trust_fees_b", revision="r2", facts=OLD_FACTS),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
        explicit_target_canonical_id="guide_other_business",
        explicit_target_revision="r1",
    )
    assert_decision(
        decide_commission(unrelated_target),
        DISPOSITION_NEEDS_REPORTING,
        "target_topic_mismatch",
        missing_refs=("target:guide_other_business",),
    )

    stale_revision = make_request(
        coverage=snapshot((item(canonical_id=GUIDE_ID, revision="r8", facts=OLD_FACTS),)),
        observations=observations_for(CURRENT_FACTS),
        explicit_target_canonical_id=GUIDE_ID,
        explicit_target_revision="r7",
    )
    assert_decision(
        decide_commission(stale_revision),
        DISPOSITION_NEEDS_REPORTING,
        "target_revision_mismatch",
        missing_refs=(f"target:{GUIDE_ID}",),
    )

    missing_target = make_request(
        coverage=snapshot((item(canonical_id=GUIDE_ID, revision="r7"),)),
        observations=observations_for(CURRENT_FACTS),
        explicit_target_canonical_id="guide_not_in_snapshot",
        explicit_target_revision="r1",
    )
    assert_decision(
        decide_commission(missing_target),
        DISPOSITION_NEEDS_REPORTING,
        "unknown_target",
        missing_refs=("guide_not_in_snapshot",),
    )


def test_ambiguous_targets_require_reporting():
    request = make_request(
        coverage=snapshot(
            (
                item(canonical_id="guide_trust_fees_a", revision="r1"),
                item(canonical_id="guide_trust_fees_b", revision="r2"),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(
        decide_commission(request),
        DISPOSITION_NEEDS_REPORTING,
        "ambiguous_target",
        missing_refs=("coverage:guide_trust_fees_a", "coverage:guide_trust_fees_b"),
    )


def test_cross_language_aliases_dedupe_by_canonical_id_only():
    request = make_request(
        coverage=snapshot(
            (
                item(
                    canonical_id=GUIDE_ID,
                    revision=GUIDE_REVISION,
                    facts=CURRENT_FACTS,
                    locales=("en",),
                    adapters=("filesystem",),
                    aliases=("Trust fees: what buyers pay",),
                ),
                item(
                    canonical_id=GUIDE_ID,
                    revision=GUIDE_REVISION,
                    facts=CURRENT_FACTS,
                    locales=("es-419",),
                    adapters=("wix_blog",),
                    aliases=("Tarifas del fideicomiso",),
                ),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(decide_commission(request), DISPOSITION_SKIP, "skip_coverage_current")

    conflict = make_request(
        coverage=snapshot(
            (
                item(canonical_id=GUIDE_ID, revision="r1", facts=CURRENT_FACTS),
                item(canonical_id=GUIDE_ID, revision="r2", facts=OLD_FACTS),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(
        decide_commission(conflict),
        DISPOSITION_NEEDS_REPORTING,
        "contradictory_coverage",
        missing_refs=(f"coverage:{GUIDE_ID}",),
    )


def test_scope_and_opaque_ids_are_exact_case_and_whitespace_sensitive():
    case_tenant = make_request(
        coverage=snapshot((item(),), scope=Scope("Fee-Desk-Demo", "fees.example.test")),
        observations=observations_for(),
    )
    assert_decision(
        decide_commission(case_tenant),
        DISPOSITION_NEEDS_REPORTING,
        "cross_tenant_input",
        missing_refs=("coverage.scope",),
    )

    case_site = make_request(
        coverage=snapshot((item(),), scope=Scope("fee-desk-demo", "Fees.example.test")),
        observations=observations_for(),
    )
    assert_decision(
        decide_commission(case_site),
        DISPOSITION_NEEDS_REPORTING,
        "scope_mismatch",
        missing_refs=("coverage.scope",),
    )

    padded_id = make_request(
        coverage=snapshot((item(canonical_id=f" {GUIDE_ID}", revision=GUIDE_REVISION),)),
        observations=observations_for(CURRENT_FACTS),
        explicit_target_canonical_id=GUIDE_ID,
        explicit_target_revision=GUIDE_REVISION,
    )
    assert_decision(
        decide_commission(padded_id),
        DISPOSITION_NEEDS_REPORTING,
        "unknown_target",
        missing_refs=(GUIDE_ID,),
    )


def test_case_distinct_fact_scope_and_units_are_not_collapsed():
    power_cov = FactAssertion("power_rating", "5 MW", "grid", "")
    power_obs = FactAssertion("power_rating", "5 mW", "grid", "")
    required = (RequiredFact("power_rating", scope="grid"),)
    unit_change = make_request(
        coverage=snapshot((item(facts=(power_cov,)),)),
        required=required,
        observations=observations_for((power_obs,)),
    )
    assert_decision(
        decide_commission(unit_change),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:power_rating",),
    )

    scope_cov = FactAssertion("power_rating", "5 MW", "GRID", "")
    scope_change = make_request(
        coverage=snapshot((item(facts=(scope_cov,)),)),
        required=required,
        observations=observations_for((power_cov,)),
    )
    assert_decision(
        decide_commission(scope_change),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:power_rating",),
    )

    uppercase_key = make_request(
        coverage=snapshot((item(facts=(FactAssertion("POWER_RATING", "5 MW", "grid", ""),)),)),
        required=required,
        observations=observations_for((power_cov,)),
    )
    assert_decision(
        decide_commission(uppercase_key),
        DISPOSITION_UPDATE,
        "update_existing_missing_facts",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:power_rating",),
    )


# -- remaining fail-closed and baseline edge cases -------------------------


def test_similar_topic_different_scope_returns_new():
    different_scope_facts = (
        FactAssertion("trust_permit_fee", "MXN 27,000", "mx", "federal schedule"),
        FactAssertion("filing_fee", "MXN 13,000", "mx", "federal schedule"),
    )
    request = make_request(
        coverage=snapshot(
            (
                item(
                    topic_identity="trust-fees:mx:2027",
                    facts=different_scope_facts,
                    aliases=("Trust fees: what buyers pay", "Tarifas del fideicomiso"),
                ),
            )
        ),
        observations=observations_for(),
    )
    assert_decision(decide_commission(request), DISPOSITION_NEW, "new_topic_uncovered")


def test_same_topic_different_fact_scope_updates_not_skips():
    federal_facts = (
        FactAssertion("trust_permit_fee", "MXN 27,000", "mx", "from 2027-01-01"),
        FactAssertion("filing_fee", "MXN 13,000", "mx", "from 2027-01-01"),
    )
    request = make_request(
        coverage=snapshot((item(facts=federal_facts),)),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(
        decide_commission(request),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )


def test_changed_qualification_updates_not_skips():
    previous = (
        CURRENT_FACTS[0],
        FactAssertion("filing_fee", "MXN 13,000", "mx-qroo", "before 2027-01-01"),
    )
    request = make_request(
        coverage=snapshot((item(facts=previous),)),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(
        decide_commission(request),
        DISPOSITION_UPDATE,
        "update_existing_fact_differs",
        target_id=GUIDE_ID,
        target_revision=GUIDE_REVISION,
        missing_refs=("fact:filing_fee",),
    )


def test_other_business_coverage_does_not_affect_new_decision():
    marina_facts = (
        FactAssertion("berth_contract_check", "inspect inventory", "mx-qroo", ""),
        FactAssertion("berth_notice_days", "30", "mx-qroo", ""),
    )
    request = make_request(
        coverage=snapshot(
            (
                item(
                    canonical_id="guide_marina_berths",
                    revision="r2",
                    topic_identity="marina-berths:mx-qroo",
                    facts=marina_facts,
                    aliases=("Trust fees: what buyers pay in the marina",),
                ),
            )
        ),
        observations=observations_for(CURRENT_FACTS),
    )
    assert_decision(decide_commission(request), DISPOSITION_NEW, "new_topic_uncovered")


def test_no_evidence_requires_reporting_with_missing_fact_refs():
    request = make_request(
        coverage=snapshot((item(facts=CURRENT_FACTS),)),
        observations=(),
    )
    assert_decision(
        decide_commission(request),
        DISPOSITION_NEEDS_REPORTING,
        "missing_reporting",
        missing_refs=("fact:filing_fee", "fact:trust_permit_fee"),
    )


def test_stale_contradictory_and_missing_passage_reporting_require_reporting():
    stale = make_request(
        observations=observations_for((CURRENT_FACTS[0],), fresh_until=AS_OF)
        + observations_for((CURRENT_FACTS[1],)),
    )
    assert_decision(
        decide_commission(stale),
        DISPOSITION_NEEDS_REPORTING,
        "stale_reporting",
        missing_refs=(
            "observation:obs_trust_permit_fee_src_decree_0",
            "observation:obs_trust_permit_fee_src_sre_1",
        ),
    )

    conflicting = FactAssertion("trust_permit_fee", "MXN 28,000", "mx-qroo", "from 2027-01-01")
    contradictory = make_request(
        observations=(
            make_obs(CURRENT_FACTS[0], source_id="src_decree", observation_id="obs_decree"),
            make_obs(conflicting, source_id="src_sre", observation_id="obs_sre"),
        )
        + observations_for((CURRENT_FACTS[1],)),
    )
    assert_decision(
        decide_commission(contradictory),
        DISPOSITION_NEEDS_REPORTING,
        "contradictory_reporting",
        missing_refs=("observation:obs_decree", "observation:obs_sre"),
    )

    no_passage = make_request(observations=observations_for(passage_refs=()))
    assert_decision(
        decide_commission(no_passage),
        DISPOSITION_NEEDS_REPORTING,
        "missing_passage_refs",
        missing_refs=("observation:obs_trust_permit_fee_src_decree_0",),
    )


def test_unknown_coverage_snapshot_mismatch_and_cross_tenant_fail_closed():
    no_coverage = CommissionRequest(
        scope=SCOPE,
        reader_question="Which trust permit fees change?",
        topic_identity=TOPIC,
        required_facts=required_facts(),
        coverage=None,
        observations=observations_for(),
        evidence_snapshot_id=EVIDENCE_SNAPSHOT_ID,
        coverage_snapshot_id=SNAPSHOT_ID,
        as_of=AS_OF,
    )
    assert_decision(
        decide_commission(no_coverage),
        DISPOSITION_NEEDS_REPORTING,
        "unknown_coverage",
        missing_refs=("coverage",),
    )

    incomplete = make_request(coverage=snapshot((item(),), complete=False))
    assert_decision(
        decide_commission(incomplete),
        DISPOSITION_NEEDS_REPORTING,
        "unknown_coverage",
        missing_refs=("coverage.complete",),
    )

    wrong_snapshot = make_request(
        observations=observations_for(coverage_snapshot_id="cov_snapshot_other"),
    )
    assert_decision(
        decide_commission(wrong_snapshot),
        DISPOSITION_NEEDS_REPORTING,
        "snapshot_mismatch",
        missing_refs=(
            "observation:obs_filing_fee_src_decree_0.snapshot",
            "observation:obs_filing_fee_src_sre_1.snapshot",
            "observation:obs_trust_permit_fee_src_decree_0.snapshot",
            "observation:obs_trust_permit_fee_src_sre_1.snapshot",
        ),
    )

    other_tenant_coverage = make_request(
        coverage=snapshot((item(),), scope=OTHER_SCOPE),
    )
    assert_decision(
        decide_commission(other_tenant_coverage),
        DISPOSITION_NEEDS_REPORTING,
        "cross_tenant_input",
        missing_refs=("coverage.scope",),
    )

    other_tenant_obs = make_request(
        observations=(
            make_obs(CURRENT_FACTS[0], scope=OTHER_SCOPE, observation_id="obs_other_tenant"),
            *observations_for((CURRENT_FACTS[1],)),
        ),
    )
    assert_decision(
        decide_commission(other_tenant_obs),
        DISPOSITION_NEEDS_REPORTING,
        "cross_tenant_input",
        missing_refs=("observation:obs_other_tenant.scope",),
    )

    other_site = make_request(
        coverage=snapshot((item(),), scope=SAME_TENANT_OTHER_SITE),
    )
    assert_decision(
        decide_commission(other_site),
        DISPOSITION_NEEDS_REPORTING,
        "scope_mismatch",
        missing_refs=("coverage.scope",),
    )


def test_immutable_input_digest_is_stable_and_flags_do_not_exist():
    request = make_request()
    decision = decide_commission(request)
    assert decision.input_digest == input_digest(request)
    assert decision.input_digest == decide_commission(make_request()).input_digest

    edited = FactAssertion("filing_fee", "MXN 14,000", "mx-qroo", "from 2027-01-01")
    changed = make_request(observations=observations_for((CURRENT_FACTS[0], edited)))
    assert input_digest(changed) != decision.input_digest

    with pytest.raises(dataclasses.FrozenInstanceError):
        request.topic_identity = "other"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.reason = "other"  # type: ignore[misc]

    request_fields = {field.name for field in dataclasses.fields(CommissionRequest)}
    required_fields = {field.name for field in dataclasses.fields(RequiredFact)}
    assert "already_accurate" not in request_fields
    assert "should_update" not in request_fields
    assert "similarity" not in request_fields
    assert "is_authoritative" not in required_fields
    assert "controlling_authority" in required_fields
    assert decision.to_dict()["input_digest"] == decision.input_digest


def test_snapshot_completeness_must_be_explicit_true():
    implicit = make_request(
        coverage=CoverageSnapshot(
            snapshot_id=SNAPSHOT_ID,
            revision=COVERAGE_REVISION,
            scope=SCOPE,
            items=(item(),),
        ),
        observations=observations_for(),
    )
    assert_decision(
        decide_commission(implicit),
        DISPOSITION_NEEDS_REPORTING,
        "unknown_coverage",
        missing_refs=("coverage.complete",),
    )

    explicit = make_request(
        coverage=CoverageSnapshot(
            snapshot_id=SNAPSHOT_ID,
            revision=COVERAGE_REVISION,
            scope=SCOPE,
            items=(item(),),
            complete=True,
        ),
        observations=observations_for(),
    )
    assert_decision(decide_commission(explicit), DISPOSITION_SKIP, "skip_coverage_current")


def test_blank_or_whitespace_identities_values_authority_refs_and_sources_rejected():
    base = make_request()

    def check(request, reason, refs):
        assert_decision(
            decide_commission(request),
            DISPOSITION_NEEDS_REPORTING,
            reason,
            missing_refs=tuple(refs),
        )

    check(dataclasses.replace(base, scope=Scope("   ", "fees.example.test")), "invalid_scope", ("scope.tenant",))
    check(dataclasses.replace(base, scope=Scope("fee-desk-demo", "  ")), "invalid_scope", ("scope.site",))
    check(
        dataclasses.replace(base, reader_question="   "),
        "missing_topic_identity",
        ("reader_question",),
    )
    check(
        dataclasses.replace(base, topic_identity="  "),
        "missing_topic_identity",
        ("topic_identity",),
    )
    check(
        dataclasses.replace(base, coverage=snapshot((item(),), snapshot_id="  ")),
        "unknown_coverage",
        ("coverage.snapshot_id",),
    )
    check(
        dataclasses.replace(base, coverage=snapshot((item(),), revision="  ")),
        "unknown_coverage",
        ("coverage.revision",),
    )
    check(
        dataclasses.replace(base, coverage=snapshot((item(canonical_id="  "),))),
        "invalid_identity",
        ("coverage.item",),
    )
    check(
        dataclasses.replace(base, coverage=snapshot((item(revision="  "),))),
        "invalid_identity",
        ("coverage.item",),
    )
    check(
        dataclasses.replace(base, coverage=snapshot((item(topic_identity="  "),))),
        "invalid_identity",
        ("coverage.item",),
    )
    check(
        dataclasses.replace(
            base,
            coverage=snapshot(
                (item(facts=(FactAssertion("trust_permit_fee", "  ", "mx-qroo", ""),),),)
            ),
        ),
        "invalid_fact",
        (f"coverage:{GUIDE_ID}",),
    )
    check(
        dataclasses.replace(base, required_facts=(RequiredFact("  "),) + base.required_facts[1:]),
        "invalid_identity",
        ("required_facts[0].key",),
    )
    check(
        dataclasses.replace(
            base,
            required_facts=(
                RequiredFact("trust_permit_fee", OWNERSHIP_EXTERNAL, scope="   "),
                *base.required_facts[1:],
            ),
        ),
        "invalid_scope",
        ("fact:trust_permit_fee",),
    )
    check(
        dataclasses.replace(
            base,
            required_facts=(
                RequiredFact(
                    "trust_permit_fee",
                    OWNERSHIP_EXTERNAL,
                    scope="mx-qroo",
                    controlling_authority=Authority("  ", "identity"),
                ),
                *base.required_facts[1:],
            ),
        ),
        "invalid_authority",
        ("fact:trust_permit_fee",),
    )

    obs = observations_for()
    bad_oid = dataclasses.replace(obs[0], observation_id="  ")
    check(
        dataclasses.replace(base, observations=(bad_oid, *obs[1:])),
        "invalid_identity",
        ("observation[0].observation_id",),
    )

    bad_source = dataclasses.replace(obs[0], source_id="   ")
    check(
        dataclasses.replace(base, observations=(bad_source, *obs[1:])),
        "missing_source_identity",
        (f"observation:{obs[0].observation_id}.source_id",),
    )

    bad_root = dataclasses.replace(obs[0], provenance_root="   ")
    check(
        dataclasses.replace(base, observations=(bad_root, *obs[1:])),
        "missing_provenance_root",
        (f"observation:{obs[0].observation_id}.provenance_root",),
    )

    bad_value = dataclasses.replace(
        obs[0], fact=FactAssertion(obs[0].fact.key, "   ", obs[0].fact.scope, obs[0].fact.qualification)
    )
    check(
        dataclasses.replace(base, observations=(bad_value, *obs[1:])),
        "invalid_fact",
        (f"observation:{obs[0].observation_id}.fact",),
    )

    bad_authority = dataclasses.replace(
        obs[0], authority=Authority("mx-qroo", "   ")
    )
    check(
        dataclasses.replace(base, observations=(bad_authority, *obs[1:])),
        "invalid_authority",
        (f"observation:{obs[0].observation_id}.authority",),
    )

    bad_passage = dataclasses.replace(obs[0], passage_refs=("   ",))
    check(
        dataclasses.replace(base, observations=(bad_passage, *obs[1:])),
        "missing_passage_refs",
        (f"observation:{obs[0].observation_id}",),
    )
    blank_passage = dataclasses.replace(obs[0], passage_refs=())
    check(
        dataclasses.replace(base, observations=(blank_passage, *obs[1:])),
        "missing_passage_refs",
        (f"observation:{obs[0].observation_id}",),
    )


def test_controlling_observation_also_rejects_blank_source_and_passage_refs():
    fact = FactAssertion("trust_permit_fee", "MXN 27,000", "mx-qroo", "from 2027-01-01")
    required = (
        RequiredFact(
            "trust_permit_fee",
            OWNERSHIP_EXTERNAL,
            scope="mx-qroo",
            controlling_authority=CONTROLLING,
        ),
    )
    for kwargs, reason, ref in (
        (
            {"source_id": "   "},
            "missing_source_identity",
            "observation:obs_gazette.source_id",
        ),
        (
            {"passage_refs": ("   ",)},
            "missing_passage_refs",
            "observation:obs_gazette",
        ),
    ):
        obs = make_obs(
            fact,
            observation_id="obs_gazette",
            source_id="gazette_pdf",
            provenance_root="gazette_root",
            authority=CONTROLLING,
        )
        obs = dataclasses.replace(obs, **kwargs)
        request = make_request(
            coverage=snapshot((item(facts=(fact,)),)),
            required=required,
            observations=(obs,),
        )
        assert_decision(
            decide_commission(request),
            DISPOSITION_NEEDS_REPORTING,
            reason,
            missing_refs=(ref,),
        )


def test_duplicate_observation_ids_and_split_provenance_roots_rejected():
    duplicate = (
        make_obs(CURRENT_FACTS[0], source_id="src_a", provenance_root="root_a", observation_id="dup_id"),
        make_obs(CURRENT_FACTS[0], source_id="src_b", provenance_root="root_b", observation_id="dup_id"),
    )
    assert_decision(
        decide_commission(make_request(observations=duplicate)),
        DISPOSITION_NEEDS_REPORTING,
        "duplicate_observation_id",
        missing_refs=("dup_id",),
    )

    split_roots = tuple(
        make_obs(
            fact,
            source_id="shared_source_id",
            provenance_root="root_a" if index == 0 else "root_b",
            observation_id=f"obs_{fact.key}_{index}",
        )
        for fact in CURRENT_FACTS
        for index, _ in enumerate((0, 1))
    )
    assert_decision(
        decide_commission(make_request(observations=split_roots)),
        DISPOSITION_NEEDS_REPORTING,
        "inconsistent_provenance_root",
        missing_refs=("source:shared_source_id",),
    )


def test_required_fact_scope_rejects_wrong_population_and_unscoped_observations():
    wrong_population = make_request(
        required=required_facts(CURRENT_FACTS),
        observations=observations_for(
            (
                FactAssertion("trust_permit_fee", "MXN 27,000", "mx", "from 2027-01-01"),
                FactAssertion("filing_fee", "MXN 13,000", "mx", "from 2027-01-01"),
            )
        ),
    )
    assert_decision(
        decide_commission(wrong_population),
        DISPOSITION_NEEDS_REPORTING,
        "fact_scope_mismatch",
        missing_refs=(
            "observation:obs_filing_fee_src_decree_0",
            "observation:obs_filing_fee_src_sre_1",
            "observation:obs_trust_permit_fee_src_decree_0",
            "observation:obs_trust_permit_fee_src_sre_1",
        ),
    )

    unscoped = make_request(
        required=(RequiredFact("trust_permit_fee", OWNERSHIP_EXTERNAL, scope=""),),
        observations=observations_for((CURRENT_FACTS[0],)),
    )
    assert_decision(
        decide_commission(unscoped),
        DISPOSITION_NEEDS_REPORTING,
        "fact_scope_mismatch",
        missing_refs=(
            "observation:obs_trust_permit_fee_src_decree_0",
            "observation:obs_trust_permit_fee_src_sre_1",
        ),
    )

    scoped_ok = make_request(
        required=(RequiredFact("trust_permit_fee", OWNERSHIP_EXTERNAL, scope="mx-qroo"),),
        observations=observations_for((CURRENT_FACTS[0],)),
    )
    assert_decision(decide_commission(scoped_ok), DISPOSITION_SKIP, "skip_coverage_current")
