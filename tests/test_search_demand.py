"""Offline tests for optional CrawlSEO search-demand context.

Search demand is optional audience context from the research companion. These
tests use the checked-in synthetic fixtures only; no provider, network or live
credential is read.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from editorial.models import Brief
from editorial.providers.plan import (
    build_plan_prompt,
    build_search_context,
    plan_request_preview,
    plan_search_context_from_brief,
    validate_plan,
)
from editorial.providers.search_demand import (
    SearchDemand,
    match_search_demand,
    parse_search_demand,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "research_api"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _demand(name: str):
    return _fixture(name)["companion"]["body"].get("searchDemand")


def test_available_fixture_parses_every_consumed_field():
    demand = parse_search_demand(_demand("search_demand_available"))
    assert isinstance(demand, SearchDemand)
    assert demand.status == "available"
    assert demand.available is True
    assert demand.source == "crawlseo"
    assert demand.project_id == "proj_cinderport_fixture"
    assert demand.site_id == "s_api_fixture"
    assert demand.read_at == "2027-04-05T09:00:00Z"
    assert demand.reason == ""
    assert demand.truncated is False
    assert demand.problem == ""
    assert [item.id for item in demand.opportunities] == [
        "opp_berthing_fees",
        "opp_unrelated_transport",
    ]
    opportunity = demand.opportunities[0]
    assert opportunity.title == (
        "Cinderport inner harbour commercial berthing fee changes for cargo barge operators"
    )
    assert opportunity.summary
    assert opportunity.type == "update"
    assert opportunity.status == "open"
    assert opportunity.page_url == "https://example.test/cinderport-inner-harbour-fees"
    assert opportunity.new_page is False
    assert opportunity.action
    assert opportunity.success_measure == "qualified organic clicks to the updated guide"
    assert opportunity.decision_ready is True
    assert opportunity.queries == (
        "cinderport berthing fee 2027",
        "cargo barge berthing charges",
    )
    assert opportunity.evidence == {
        "query": "cinderport berthing fee 2027",
        "impressions": 1200,
        "clicks": 80,
        "position": 4.2,
        "windowDays": 28,
    }
    assert opportunity.to_dict()["pageUrl"] == opportunity.page_url
    assert opportunity.to_dict()["decisionReady"] is True
    assert opportunity.to_dict()["queries"] == list(opportunity.queries)
    assert opportunity.to_dict()["evidence"] == opportunity.evidence
    summary = demand.summary()
    assert summary["status"] == "available"
    assert summary["source"] == "crawlseo"
    assert summary["projectId"] == "proj_cinderport_fixture"
    assert summary["siteId"] == "s_api_fixture"
    assert summary["readAt"] == "2027-04-05T09:00:00Z"
    assert summary["reason"] == ""
    assert summary["truncated"] is False
    assert summary["opportunity_count"] == 2


def test_unavailable_and_absent_fixtures_do_not_block_context():
    unavailable = parse_search_demand(_demand("search_demand_unavailable"))
    assert unavailable.status == "unavailable"
    assert unavailable.available is False
    assert unavailable.reason == "unauthorized"
    assert unavailable.source == "crawlseo"
    assert unavailable.project_id == "proj_cinderport_fixture"
    assert unavailable.site_id == "s_api_fixture"
    assert unavailable.read_at == "2027-04-05T09:00:00Z"
    assert unavailable.opportunities == ()
    assert unavailable.summary()["reason"] == "unauthorized"

    absent = parse_search_demand(_demand("search_demand_absent"))
    assert absent.status == "absent"
    assert absent.available is False
    assert absent.reason == "not_provided"
    assert absent.opportunities == ()
    assert absent.summary()["status"] == "absent"


def test_malformed_optional_search_demand_is_recorded_invalid_never_evidence():
    valid = _demand("search_demand_available")
    cases = [
        "not-an-object",
        {**copy.deepcopy(valid), "status": "something_else"},
        {**copy.deepcopy(valid), "source": 7},
        {**copy.deepcopy(valid), "projectId": 7},
        {**copy.deepcopy(valid), "siteId": 7},
        {**copy.deepcopy(valid), "readAt": []},
        {**copy.deepcopy(valid), "reason": {}},
        {**copy.deepcopy(valid), "truncated": "no"},
        {**copy.deepcopy(valid), "opportunities": {}},
        {**copy.deepcopy(valid), "opportunities": [{"id": "   "}]},
        {
            **copy.deepcopy(valid),
            "opportunities": [
                {
                    **copy.deepcopy(valid["opportunities"][0]),
                    "evidence": {"impressions": -1},
                }
            ],
        },
        {
            **copy.deepcopy(valid),
            "opportunities": [
                {
                    **copy.deepcopy(valid["opportunities"][0]),
                    "decisionReady": "yes",
                }
            ],
        },
        {
            **copy.deepcopy(valid),
            "opportunities": [
                {
                    **copy.deepcopy(valid["opportunities"][0]),
                    "newPage": "false",
                }
            ],
        },
        {
            **copy.deepcopy(valid),
            "opportunities": [
                copy.deepcopy(valid["opportunities"][0]),
                copy.deepcopy(valid["opportunities"][0]),
            ],
        },
    ]
    for raw in cases:
        parsed = parse_search_demand(raw)
        assert parsed.status == "invalid"
        assert parsed.available is False
        assert parsed.opportunities == ()
        assert parsed.reason == "invalid_search_demand"
        assert parsed.problem
        assert parsed.summary()["status"] == "invalid"


def test_search_demand_matches_target_prior_page_or_topic_only():
    demand = parse_search_demand(_demand("search_demand_available"))
    by_page = match_search_demand(
        demand,
        target_urls=["https://example.test/cinderport-inner-harbour-fees/"],
    )
    assert by_page.opportunity_ids == ["opp_berthing_fees"]
    assert by_page.reasons == {"opp_berthing_fees": "target_or_prior_page"}

    by_topic = match_search_demand(
        demand,
        assignment_terms=[
            "What changed in Cinderport inner harbour commercial berthing fees "
            "for independent cargo barge operators from May 2027?"
        ],
    )
    assert by_topic.opportunity_ids == ["opp_berthing_fees"]
    assert by_topic.reasons == {"opp_berthing_fees": "topic_match"}

    unrelated = match_search_demand(
        demand,
        assignment_terms=["A clinic licence renewal schedule for dental practices."],
        target_urls=["https://example.test/unrelated"],
    )
    assert unrelated.opportunity_ids == []
    assert unrelated.reasons == {}


def test_search_context_records_matched_and_informing_ids_and_queries():
    demand = parse_search_demand(_demand("search_demand_available"))
    context = build_search_context(
        demand,
        target_urls=["https://example.test/cinderport-inner-harbour-fees"],
        assignment_terms=["Cinderport inner harbour berthing fee"],
    )
    assert context["matched_opportunity_ids"] == ["opp_berthing_fees"]
    assert context["informing_opportunity_ids"] == ["opp_berthing_fees"]
    assert context["queries"] == [
        "cinderport berthing fee 2027",
        "cargo barge berthing charges",
    ]
    assert context["summary"]["status"] == "available"
    assert context["summary"]["matched_count"] == 1
    assert context["summary"]["match_reasons"] == {
        "opp_berthing_fees": "target_or_prior_page"
    }
    assert context["summary"]["queries"] == context["queries"]
    assert len(context["matched_opportunities"]) == 1
    opportunity = context["matched_opportunities"][0]
    assert opportunity["id"] == "opp_berthing_fees"
    assert opportunity["pageUrl"] == (
        "https://example.test/cinderport-inner-harbour-fees"
    )
    assert opportunity["queries"] == list(demand.opportunities[0].queries)
    assert opportunity["evidence"]["impressions"] == 1200


def test_plan_prompt_uses_matched_demand_as_context_never_as_finding():
    demand = _demand("search_demand_available")
    brief = Brief.model_validate(
        {
            "tenant": "tenant_search_unit",
            "locales": ["en"],
            "topic": {
                "question": (
                    "What changed in Cinderport inner harbour commercial "
                    "berthing fees for cargo barge operators from May 2027?"
                )
            },
            "reader": {
                "who": "cargo barge operators",
                "place": "Cinderport inner harbour",
                "decision": "how to budget berthing fees from May 2027",
            },
            "policy": {"min_words": 350, "max_words": 1600},
        }
    )
    findings = [
        {
            "finding_id": "f_fee",
            "statement": "The notice sets the fee at GBP 56 from 1 May 2027.",
            "what_changed": "The fee changes.",
            "affected_segments": ["cargo barge operators"],
        }
    ]
    preview = plan_request_preview(
        brief=brief,
        findings=findings,
        search_demand=demand,
    )
    assert preview["matched_search_opportunity_ids"] == ["opp_berthing_fees"]
    assert preview["informing_opportunity_ids"] == ["opp_berthing_fees"]
    assert preview["search_queries"] == [
        "cinderport berthing fee 2027",
        "cargo barge berthing charges",
    ]
    prompt = preview["user"]
    assert "opp_berthing_fees" in prompt
    assert "cinderport berthing fee 2027" in prompt
    assert "opp_unrelated_transport" not in prompt
    assert "never treat search demand as evidence" in prompt
    assert "f_fee" in prompt

    plan = validate_plan(
        {
            "thesis": "The May 2027 fee change changes the operator budget.",
            "patterns": [
                {"rule": "One notice changes the fee.", "finding_ids": ["f_fee"]}
            ],
            "sections": [
                {
                    "purpose": "State the fee",
                    "reader_decision": "Decide the budget line",
                    "finding_ids": ["f_fee"],
                    "keep": "GBP 56 from 1 May 2027",
                    "illustrative_finding_id": "f_fee",
                    "word_budget": 800,
                }
            ],
            "excluded": [],
            "target_words": 800,
        },
        findings=findings,
        min_words=350,
        max_words=1600,
        search_context=build_search_context(
            demand,
            assignment_terms=[brief.topic.question],
        ),
    )
    assert plan["included_finding_ids"] == ["f_fee"]
    assert plan["excluded_finding_ids"] == []
    assert plan["matched_opportunity_ids"] == ["opp_berthing_fees"]
    assert plan["informing_opportunity_ids"] == ["opp_berthing_fees"]
    assert plan["search_queries"] == [
        "cinderport berthing fee 2027",
        "cargo barge berthing charges",
    ]
    assert plan["search_demand"]["status"] == "available"
    assert "opportunities" not in plan["search_demand"]
    # Search demand does not become a finding, a required point or a source.
    prompt_without_demand = build_plan_prompt(
        brief=brief,
        findings=findings,
        search_context=build_search_context(None),
        locale="en",
    )
    assert "f_fee" in prompt_without_demand
    assert "opp_berthing_fees" not in prompt_without_demand
    assert "opp_unrelated_transport" not in prompt


def test_plan_search_context_matches_prior_page_url_from_brief_metadata():
    demand = _demand("search_demand_available")
    brief = Brief.model_validate(
        {
            "tenant": "tenant_search_unit",
            "locales": ["en"],
            "topic": {"question": "An unrelated clinic licensing question."},
            "reader": {"who": "clinic managers", "place": "another city"},
            "metadata": {
                "prior_page_url": "https://example.test/cinderport-inner-harbour-fees"
            },
            "policy": {"min_words": 350, "max_words": 1600},
        }
    )
    context = plan_search_context_from_brief(brief, demand)
    assert context["matched_opportunity_ids"] == ["opp_berthing_fees"]
    assert context["reasons"] == {"opp_berthing_fees": "target_or_prior_page"}
    assert context["queries"] == [
        "cinderport berthing fee 2027",
        "cargo barge berthing charges",
    ]
