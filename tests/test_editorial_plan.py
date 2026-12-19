"""Offline unit tests for the editorial plan stage.

These tests prove the plan contract, plan-derived required points, conflict
preservation and generic audience context without any live model, network,
tenant-specific mapping or vertical vocabulary.
"""

from __future__ import annotations

import copy

import pytest

from editorial import commissioning
from editorial.models import Brief
from editorial.providers import plan as plan_provider
from editorial.providers.plan import (
    PlanValidationError,
    associate_conflicts,
    build_plan_prompt,
    plan_request_preview,
    required_points_from_plan,
    validate_plan,
)

FINDINGS = [
    {
        "finding_id": "f_fee",
        "statement": "The issuer notice states the fee rises to GBP 56 from 1 May 2027.",
        "what_changed": "The issuer notice sets a higher daily fee from May 2027.",
        "affected_segments": ["licensed operators"],
        "attribution_required": True,
        "attribution": "Issuer Notice (origin: Harbour Authority)",
    },
    {
        "finding_id": "f_waste",
        "statement": "The weekly waste-handling charge ends on 1 May 2027.",
        "what_changed": "A separate weekly charge ends.",
        "affected_segments": ["licensed operators"],
        "attribution_required": False,
        "attribution": "",
    },
    {
        "finding_id": "f_history",
        "statement": "The prior fee schedule was published in 2024.",
        "what_changed": "Background only.",
        "affected_segments": ["licensed operators"],
        "attribution_required": False,
        "attribution": "",
    },
]
CONFLICT = (
    "A competing report says the fee rises to GBP 60, while the issuer notice "
    "states the fee rises to GBP 56 from May 2027."
)


def _plan(**overrides):
    data = {
        "thesis": "The May 2027 fee change and ended weekly charge change the operator budget.",
        "patterns": [
            {
                "rule": "One notice changes two operating charges.",
                "finding_ids": ["f_fee", "f_waste"],
            }
        ],
        "sections": [
            {
                "purpose": "State the fee change",
                "reader_decision": "Decide the daily berthing budget line",
                "finding_ids": ["f_fee"],
                "keep": "GBP 56 per day from 1 May 2027",
                "illustrative_finding_id": "f_fee",
                "word_budget": 480,
            },
            {
                "purpose": "State the ended charge",
                "reader_decision": "Decide whether to keep the weekly waste line",
                "finding_ids": ["f_waste"],
                "keep": "The weekly waste-handling charge ends on 1 May 2027",
                "illustrative_finding_id": None,
                "word_budget": 320,
            },
        ],
        "excluded": [
            {
                "finding_id": "f_history",
                "reason": "Prior schedule is background and does not change the budget decision.",
            }
        ],
        "target_words": 800,
    }
    data.update(overrides)
    return data


def _brief(*, reader: dict | None = None) -> Brief:
    return Brief.model_validate(
        {
            "tenant": "tenant_plan_unit",
            "locales": ["en"],
            "topic": {
                "question": "How do the 2027 fee changes affect an operator budget?",
                "angle": "What the two charge changes mean for the next budget.",
                "primary_keyword": "operator fee changes",
            },
            "reader": reader
            or {
                "who": "small licensed operators",
                "place": "the inner district",
                "decision": "whether to re-budget daily and weekly charges",
            },
            "policy": {"min_words": 350, "max_words": 1600},
        }
    )


def test_plan_validates_exact_shape_and_records_excluded_findings():
    plan = validate_plan(
        _plan(),
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
    )
    assert plan["status"] == "accepted"
    assert plan["declined"] is False
    assert plan["target_words"] == 800
    assert plan["included_finding_ids"] == ["f_fee", "f_waste"]
    assert plan["excluded_finding_ids"] == ["f_history"]
    assert plan["excluded_findings"] == [
        {
            "finding_id": "f_history",
            "issue": "plan_excluded",
            "reason": "Prior schedule is background and does not change the budget decision.",
        }
    ]
    assert [row["keep"] for row in plan["sections"]] == [
        "GBP 56 per day from 1 May 2027",
        "The weekly waste-handling charge ends on 1 May 2027",
    ]


def test_required_points_come_from_section_keep_not_full_finding_statement():
    plan = validate_plan(
        _plan(),
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
    )
    points = required_points_from_plan(plan, FINDINGS)
    assert [point["id"] for point in points] == ["f_fee", "f_waste"]
    by_id = {point["id"]: point for point in points}
    assert by_id["f_fee"]["description"] == "GBP 56 per day from 1 May 2027"
    assert by_id["f_waste"]["description"] == (
        "The weekly waste-handling charge ends on 1 May 2027"
    )
    assert by_id["f_fee"]["description"] != FINDINGS[0]["statement"]
    assert by_id["f_waste"]["description"] != FINDINGS[1]["statement"]
    assert by_id["f_fee"]["attribution_required"] is True
    assert by_id["f_fee"]["attribution"] == FINDINGS[0]["attribution"]
    assert "attribution_required" not in by_id["f_waste"]
    assert "f_history" not in by_id
    assert all(
        row["description"] != FINDINGS[2]["statement"] for row in points
    )


def test_included_finding_keeps_disclosed_conflict_and_writer_context():
    plan = validate_plan(
        _plan(),
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
        conflicts=[CONFLICT],
    )
    assert plan["conflict_finding_ids"] == ["f_fee"]
    assert plan["conflicts"] == [
        {"conflict": CONFLICT, "finding_ids": ["f_fee"], "preserved": True}
    ]
    fee_section = plan["sections"][0]
    assert fee_section["conflicts"] == [CONFLICT]
    assert plan["sections"][1]["conflicts"] == []

    brief = _brief()
    updated = commissioning.apply_plan_to_brief(brief, plan)
    assert brief.requirements.action == ""
    action = updated.requirements.action
    assert "Editorial plan for this piece" in action
    assert CONFLICT in action
    assert "GBP 56 per day from 1 May 2027" in action
    assert "one illustrative case per pattern" in action


def test_conflict_association_is_generic_lexical_overlap():
    linked = associate_conflicts(FINDINGS, [CONFLICT])
    assert set(linked) == {"f_fee"}
    unrelated = associate_conflicts(
        FINDINGS,
        ["A separate regional bus timetable dispute concerns routes and hours."],
    )
    assert unrelated == {}


def test_unknown_finding_id_is_rejected():
    data = _plan()
    data["sections"][0]["finding_ids"] = ["f_unknown"]
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "unknown_finding_id"

    excluded = _plan()
    excluded["excluded"][0]["finding_id"] = "f_unknown"
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(excluded, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "unknown_finding_id"

    pattern = _plan()
    pattern["patterns"][0]["finding_ids"] = ["f_unknown"]
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(pattern, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "unknown_finding_id"


def test_silently_dropping_a_finding_is_rejected():
    data = _plan(excluded=[])
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "missing_finding"
    assert "f_history" in caught.value.detail


def test_finding_cannot_be_both_included_and_excluded():
    data = _plan()
    data["excluded"].append({"finding_id": "f_fee", "reason": "duplicate"})
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "finding_both_included_and_excluded"


def test_section_word_budgets_must_sum_to_target_within_ten_percent():
    plan = validate_plan(
        _plan(),
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
    )
    assert [row["word_budget"] for row in plan["sections"]] == [480, 320]
    assert sum(row["word_budget"] for row in plan["sections"]) == plan["target_words"]

    for low, high, accepted in (
        (400, 320, True),  # 720, exactly -10%
        (399, 320, False),  # 719, just outside
        (560, 320, True),  # 880, exactly +10%
        (561, 320, False),  # 881, just outside
    ):
        data = _plan()
        data["sections"][0]["word_budget"] = low
        data["sections"][1]["word_budget"] = high
        if accepted:
            assert validate_plan(
                data, findings=FINDINGS, min_words=350, max_words=1600
            )["status"] == "accepted"
        else:
            with pytest.raises(PlanValidationError) as caught:
                validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
            assert caught.value.code == "section_budget_mismatch"
            assert caught.value.refs == ("sections", "target_words")

    for bad in (0, -100, "480", 480.5, True, None):
        data = _plan()
        if bad is None:
            data["sections"][0].pop("word_budget")
        else:
            data["sections"][0]["word_budget"] = bad
        with pytest.raises(PlanValidationError) as caught:
            validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
        assert caught.value.code in {
            "invalid_section_word_budget",
            "invalid_section",
        }


PLACE_FINDINGS = [
    {
        "finding_id": "f_place",
        "statement": "The inner district berth fee rises to GBP 56 per day.",
        "what_changed": "The daily fee rises.",
        "affected_segments": ["licensed operators"],
        "attribution_required": False,
        "attribution": "",
    },
    {
        "finding_id": "f_far",
        "statement": "A distant harbour published a new timetable.",
        "what_changed": "The timetable changed.",
        "affected_segments": ["shipping lines"],
        "attribution_required": False,
        "attribution": "",
    },
]


def _place_plan(*, lead: str, second: str) -> dict:
    return {
        "thesis": "The district fee change is what this reader must plan around.",
        "patterns": [
            {"rule": "Only the district fee changes the budget.", "finding_ids": ["f_place"]}
        ],
        "sections": [
            {
                "purpose": "Lead with the district change",
                "reader_decision": "Decide the daily budget line",
                "finding_ids": [lead],
                "keep": "Keep the district fee figure.",
                "illustrative_finding_id": lead,
                "word_budget": 400,
            },
            {
                "purpose": "Second section",
                "reader_decision": "Decide whether to check the timetable",
                "finding_ids": [second],
                "keep": "Keep the timetable change.",
                "illustrative_finding_id": None,
                "word_budget": 400,
            },
        ],
        "excluded": [],
        "target_words": 800,
    }


def test_lead_section_must_use_the_finding_about_the_readers_place():
    reader = {
        "who": "small licensed operators",
        "place": "the inner district",
        "decision": "whether to re-budget daily charges",
    }
    plan = validate_plan(
        _place_plan(lead="f_place", second="f_far"),
        findings=PLACE_FINDINGS,
        min_words=350,
        max_words=1600,
        reader=reader,
    )
    assert plan["sections"][0]["finding_ids"] == ["f_place"]

    with pytest.raises(PlanValidationError) as caught:
        validate_plan(
            _place_plan(lead="f_far", second="f_place"),
            findings=PLACE_FINDINGS,
            min_words=350,
            max_words=1600,
            reader=reader,
        )
    assert caught.value.code == "lead_section_not_place_relevant"
    assert caught.value.refs == ("f_place",)
    assert "the inner district" in caught.value.detail

    # No finding concerns the reader's place: nothing to lead with.
    assert validate_plan(
        _place_plan(lead="f_far", second="f_place"),
        findings=PLACE_FINDINGS,
        min_words=350,
        max_words=1600,
        reader={"who": "", "place": "a coastal city", "decision": ""},
    )["status"] == "accepted"


def test_plan_context_and_prompt_carry_section_budgets_and_ranking_rules():
    plan = validate_plan(
        _plan(),
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
    )
    action = commissioning.apply_plan_to_brief(_brief(), plan).requirements.action
    assert '"word_budget": 480' in action
    assert '"word_budget": 320' in action

    prompt = build_plan_prompt(brief=_brief(), findings=FINDINGS, analysis=None)
    assert '"word_budget"' in prompt
    assert "sum to target_words within 10%" in prompt
    assert "reader's place" in prompt
    assert "for a reader in the inner district" in prompt


def test_target_words_outside_policy_range_is_rejected():
    for target in (349, 1601, "800", True):
        with pytest.raises(PlanValidationError) as caught:
            validate_plan(
                _plan(target_words=target),
                findings=FINDINGS,
                min_words=350,
                max_words=1600,
            )
        assert caught.value.code in {
            "target_words_out_of_range",
            "invalid_target_words",
        }


def test_plan_response_must_have_exact_keys():
    extra = _plan()
    extra["unexpected"] = "value"
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(extra, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "invalid_plan_keys"
    assert "unexpected" in caught.value.refs

    missing = _plan()
    missing.pop("target_words")
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(missing, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "invalid_plan_keys"


def test_illustrative_finding_must_belong_to_its_section():
    data = _plan()
    data["sections"][0]["illustrative_finding_id"] = "f_waste"
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(data, findings=FINDINGS, min_words=350, max_words=1600)
    assert caught.value.code == "illustrative_finding_outside_section"


def test_decline_is_exact_and_records_context_without_sections():
    search_context = {"summary": {"status": "absent"}, "matched_opportunity_ids": []}
    plan = validate_plan(
        {"decline": "None of the validated findings changes this reader's decision."},
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
        search_context=search_context,
    )
    assert plan["status"] == "declined"
    assert plan["declined"] is True
    assert plan["decline_reason"] == (
        "None of the validated findings changes this reader's decision."
    )
    assert plan["sections"] == []
    assert plan["excluded"] == []
    assert plan["excluded_findings"] == []
    assert plan["search_demand"] == {"status": "absent"}
    assert required_points_from_plan(plan, FINDINGS) == []

    with pytest.raises(PlanValidationError) as caught:
        validate_plan(
            {"decline": "Reason", "target_words": 800},
            findings=FINDINGS,
            min_words=350,
            max_words=1600,
        )
    assert caught.value.code == "invalid_plan_keys"

    with pytest.raises(PlanValidationError) as caught:
        validate_plan(
            {"decline": "   "},
            findings=FINDINGS,
            min_words=350,
            max_words=1600,
        )
    assert caught.value.code == "invalid_decline"


def test_plan_prompt_and_preview_are_generic_and_use_reader_and_demand():
    brief = _brief()
    demand = {
        "status": "available",
        "source": "crawlseo",
        "projectId": "project_any",
        "siteId": "site_any",
        "readAt": "2027-04-05T09:00:00Z",
        "reason": "",
        "truncated": False,
        "opportunities": [
            {
                "id": "opp_budget_change",
                "title": "Operator fee changes and annual budgets",
                "summary": "Small operators are searching for the changed daily fee and the ended weekly charge.",
                "type": "update",
                "status": "open",
                "pageUrl": "https://example.test/operator-fee-budget",
                "newPage": False,
                "action": "Update the budget guide.",
                "successMeasure": "qualified organic clicks",
                "decisionReady": True,
                "queries": ["operator fee changes 2027", "weekly charge ends"],
                "evidence": {
                    "query": "operator fee changes 2027",
                    "impressions": 1200,
                    "clicks": 80,
                    "position": 4.2,
                    "windowDays": 28,
                },
            },
            {
                "id": "opp_unrelated",
                "title": "Regional municipal bus timetable",
                "summary": "Bus timetable changes.",
                "type": "new",
                "status": "open",
                "pageUrl": "https://example.test/bus",
                "newPage": True,
                "action": "Create a bus page.",
                "successMeasure": "page views",
                "decisionReady": False,
                "queries": ["bus timetable 2027"],
                "evidence": {
                    "query": "bus timetable 2027",
                    "impressions": 20,
                    "clicks": 1,
                    "position": 12.0,
                    "windowDays": 28,
                },
            },
        ],
    }
    preview = plan_request_preview(
        brief=brief,
        findings=FINDINGS,
        search_demand=demand,
    )
    prompt = preview["user"]
    assert preview["finding_ids"] == ["f_fee", "f_waste", "f_history"]
    assert preview["reader"] == {
        "who": "small licensed operators",
        "place": "the inner district",
        "decision": "whether to re-budget daily and weekly charges",
    }
    assert preview["matched_search_opportunity_ids"] == ["opp_budget_change"]
    assert preview["informing_opportunity_ids"] == ["opp_budget_change"]
    assert preview["search_queries"] == [
        "operator fee changes 2027",
        "weekly charge ends",
    ]
    assert "small licensed operators" in prompt
    assert "the inner district" in prompt
    assert "whether to re-budget daily and weekly charges" in prompt
    assert "opp_budget_change" in prompt
    assert "operator fee changes 2027" in prompt
    assert "never a fact or source" in prompt
    assert "never treat search demand as evidence" in prompt
    assert "Cinderport" not in prompt
    assert "opp_unrelated" not in prompt
    assert prompt == build_plan_prompt(
        brief=brief,
        findings=FINDINGS,
        analysis=None,
        search_context=plan_provider.plan_search_context_from_brief(
            brief, demand
        ),
        locale="en",
    )


def test_finding_can_serve_more_than_one_section_and_keep_merges_for_point():
    data = _plan()
    data["sections"][0]["word_budget"] = 400
    data["sections"][1]["word_budget"] = 300
    data["sections"].append(
        {
            "purpose": "Show what the fee change means for the annual budget",
            "reader_decision": "Decide the full-year budget line",
            "finding_ids": ["f_fee"],
            "keep": "Budget the GBP 56 daily fee across the 2027 season",
            "illustrative_finding_id": None,
            "word_budget": 100,
        }
    )
    plan = validate_plan(
        data,
        findings=FINDINGS,
        min_words=350,
        max_words=1600,
        conflicts=[CONFLICT],
    )
    assert [row["finding_ids"] for row in plan["sections"]] == [
        ["f_fee"],
        ["f_waste"],
        ["f_fee"],
    ]
    assert plan["included_finding_ids"] == ["f_fee", "f_waste"]
    assert plan["conflict_finding_ids"] == ["f_fee"]
    assert all(
        CONFLICT in row["conflicts"]
        for row in plan["sections"]
        if "f_fee" in row["finding_ids"]
    )
    assert len(plan["conflicts"]) == 1
    assert plan["conflicts"][0]["finding_ids"] == ["f_fee"]

    points = required_points_from_plan(plan, FINDINGS)
    assert [point["id"] for point in points] == ["f_fee", "f_waste"]
    fee_point = points[0]
    assert fee_point["description"] == (
        "GBP 56 per day from 1 May 2027; "
        "Budget the GBP 56 daily fee across the 2027 season"
    )
    assert fee_point["attribution_required"] is True
    assert fee_point["attribution"] == FINDINGS[0]["attribution"]
    assert points[1]["description"] == (
        "The weekly waste-handling charge ends on 1 May 2027"
    )


def test_run6_duplicate_section_finding_regression_is_accepted():
    run6_finding = {
        "finding_id": "mkt_find:6814a5a3b1e815f87829fab4",
        "statement": "The prior coverage document states a different permit rule.",
        "what_changed": "The rule changed in 2027.",
        "affected_segments": ["buyers"],
    }
    raw = {
        "thesis": "Buyers must verify the changed permit rule before paying a deposit.",
        "patterns": [
            {
                "rule": "The changed rule appears both in the summary and the check.",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
            }
        ],
        "sections": [
            {
                "purpose": "State the change",
                "reader_decision": "Decide whether to verify the permit",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
                "keep": "The permit rule changed in 2027.",
                "illustrative_finding_id": "mkt_find:6814a5a3b1e815f87829fab4",
                "word_budget": 400,
            },
            {
                "purpose": "Turn the change into a buyer check",
                "reader_decision": "Check the permit before paying",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
                "keep": "Check the permit rule before paying a deposit.",
                "illustrative_finding_id": None,
                "word_budget": 400,
            },
        ],
        "excluded": [],
        "target_words": 800,
    }
    plan = validate_plan(
        raw,
        findings=[run6_finding],
        min_words=350,
        max_words=1600,
    )
    assert plan["status"] == "accepted"
    assert plan["included_finding_ids"] == ["mkt_find:6814a5a3b1e815f87829fab4"]
    assert len(plan["sections"]) == 2
    assert required_points_from_plan(plan, [run6_finding]) == [
        {
            "id": "mkt_find:6814a5a3b1e815f87829fab4",
            "description": (
                "The permit rule changed in 2027.; "
                "Check the permit rule before paying a deposit."
            ),
        }
    ]


def test_repair_prompt_carries_validation_errors_and_previous_raw():
    previous = '{"thesis":"old","patterns":[],"sections":[],"excluded":[],"target_words":800}'
    errors = [
        {
            "code": "unknown_finding_id",
            "detail": "sections[0].finding_ids names unknown finding 'f_missing'",
            "refs": ["f_missing"],
        }
    ]
    repair = plan_provider.build_plan_repair_prompt(
        previous_raw=previous,
        errors=errors,
    )
    assert "did not validate" in repair
    assert "unknown_finding_id" in repair
    assert "sections[0].finding_ids names unknown finding 'f_missing'" in repair
    assert previous in repair
    assert "Return only a corrected strict JSON plan object" in repair


def test_invalid_plan_diagnostics_are_readable_with_raw_and_parsed_attempts():
    parsed = {
        "thesis": "Readable thesis",
        "patterns": [],
        "sections": [
            {
                "purpose": "State it",
                "reader_decision": "Decide",
                "finding_ids": ["f_missing"],
                "keep": "Keep this",
                "illustrative_finding_id": None,
            }
        ],
        "excluded": [],
        "target_words": 800,
    }
    attempts = [
        {
            "attempt": 1,
            "status": "invalid",
            "raw_response": "{raw-1}",
            "parsed_plan": {"thesis": "first"},
            "errors": [{"code": "invalid_plan_keys", "detail": "", "refs": []}],
        },
        {
            "attempt": 2,
            "status": "invalid",
            "raw_response": "{raw-2}",
            "parsed_plan": parsed,
            "errors": [
                {
                    "code": "unknown_finding_id",
                    "detail": "unknown f_missing",
                    "refs": ["f_missing"],
                }
            ],
        },
    ]
    diagnostic = plan_provider.invalid_plan_diagnostics(
        attempts,
        errors=attempts[-1]["errors"],
        search_context={"summary": {"status": "absent"}, "matched_opportunity_ids": []},
    )
    assert diagnostic["status"] == "invalid"
    assert diagnostic["thesis"] == "Readable thesis"
    assert diagnostic["sections"] == parsed["sections"]
    assert diagnostic["errors"] == attempts[-1]["errors"]
    assert diagnostic["raw_responses"] == ["{raw-1}", "{raw-2}"]
    assert diagnostic["parsed_plan"] == parsed
    assert diagnostic["attempts"] == attempts
    assert diagnostic["search_demand"] == {"status": "absent"}


def test_run6_duplicate_section_plan_replays_through_fake_transport():
    import json

    from editorial.providers.voice import BUILTIN
    from editorial.providers.writer import OpenAIWriter

    run6_finding = {
        "finding_id": "mkt_find:6814a5a3b1e815f87829fab4",
        "statement": "The prior coverage document states a different permit rule.",
        "what_changed": "The rule changed in 2027.",
        "affected_segments": ["buyers"],
    }
    raw_payload = {
        "thesis": "Buyers must verify the changed permit rule before paying a deposit.",
        "patterns": [
            {
                "rule": "The changed rule appears both in the summary and the check.",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
            }
        ],
        "sections": [
            {
                "purpose": "State the change",
                "reader_decision": "Decide whether to verify the permit",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
                "keep": "The permit rule changed in 2027.",
                "illustrative_finding_id": "mkt_find:6814a5a3b1e815f87829fab4",
                "word_budget": 400,
            },
            {
                "purpose": "Turn the change into a buyer check",
                "reader_decision": "Check the permit before paying",
                "finding_ids": ["mkt_find:6814a5a3b1e815f87829fab4"],
                "keep": "Check the permit rule before paying a deposit.",
                "illustrative_finding_id": None,
                "word_budget": 400,
            },
        ],
        "excluded": [],
        "target_words": 800,
    }
    raw_content = json.dumps(raw_payload, ensure_ascii=False)

    class _FakeTransport:
        authorized = True
        metered = True

        def __init__(self):
            self.calls: list[dict] = []

        def __call__(self, request: dict) -> dict:
            self.calls.append(copy.deepcopy(request))
            return {
                "model": "fake-plan-writer",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": raw_content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 100,
                    "total_tokens": 200,
                },
            }

    transport = _FakeTransport()
    writer = OpenAIWriter(
        model="fake-plan-writer",
        providers=[],
        model_transport=transport,
    )
    plan = writer.plan(
        brief=_brief(reader={}),
        voice=BUILTIN,
        locale="en",
        findings=[run6_finding],
    )
    assert len(transport.calls) == 1
    assert plan["status"] == "accepted"
    assert plan["included_finding_ids"] == ["mkt_find:6814a5a3b1e815f87829fab4"]
    assert len(plan["sections"]) == 2
    assert required_points_from_plan(plan, [run6_finding]) == [
        {
            "id": "mkt_find:6814a5a3b1e815f87829fab4",
            "description": (
                "The permit rule changed in 2027.; "
                "Check the permit rule before paying a deposit."
            ),
        }
    ]
    assert writer.last_plan_raw_response == raw_content
    assert writer.last_plan_parsed == raw_payload


def test_malformed_plan_response_is_a_validation_error_with_raw_text():
    from editorial.providers.voice import BUILTIN
    from editorial.providers.writer import OpenAIWriter

    class _MalformedTransport:
        authorized = True
        metered = True

        def __call__(self, request: dict) -> dict:
            return {
                "model": "fake-plan-writer",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "{broken plan"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                },
            }

    writer = OpenAIWriter(
        model="fake-plan-writer",
        providers=[],
        model_transport=_MalformedTransport(),
    )
    with pytest.raises(PlanValidationError) as caught:
        writer.plan(
            brief=_brief(reader={}),
            voice=BUILTIN,
            locale="en",
            findings=[
                {
                    "finding_id": "f_fee",
                    "statement": "The fee rises to GBP 56.",
                    "what_changed": "Fee changed.",
                }
            ],
        )
    assert caught.value.code == "malformed_json"
    assert caught.value.raw_response == "{broken plan"
    assert caught.value.parsed_plan is None
    assert writer.last_plan_raw_response == "{broken plan"
