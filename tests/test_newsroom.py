"""An editorial desk that can refuse, and a voice that belongs to the site.

One article that reached an owner read like a trade journal about a private hair
and makeup studio: never naming her, recommending clinic procedures she does not
perform, in eleven identical "Step N" sections. Three structural defects produced
it, and each is tested here as a class rather than as that one article:

- the voice was a generic house style, because the tenant never authored a voice
  file and nothing else was consulted;
- the shape was fixed to a how-to, because `format: article` selected one
  instruction for every article in the fleet;
- no stage could say no, so a competent, correctly-quoted, empty piece always ran.
"""

from __future__ import annotations

import pytest

from editorial.models import Artifact, Brief, Plan, PostState, SHAPES, Verdict
from editorial.orchestrator import Refused
from editorial.providers.voice import BUILTIN, derive_voice
from editorial.providers.writer import (
    REFUSAL_REASONS,
    WriterOutput,
    _commission_prompt,
    _review_prompt,
    _shape_block,
    _system_prompt,
    _verdict_prompt,
    _write_prompt,
)
from editorial.models import Coverage

from .conftest import make_brief, new_post

SITE_COPY = (
    "Soy Astrid. Te recibo en mi estudio privado en casa, un espacio tranquilo donde "
    "te atiendo personalmente, una clienta a la vez. Tu color. Tu corte. Tu estilista."
)


def _brief(**business) -> Brief:
    data = {
        "tenant": "site-x",
        "mode": "brief",
        "locales": ["es"],
        "topic": {
            "question": "¿Qué maquillaje llevar a una boda de día?",
            "angle": "Lo que funciona con luz natural.",
            "primary_keyword": "maquillaje novia",
        },
    }
    if business:
        data["business"] = business
    return Brief.model_validate(data)


# -- voice ------------------------------------------------------------------


def test_a_tenant_voice_is_its_own_copy_not_a_house_style():
    voice = derive_voice(
        _brief(
            name="Astrid Rincón",
            voice_sample=SITE_COPY,
            voice_basis="site_copy",
            services=["color", "balayage", "corte", "novias"],
        )
    )

    assert voice.id == "derived"
    assert voice.basis == "site_copy"
    # The sample is handed to the writer verbatim: it is matching a register,
    # not following a description of one.
    assert voice.sample == SITE_COPY
    assert "Astrid Rincón" in voice.guidance
    assert "novias" in voice.guidance


def test_the_site_copy_sample_reaches_the_writer_and_is_labelled_as_voice():
    voice = derive_voice(
        _brief(name="Astrid Rincón", voice_sample=SITE_COPY, voice_basis="site_copy")
    )
    prompt = _system_prompt(voice, "es")

    assert SITE_COPY in prompt
    # It is a register to match, explicitly not a source of facts.
    assert "not a source of facts" in prompt


def test_a_tenant_with_no_voice_at_all_is_told_so_rather_than_given_one():
    """Silence is not evidence: the alternative is an invented personality."""
    voice = derive_voice(_brief(name="New Studio", voice_basis="none"))

    assert voice.basis == "none"
    assert "do not invent a personality" in voice.guidance
    # A site whose name is known still writes as itself, not as "the brand".
    assert "New Studio" in voice.guidance


def test_a_bare_brief_falls_back_to_the_neutral_default():
    assert derive_voice(_brief()).id == BUILTIN.id


def test_the_accepted_customer_context_outranks_nothing_but_is_used_when_present():
    voice = derive_voice(
        _brief(
            name="Astrid Rincón",
            identity="Close, warm, first person, never salesy.",
            voice_basis="customer_context",
        )
    )

    assert voice.basis == "customer_context"
    assert "Close, warm, first person, never salesy." in voice.guidance


def test_a_tenant_is_not_told_to_write_about_services_it_does_not_offer():
    voice = derive_voice(
        _brief(name="Astrid Rincón", services=["color", "corte"], voice_basis="site_copy")
    )

    assert "This is the work the site actually does" in voice.guidance
    assert "the wrong piece, not a stretch" in voice.guidance


# -- shape ------------------------------------------------------------------


def test_no_commission_means_no_default_how_to():
    block = _shape_block(None)

    assert "Do not default to a numbered how-to" in block


def test_the_shape_comes_from_the_plan_and_not_from_the_brief_format():
    plan = Plan(
        shape="explainer",
        thesis="Award-season skincare is a set of named routines, not one protocol.",
        reader_value="The reader can tell which routine is worth copying.",
        sections=["What the artists actually named", "What the sources do not claim"],
    )
    block = _shape_block(plan)

    assert "This is an explainer" in block
    assert plan.thesis in block
    assert "What the artists actually named" in block
    # The how-to instruction must not appear for a piece that is not a how-to.
    assert "Teach each step" not in block


def test_a_how_to_only_gets_the_how_to_instruction_when_it_is_commissioned_as_one():
    plan = Plan(shape="how_to", thesis="Three passes, not five.")
    block = _shape_block(plan)

    assert "This is a how-to" in block
    # The old prompt demanded these literal labels, which is what produced a
    # page full of "Gesture:" and "Check:" lines.
    assert "Gesture:" not in block
    assert "as prose" in block


def test_the_written_prompt_carries_the_commissioned_thesis():
    plan = Plan(shape="piece", thesis="The studio's own colour work is the story.")
    prompt = _write_prompt(
        brief=_brief(),
        locale="es",
        coverage=Coverage(),
        previous=None,
        issues=[],
        sources=[],
        plan=plan,
    )

    assert "The studio's own colour work is the story." in prompt
    assert "Do not summarise the steps" not in prompt


def test_the_review_judges_against_the_commission():
    plan = Plan(shape="piece", thesis="A claim worth repeating.", sections=["Opening"])
    artifact = Artifact(locale="es", title="Un título", body_markdown="## Algo\n\nTexto.")
    prompt = _review_prompt(_brief(), artifact, "es", plan)

    assert "Commissioned thesis: A claim worth repeating." in prompt
    assert "commissioned sections" in prompt.lower()


# -- refusing ---------------------------------------------------------------


def test_the_commission_accepts_only_the_four_shapes_it_can_write():
    """A shape name that is not in the contract must not crash the desk.

    The writer and the model layer ship together, so a missing import shows up
    only when a real commission runs — after the money is spent and outside the
    unit tests that check prompt text.
    """
    from editorial.providers.writer import _shape

    for shape in SHAPES:
        assert _shape(shape) == shape
    assert _shape("a_press_release") == "piece"
    assert _shape("") == "piece"


def test_every_refusal_reason_is_named_and_only_one_is_retryable():
    assert Verdict(decision="refuse", reason="evidence_insufficient").retryable
    for reason in REFUSAL_REASONS - {"evidence_insufficient"}:
        assert not Verdict(decision="refuse", reason=reason).retryable, reason
    assert not Verdict().refused


def test_the_commission_prompt_lets_the_editor_decline_without_researching():
    prompt = _commission_prompt(_brief(name="Astrid Rincón", services=["color"]), "es")

    assert "out_of_beat" in prompt
    assert "unsupported_by_business" in prompt
    assert "no_thesis" in prompt
    # The studio case, stated as the example that matters: a business cannot
    # publish a piece about work it does not perform.
    assert "does not perform" in prompt
    assert '"decision"' in prompt


def test_the_verdict_prompt_refuses_competent_and_empty():
    artifact = Artifact(locale="es", title="Un título", body_markdown="## Algo\n\nTexto.")
    prompt = _verdict_prompt(_brief(name="Astrid Rincón"), artifact, "es", None)

    assert "That is the normal shape of a piece that should not run." in prompt
    assert "no_distinct_value" in prompt
    # And it must not punish plain prose, or it becomes a taste filter.
    assert "plain and useful is a success" in prompt


# -- the pipeline -----------------------------------------------------------


def test_a_refused_commission_never_researches_and_keeps_its_reason(store, orchestrator):
    class RefusingWriter(WriterOutput):
        def commission(self, *, brief, voice, locale):
            return None, Verdict(
                decision="refuse",
                reason="unsupported_by_business",
                rationale="This studio does not perform clinical treatments.",
            )

    orchestrator.writer = RefusingWriter()
    post = new_post(store, make_brief(evidence={"bundle_path": "", "min_sources": 1}))

    result = orchestrator.run(post.id)

    assert result.state == PostState.HELD
    assert result.refusal["reason"] == "unsupported_by_business"
    assert result.refusal["stage"] == "commission/en"
    assert "clinical treatments" in result.error
    # Nothing was researched: an editorial judgement must not cost a research pass.
    events = [row["type"] for row in store.events(result.id)]
    assert "research.done" not in events
    assert "commission.decided" in events


def test_a_refused_draft_is_retained_so_the_decline_can_be_read(store, orchestrator):
    class RefusingVerdict(WriterOutput):
        def verdict(self, *, brief, voice, locale, artifact, plan=None):
            return Verdict(
                decision="refuse",
                reason="no_distinct_value",
                rationale="Competent and empty: the site adds nothing of its own.",
            )

    orchestrator.writer = RefusingVerdict()
    result = orchestrator.run(new_post(store, make_brief()).id)

    assert result.state == PostState.HELD
    assert result.refusal["reason"] == "no_distinct_value"
    assert result.refusal["stage"] == "verdict/en"
    # The draft exists and is marked held: the owner can see what was declined.
    held = result.artifacts["en"]
    assert held.status == "held"
    assert held.editorial["refusal"]["reason"] == "no_distinct_value"
    assert held.body_markdown


def test_a_refusal_survives_a_reload_because_it_is_the_only_record_of_why(store, orchestrator):
    class RefusingVerdict(WriterOutput):
        def verdict(self, **kwargs):
            return Verdict(
                decision="refuse", reason="no_thesis", rationale="Nothing to repeat."
            )

    orchestrator.writer = RefusingVerdict()
    result = orchestrator.run(new_post(store, make_brief()).id)

    reloaded = store.get_post(result.id)
    assert reloaded is not None
    assert reloaded.refusal["reason"] == "no_thesis"
    assert reloaded.refusal["rationale"] == "Nothing to repeat."


def test_a_requested_page_change_is_not_commissioned_or_refused(store, orchestrator):
    """Only an article is a piece that runs or does not run.

    The owner asked for this edit. There is no publication judgement to make
    about whether it should exist, so the desk must not decline it.
    """
    class NeverAsked(WriterOutput):
        def commission(self, *, brief, voice, locale):
            raise AssertionError("a page update must not be commissioned")

        def verdict(self, **kwargs):
            raise AssertionError("a page update must not face a verdict")

    orchestrator.writer = NeverAsked()
    brief = make_brief(
        format="page_update",
        target={"mode": "update", "external_id": "page-1", "url": "https://demo.example/page"},
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 40,
            "fact_check_rounds": 1,
            "on_unverified": "hold",
        },
    )
    result = orchestrator.run(new_post(store, brief).id)

    assert result.state == PostState.PUBLISHED


def test_an_accepted_commission_and_verdict_publish_normally(store, orchestrator):
    post = new_post(store, make_brief())
    result = orchestrator.run(post.id)

    assert result.state == PostState.PUBLISHED
    assert result.refusal == {}
    events = [row["type"] for row in store.events(result.id)]
    assert "commission.decided" in events
    assert "artifact.verdict" in events
