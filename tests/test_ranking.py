"""Ranking and award allocation — the part of the system that spends money.

These are pure functions with no I/O, so they are tested exhaustively.
"""

from __future__ import annotations

import pytest

from app.services.ranking import (
    Candidate,
    build_award_plan,
    parse_payment_term_days,
    score_candidates,
)


def make_candidate(
    code: str,
    price: float,
    quantity: float = 100.0,
    lead_time: int = 30,
    terms: str = "Net 30",
    moq: float | None = None,
    performance: float = 0.8,
    confidence: float = 1.0,
) -> Candidate:
    return Candidate(
        thread_id=abs(hash(code)) % 10_000,
        supplier_code=code,
        supplier_name=f"{code} Ltd",
        quote_id=abs(hash(code + "q")) % 10_000,
        price_per_tonne=price,
        quantity_tonnes=quantity,
        lead_time_days=lead_time,
        payment_terms=terms,
        moq_tonnes=moq,
        historical_performance=performance,
        extraction_confidence=confidence,
    )


class TestPaymentTerms:
    @pytest.mark.parametrize(
        ("terms", "expected"),
        [
            ("Net 30", 30),
            ("net45", 45),
            ("NET 60", 60),
            ("Payment within 15 days", 15),
            ("Letter of credit at sight", 45),
            ("Cash against documents", 15),
            ("100% advance", -30),
            ("30% advance, 70% against documents", -9),
            ("", 30),
            (None, 30),
            ("something unparseable", 30),
        ],
    )
    def test_parses_credit_period(self, terms, expected):
        assert parse_payment_term_days(terms) == expected

    def test_advance_payment_scores_below_net_terms(self):
        assert parse_payment_term_days("100% advance") < parse_payment_term_days("Net 30")


class TestScoring:
    def test_cheapest_wins_when_all_else_is_equal(self):
        ranked = score_candidates(
            [make_candidate("A", 2000), make_candidate("B", 1800), make_candidate("C", 1900)],
            requested_quantity=100,
        )
        assert [s.candidate.supplier_code for s in ranked] == ["B", "C", "A"]

    def test_price_is_not_the_only_factor(self):
        """A slightly cheaper supplier with a poor record and slow delivery loses."""
        ranked = score_candidates(
            [
                make_candidate("CHEAP", 1800, lead_time=90, performance=0.4, terms="100% advance"),
                make_candidate("SOLID", 1850, lead_time=20, performance=0.95, terms="Net 60"),
            ],
            requested_quantity=100,
        )
        assert ranked[0].candidate.supplier_code == "SOLID"

    def test_moq_above_requirement_is_disqualified(self):
        ranked = score_candidates(
            [make_candidate("BULK", 1500, moq=500), make_candidate("OK", 1900)],
            requested_quantity=100,
        )
        bulk = next(s for s in ranked if s.candidate.supplier_code == "BULK")
        assert bulk.disqualified
        assert "Minimum order quantity" in bulk.disqualification_reason
        assert ranked[0].candidate.supplier_code == "OK"

    def test_partial_coverage_reduces_score(self):
        full = score_candidates([make_candidate("F", 1800, quantity=100)], 100)[0]
        half = score_candidates([make_candidate("H", 1800, quantity=50)], 100)[0]
        assert half.score < full.score

    def test_low_extraction_confidence_is_penalised(self):
        sure = score_candidates([make_candidate("S", 1800, confidence=1.0)], 100)[0]
        unsure = score_candidates([make_candidate("U", 1800, confidence=0.2)], 100)[0]
        assert unsure.score < sure.score

    def test_ranking_is_deterministic(self):
        candidates = [make_candidate("A", 1900), make_candidate("B", 1850), make_candidate("C", 1875)]
        first = [s.candidate.supplier_code for s in score_candidates(candidates, 100)]
        second = [s.candidate.supplier_code for s in score_candidates(candidates, 100)]
        assert first == second

    def test_empty_input(self):
        assert score_candidates([], 100) == []


class TestAwardPlan:
    def test_single_supplier_covers_everything(self):
        plan = build_award_plan(
            [make_candidate("A", 1800, quantity=100), make_candidate("B", 1900, quantity=100)], 100
        )
        assert len(plan.allocations) == 1
        assert plan.allocations[0].supplier_code == "A"
        assert plan.allocations[0].quantity_tonnes == 100
        assert plan.is_fully_covered
        assert not plan.is_split

    def test_splits_across_suppliers_when_nobody_covers_alone(self):
        plan = build_award_plan(
            [
                make_candidate("A", 1800, quantity=60),
                make_candidate("B", 1850, quantity=50),
                make_candidate("C", 1900, quantity=40),
            ],
            requested_quantity=100,
        )
        assert plan.is_split
        assert plan.covered_quantity == pytest.approx(100)
        assert plan.is_fully_covered
        assert [a.supplier_code for a in plan.allocations] == ["A", "B"]
        assert plan.allocations[1].quantity_tonnes == pytest.approx(40)

    def test_split_disabled_takes_the_best_partial_and_flags_it(self):
        plan = build_award_plan(
            [make_candidate("A", 1800, quantity=60), make_candidate("B", 1850, quantity=50)],
            requested_quantity=100,
            allow_split=False,
        )
        assert len(plan.allocations) == 1
        assert not plan.is_fully_covered
        assert plan.shortfall == pytest.approx(40)
        assert any("Split award disabled" in note for note in plan.notes)

    def test_shortfall_is_reported_when_market_cannot_cover(self):
        plan = build_award_plan([make_candidate("A", 1800, quantity=30)], requested_quantity=100)
        assert plan.shortfall == pytest.approx(70)
        assert not plan.is_fully_covered
        assert any("Shortfall" in note for note in plan.notes)

    def test_supplier_skipped_when_remaining_quantity_is_below_its_moq(self):
        """B can supply 50t but will not accept an order below 45t."""
        plan = build_award_plan(
            [
                make_candidate("A", 1800, quantity=80),
                make_candidate("B", 1850, quantity=50, moq=45),
                make_candidate("C", 1900, quantity=50, moq=5),
            ],
            requested_quantity=100,
        )
        awarded = {a.supplier_code: a.quantity_tonnes for a in plan.allocations}
        assert awarded["A"] == pytest.approx(80)
        assert "B" not in awarded  # only 20t left, below B's 45t minimum
        assert awarded["C"] == pytest.approx(20)

    def test_no_eligible_candidates_yields_no_award(self):
        plan = build_award_plan([make_candidate("BULK", 1500, moq=900)], requested_quantity=100)
        assert not plan.has_award
        assert plan.shortfall == pytest.approx(100)
