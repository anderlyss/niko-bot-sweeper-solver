import random
from decimal import Decimal
from uuid import uuid4

import pytest

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason, GameFeatures
from niko_sweeper.analytics.payout import (
    PayoutCandidate,
    fit_payout_models,
    parse_payout_text,
    predict_payout,
)
from niko_sweeper.domain.board import CELL_COUNT
from niko_sweeper.domain.enums import GameOutcome
from niko_sweeper.simulator import RewardPayoutConfig


def make_features(  # noqa: PLR0913
    *,
    bet: float,
    payout: float | None,
    mine_count: int | None,
    perfect_clear: bool,
    opened_safe: int,
    diamonds: int,
    payout_known: bool | None = None,
) -> GameFeatures:
    total_safe = None if mine_count is None else CELL_COUNT - mine_count
    if perfect_clear:
        if total_safe is None or opened_safe != total_safe:
            raise AssertionError("a perfect clear requires a full known-safe board")
    elif total_safe is None:
        if opened_safe > CELL_COUNT - 9 - 1:
            raise AssertionError("non-perfect rows must leave a safe cell under 8 or 9 mines")
    elif opened_safe >= total_safe:
        raise AssertionError("a non-perfect row must leave at least one safe cell")
    if not 0 <= diamonds <= opened_safe:
        raise AssertionError("diamonds must be within opened_safe")

    bags = opened_safe - diamonds
    payout_decimal = None if payout is None else Decimal(str(payout))
    net = None if payout_decimal is None else payout_decimal - Decimal(str(bet))
    return GameFeatures(
        game_id=uuid4(),
        bet=Decimal(str(bet)),
        payout=payout_decimal,
        net=net,
        outcome=GameOutcome.WIN,
        end_reason=(GameEndReason.PERFECT_CLEAR if perfect_clear else GameEndReason.CASH_OUT),
        perfect_clear=perfect_clear,
        mine_count=mine_count,
        opened_safe=opened_safe,
        post_loss_safe=0,
        bombs=0,
        bags=bags,
        diamonds=diamonds,
        payout_known=payout is not None if payout_known is None else payout_known,
    )


def make_bomb_features() -> GameFeatures:
    return GameFeatures(
        game_id=uuid4(),
        bet=Decimal("100"),
        payout=Decimal("0"),
        net=Decimal("-100"),
        outcome=GameOutcome.LOSS,
        end_reason=GameEndReason.BOMB,
        perfect_clear=False,
        mine_count=8,
        opened_safe=4,
        post_loss_safe=0,
        bombs=8,
        bags=3,
        diamonds=1,
        payout_known=True,
    )


@pytest.mark.parametrize(
    ("raw", "bet", "payout", "confidence", "currency"),
    [
        ("Bet: 1,000 coins | Won: 1,200 coins", "1000", "1200", 1.0, "coins"),
        ("wager 12,50 €", "12.50", None, 0.5, "€"),
        ("payout 1_234.56$", None, "1234.56", 0.5, "$"),
        ("Stake 1.234,56", "1234.56", None, 0.5, None),
        ("profit: 50", None, "50", 0.5, None),
        ("reward = 2 500 coins", None, "2500", 0.5, "coins"),
    ],
)
def test_parse_labeled_payout_variants(
    raw: str,
    bet: str | None,
    payout: str | None,
    confidence: float,
    currency: str | None,
) -> None:
    observation = parse_payout_text(raw)

    assert observation.raw_text == raw
    assert observation.bet == (None if bet is None else Decimal(bet))
    assert observation.payout == (None if payout is None else Decimal(payout))
    assert observation.confidence == confidence
    assert observation.currency == currency


def test_parse_does_not_guess_from_bare_numbers() -> None:
    observation = parse_payout_text("You received 1,234 coins after 100")

    assert observation.raw_text == "You received 1,234 coins after 100"
    assert observation.bet is None
    assert observation.payout is None
    assert observation.confidence == 0.0


def test_parse_keeps_first_labeled_value() -> None:
    observation = parse_payout_text("bet 100 won 250, previous bet 50")

    assert observation.bet == Decimal("100")
    assert observation.payout == Decimal("250")


def test_parse_trims_currency_from_number_token() -> None:
    observation = parse_payout_text("Bet: $100 Won: $250")

    assert observation.bet == Decimal("100")
    assert observation.payout == Decimal("250")


def test_parse_missing_label_on_one_side_lowers_confidence() -> None:
    observation = parse_payout_text("won 700 coins")

    assert observation.bet is None
    assert observation.payout == Decimal("700")
    assert observation.confidence == 0.5


def _independent_rows(count: int) -> list[GameFeatures]:
    rng = random.Random(42)
    rows: list[GameFeatures] = []
    for index in range(count):
        bet = rng.uniform(100.0, 1000.0)
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        payout = 7.0 + 0.05 * bet + 3.0 * bags + 3.54 * diamonds + 11.0 * perfect_clear
        rows.append(
            make_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )
    return rows


def _mixed_mine_rows() -> list[GameFeatures]:
    rng = random.Random(31)
    rows: list[GameFeatures] = []
    for index in range(45):
        bet = rng.uniform(100.0, 1000.0)
        mine_count = None if index % 3 == 0 else (8 if index % 2 == 0 else 9)
        if mine_count is None:
            perfect_clear = False
            opened_safe = rng.randint(0, CELL_COUNT - 9 - 1)
        else:
            total_safe = CELL_COUNT - mine_count
            perfect_clear = index % 5 == 0
            opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        mine_effect = 2.0 if mine_count == 9 else 0.0
        payout = (
            7.0 + 0.05 * bet + 3.0 * bags + 3.54 * diamonds + 11.0 * perfect_clear + mine_effect
        )
        rows.append(
            make_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )
    return rows


def test_recovers_base_model_coefficients_and_premium() -> None:
    report = fit_payout_models(FeatureDataset(games=tuple(_independent_rows(80))))

    base = next(candidate for candidate in report.candidates if candidate.name == "base")
    assert base.intercept == pytest.approx(7.0, abs=1e-6)
    assert base.coefficients["bet"] == pytest.approx(0.05, abs=1e-8)
    assert base.coefficients["bags"] == pytest.approx(3.0, abs=1e-6)
    assert base.coefficients["diamonds"] == pytest.approx(3.54, abs=1e-6)
    assert base.coefficients["perfect_clear"] == pytest.approx(11.0, abs=1e-6)
    assert base.r_squared == pytest.approx(1.0, abs=1e-9)
    assert base.diamond_premium == pytest.approx(1.18, abs=1e-3)
    assert report.diamond_premium_range_ok is True


def test_base_and_reduced_both_recover_the_diamond_premium() -> None:
    rng = random.Random(5)
    rows: list[GameFeatures] = []
    for index in range(60):
        bet = 100.0 + 37.0 * index
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        payout = 10.0 + 0.1 * bet + 5.0 * opened_safe + 0.9 * diamonds + 20.0 * perfect_clear
        rows.append(
            make_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )

    report = fit_payout_models(FeatureDataset(games=tuple(rows)))
    base = next(candidate for candidate in report.candidates if candidate.name == "base")
    reduced = next(candidate for candidate in report.candidates if candidate.name == "reduced")

    assert base.coefficients["bags"] == pytest.approx(5.0, abs=1e-6)
    assert base.coefficients["diamonds"] == pytest.approx(5.9, abs=1e-6)
    assert base.diamond_premium == pytest.approx(1.18, abs=1e-3)

    assert reduced.coefficients["opened_safe"] == pytest.approx(5.0, abs=1e-6)
    assert reduced.coefficients["diamonds"] == pytest.approx(0.9, abs=1e-6)
    assert reduced.diamond_premium == pytest.approx(1.18, abs=1e-3)


def _reward_config_rows(
    rewards: RewardPayoutConfig,
    count: int,
    seed: int,
) -> list[GameFeatures]:
    rng = random.Random(seed)
    rows: list[GameFeatures] = []
    for index in range(count):
        bet = Decimal(str(round(rng.uniform(100.0, 5000.0), 2)))
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        payout = bags * rewards.bag_value(bet) + diamonds * rewards.diamond_value(bet)
        if perfect_clear:
            payout += rewards.perfect_clear_bonus(bet)
        rows.append(
            make_features(
                bet=float(bet),
                payout=float(payout),
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )
    return rows


def test_reward_interaction_recovers_bet_scaled_rewards() -> None:
    rewards = RewardPayoutConfig(
        bag_fixed=Decimal("5"),
        bag_bet_fraction=Decimal("0.05"),
        diamond_multiplier=Decimal("1.18"),
        perfect_clear_bonus_fixed=Decimal("10"),
        perfect_clear_bonus_bet_fraction=Decimal("0.5"),
    )
    rows = _reward_config_rows(rewards, 120, 71)
    report = fit_payout_models(FeatureDataset(games=tuple(rows)))
    candidate = next(item for item in report.candidates if item.name == "reward_interaction")
    coefficients = candidate.coefficients

    def interaction(left: str, right: str) -> float | None:
        return coefficients.get(f"{left}:{right}", coefficients.get(f"{right}:{left}"))

    assert coefficients["bags"] == pytest.approx(5.0, abs=1e-6)
    assert coefficients["diamonds"] == pytest.approx(5.9, abs=1e-6)
    assert interaction("bet", "bags") == pytest.approx(0.05, abs=1e-8)
    assert interaction("bet", "diamonds") == pytest.approx(0.059, abs=1e-8)
    assert coefficients["perfect_clear"] == pytest.approx(10.0, abs=1e-6)
    assert interaction("bet", "perfect_clear") == pytest.approx(0.5, abs=1e-8)
    assert candidate.diamond_premium == pytest.approx(1.18, abs=1e-6)
    assert candidate.premium_details["fixed"] == pytest.approx(1.18, abs=1e-6)
    assert candidate.premium_details["scaled"] == pytest.approx(1.18, abs=1e-6)
    assert predict_payout(candidate, rows[0]) == pytest.approx(rows[0].payout, abs=Decimal("1e-6"))


def test_payout_fit_excludes_bombs_and_still_recovers_interaction_model() -> None:
    rewards = RewardPayoutConfig(
        bag_fixed=Decimal("5"),
        bag_bet_fraction=Decimal("0.05"),
        diamond_multiplier=Decimal("1.18"),
        perfect_clear_bonus_fixed=Decimal("10"),
        perfect_clear_bonus_bet_fraction=Decimal("0.5"),
    )
    rows = _reward_config_rows(rewards, 120, 71)
    dataset = FeatureDataset(games=(*rows, make_bomb_features(), make_bomb_features()))

    report = fit_payout_models(dataset)
    candidate = next(item for item in report.candidates if item.name == "reward_interaction")

    assert report.n_obs == 120
    assert report.excluded_bomb_rows == 2
    assert report.excluded_missing_payout == 0
    assert any("2 bomb rows" in warning for warning in report.warnings)
    assert candidate.coefficients["bags"] == pytest.approx(5.0, abs=1e-6)
    assert candidate.diamond_premium == pytest.approx(1.18, abs=1e-6)


def test_mine_adjusted_fits_with_both_mine_counts() -> None:
    rng = random.Random(21)
    rows: list[GameFeatures] = []
    for index in range(80):
        bet = rng.uniform(100.0, 1000.0)
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        payout = (
            7.0
            + 0.05 * bet
            + 3.0 * bags
            + 3.54 * diamonds
            + 11.0 * perfect_clear
            + 2.0 * (mine_count - 8)
        )
        rows.append(
            make_features(
                bet=bet,
                payout=payout,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )

    report = fit_payout_models(FeatureDataset(games=tuple(rows)))
    mine_adjusted = next(
        candidate for candidate in report.candidates if candidate.name == "mine_adjusted"
    )

    assert mine_adjusted.n_obs == 80
    assert mine_adjusted.coefficients["bags"] == pytest.approx(3.0, abs=1e-6)
    assert mine_adjusted.coefficients["diamonds"] == pytest.approx(3.54, abs=1e-6)
    assert mine_adjusted.diamond_premium == pytest.approx(1.18, abs=1e-3)
    assert any(name.startswith("C(mine_count)") for name in mine_adjusted.coefficients)


def test_no_candidate_uses_singular_opened_bags_diamonds_combination() -> None:
    report = fit_payout_models(FeatureDataset(games=tuple(_independent_rows(80))))

    assert {candidate.name for candidate in report.candidates} == {
        "base",
        "mine_adjusted",
        "reduced",
        "reward_interaction",
        "per_bet",
    }
    for candidate in report.candidates:
        formula = candidate.formula
        uses_three = "opened_safe" in formula and "bags" in formula and "diamonds" in formula
        assert not uses_three


def test_recovers_diamond_premium_from_per_bet_model() -> None:
    rng = random.Random(7)
    rows: list[GameFeatures] = []
    for index in range(80):
        bet = rng.uniform(100.0, 1000.0)
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        ratio = 0.5 + 2.0 * bags + 2.36 * diamonds + 0.2 * perfect_clear
        rows.append(
            make_features(
                bet=bet,
                payout=bet * ratio,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )

    report = fit_payout_models(FeatureDataset(games=tuple(rows)))

    per_bet = next(candidate for candidate in report.candidates if candidate.name == "per_bet")
    assert per_bet.coefficients["bags"] == pytest.approx(2.0, abs=1e-3)
    assert per_bet.coefficients["diamonds"] == pytest.approx(2.36, abs=1e-3)
    assert per_bet.diamond_premium == pytest.approx(1.18, abs=1e-3)
    assert not any("per_bet" in warning and "outside" in warning for warning in report.warnings)


def test_out_of_range_diamond_premium_warns() -> None:
    rng = random.Random(13)
    rows: list[GameFeatures] = []
    for index in range(80):
        bet = rng.uniform(100.0, 1000.0)
        mine_count = 8 if index % 2 == 0 else 9
        total_safe = CELL_COUNT - mine_count
        perfect_clear = index % 3 == 0
        opened_safe = total_safe if perfect_clear else rng.randint(0, total_safe - 1)
        diamonds = rng.randint(0, opened_safe)
        bags = opened_safe - diamonds
        ratio = 0.5 + 2.0 * bags + 3.0 * diamonds + 0.2 * perfect_clear
        rows.append(
            make_features(
                bet=bet,
                payout=bet * ratio,
                mine_count=mine_count,
                perfect_clear=perfect_clear,
                opened_safe=opened_safe,
                diamonds=diamonds,
            )
        )

    report = fit_payout_models(FeatureDataset(games=tuple(rows)))
    per_bet = next(candidate for candidate in report.candidates if candidate.name == "per_bet")

    assert per_bet.diamond_premium == pytest.approx(1.5, abs=1e-3)
    assert any("per_bet" in warning and "outside" in warning for warning in report.warnings)
    assert report.best_model != "per_bet"


def test_unknown_mine_counts_do_not_remove_rows_from_unrelated_candidates() -> None:
    rows = _mixed_mine_rows()
    report = fit_payout_models(FeatureDataset(games=tuple(rows)))
    by_name = {candidate.name: candidate for candidate in report.candidates}
    known_mine_rows = sum(row.mine_count is not None for row in rows)

    assert by_name["base"].n_obs == len(rows)
    assert by_name["reduced"].n_obs == len(rows)
    assert by_name["per_bet"].n_obs == len(rows)
    assert by_name["mine_adjusted"].n_obs == known_mine_rows
    assert report.n_obs == len(rows)


def test_model_selection_excludes_per_bet_and_unequal_samples() -> None:
    report = fit_payout_models(FeatureDataset(games=tuple(_mixed_mine_rows())))

    assert report.best_model in {"base", "reduced", "mine_adjusted", "reward_interaction"}
    assert report.best_model != "per_bet"
    assert "per_bet" in {candidate.name for candidate in report.candidates}
    assert any("per_bet is reported as a diagnostic" in warning for warning in report.warnings)
    assert any("excluded from model selection" in warning for warning in report.warnings)
    selected = next(
        candidate for candidate in report.candidates if candidate.name == report.best_model
    )
    if selected.diamond_premium is not None:
        in_range = 1.167 <= selected.diamond_premium <= 1.20
        assert report.diamond_premium_range_ok is in_range


def test_missing_payouts_are_excluded_not_zeroed() -> None:
    known = _independent_rows(20)
    missing = [
        make_features(
            bet=100.0,
            payout=None,
            mine_count=8,
            perfect_clear=False,
            opened_safe=3,
            diamonds=1,
            payout_known=False,
        )
        for _ in range(4)
    ]
    report = fit_payout_models(FeatureDataset(games=tuple(known + missing)))

    assert report.n_obs == 20
    assert report.excluded_missing_payout == 4


def test_small_sample_returns_warning_without_crashing() -> None:
    report = fit_payout_models(FeatureDataset(games=tuple(_independent_rows(3))))

    assert report.candidates == []
    assert report.best_model is None
    assert report.n_obs == 3
    assert any("at least 5" in warning for warning in report.warnings)


def test_money_stays_decimal_while_model_fields_are_statistical_floats() -> None:
    dataset = FeatureDataset(games=tuple(_independent_rows(20)))
    report = fit_payout_models(dataset)

    assert isinstance(dataset.games[0].bet, Decimal)
    assert isinstance(dataset.games[0].payout, Decimal)
    assert isinstance(report.candidates[0].coefficients["bet"], float)
    assert isinstance(report.candidates[0].intercept, float)


def test_empty_dataset_is_reported_gracefully() -> None:
    report = fit_payout_models(FeatureDataset())

    assert report.n_obs == 0
    assert report.best_model is None
    assert any("only 0" in warning for warning in report.warnings)


def _candidate(
    *,
    name: str,
    response: str,
    coefficients: dict[str, float],
    intercept: float,
) -> PayoutCandidate:
    return PayoutCandidate(
        name=name,
        formula="test",
        response=response,  # type: ignore[arg-type]
        coefficients=coefficients,
        intercept=intercept,
        r_squared=1.0,
        adj_r_squared=1.0,
        aic=0.0,
        bic=0.0,
        n_obs=10,
        residual_std=0.0,
        p_values={},
    )


def test_predict_payout_for_each_candidate() -> None:
    game = make_features(
        bet=100.0,
        payout=0.0,
        mine_count=9,
        perfect_clear=False,
        opened_safe=4,
        diamonds=1,
    )
    common = {"bet": 0.5, "diamonds": 3.0, "perfect_clear": 10.0}

    base = _candidate(
        name="base",
        response="payout",
        coefficients={**common, "bags": 2.0},
        intercept=5.0,
    )
    mine_adjusted = _candidate(
        name="mine_adjusted",
        response="payout",
        coefficients={**common, "bags": 2.0, "C(mine_count)[T.9]": 7.0},
        intercept=5.0,
    )
    reduced = _candidate(
        name="reduced",
        response="payout",
        coefficients={**common, "opened_safe": 2.0},
        intercept=5.0,
    )
    per_bet = _candidate(
        name="per_bet",
        response="payout_per_bet",
        coefficients={"bags": 2.0, "diamonds": 3.0, "perfect_clear": 10.0},
        intercept=0.0,
    )

    assert predict_payout(base, game) == Decimal("64.0")
    assert predict_payout(mine_adjusted, game) == Decimal("71.0")
    assert predict_payout(reduced, game) == Decimal("66.0")
    assert predict_payout(per_bet, game) == Decimal("900.0")
