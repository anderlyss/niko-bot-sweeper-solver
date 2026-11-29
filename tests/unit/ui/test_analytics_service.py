from decimal import Decimal

import pytest

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason
from niko_sweeper.domain.enums import GameOutcome
from niko_sweeper.domain.game import MIN_BET
from niko_sweeper.simulator.types import GeneratorHypothesis
from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsService,
    resolve_modal_bet,
)
from niko_sweeper.ui.app_context import AppContext

pytestmark = pytest.mark.ui


def test_service_resolves_bet_and_builds_full_snapshot(analytics_context: AppContext) -> None:
    service = AnalyticsService(analytics_context)

    snapshot = service.run(
        AnalyticsRequest(games_per_hour=12, simulations=10, seed=7),
    )

    assert snapshot.games == 16
    assert snapshot.payout_known == 16
    assert snapshot.bet == Decimal("1000")
    assert snapshot.games_per_hour == 12
    assert snapshot.seed == 7
    assert snapshot.simulations == 10
    assert snapshot.end_reason_counts[GameEndReason.BOMB] == 8
    assert snapshot.end_reason_counts[GameEndReason.CASH_OUT] == 6
    assert snapshot.end_reason_counts[GameEndReason.PERFECT_CLEAR] == 2

    assert snapshot.payout_fit.n_obs == 8
    assert snapshot.payout_fit.candidates
    assert snapshot.reward_fit.config is not None
    assert snapshot.reward_fit.n_obs == 8
    assert snapshot.reward_fit.r_squared is not None

    assert snapshot.generator_fit is not None
    assert snapshot.generator_fit.best_hypothesis is not None
    assert snapshot.generator_fit.selected_hypothesis is GeneratorHypothesis.H6
    assert len(snapshot.generator_fit.candidates) == 6
    assert "H5 remains the hard baseline" in snapshot.generator_fit.selection_reason

    assert snapshot.observed is not None
    assert snapshot.observed.games == 16
    assert snapshot.observed.end_reason_counts[GameEndReason.BOMB] == 8
    assert len(snapshot.observed_nets) == 16

    assert len(snapshot.simulated) == 3
    for simulation in snapshot.simulated:
        assert simulation.summary.games == 10
        assert simulation.summary.seed == 7
        assert simulation.net_per_hour == simulation.summary.mean_net * 12
    assert snapshot.warnings


def test_service_handles_missing_database(app_context: AppContext) -> None:
    snapshot = AnalyticsService(app_context).run(
        AnalyticsRequest(simulations=10, generator_simulations=10),
    )

    assert snapshot.games == 0
    assert snapshot.payout_known == 0
    assert snapshot.bet == MIN_BET
    assert snapshot.observed is None
    assert snapshot.generator_fit is None
    assert snapshot.simulated == ()
    assert snapshot.observed_nets == ()
    assert snapshot.reward_fit.config is None
    assert any("No database" in warning for warning in snapshot.warnings)


def test_service_handles_games_without_payouts(
    app_context: AppContext,
    game_factory,
) -> None:
    app_context.init_db()
    with app_context.repository() as repository:
        repository.add_game(
            game_factory(
                payout=None,
                outcome=GameOutcome.UNKNOWN,
                confidence=0.5,
            )
        )

    snapshot = AnalyticsService(app_context).run(
        AnalyticsRequest(simulations=10, generator_simulations=10),
    )

    assert snapshot.games == 1
    assert snapshot.payout_known == 0
    assert snapshot.observed is None
    assert snapshot.reward_fit.config is None
    assert snapshot.simulated == ()
    assert any("payout-known" in warning for warning in snapshot.warnings)


def test_resolve_modal_bet_uses_median_for_tied_modes(game_factory) -> None:
    games = [
        game_factory(bet=Decimal("100"), outcome=GameOutcome.WIN, payout=Decimal("150")),
        game_factory(bet=Decimal("100"), outcome=GameOutcome.WIN, payout=Decimal("150")),
        game_factory(bet=Decimal("200"), outcome=GameOutcome.WIN, payout=Decimal("250")),
        game_factory(bet=Decimal("200"), outcome=GameOutcome.WIN, payout=Decimal("250")),
    ]

    assert resolve_modal_bet(FeatureDataset.from_games(games)) == Decimal("150")
