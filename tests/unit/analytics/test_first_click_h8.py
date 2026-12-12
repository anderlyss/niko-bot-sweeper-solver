from __future__ import annotations

import inspect
from decimal import Decimal

import pytest

from niko_sweeper.analytics.first_click_h8 import (
    DEFAULT_BET,
    RANKING_RULE,
    FirstClickH8CellResult,
    FirstClickH8Config,
    FirstClickH8StrategyResult,
    FirstClickH8TournamentResult,
    rank_cells,
    result_to_dict,
    result_to_markdown,
    run_first_click_h8_tournament,
    select_finalists,
    split_games,
)
from niko_sweeper.analytics.new_era import (
    NEW_ERA_ALL8_REWARD_CONFIG,
    NEW_ERA_MIXED_REWARD_CONFIG,
)
from niko_sweeper.domain.board import CellCoord
from niko_sweeper.simulator.belief import DEFAULT_H8_EDGE_LAMBDA, DEFAULT_H8_MINE_PRIOR
from niko_sweeper.simulator.types import GeneratorConfig, GeneratorHypothesis


def _mixed_generator() -> GeneratorConfig:
    return GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=DEFAULT_H8_MINE_PRIOR,
        soft_mine_edge_lambda=DEFAULT_H8_EDGE_LAMBDA,
    )


def _all8_generator() -> GeneratorConfig:
    return GeneratorConfig(
        hypothesis=GeneratorHypothesis.H8,
        mine_prior=(1.0, 0.0),
        soft_mine_edge_lambda=0.48,
    )


def _strategy(policy: str, mean_net: str) -> FirstClickH8StrategyResult:
    mean = Decimal(mean_net)
    return FirstClickH8StrategyResult(
        policy=policy,
        games=300,
        mean_net=mean,
        stderr=Decimal(1),
        ci_low=mean - Decimal(1),
        ci_high=mean + Decimal(1),
        net_per_hour=mean * Decimal(20),
        bomb_rate=0.1,
        cash_out_rate=0.4,
        perfect_clear_rate=0.2,
        mean_clicks=10.0,
        mean_seconds=0.01,
    )


def _cell(col: int, row: int, first: str, second: str) -> FirstClickH8CellResult:
    return FirstClickH8CellResult(
        cell=CellCoord(col=col, row=row),
        games_per_strategy=300,
        strategies=(_strategy("a", first), _strategy("b", second)),
    )


def _signature(result: FirstClickH8TournamentResult) -> list[tuple[object, ...]]:
    return [
        (
            cell.cell.col,
            cell.cell.row,
            cell.games_per_strategy,
            tuple(
                (
                    strategy.policy,
                    strategy.games,
                    strategy.mean_net,
                    strategy.ci_low,
                    strategy.ci_high,
                    strategy.bomb_rate,
                    strategy.cash_out_rate,
                    strategy.perfect_clear_rate,
                    strategy.mean_clicks,
                )
                for strategy in cell.strategies
            ),
        )
        for cell in (*result.screening, *result.finalists)
    ]


def test_default_bet_is_thirty_thousand() -> None:
    assert Decimal("30000") == DEFAULT_BET


def test_cli_default_bet_is_thirty_thousand() -> None:
    from niko_sweeper.cli import first_click_h8_tournament  # noqa: PLC0415

    default = inspect.signature(first_click_h8_tournament).parameters["bet"].default
    assert Decimal("30000") == default


def test_cli_defaults_match_the_mixed_era() -> None:
    from niko_sweeper.cli import first_click_h8_tournament  # noqa: PLC0415

    parameters = inspect.signature(first_click_h8_tournament).parameters
    prior = tuple(float(part) for part in str(parameters["mine_prior"].default).split(","))
    assert prior == pytest.approx(DEFAULT_H8_MINE_PRIOR)
    assert parameters["payout_mode"].default == "mixed"
    assert parameters["soft_mine_edge_lambda"].default == DEFAULT_H8_EDGE_LAMBDA
    assert str(parameters["out"].default).endswith("first_click_h8_2026-12-11")


def test_default_config_matches_the_requested_tournament() -> None:
    config = FirstClickH8Config()

    assert config.screening_games_per_cell == 300
    assert config.finalist_games_per_cell == 2_000
    assert config.finalist_count == 6
    assert config.strategies == ("h8_aware_200", "h8_ev_200")
    assert config.games_per_hour == 20
    assert config.soft_mine_edge_lambda == DEFAULT_H8_EDGE_LAMBDA == 0.05


def test_ranking_rule_states_the_combined_and_worst_strategy_means() -> None:
    assert "mean of the two strategies" in RANKING_RULE
    assert "worst-strategy mean" in RANKING_RULE


def test_rank_uses_combined_mean_then_worst_strategy_tiebreak() -> None:
    cells = [
        _cell(0, 0, "100", "90"),
        _cell(1, 0, "200", "-10"),
        _cell(2, 0, "96", "96"),
        _cell(3, 0, "97", "95"),
    ]

    ranked = rank_cells(cells)

    assert [cell.name for cell in ranked] == ["(2,0)", "(3,0)", "(0,0)", "(1,0)"]
    assert [cell.name for cell in select_finalists(cells, 2)] == ["(2,0)", "(3,0)"]


def test_select_finalists_rejects_bad_count() -> None:
    cells = [_cell(0, 0, "1", "1")]

    with pytest.raises(ValueError, match="count"):
        select_finalists(cells, 0)
    with pytest.raises(ValueError, match="count"):
        select_finalists(cells, 2)


@pytest.mark.parametrize(
    ("total", "shards", "expected"),
    [
        (300, 16, None),
        (3, 5, (1, 1, 1, 0, 0)),
        (0, 3, (0, 0, 0)),
        (5, 1, (5,)),
    ],
)
def test_split_games_is_exact(
    total: int,
    shards: int,
    expected: tuple[int, ...] | None,
) -> None:
    parts = split_games(total, shards)

    assert len(parts) == shards
    assert sum(parts) == total
    assert max(parts) - min(parts) <= 1
    if expected is not None:
        assert parts == expected


def test_split_games_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="total"):
        split_games(-1, 2)
    with pytest.raises(ValueError, match="shards"):
        split_games(1, 0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"screening_games_per_cell": 0}, "screening_games_per_cell"),
        ({"finalist_games_per_cell": 0}, "finalist_games_per_cell"),
        ({"finalist_count": 0}, "finalist_count"),
        ({"finalist_count": 29}, "finalist_count"),
        ({"strategies": ("h8_aware_1",)}, "exactly two"),
        ({"strategies": ("h8_aware_1", "h8_aware_1")}, "unique"),
        ({"strategies": ("nope", "h8_ev_1")}, "unsupported variant"),
        ({"workers": 0}, "workers"),
        ({"shards_per_cell": 0}, "shards_per_cell"),
        ({"mcmc_burn_in": -1}, "sampler"),
        ({"thinning": 0}, "sampler"),
        ({"chains": 0}, "sampler"),
        ({"games_per_hour": 0}, "games_per_hour"),
        ({"bootstrap_resamples": 0}, "bootstrap_resamples"),
        ({"soft_mine_edge_lambda": -0.1}, "soft_mine_edge_lambda"),
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        FirstClickH8Config(**kwargs)  # type: ignore[arg-type]


def test_tournament_rejects_non_h8_and_lambda_mismatch() -> None:
    config = FirstClickH8Config(
        screening_games_per_cell=1,
        finalist_games_per_cell=1,
        finalist_count=1,
        strategies=("h8_aware_1", "h8_ev_1"),
        workers=1,
        shards_per_cell=1,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=5,
    )
    h6_generator = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=(1.0, 0.0))

    with pytest.raises(ValueError, match="H8"):
        run_first_click_h8_tournament(
            h6_generator,
            NEW_ERA_ALL8_REWARD_CONFIG,
            Decimal("100"),
            config,
        )

    mismatched = FirstClickH8Config(
        screening_games_per_cell=1,
        finalist_games_per_cell=1,
        finalist_count=1,
        strategies=("h8_aware_1", "h8_ev_1"),
        workers=1,
        shards_per_cell=1,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=5,
        soft_mine_edge_lambda=0.2,
    )
    with pytest.raises(ValueError, match="lambda"):
        run_first_click_h8_tournament(
            _all8_generator(),
            NEW_ERA_ALL8_REWARD_CONFIG,
            Decimal("100"),
            mismatched,
        )


def test_small_mixed_tournament_is_sharded_and_reproducible() -> None:
    config = FirstClickH8Config(
        screening_games_per_cell=2,
        finalist_games_per_cell=2,
        finalist_count=3,
        strategies=("h8_aware_1", "h8_ev_1"),
        seed=11,
        workers=2,
        shards_per_cell=2,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=10,
    )

    first = run_first_click_h8_tournament(
        _mixed_generator(),
        NEW_ERA_MIXED_REWARD_CONFIG,
        DEFAULT_BET,
        config,
    )
    second = run_first_click_h8_tournament(
        _mixed_generator(),
        NEW_ERA_MIXED_REWARD_CONFIG,
        DEFAULT_BET,
        config,
    )

    assert first.bet == DEFAULT_BET
    assert first.mine_prior == DEFAULT_H8_MINE_PRIOR
    assert first.reward_config == NEW_ERA_MIXED_REWARD_CONFIG
    assert len(first.screening) == 28
    assert all(cell.games_per_strategy == 2 for cell in first.screening)
    assert len(first.finalists) == config.finalist_count
    assert all(cell.games_per_strategy == 2 for cell in first.finalists)
    assert [cell.name for cell in first.finalists] == [cell.name for cell in second.finalists]
    assert _signature(first) == _signature(second)

    payload = result_to_dict(first)
    assert payload["ranking_rule"] == RANKING_RULE
    assert payload["bet"] == str(DEFAULT_BET)
    assert payload["mine_prior"] == list(DEFAULT_H8_MINE_PRIOR)  # type: ignore[comparison-overlap]
    assert len(payload["screening"]) == 28  # type: ignore[arg-type]
    assert payload["selected_cells"] == [cell.name for cell in first.finalists]
    assert set(payload["best_cell_by_strategy"]) == set(config.strategies)  # type: ignore[arg-type]
    assert "H8 first-click tournament (new era, mixed 8/9)" in result_to_markdown(first)


def test_all8_historical_configuration_remains_reproducible() -> None:
    config = FirstClickH8Config(
        screening_games_per_cell=1,
        finalist_games_per_cell=1,
        finalist_count=1,
        strategies=("h8_aware_1", "h8_ev_1"),
        seed=5,
        workers=1,
        shards_per_cell=1,
        mcmc_burn_in=1,
        thinning=1,
        chains=1,
        bootstrap_resamples=5,
        soft_mine_edge_lambda=0.48,
    )

    result = run_first_click_h8_tournament(
        _all8_generator(),
        NEW_ERA_ALL8_REWARD_CONFIG,
        DEFAULT_BET,
        config,
    )

    assert result.mine_prior == (1.0, 0.0)
    assert result.reward_config == NEW_ERA_ALL8_REWARD_CONFIG
    assert "H8 first-click tournament (new era, all-8)" in result_to_markdown(result)
