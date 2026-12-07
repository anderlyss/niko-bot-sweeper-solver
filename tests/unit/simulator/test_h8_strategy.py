import random
from decimal import Decimal
from typing import cast

import pytest

from niko_sweeper.analytics.new_era import NEW_ERA_ALL8_REWARD_CONFIG
from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator import (
    EndReason,
    GeneratorConfig,
    GeneratorHypothesis,
    H8MCMCSampler,
    RoundState,
    generate_round,
)
from niko_sweeper.simulator.strategy import H6AwareGreedy, H6EVAction, H6EVCashOut

BET = Decimal("25000")
PRIOR = (1.0, 0.0)


def _hidden_board() -> Board:
    return Board(cells=tuple(Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()))


class _FakeState:
    """Minimal state whose ``generated`` property fails if a policy reads the true world."""

    def __init__(self, cash_out_value: Decimal = Decimal("0")) -> None:
        self.reward_config = NEW_ERA_ALL8_REWARD_CONFIG
        self.bet = BET
        self.cash_out_value = cash_out_value
        self.is_over = False
        self.end_reason = None

    def to_solver_board(self) -> Board:
        return _hidden_board()

    @property
    def hidden_cells(self) -> tuple[CellCoord, ...]:
        return all_coords()

    @property
    def generated(self) -> None:
        raise AssertionError("the H8-aware policy must not read the generated round")


def _sampler() -> H8MCMCSampler:
    return H8MCMCSampler(sample_count=20, burn_in=20, chains=2, seed=4)


def test_h8_aware_greedy_smoke_and_no_leak() -> None:
    policy = H6AwareGreedy(sampler=_sampler())
    state = cast(RoundState, _FakeState())

    chosen = policy.choose(state, PRIOR, random.Random(0))

    assert chosen in all_coords()


def test_h8_ev_action_smoke_and_no_leak() -> None:
    policy = H6EVAction(sampler=_sampler(), seed=1)
    state = cast(RoundState, _FakeState())

    chosen = policy.choose(state, PRIOR, random.Random(0))
    cashes_out = policy.should_cash_out(state, PRIOR)

    assert chosen in all_coords()
    assert isinstance(cashes_out, bool)


def test_h8_aware_perfect_clear_path() -> None:
    generated = generate_round(
        GeneratorConfig(hypothesis=GeneratorHypothesis.H8, mine_prior=PRIOR),
        CellCoord(col=3, row=3),
        random.Random(5),
        diamond_probability=0.0175,
    )
    state = RoundState(generated, NEW_ERA_ALL8_REWARD_CONFIG, BET)
    safe_hidden = [coord for coord in state.hidden_cells if coord not in generated.mines]
    for coord in safe_hidden[:-1]:
        state.reveal(coord)

    last_safe = safe_hidden[-1]
    policy = H6AwareGreedy(sampler=H8MCMCSampler(sample_count=50, burn_in=100, chains=2, seed=1))
    chosen = policy.choose(state, PRIOR, random.Random(0))

    assert chosen == last_safe
    state.reveal(chosen)
    assert state.end_reason is EndReason.PERFECT_CLEAR
    assert state.perfect_clear


def test_h8_aware_cash_out_path() -> None:
    policy = H6EVCashOut(sampler=_sampler())
    state = cast(RoundState, _FakeState(cash_out_value=Decimal("1000000")))

    assert policy.should_cash_out(state, PRIOR) is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sample_count": 0}, "sample_count"),
        ({"burn_in": -1}, "burn_in"),
        ({"chains": 0}, "chains"),
        ({"soft_mine_edge_lambda": -0.1}, "non-negative"),
    ],
)
def test_invalid_h8_sampler_configuration_is_rejected(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        H8MCMCSampler(**kwargs)  # type: ignore[arg-type]
