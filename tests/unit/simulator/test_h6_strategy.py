import random
from decimal import Decimal
from typing import cast

import pytest

from niko_sweeper.domain.board import Board, Cell, CellCoord, all_coords
from niko_sweeper.domain.enums import CellState
from niko_sweeper.simulator import (
    BayesianGreedy,
    H6AwareGreedy,
    H6BeliefSample,
    H6BeliefSampler,
    H6EVCashOut,
    RewardPayoutConfig,
    RoundState,
)

BET = Decimal("100")
PRIOR = (0.5, 0.5)
REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("10"),
    bag_bet_fraction=Decimal("0.02"),
    diamond_multiplier=Decimal("1.18"),
    diamond_probability=0.1,
)


def _hidden_board() -> Board:
    return Board(cells=tuple(Cell(coord=coord, state=CellState.HIDDEN) for coord in all_coords()))


def _sample(mines: frozenset[CellCoord]) -> H6BeliefSample:
    return H6BeliefSample(
        mines=mines,
        mine_count=8,
        first_click=CellCoord(col=3, row=6),
        clear_cells=frozenset(
            {
                CellCoord(col=3, row=6),
                CellCoord(col=3, row=5),
                CellCoord(col=2, row=6),
            }
        ),
    )


class _FixedSampler:
    def __init__(self, samples: tuple[H6BeliefSample, ...]) -> None:
        self.samples = samples

    def sample(
        self,
        _board: Board,
        _rng: random.Random | None = None,
    ) -> tuple[H6BeliefSample, ...]:
        return self.samples


class _FakeState:
    def __init__(
        self,
        board: Board,
        hidden: tuple[CellCoord, ...],
        cash_out_value: Decimal = Decimal("0"),
        reward_config: RewardPayoutConfig = REWARDS,
    ) -> None:
        self._board = board
        self._hidden = hidden
        self.reward_config = reward_config
        self.bet = BET
        self.cash_out_value = cash_out_value

    def to_solver_board(self) -> Board:
        return self._board

    @property
    def hidden_cells(self) -> tuple[CellCoord, ...]:
        return self._hidden

    @property
    def generated(self) -> None:
        raise AssertionError("the policy must not read the generated round")


def test_h6_aware_chooses_cell_with_lowest_sampled_mine_frequency() -> None:
    a = CellCoord(col=0, row=0)
    b = CellCoord(col=1, row=0)
    c = CellCoord(col=2, row=0)
    filler = tuple(coord for coord in all_coords() if coord not in {a, b, c})[:8]
    samples = (
        _sample(frozenset({a, *filler[:7]})),
        _sample(frozenset({a, b, *filler[:6]})),
        _sample(frozenset({a, b, *filler[:6]})),
    )
    policy = H6AwareGreedy(sampler=cast(H6BeliefSampler, _FixedSampler(samples)))
    state = cast(RoundState, _FakeState(_hidden_board(), (a, b, c)))

    chosen = policy.choose(state, PRIOR, random.Random(0))

    assert chosen == c


def test_h6_aware_falls_back_to_bayesian_greedy_when_sampling_is_empty() -> None:
    board = _hidden_board()
    hidden = all_coords()
    policy = H6AwareGreedy(sampler=cast(H6BeliefSampler, _FixedSampler(())))
    state = cast(RoundState, _FakeState(board, hidden))

    chosen = policy.choose(state, PRIOR, random.Random(0))
    expected = BayesianGreedy().choose(state, PRIOR, random.Random(0))

    assert chosen == expected


def test_h6_aware_does_not_read_generated_mines() -> None:
    a = CellCoord(col=0, row=0)
    b = CellCoord(col=1, row=0)
    c = CellCoord(col=2, row=0)
    filler = tuple(coord for coord in all_coords() if coord not in {a, b, c})[:8]
    samples = (
        _sample(frozenset({a, b, *filler[:6]})),
        _sample(frozenset({a, b, *filler[:6]})),
        _sample(frozenset({a, *filler[:7]})),
    )
    policy = H6AwareGreedy(sampler=cast(H6BeliefSampler, _FixedSampler(samples)))
    # The fake state's ``generated`` property raises if it is touched.
    state = cast(RoundState, _FakeState(_hidden_board(), (a, b, c)))

    assert policy.choose(state, PRIOR, random.Random(3)) in {a, b, c}


def test_h6_aware_name_is_explicit() -> None:
    assert H6AwareGreedy().name == "h6_bayesian_greedy"


@pytest.mark.parametrize("mine", [CellCoord(col=0, row=0), CellCoord(col=3, row=6)])
def test_h6_belief_sample_rejects_impossible_counts(mine: CellCoord) -> None:
    with pytest.raises(ValueError, match="mine_count"):
        H6BeliefSample(
            mines=frozenset({mine}),
            mine_count=9,
            first_click=CellCoord(col=3, row=6),
            clear_cells=frozenset(
                {CellCoord(col=3, row=6), CellCoord(col=2, row=6), CellCoord(col=3, row=5)}
            ),
        )


def test_h6_ev_cash_out_falls_back_without_particles() -> None:
    board = _hidden_board()
    state = cast(RoundState, _FakeState(board, all_coords(), cash_out_value=Decimal("10")))
    policy = H6EVCashOut(sampler=cast(H6BeliefSampler, _FixedSampler(())))

    assert isinstance(policy.should_cash_out(state, PRIOR), bool)


def test_h6_ev_cash_out_includes_the_perfect_clear_bonus() -> None:
    a = CellCoord(col=0, row=0)
    filler = tuple(coord for coord in all_coords() if coord != a)[:8]
    samples = (
        _sample(frozenset({a, *filler[:7]})),
        _sample(frozenset(filler)),
    )
    state = cast(RoundState, _FakeState(_hidden_board(), (a,), cash_out_value=Decimal("20")))
    no_bonus_rewards = REWARDS.model_copy(update={"perfect_clear_bonus_bet_fraction": Decimal(0)})
    no_bonus_state = cast(
        RoundState,
        _FakeState(
            _hidden_board(),
            (a,),
            cash_out_value=Decimal("20"),
            reward_config=no_bonus_rewards,
        ),
    )
    sampler = cast(H6BeliefSampler, _FixedSampler(samples))

    with_bonus = H6EVCashOut(sampler=sampler)
    without_bonus = H6EVCashOut(sampler=sampler)

    assert with_bonus.should_cash_out(state, PRIOR) is False
    assert without_bonus.should_cash_out(no_bonus_state, PRIOR) is True


def test_h6_ev_cash_out_does_not_read_generated_mines_and_is_deterministic() -> None:
    a = CellCoord(col=0, row=0)
    filler = tuple(coord for coord in all_coords() if coord != a)[:8]
    samples = (
        _sample(frozenset({a, *filler[:7]})),
        _sample(frozenset(filler)),
    )
    policy = H6EVCashOut(sampler=cast(H6BeliefSampler, _FixedSampler(samples)))
    state = cast(RoundState, _FakeState(_hidden_board(), (a,), cash_out_value=Decimal("20")))

    first = policy.should_cash_out(state, PRIOR)
    second = policy.should_cash_out(state, PRIOR)

    assert first is second
