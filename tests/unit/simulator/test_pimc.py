import random
from collections.abc import Mapping
from decimal import Decimal
from typing import cast

from niko_sweeper.domain.board import Board, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator import (
    CashOut,
    Click,
    CornerFirst,
    EndReason,
    FirstClickMode,
    GeneratedRound,
    GeneratorConfig,
    GeneratorHypothesis,
    H6MCMCSample,
    H6MCMCSampler,
    PIMCPolicy,
    RewardPayoutConfig,
    RoundState,
    Strategy,
    simulate_round,
)

BET = Decimal("100")
PRIOR = (0.5, 0.5)
MINES = frozenset(
    {
        CellCoord(col=0, row=4),
        CellCoord(col=1, row=4),
        CellCoord(col=2, row=4),
        CellCoord(col=3, row=4),
        CellCoord(col=0, row=5),
        CellCoord(col=1, row=5),
        CellCoord(col=2, row=5),
        CellCoord(col=3, row=5),
    }
)
CLEAR = frozenset(
    {
        CellCoord(col=0, row=0),
        CellCoord(col=1, row=0),
        CellCoord(col=0, row=1),
    }
)
FIRST_CLICK = CellCoord(col=0, row=0)

CASH_DOMINANT_REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("0"),
    bag_bet_fraction=Decimal("0"),
    diamond_probability=0.0,
    perfect_clear_bonus_fixed=Decimal("0"),
    perfect_clear_bonus_bet_fraction=Decimal("0"),
    base_fixed=Decimal("1000000"),
)
PERFECT_DOMINANT_REWARDS = RewardPayoutConfig(
    bag_fixed=Decimal("1"),
    bag_bet_fraction=Decimal("0"),
    diamond_probability=0.0,
    perfect_clear_bonus_fixed=Decimal("10000"),
    perfect_clear_bonus_bet_fraction=Decimal("0"),
)


def _round(rewards: RewardPayoutConfig) -> RoundState:
    safe = set(all_coords()) - MINES
    generated = GeneratedRound(
        mines=MINES,
        clear_cells=CLEAR,
        rewards=dict.fromkeys(sorted(safe, key=lambda cell: cell.index), RewardType.MONEY_BAG),
        mine_count=len(MINES),
        first_click=FIRST_CLICK,
    )
    return RoundState(generated, rewards, BET, FirstClickMode.CLEAR_SET)


def _sample() -> H6MCMCSample:
    return H6MCMCSample(mines=MINES, mine_count=len(MINES))


class _FixedSampler:
    def __init__(self, samples: tuple[H6MCMCSample, ...]) -> None:
        self.samples = samples

    def sample(
        self,
        _board: Board,
        _rng: random.Random | None = None,
    ) -> tuple[H6MCMCSample, ...]:
        return self.samples


class _NoGeneratedState:
    """A state proxy whose ``generated`` property raises if a policy touches it."""

    def __init__(self, real: RoundState) -> None:
        self._real = real

    @property
    def hidden_cells(self) -> tuple[CellCoord, ...]:
        return self._real.hidden_cells

    @property
    def cash_out_value(self) -> Decimal:
        return self._real.cash_out_value

    @property
    def bet(self) -> Decimal:
        return self._real.bet

    @property
    def reward_config(self) -> RewardPayoutConfig:
        return self._real.reward_config

    def to_solver_board(self) -> Board:
        return self._real.to_solver_board()

    def clone_with_world(
        self,
        mines: frozenset[CellCoord],
        hidden_rewards: Mapping[CellCoord, RewardType] | None = None,
        *,
        rng: random.Random | None = None,
    ) -> RoundState:
        return self._real.clone_with_world(mines, hidden_rewards, rng=rng)

    @property
    def generated(self) -> None:
        raise AssertionError("PIMC must not read the generated true mine set")


def test_pimc_cashes_out_when_the_bank_dominates_every_click() -> None:
    state = _round(CASH_DOMINANT_REWARDS)
    opened = state.opened_cells
    accumulated = state.accumulated
    sampler = _FixedSampler(tuple(_sample() for _ in range(8)))
    policy = PIMCPolicy(
        worlds=8,
        actions=4,
        max_rollout_steps=8,
        seed=3,
        sampler=sampler,
    )

    assert policy.should_cash_out(state, PRIOR) is True
    assert isinstance(policy.decide(state, random.Random(0)).move, CashOut)
    assert state.opened_cells == opened
    assert state.accumulated == accumulated


def test_pimc_clicks_a_safe_perfect_clear_when_it_dominates_cash() -> None:
    state = _round(PERFECT_DOMINANT_REWARDS)
    target = CellCoord(col=3, row=3)
    for coord in all_coords():
        if coord in MINES or coord == target:
            continue
        if coord in state.hidden_cells:
            state.reveal(coord)
    assert target in state.hidden_cells
    assert not state.is_over

    sampler = _FixedSampler((_sample(),))
    policy = PIMCPolicy(
        worlds=1,
        actions=1,
        max_rollout_steps=4,
        seed=1,
        sampler=sampler,
    )

    assert policy.should_cash_out(state, PRIOR) is False
    assert policy.choose(state, PRIOR, random.Random(0)) == target


def test_pimc_never_reads_generated_true_mines() -> None:
    real = _round(CASH_DOMINANT_REWARDS)
    proxy = _NoGeneratedState(real)
    sampler = _FixedSampler((_sample(), _sample()))
    policy = PIMCPolicy(
        worlds=2,
        actions=2,
        max_rollout_steps=4,
        seed=2,
        sampler=sampler,
    )

    cash_out = policy.should_cash_out(cast(RoundState, proxy), PRIOR)
    chosen = policy.choose(cast(RoundState, proxy), PRIOR, random.Random(0))

    assert isinstance(cash_out, bool)
    assert chosen in real.hidden_cells


def test_pimc_is_deterministic_with_a_fixed_seed() -> None:
    state = _round(PERFECT_DOMINANT_REWARDS)
    sampler = _FixedSampler(tuple(_sample() for _ in range(4)))
    first = PIMCPolicy(worlds=4, actions=3, max_rollout_steps=6, seed=11, sampler=sampler)
    second = PIMCPolicy(worlds=4, actions=3, max_rollout_steps=6, seed=11, sampler=sampler)

    first_cash = first.should_cash_out(state, PRIOR)
    second_cash = second.should_cash_out(state, PRIOR)
    first_click = first.choose(state, PRIOR, random.Random(99))
    second_click = second.choose(state, PRIOR, random.Random(99))

    assert first_cash is second_cash
    assert first_click == second_click


def test_pimc_simulates_rounds_without_exploding() -> None:
    config = GeneratorConfig(hypothesis=GeneratorHypothesis.H6, mine_prior=PRIOR)
    rewards = RewardPayoutConfig(
        bag_fixed=Decimal("10"),
        bag_bet_fraction=Decimal("0.02"),
        diamond_probability=0.1,
    )
    policy = PIMCPolicy(
        worlds=2,
        actions=2,
        max_rollout_steps=6,
        mine_prior=PRIOR,
        seed=4,
        sampler=H6MCMCSampler(sample_count=2, burn_in=2, mine_prior=PRIOR),
    )
    strategy = Strategy(
        first_click=CornerFirst(),
        continuation=policy,
        cash_out=policy,
        mine_prior=PRIOR,
    )

    for game in range(2):
        result = simulate_round(config, strategy, rewards, BET, random.Random(game))
        assert result.clicks >= 1
        assert result.end_reason in set(EndReason)
        assert result.payout >= 0


def test_pimc_decision_is_a_click_or_cash_out() -> None:
    state = _round(PERFECT_DOMINANT_REWARDS)
    sampler = _FixedSampler(tuple(_sample() for _ in range(2)))
    policy = PIMCPolicy(worlds=2, actions=2, max_rollout_steps=4, seed=5, sampler=sampler)

    decision = policy.decide(state, random.Random(0))

    assert isinstance(decision.move, Click | CashOut)
