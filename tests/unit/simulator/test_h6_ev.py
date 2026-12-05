from __future__ import annotations

import random
from decimal import Decimal

from niko_sweeper.domain.board import Board, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.simulator import (
    H6EVAction,
    H6MCMCSample,
    ParticleQuality,
    particle_quality,
)
from niko_sweeper.simulator.state import RoundState
from niko_sweeper.simulator.types import (
    FirstClickMode,
    GeneratedRound,
    RewardPayoutConfig,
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


def test_h6_ev_cashes_out_when_bank_dominates() -> None:
    state = _round(CASH_DOMINANT_REWARDS)
    policy = H6EVAction(sampler=_FixedSampler((_sample(),)))

    assert policy.should_cash_out(state, PRIOR) is True


def test_h6_ev_clicks_a_perfect_clear_when_it_dominates() -> None:
    state = _round(PERFECT_DOMINANT_REWARDS)
    target = CellCoord(col=3, row=3)
    for coord in all_coords():
        if coord in MINES or coord == target:
            continue
        if coord in state.hidden_cells:
            state.reveal(coord)
    policy = H6EVAction(sampler=_FixedSampler((_sample(),)))

    assert policy.should_cash_out(state, PRIOR) is False
    assert policy.choose(state, PRIOR, random.Random(0)) == target


def test_particle_quality_counts_unanimous_cells() -> None:
    hidden = tuple(coord for coord in all_coords() if coord not in CLEAR)
    samples = (_sample(), _sample())

    quality = particle_quality(samples, hidden)

    assert isinstance(quality, ParticleQuality)
    assert quality.samples == 2
    assert quality.unique_mine_sets == 1
    assert quality.effective_sample_size == 1.0
    assert quality.always_mine == len(MINES)
    assert quality.always_safe == len(hidden) - len(MINES)
