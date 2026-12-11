"""Configuration, generator output, and simulation result models.

The simulator is deliberately independent of the storage and vision layers: it consumes plain
configs and produces reproducible results that record every assumption that influenced them.
"""

from __future__ import annotations

import math
from decimal import Decimal
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from niko_sweeper.domain.board import CELL_COUNT, CellCoord, all_coords
from niko_sweeper.domain.enums import RewardType
from niko_sweeper.solver.types import RewardModel

_PRIOR_LENGTH = 2
_MINE_COUNTS = frozenset({8, 9})
_MINE_COUNT_WITH_BONUS = 9
_CLEAR_CELL_COUNT = 3
_DIAMOND_MULTIPLIER_MIN = Decimal("1.167")
_DIAMOND_MULTIPLIER_MAX = Decimal("1.20")


class EndReason(StrEnum):
    """How a simulated round finished."""

    BOMB = "bomb"
    CASH_OUT = "cash_out"
    PERFECT_CLEAR = "perfect_clear"


class FirstClickMode(StrEnum):
    """How much of the guaranteed-clear set the first click opens.

    The confirmed rule is that a first click opens all three guaranteed-clear cells, so
    ``CLEAR_SET`` is the default. ``SINGLE`` is retained as an alternative hypothesis. Neither
    mode expands into neighbouring cells: there is no flood fill in any game version.
    """

    SINGLE = "single"
    CLEAR_SET = "clear_set"


class GeneratorHypothesis(StrEnum):
    """Candidate rule for clear-set placement and mine constraints.

    H1 is the legacy random clear set: the first click plus two arbitrary cells. H2 is the
    confirmed current/recorded clear set: the first click plus two orthogonal neighbours. H3
    keeps the legacy weighted clear set; H4 applies the H2 clear set and rejects four-in-a-row
    mine runs; H5 is the legacy hardened rule: H2 plus no four-run and no safe cell with
    three or four adjacent mines. H6 is a statistical refinement of H5: it keeps every H5 hard
    constraint and softly penalises orthogonal three-in-a-row mine windows. H6 is not a
    confirmed rule; H5 remains the legacy hard baseline. H7 keeps the H2 clear set and uniformly
    places mines, rejecting placements where the non-mine cells split into more than one
    4-connected component; it is the connectivity baseline. H8 is the 2026-12-07 era model: it
    keeps the H7 connectivity constraint and softly penalises orthogonal mine-mine edges, which
    disperses mines while still allowing three-adjacent-safe cells and rare four-runs. H8 is a
    statistical model, not a confirmed original algorithm. A much older version could show a
    three-adjacent safe cell; the H5 rule is era-specific.
    """

    H1 = "H1"
    H2 = "H2"
    H3 = "H3"
    H4 = "H4"
    H5 = "H5"
    H6 = "H6"
    H7 = "H7"
    H8 = "H8"


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


def _validate_prior(value: tuple[float, float]) -> tuple[float, float]:
    if len(value) != _PRIOR_LENGTH:
        raise ValueError("mine_prior must contain P(8) and P(9)")
    if any(not (0.0 <= probability <= 1.0) for probability in value):
        raise ValueError("mine_prior entries must be probabilities in [0, 1]")
    if value[0] + value[1] <= 0.0:
        raise ValueError("mine_prior must assign positive total probability")
    return value


class GeneratorConfig(BaseModel):
    """Parameters of the board generator being simulated.

    ``first_click_mode`` is kept here because it is a rule hypothesis, but it never affects
    generation: it only decides how many guaranteed-clear cells the first click opens. The
    confirmed rule opens all three clear cells.

    ``soft_three_run_lambda`` weights the H6 rejection acceptance probability
    ``exp(-lambda * n3)``, where ``n3`` is the number of orthogonal three-in-a-row mine windows.
    It applies only to H6; H1-H5 ignore it. A value of zero makes H6 reproduce H5 exactly.

    ``soft_mine_edge_lambda`` weights the H8 rejection acceptance probability
    ``exp(-lambda * E)``, where ``E`` is the number of unordered orthogonal mine-mine edges. It
    applies only to H8; a value of zero makes H8 reproduce H7 exactly. The default 0.05 is the
    single-lambda refit on the 2026-12-11 mixed 8/9 sample; 0.48 and 0.45 are historical all-8
    fits used with ``mine_prior=(1.0, 0.0)`` for provenance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis: GeneratorHypothesis = GeneratorHypothesis.H5
    mine_prior: tuple[float, float] = (0.5, 0.5)
    first_click_mode: FirstClickMode = FirstClickMode.CLEAR_SET
    corner_weight: float = Field(default=1.5, gt=0.0)
    edge_weight: float = Field(default=1.2, gt=0.0)
    interior_weight: float = Field(default=1.0, gt=0.0)
    soft_three_run_lambda: float = Field(default=1.0, ge=0.0)
    soft_mine_edge_lambda: float = Field(default=0.05, ge=0.0)

    @field_validator("mine_prior")
    @classmethod
    def _check_prior(cls, value: tuple[float, float]) -> tuple[float, float]:
        return _validate_prior(value)

    @field_validator("corner_weight", "edge_weight", "interior_weight")
    @classmethod
    def _check_finite_weight(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("cell weights must be finite")
        return value

    @field_validator("soft_three_run_lambda", "soft_mine_edge_lambda")
    @classmethod
    def _check_finite_lambda(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("soft penalties must be finite")
        return value


class RewardPayoutConfig(BaseModel):
    """Explicit reward and payout model used until stage 4 fits the real one.

    The fixed-plus-bet-fraction split is configurable because Q14 is unresolved. Diamond
    premiums are constrained to the observed 16.7%-20% band.

    The per-bet base and nine-mine bonus are paid on a cash-out or a perfect clear, never on a
    bomb. Their bet fractions may be negative: cashing out early can pay less than the bet.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    era: Literal["legacy", "new"] = "legacy"
    bag_fixed: Decimal = Decimal("0")
    bag_bet_fraction: Decimal = Decimal("0.05")
    diamond_multiplier: Decimal = Decimal("1.18")
    diamond_probability: float = Field(default=0.1, ge=0.0, le=1.0)
    perfect_clear_bonus_fixed: Decimal = Decimal("0")
    perfect_clear_bonus_bet_fraction: Decimal = Decimal("0.5")
    base_fixed: Decimal = Decimal("0")
    base_bet_fraction: Decimal = Decimal("0")
    mine_count_9_bonus_fixed: Decimal = Decimal("0")
    mine_count_9_bonus_bet_fraction: Decimal = Decimal("0")

    @field_validator(
        "bag_fixed",
        "bag_bet_fraction",
        "diamond_multiplier",
        "perfect_clear_bonus_fixed",
        "perfect_clear_bonus_bet_fraction",
        "base_fixed",
        "base_bet_fraction",
        "mine_count_9_bonus_fixed",
        "mine_count_9_bonus_bet_fraction",
        mode="before",
    )
    @classmethod
    def _reject_float_fields(cls, value: object) -> object:
        return _reject_float_money(value)

    @field_validator(
        "bag_fixed",
        "bag_bet_fraction",
        "diamond_multiplier",
        "perfect_clear_bonus_fixed",
        "perfect_clear_bonus_bet_fraction",
        "base_fixed",
        "base_bet_fraction",
        "mine_count_9_bonus_fixed",
        "mine_count_9_bonus_bet_fraction",
    )
    @classmethod
    def _check_finite(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("reward and payout parameters must be finite")
        return value

    @field_validator("bag_fixed", "bag_bet_fraction", "perfect_clear_bonus_fixed")
    @classmethod
    def _check_non_negative(cls, value: Decimal) -> Decimal:
        if value < 0:
            raise ValueError("fixed rewards and bet fractions must be non-negative")
        return value

    @field_validator("perfect_clear_bonus_bet_fraction")
    @classmethod
    def _check_bonus_fraction(cls, value: Decimal) -> Decimal:
        if value < 0:
            raise ValueError("perfect-clear bonus fractions must be non-negative")
        return value

    @field_validator("diamond_multiplier")
    @classmethod
    def _check_diamond_multiplier(cls, value: Decimal) -> Decimal:
        if value <= 0:
            raise ValueError("diamond_multiplier must be positive")
        return value

    @model_validator(mode="after")
    def _check_legacy_diamond_band(self) -> Self:
        if self.era == "legacy" and not (
            _DIAMOND_MULTIPLIER_MIN <= self.diamond_multiplier <= _DIAMOND_MULTIPLIER_MAX
        ):
            raise ValueError(
                f"legacy diamond_multiplier must be in "
                f"[{_DIAMOND_MULTIPLIER_MIN}, {_DIAMOND_MULTIPLIER_MAX}]; "
                "set era='new' for the new-era estimate"
            )
        return self

    def bag_value(self, bet: Decimal) -> Decimal:
        """Return the reward of a money bag, ``bag_fixed + bag_bet_fraction * bet``."""
        return self.bag_fixed + self.bag_bet_fraction * bet

    def diamond_value(self, bet: Decimal) -> Decimal:
        """Return the reward of a diamond, the bag value times the diamond multiplier."""
        return self.bag_value(bet) * self.diamond_multiplier

    def reward_value(self, reward: RewardType, bet: Decimal) -> Decimal:
        """Return the reward of ``reward`` at the given bet."""
        if reward is RewardType.DIAMOND:
            return self.diamond_value(bet)
        return self.bag_value(bet)

    def perfect_clear_bonus(self, bet: Decimal) -> Decimal:
        """Return the extra perfect-clear bonus for the given bet."""
        return self.perfect_clear_bonus_fixed + self.perfect_clear_bonus_bet_fraction * bet

    def base_value(self, bet: Decimal) -> Decimal:
        """Return the per-bet base paid on a cash-out or perfect clear.

        The result may be negative, reflecting that an early cash-out can pay less than the
        bet. It is not paid on a bomb.
        """
        return self.base_fixed + self.base_bet_fraction * bet

    def mine_count_bonus(self, bet: Decimal, mine_count: int) -> Decimal:
        """Return the nine-mine bonus paid on a cash-out or perfect clear.

        A round with any mine count other than nine pays no bonus. Like the base, the bonus
        is not paid on a bomb.
        """
        if mine_count == _MINE_COUNT_WITH_BONUS:
            return self.mine_count_9_bonus_fixed + self.mine_count_9_bonus_bet_fraction * bet
        return Decimal(0)

    def to_reward_model(self, bet: Decimal) -> RewardModel:
        """Build the solver reward model implied by this config and bet."""
        return RewardModel(
            mean_bag=self.bag_value(bet),
            mean_diamond=self.diamond_value(bet),
            diamond_probability=self.diamond_probability,
        )


class GeneratedRound(BaseModel):
    """One generated board with its clear set, mine set, and reward assignment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mines: frozenset[CellCoord]
    clear_cells: frozenset[CellCoord]
    rewards: dict[CellCoord, RewardType]
    mine_count: int
    first_click: CellCoord

    @model_validator(mode="after")
    def _check_generation_invariants(self) -> Self:
        board_coords = frozenset(all_coords())
        if self.mine_count not in _MINE_COUNTS:
            raise ValueError("mine_count must be 8 or 9")
        if len(self.mines) != self.mine_count:
            raise ValueError("mine set size does not match mine_count")
        if not self.mines <= board_coords:
            raise ValueError("mine set contains a coordinate outside the board")
        if len(self.clear_cells) != _CLEAR_CELL_COUNT:
            raise ValueError(f"clear set must contain exactly {_CLEAR_CELL_COUNT} cells")
        if not self.clear_cells <= board_coords:
            raise ValueError("clear set contains a coordinate outside the board")
        if self.first_click not in self.clear_cells:
            raise ValueError("first click must belong to the guaranteed-clear set")
        if not self.clear_cells.isdisjoint(self.mines):
            raise ValueError("guaranteed-clear cells must not contain mines")

        safe_cells = board_coords - self.mines
        if set(self.rewards) != safe_cells:
            raise ValueError("every non-mine cell must carry exactly one reward")
        return self

    @property
    def safe_cell_count(self) -> int:
        """Return the number of non-mine cells."""
        return CELL_COUNT - self.mine_count


class RoundResult(BaseModel):
    """Outcome of one simulated round, including its full money accounting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    end_reason: EndReason
    opened_cells: int = Field(ge=0, le=CELL_COUNT)
    accumulated: Decimal
    payout: Decimal
    net: Decimal
    perfect_clear: bool
    mine_count: int
    first_click: CellCoord
    clicks: int = Field(ge=1)

    @field_validator("accumulated", "payout", "net", mode="before")
    @classmethod
    def _reject_float_money(cls, value: object) -> object:
        return _reject_float_money(value)

    @field_validator("accumulated", "payout", "net")
    @classmethod
    def _check_finite(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("round money values must be finite")
        return value

    @field_validator("accumulated", "payout")
    @classmethod
    def _check_non_negative(cls, value: Decimal) -> Decimal:
        if value < 0:
            raise ValueError("accumulated rewards and payout must be non-negative")
        return value

    @model_validator(mode="after")
    def _check_end_reason_consistency(self) -> Self:
        if self.perfect_clear != (self.end_reason is EndReason.PERFECT_CLEAR):
            raise ValueError("perfect_clear must match the perfect_clear end reason")
        if self.end_reason is EndReason.BOMB and self.payout != 0:
            raise ValueError("a bomb must pay zero")
        return self


class SimulationSummary(BaseModel):
    """Aggregate Monte Carlo statistics for one strategy and configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    games: int = Field(ge=1)
    seed: int
    generator_config: GeneratorConfig
    reward_config: RewardPayoutConfig
    bet: Decimal
    strategy_name: str
    mean_net: Decimal
    median_net: Decimal
    stderr: Decimal
    ci_low: Decimal
    ci_high: Decimal
    mean_payout: Decimal
    mean_opened: float
    bomb_rate: float = Field(ge=0.0, le=1.0)
    cash_out_rate: float = Field(ge=0.0, le=1.0)
    perfect_clear_rate: float = Field(ge=0.0, le=1.0)
    mean_clicks: float
    end_reason_counts: dict[EndReason, int]

    @field_validator(
        "bet", "mean_net", "median_net", "stderr", "ci_low", "ci_high", "mean_payout", mode="before"
    )
    @classmethod
    def _reject_float_money(cls, value: object) -> object:
        return _reject_float_money(value)

    @model_validator(mode="after")
    def _check_counts_and_ci(self) -> Self:
        if sum(self.end_reason_counts.values()) != self.games:
            raise ValueError("end-reason counts must sum to the number of games")
        if not (self.ci_low <= self.mean_net <= self.ci_high):
            raise ValueError("the confidence interval must contain the mean net")
        return self
