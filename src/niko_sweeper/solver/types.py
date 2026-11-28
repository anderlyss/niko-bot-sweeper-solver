"""Pydantic request, result, and configuration models for the solver."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from niko_sweeper.domain.board import Board, CellCoord

_PRIOR_LENGTH = 2
_MINE_COUNTS = frozenset({8, 9})


def _reject_float_money(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a Decimal or a decimal string, never a float")
    return value


class RewardModel(BaseModel):
    """Mean reward per safe cell, given a bag/diamond mixture.

    ``diamond_probability`` is a probability, so a float is appropriate there. All money
    arithmetic converts it through :class:`~decimal.Decimal` first; no float ever reaches a
    monetary value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mean_bag: Decimal
    mean_diamond: Decimal
    diamond_probability: float = Field(ge=0.0, le=1.0)

    @field_validator("mean_bag", "mean_diamond", mode="before")
    @classmethod
    def _validate_money(cls, value: object) -> object:
        return _reject_float_money(value)

    @field_validator("mean_bag", "mean_diamond")
    @classmethod
    def _validate_finite_non_negative(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("reward means must be finite")
        if value < 0:
            raise ValueError("reward means must be non-negative")
        return value

    @property
    def mean_safe_reward(self) -> Decimal:
        """Return the mixture mean ``(1-p)*bag + p*diamond`` as a Decimal."""
        diamond_probability = Decimal(str(self.diamond_probability))
        bag_probability = Decimal(1) - diamond_probability
        return bag_probability * self.mean_bag + diamond_probability * self.mean_diamond


class MonteCarloConfig(BaseModel):
    """Bounds and seed for the approximate fallback."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_exact_nodes: int = Field(default=200_000, ge=1)
    max_sample_nodes: int = Field(default=10_000, ge=1)
    samples: int = Field(default=20_000, ge=1)
    seed: int = 0


class SolveRequest(BaseModel):
    """Input for :func:`niko_sweeper.solver.solve.solve`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    board: Board
    mine_count: int | None = None
    mine_prior: tuple[float, float] = (0.5, 0.5)
    reward_model: RewardModel | None = None
    monte_carlo: MonteCarloConfig | None = Field(default_factory=MonteCarloConfig)

    @field_validator("mine_count")
    @classmethod
    def _validate_mine_count(cls, value: int | None) -> int | None:
        if value is not None and value not in _MINE_COUNTS:
            raise ValueError("mine_count must be 8 or 9 when present")
        return value

    @field_validator("mine_prior")
    @classmethod
    def _validate_prior(cls, value: tuple[float, float]) -> tuple[float, float]:
        if len(value) != _PRIOR_LENGTH:
            raise ValueError("mine_prior must contain P(8) and P(9)")
        if any(not (0.0 <= probability <= 1.0) for probability in value):
            raise ValueError("mine_prior entries must be probabilities in [0, 1]")
        if value[0] + value[1] <= 0.0:
            raise ValueError("mine_prior must assign positive total probability")
        return value


class SolveResult(BaseModel):
    """Exact or approximate solution for one board."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    safe_cells: list[CellCoord]
    mine_cells: list[CellCoord]
    probabilities: dict[CellCoord, float]
    expected_rewards: dict[CellCoord, Decimal]
    best_click: CellCoord | None
    best_click_survival: float | None
    solution_count: int = Field(
        description=(
            "Exact: total consistent mine assignments across feasible totals. "
            "Monte Carlo: number of accepted samples."
        )
    )
    mine_count_used: int | None
    feasible_mine_counts: tuple[int, ...]
    method: Literal["exact", "monte_carlo"]
    seed: int | None = None
    iterations: int = 0
    elapsed_ms: float

    @model_validator(mode="after")
    def _check_probability_ranges(self) -> Self:
        if any(not (0.0 <= probability <= 1.0) for probability in self.probabilities.values()):
            raise ValueError("probabilities must be in [0, 1]")
        return self
