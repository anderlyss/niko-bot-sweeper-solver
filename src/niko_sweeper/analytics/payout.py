"""Conservative payout-text parsing and ordinary-least-squares payout fitting.

Parsing never guesses a bet or payout from unlabeled numbers: if no label is present the
observation keeps only ``raw_text``. Fitting converts money to ``float`` solely to build the
regression matrix; the returned model fields are statistical coefficients, not money records.
"""

from __future__ import annotations

import math
import re
import warnings as warning_filters
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import statsmodels.formula.api as smf  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field

from niko_sweeper.analytics.features import FeatureDataset, GameEndReason, GameFeatures
from niko_sweeper.domain.game import PayoutObservation

_BET_LABELS = frozenset({"bet", "wager", "stake"})
_PAYOUT_LABELS = frozenset({"won", "win", "payout", "reward", "profit", "return"})
_ALL_LABELS = "|".join(sorted(_BET_LABELS | _PAYOUT_LABELS, key=len, reverse=True))
_GAP = r"[^\w\n]{0,4}"
_AMOUNT_WORD = r"(?:amount|total|is|was|were)?"
_NUMBER = r"\d(?:[\d\s_,.]*\d)?"
_LABEL_RE = re.compile(
    rf"(?P<label>{_ALL_LABELS})\b{_GAP}{_AMOUNT_WORD}{_GAP}(?P<number>{_NUMBER})",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(r"(coins?|coin|\$|€|£|₹)", re.IGNORECASE)

_MIN_OBSERVATIONS = 5
_MINE_COUNT_HIGH = 9
_PREMIUM_INCONSISTENCY = 0.05
_THOUSANDS_GROUP = 3
_SPLIT_PARTS = 2
_MAX_LEADING_GROUP = 3
_DIAMOND_PREMIUM_MIN = 1.167
_DIAMOND_PREMIUM_MAX = 1.20


def _normalize_money(token: str) -> Decimal | None:  # noqa: PLR0912
    """Parse a money token with thousands separators and an optional decimal mark.

    A trailing group of exactly three digits after a single comma is treated as a thousands
    separator (``1,234`` -> 1234); any other single separator is treated as a decimal mark
    (``12,50`` -> 12.50). When both marks appear, the rightmost one is the decimal mark.
    """
    cleaned = token.strip().replace(" ", "").replace("_", "").strip(",.")
    if not cleaned:
        return None

    has_dot = "." in cleaned
    has_comma = "," in cleaned
    if has_dot and has_comma:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif has_comma:
        parts = cleaned.split(",")
        if len(parts) == _SPLIT_PARTS and len(parts[1]) != _THOUSANDS_GROUP:
            cleaned = cleaned.replace(",", ".")
        elif (
            all(len(part) == _THOUSANDS_GROUP for part in parts[1:])
            and 1 <= len(parts[0]) <= _MAX_LEADING_GROUP
        ):
            cleaned = cleaned.replace(",", "")
        else:
            cleaned = ",".join(parts[:-1]).replace(",", "") + "." + parts[-1]
    elif has_dot:
        parts = cleaned.split(".")
        if len(parts) > _SPLIT_PARTS:
            if (
                all(len(part) == _THOUSANDS_GROUP for part in parts[1:])
                and 1 <= len(parts[0]) <= _MAX_LEADING_GROUP
            ):
                cleaned = cleaned.replace(".", "")
            else:
                cleaned = ".".join(parts[:-1]).replace(".", "") + "." + parts[-1]

    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _detect_currency(raw: str) -> str | None:
    match = _CURRENCY_RE.search(raw)
    return match.group(1).lower() if match else None


def parse_payout_text(raw: str) -> PayoutObservation:
    """Extract a labeled bet and payout from OCR chat text, never guessing bare numbers.

    Returns:
        A :class:`PayoutObservation` whose ``confidence`` is 1.0 when both values were found,
        0.5 when exactly one was found, and 0.0 when none was found. ``raw_text`` is always
        preserved.
    """
    bet: Decimal | None = None
    payout: Decimal | None = None

    for match in _LABEL_RE.finditer(raw):
        value = _normalize_money(match.group("number"))
        if value is None:
            continue
        label = match.group("label").lower()
        if label in _BET_LABELS and bet is None:
            bet = value
        elif label in _PAYOUT_LABELS and payout is None:
            payout = value

    found = int(bet is not None) + int(payout is not None)
    confidence = found / 2.0
    return PayoutObservation(
        raw_text=raw,
        bet=bet,
        payout=payout,
        currency=_detect_currency(raw),
        confidence=confidence,
    )


class PayoutCandidate(BaseModel):
    """One fitted payout model with fit statistics and diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    formula: str
    response: Literal["payout", "payout_per_bet"]
    coefficients: dict[str, float]
    intercept: float
    r_squared: float
    adj_r_squared: float
    aic: float
    bic: float
    n_obs: int = Field(ge=0)
    residual_std: float
    p_values: dict[str, float]
    diamond_premium: float | None = None
    premium_details: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class PayoutFitReport(BaseModel):
    """All candidate fits for a dataset, with the selected model and diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidates: list[PayoutCandidate] = Field(default_factory=list)
    best_model: str | None = None
    n_obs: int = Field(ge=0)
    excluded_missing_payout: int = Field(ge=0)
    excluded_bomb_rows: int = Field(default=0, ge=0)
    diamond_premium_range_ok: bool = True
    warnings: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _CandidateSpec:
    name: str
    formula: str
    response: Literal["payout", "payout_per_bet"]
    required_columns: tuple[str, ...]


_CANDIDATES: tuple[_CandidateSpec, ...] = (
    _CandidateSpec(
        name="base",
        formula="payout ~ bet + bags + diamonds + perfect_clear",
        response="payout",
        required_columns=("payout", "bet", "bags", "diamonds", "perfect_clear"),
    ),
    _CandidateSpec(
        name="reward_interaction",
        formula=(
            "payout ~ bet + bags + diamonds + perfect_clear + bet:bags + bet:diamonds + "
            "bet:perfect_clear"
        ),
        response="payout",
        required_columns=("payout", "bet", "bags", "diamonds", "perfect_clear"),
    ),
    _CandidateSpec(
        name="mine_adjusted",
        formula="payout ~ bet + bags + diamonds + perfect_clear + C(mine_count)",
        response="payout",
        required_columns=(
            "payout",
            "bet",
            "bags",
            "diamonds",
            "perfect_clear",
            "mine_count",
        ),
    ),
    _CandidateSpec(
        name="reduced",
        formula="payout ~ bet + opened_safe + diamonds + perfect_clear",
        response="payout",
        required_columns=("payout", "bet", "opened_safe", "diamonds", "perfect_clear"),
    ),
    _CandidateSpec(
        name="per_bet",
        formula="payout_per_bet ~ bags + diamonds + perfect_clear",
        response="payout_per_bet",
        required_columns=("payout_per_bet", "bags", "diamonds", "perfect_clear"),
    ),
)


def _interaction_coefficient(
    coefficients: dict[str, float],
    left: str,
    right: str,
) -> float | None:
    for name in (f"{left}:{right}", f"{right}:{left}"):
        value = coefficients.get(name)
        if value is not None:
            return value
    return None


def _premium_details(
    name: str,
    coefficients: dict[str, float],
) -> tuple[float | None, dict[str, float], list[str]]:
    warnings: list[str] = []
    if name == "reward_interaction":
        details: dict[str, float] = {}
        bags = coefficients.get("bags")
        diamonds = coefficients.get("diamonds")
        fixed: float | None = None
        if bags is not None and diamonds is not None and bags != 0.0:
            fixed = diamonds / bags
            details["fixed"] = fixed
        bet_bags = _interaction_coefficient(coefficients, "bet", "bags")
        bet_diamonds = _interaction_coefficient(coefficients, "bet", "diamonds")
        scaled: float | None = None
        if bet_bags is not None and bet_diamonds is not None and bet_bags != 0.0:
            scaled = bet_diamonds / bet_bags
            details["scaled"] = scaled
        if (
            fixed is not None
            and scaled is not None
            and abs(fixed - scaled) > _PREMIUM_INCONSISTENCY
        ):
            warnings.append(
                "reward_interaction: fixed and bet-scaled diamond premiums disagree "
                f"({fixed:.4f} vs {scaled:.4f})"
            )
        premium = scaled if scaled is not None else fixed
        return premium, details, warnings

    bags = coefficients.get("bags")
    diamonds = coefficients.get("diamonds")
    if bags is not None and diamonds is not None and bags != 0.0:
        premium = diamonds / bags
        return premium, {"fixed": premium}, warnings
    opened_safe = coefficients.get("opened_safe")
    if opened_safe is not None and diamonds is not None and opened_safe != 0.0:
        # ``opened_safe`` is the bag baseline (bags + diamonds); its coefficient values a bag,
        # so the diamond premium is the bag plus the extra diamond coefficient.
        premium = (opened_safe + diamonds) / opened_safe
        return premium, {"bag_baseline": premium}, warnings
    return None, {}, warnings


def _premium_is_valid(premium: float) -> bool:
    return _DIAMOND_PREMIUM_MIN <= premium <= _DIAMOND_PREMIUM_MAX


def _fit_candidate(
    spec: _CandidateSpec,
    frame: pd.DataFrame,
) -> tuple[PayoutCandidate | None, list[str]]:
    warnings: list[str] = []
    data = frame.dropna(subset=list(spec.required_columns)).copy()
    if spec.name == "mine_adjusted":
        # Only this candidate needs a known mine count; other candidates must keep every row
        # that satisfies their own required columns.
        data = data[data["mine_count"].notna()]
        data["mine_count"] = data["mine_count"].astype(int)
    if spec.response == "payout_per_bet":
        data = data[data["bet"] > 0]

    data["perfect_clear"] = data["perfect_clear"].astype(int)

    n_obs = len(data)
    if n_obs < _MIN_OBSERVATIONS:
        warnings.append(
            f"{spec.name}: skipped, only {n_obs} usable rows (need at least {_MIN_OBSERVATIONS})"
        )
        return None, warnings

    try:
        # Rank is checked explicitly below; suppress statsmodels' duplicate warning so a
        # skipped collinear candidate does not leak noise into test or CLI output.
        with warning_filters.catch_warnings():
            warning_filters.simplefilter("ignore")
            model = smf.ols(spec.formula, data=data).fit(cov_type="HC3")
        exog = np.asarray(model.model.exog, dtype=float)
        params = model.params
        if not np.isfinite(exog).all() or not np.all(np.isfinite(np.asarray(params, dtype=float))):
            raise ValueError("non-finite design matrix or coefficients")
        if int(np.linalg.matrix_rank(exog)) < exog.shape[1]:
            raise ValueError("design matrix is singular (collinear regressors)")
        if n_obs <= exog.shape[1]:
            raise ValueError(
                f"underdetermined: {n_obs} rows for {exog.shape[1]} estimated parameters"
            )
    except Exception as exc:  # a bad candidate must not abort the report
        warnings.append(f"{spec.name}: skipped, fit failed: {exc}")
        return None, warnings

    coefficients = {
        str(name): float(value) for name, value in params.items() if str(name) != "Intercept"
    }
    p_values = {
        str(name): float(value) for name, value in model.pvalues.items() if str(name) != "Intercept"
    }
    intercept = float(params["Intercept"])
    residual_std = float(math.sqrt(float(model.mse_resid)))
    parameter_count = len(params)
    if n_obs < 10 * parameter_count:
        warnings.append(
            f"{spec.name}: small sample ({n_obs} rows for {parameter_count} estimated "
            "parameters); estimates may be unstable"
        )
    premium, premium_details, premium_warnings = _premium_details(spec.name, coefficients)
    warnings.extend(premium_warnings)
    if premium is not None and not _premium_is_valid(premium):
        warnings.append(
            f"{spec.name}: diamond premium {premium:.4f} is outside "
            f"[{_DIAMOND_PREMIUM_MIN}, {_DIAMOND_PREMIUM_MAX}]"
        )

    candidate = PayoutCandidate(
        name=spec.name,
        formula=spec.formula,
        response=spec.response,
        coefficients=coefficients,
        intercept=intercept,
        r_squared=float(model.rsquared),
        adj_r_squared=float(model.rsquared_adj),
        aic=float(model.aic),
        bic=float(model.bic),
        n_obs=n_obs,
        residual_std=residual_std,
        p_values=p_values,
        diamond_premium=premium,
        premium_details=premium_details,
        warnings=warnings,
    )
    return candidate, warnings


def _coefficient(coefficients: dict[str, float], name: str) -> float:
    return coefficients.get(name, 0.0)


def _mine_nine_coefficient(coefficients: dict[str, float]) -> float:
    exact = coefficients.get("C(mine_count)[T.9]")
    if exact is not None:
        return exact
    for name, value in coefficients.items():
        if name.startswith("C(mine_count)") and "9" in name:
            return value
    return 0.0


def predict_payout(candidate: PayoutCandidate, game: GameFeatures) -> Decimal:
    """Predict a game payout from a fitted candidate model.

    The result is a statistical prediction for charts and diagnostics, not a stored money
    value. Missing coefficients are treated as zero.
    """
    perfect = float(game.perfect_clear)
    bet = float(game.bet)
    if candidate.name == "per_bet":
        ratio = (
            candidate.intercept
            + _coefficient(candidate.coefficients, "bags") * game.bags
            + _coefficient(candidate.coefficients, "diamonds") * game.diamonds
            + _coefficient(candidate.coefficients, "perfect_clear") * perfect
        )
        prediction = ratio * bet
    elif candidate.name == "reduced":
        prediction = (
            candidate.intercept
            + _coefficient(candidate.coefficients, "bet") * bet
            + _coefficient(candidate.coefficients, "opened_safe") * game.opened_safe
            + _coefficient(candidate.coefficients, "diamonds") * game.diamonds
            + _coefficient(candidate.coefficients, "perfect_clear") * perfect
        )
    elif candidate.name == "reward_interaction":
        bet_bags = _interaction_coefficient(candidate.coefficients, "bet", "bags") or 0.0
        bet_diamonds = _interaction_coefficient(candidate.coefficients, "bet", "diamonds") or 0.0
        bet_perfect = (
            _interaction_coefficient(candidate.coefficients, "bet", "perfect_clear") or 0.0
        )
        prediction = (
            candidate.intercept
            + _coefficient(candidate.coefficients, "bet") * bet
            + _coefficient(candidate.coefficients, "bags") * game.bags
            + bet * game.bags * bet_bags
            + _coefficient(candidate.coefficients, "diamonds") * game.diamonds
            + bet * game.diamonds * bet_diamonds
            + _coefficient(candidate.coefficients, "perfect_clear") * perfect
            + bet * perfect * bet_perfect
        )
    else:
        prediction = (
            candidate.intercept
            + _coefficient(candidate.coefficients, "bet") * bet
            + _coefficient(candidate.coefficients, "bags") * game.bags
            + _coefficient(candidate.coefficients, "diamonds") * game.diamonds
            + _coefficient(candidate.coefficients, "perfect_clear") * perfect
        )
        if candidate.name == "mine_adjusted" and game.mine_count == _MINE_COUNT_HIGH:
            prediction += _mine_nine_coefficient(candidate.coefficients)
    return Decimal(str(float(prediction)))


def fit_payout_models(dataset: FeatureDataset) -> PayoutFitReport:
    """Fit the candidate payout models and select the best by BIC then adjusted R².

    Rows with unknown payout semantics are excluded rather than treated as zero. Candidates
    that are singular, collinear, or have fewer than five usable rows are skipped with a
    warning so that messy real data never aborts the report.
    """
    frame = dataset.to_dataframe()
    known = frame[frame["payout_known"].astype(bool)].copy()
    excluded_missing_payout = len(frame) - len(known)
    bomb_mask = known["end_reason"] == GameEndReason.BOMB.value
    excluded_bomb_rows = int(bomb_mask.sum())
    known = known[~bomb_mask].copy()
    n_obs = len(known)

    report_warnings: list[str] = []
    if excluded_bomb_rows:
        noun = "row" if excluded_bomb_rows == 1 else "rows"
        report_warnings.append(
            f"excluded {excluded_bomb_rows} bomb {noun}: a bomb pays zero by rule and is "
            "not part of the cell-reward payout formula"
        )
    if n_obs < _MIN_OBSERVATIONS:
        report_warnings.append(
            f"only {n_obs} games have a known payout; need at least "
            f"{_MIN_OBSERVATIONS} to fit any model"
        )
        return PayoutFitReport(
            candidates=[],
            best_model=None,
            n_obs=n_obs,
            excluded_missing_payout=excluded_missing_payout,
            excluded_bomb_rows=excluded_bomb_rows,
            diamond_premium_range_ok=True,
            warnings=report_warnings,
        )

    known["payout_per_bet"] = known["payout"] / known["bet"]

    candidates: list[PayoutCandidate] = []
    for spec in _CANDIDATES:
        candidate, warnings = _fit_candidate(spec, known)
        report_warnings.extend(warnings)
        if candidate is not None:
            candidates.append(candidate)

    if not candidates:
        report_warnings.append("no payout candidate could be fitted to the available rows")
        return PayoutFitReport(
            candidates=[],
            best_model=None,
            n_obs=n_obs,
            excluded_missing_payout=excluded_missing_payout,
            excluded_bomb_rows=excluded_bomb_rows,
            diamond_premium_range_ok=True,
            warnings=report_warnings,
        )

    premiums = [
        candidate.diamond_premium
        for candidate in candidates
        if candidate.diamond_premium is not None
    ]
    if not premiums:
        report_warnings.append(
            "diamond premium could not be estimated: no fitted candidate contained the "
            "bag and diamond coefficients needed for the ratio"
        )

    if any(candidate.response == "payout_per_bet" for candidate in candidates):
        report_warnings.append(
            "per_bet is reported as a diagnostic but is not eligible for model selection "
            "because its response variable is payout/bet"
        )

    payout_candidates = [candidate for candidate in candidates if candidate.response == "payout"]
    best: PayoutCandidate | None = None
    if payout_candidates:
        largest_sample = max(candidate.n_obs for candidate in payout_candidates)
        eligible = [
            candidate for candidate in payout_candidates if candidate.n_obs == largest_sample
        ]
        if len(eligible) < len(payout_candidates):
            excluded = sorted(
                candidate.name for candidate in payout_candidates if candidate not in eligible
            )
            report_warnings.append(
                "candidate(s) "
                + ", ".join(excluded)
                + " excluded from model selection because their sample size differs from the "
                f"largest available ({largest_sample})"
            )
        best = min(eligible, key=lambda candidate: (candidate.bic, -candidate.adj_r_squared))
    else:
        report_warnings.append("no payout-response candidate was available for model selection")
    # The report-level flag describes the selected model. Misspecified candidates can yield
    # spurious premiums, so they stay visible in their own warnings without overriding the
    # conclusion drawn from the best-fitting model.
    premium_ok = (
        best is None or best.diamond_premium is None or _premium_is_valid(best.diamond_premium)
    )
    if best is not None and best.diamond_premium is not None and not premium_ok:
        report_warnings.append(
            f"best model {best.name}: diamond premium {best.diamond_premium:.4f} is outside "
            f"[{_DIAMOND_PREMIUM_MIN}, {_DIAMOND_PREMIUM_MAX}]"
        )

    return PayoutFitReport(
        candidates=candidates,
        best_model=None if best is None else best.name,
        n_obs=n_obs,
        excluded_missing_payout=excluded_missing_payout,
        excluded_bomb_rows=excluded_bomb_rows,
        diamond_premium_range_ok=premium_ok,
        warnings=report_warnings,
    )


__all__ = [
    "PayoutCandidate",
    "PayoutFitReport",
    "fit_payout_models",
    "parse_payout_text",
    "predict_payout",
]
