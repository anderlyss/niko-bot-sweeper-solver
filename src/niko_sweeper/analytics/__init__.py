"""Analytics: derived features, payout fitting, generator fitting, and statistics."""

from niko_sweeper.analytics.dataset import (
    dataset_fingerprint,
    load_games,
    load_games_from_db,
    load_games_from_jsonl,
)
from niko_sweeper.analytics.features import (
    FeatureDataset,
    GameEndReason,
    GameFeatures,
)
from niko_sweeper.analytics.generator_fitting import (
    BoardSummary,
    GeneratorFitReport,
    HypothesisFit,
    ObservedBoard,
    compare_generator_hypotheses,
    laplace_mine_prior,
    summarize_boards,
    summary_distance,
)
from niko_sweeper.analytics.payout import (
    PayoutCandidate,
    PayoutFitReport,
    fit_payout_models,
    parse_payout_text,
    predict_payout,
)
from niko_sweeper.analytics.profitability import (
    DiamondComparison,
    MineNineComparison,
    ObservedProfitability,
    ProfitabilityConfig,
    RewardConfigFit,
    RewardFeatureMode,
    SimulatedProfitability,
    compute_observed_profitability,
    fit_reward_config,
    kelly_bet,
    simulate_profitability,
)
from niko_sweeper.analytics.report import ReportConfig, ReportResult, build_report
from niko_sweeper.analytics.stats import (
    ChiSquareResult,
    bootstrap_ci,
    chi_square_goodness_of_fit,
    describe,
    proportion_ci,
)

__all__ = [
    "BoardSummary",
    "ChiSquareResult",
    "DiamondComparison",
    "FeatureDataset",
    "GameEndReason",
    "GameFeatures",
    "GeneratorFitReport",
    "HypothesisFit",
    "MineNineComparison",
    "ObservedBoard",
    "ObservedProfitability",
    "PayoutCandidate",
    "PayoutFitReport",
    "ProfitabilityConfig",
    "ReportConfig",
    "ReportResult",
    "RewardConfigFit",
    "RewardFeatureMode",
    "SimulatedProfitability",
    "bootstrap_ci",
    "build_report",
    "chi_square_goodness_of_fit",
    "compare_generator_hypotheses",
    "compute_observed_profitability",
    "dataset_fingerprint",
    "describe",
    "fit_payout_models",
    "fit_reward_config",
    "kelly_bet",
    "laplace_mine_prior",
    "load_games",
    "load_games_from_db",
    "load_games_from_jsonl",
    "parse_payout_text",
    "predict_payout",
    "proportion_ci",
    "simulate_profitability",
    "summarize_boards",
    "summary_distance",
]
