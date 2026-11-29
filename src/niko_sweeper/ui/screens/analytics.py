"""Analytics screen: payout fit, generator evidence, and simulated profitability."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from niko_sweeper.analytics.features import GameEndReason
from niko_sweeper.analytics.generator_fitting import GeneratorFitReport
from niko_sweeper.analytics.profitability import RewardConfigFit, SimulatedProfitability
from niko_sweeper.ui.analytics_service import (
    AnalyticsRequest,
    AnalyticsRunner,
    AnalyticsService,
    AnalyticsSnapshot,
)
from niko_sweeper.ui.app_context import AppContext
from niko_sweeper.ui.preferences import UserPreferences
from niko_sweeper.ui.theme import Theme, tokens
from niko_sweeper.ui.workers import AnalyticsWorker

PAYOUT_COLUMNS = ("Setting", "Value")
GENERATOR_COLUMNS = ("Hypothesis", "Distance", "p-value", "Read")
STRATEGY_COLUMNS = (
    "Strategy",
    "Mean net",
    "95% CI",
    "Net/hour",
    "Bomb",
    "Cash-out",
    "Perfect",
)
END_REASON_ORDER = (
    GameEndReason.BOMB,
    GameEndReason.CASH_OUT,
    GameEndReason.PERFECT_CLEAR,
    GameEndReason.UNKNOWN,
)
END_REASON_LABELS = {
    GameEndReason.BOMB: "Bomb",
    GameEndReason.CASH_OUT: "Cash-out",
    GameEndReason.PERFECT_CLEAR: "Perfect clear",
    GameEndReason.UNKNOWN: "Unknown",
}
STRATEGY_PART_LABELS = {
    "corner_first": "Corner first",
    "bayesian_greedy": "Safe pick",
    "never_cash_out": "Never cash out",
    "cash_out_at_5": "Cash out at 5",
    "ev_greedy_cash_out": "EV cash-out",
}
PROGRESS_IDLE_MIN = 0
PROGRESS_IDLE_MAX = 1
PROGRESS_DONE = 1
PROGRESS_FAILED = 0
WARNING_LIMIT = 4
WARNING_CHARS = 130


def _set_tone(label: QLabel, text: str, tone: str) -> None:
    label.setText(text)
    label.setProperty("tone", tone)
    style = label.style()
    style.unpolish(label)
    style.polish(label)
    label.update()


def _money(value: Decimal | None) -> str:
    return "—" if value is None else f"{value:,.2f}"


def _strategy_label(name: str) -> str:
    parts = name.split("+")
    return " · ".join(
        STRATEGY_PART_LABELS.get(part, part.replace("_", " ").title()) for part in parts
    )


def _make_spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setAccelerated(True)
    spin.setKeyboardTracking(False)
    return spin


def _card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)
    return frame, layout


class _SummaryCard(QFrame):
    """One headline metric with a value and a short supporting line."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(110)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        heading = QLabel(title)
        heading.setProperty("tone", "muted")
        layout.addWidget(heading)

        self.value_label = QLabel("—")
        self.value_label.setWordWrap(True)
        font = self.value_label.font()
        font.setPointSize(font.pointSize() + 5)
        font.setBold(True)
        self.value_label.setFont(font)
        layout.addWidget(self.value_label)

        self.detail_label = QLabel("")
        self.detail_label.setProperty("tone", "muted")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)
        layout.addStretch(1)

    def set_metric(self, value: str, detail: str = "", tone: str | None = None) -> None:
        """Update the value and detail, colouring the value when ``tone`` is supplied."""
        _set_tone(self.value_label, value, "" if tone is None else tone)
        self.detail_label.setText(detail)


class _ChartCard(QFrame):
    """A titled pyqtgraph plot that swaps to a compact empty state when it has no data."""

    def __init__(self, title: str, empty_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._palette = tokens(Theme.DARK)
        self._has_data = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        heading = QLabel(title)
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)

        self.empty_label = QLabel(empty_text)
        self.empty_label.setProperty("tone", "muted")
        self.empty_label.setWordWrap(True)
        self.empty_label.setMinimumHeight(150)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty_label)

        self.plot = pg.PlotWidget(background=self._palette.background)
        self.plot.setMinimumHeight(150)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.showGrid(x=False, y=True, alpha=0.12)
        for axis_name in ("left", "bottom"):
            axis = self.plot.getAxis(axis_name)
            axis.setPen(pg.mkPen(self._palette.text_muted))
            axis.setTextPen(pg.mkPen(self._palette.text_muted))
        layout.addWidget(self.plot, 1)
        self.show_empty(empty_text)

    @property
    def has_data(self) -> bool:
        """Return whether the chart currently renders a dataset."""
        return self._has_data

    def prepare(self, bottom_label: str, left_label: str) -> None:
        """Clear the plot and set its labels before adding a new dataset."""
        self.plot.clear()
        bottom = self.plot.getAxis("bottom")
        bottom.setLabel(bottom_label, color=self._palette.text_muted)
        bottom.setTicks(None)
        self.plot.getAxis("left").setLabel(left_label, color=self._palette.text_muted)

    def show_empty(self, text: str) -> None:
        """Hide the plot and show a short explanatory placeholder."""
        self._has_data = False
        self.plot.clear()
        self.empty_label.setText(text)
        self.empty_label.setVisible(True)
        self.plot.setVisible(False)

    def show_plot(self) -> None:
        """Show the populated plot and hide the placeholder."""
        self._has_data = True
        self.empty_label.setVisible(False)
        self.plot.setVisible(True)


class AnalyticsScreen(QWidget):
    """Read-only analytics report computed from the AppContext SQLite database."""

    def __init__(
        self,
        context: AppContext,
        *,
        service: AnalyticsRunner | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self._service = service if service is not None else AnalyticsService(context)
        self._pool = QThreadPool.globalInstance()
        self._worker: AnalyticsWorker | None = None
        self._snapshot: AnalyticsSnapshot | None = None
        self._palette = tokens(Theme.DARK)
        self._build_ui()

    @property
    def busy(self) -> bool:
        """Return whether an analytics worker is currently active."""
        return self._worker is not None

    @property
    def snapshot(self) -> AnalyticsSnapshot | None:
        """Return the most recently displayed snapshot, if any."""
        return self._snapshot

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 24, 30, 22)
        layout.setSpacing(12)

        title = QLabel("Analytics")
        title.setObjectName("Title")
        layout.addWidget(title)
        subtitle = QLabel(
            "How payouts fit, which generator rule the final boards support, and what each "
            "strategy would earn at the observed bet. Every estimate records its seed."
        )
        subtitle.setProperty("tone", "muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        layout.addWidget(self._build_controls())

        self.status_label = QLabel("Choose settings and run the analysis.")
        self.status_label.setProperty("tone", "muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(PROGRESS_IDLE_MIN, PROGRESS_IDLE_MAX)
        self.progress_bar.setValue(PROGRESS_FAILED)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.warnings_label = QLabel("")
        self.warnings_label.setProperty("tone", "warning")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setMaximumHeight(120)
        self.warnings_label.setVisible(False)
        layout.addWidget(self.warnings_label)

        layout.addLayout(self._build_summary())
        layout.addWidget(self._build_body(), 1)

    def _build_controls(self) -> QWidget:
        card, layout = _card()
        row = QHBoxLayout()
        row.setSpacing(8)
        preferences = self.context.preferences

        row.addWidget(QLabel("Games/hour"))
        self.games_per_hour_spin = _make_spin(1, 1000, preferences.games_per_hour)
        row.addWidget(self.games_per_hour_spin)

        row.addWidget(QLabel("Simulations"))
        self.simulations_spin = _make_spin(10, 5000, preferences.simulations)
        row.addWidget(self.simulations_spin)

        row.addWidget(QLabel("Seed"))
        self.seed_spin = _make_spin(0, 2_000_000_000, 0)
        row.addWidget(self.seed_spin)

        row.addSpacing(8)
        bet_caption = QLabel("Bet")
        bet_caption.setProperty("tone", "muted")
        row.addWidget(bet_caption)
        self.bet_value_label = QLabel("—")
        self.bet_value_label.setToolTip("Resolved from payout-known games; read-only.")
        row.addWidget(self.bet_value_label)
        row.addStretch(1)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        row.addWidget(self.refresh_button)
        self.run_button = QPushButton("Run analysis")
        self.run_button.setObjectName("PrimaryButton")
        self.run_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_button.clicked.connect(self.start_analysis)
        row.addWidget(self.run_button)

        layout.addLayout(row)
        return card

    def _build_summary(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)

        self.games_card = _SummaryCard("Games")
        self.payout_known_card = _SummaryCard("Payout known")
        self.observed_net_card = _SummaryCard("Observed net/game")
        self.observed_hour_card = _SummaryCard("Observed net/hour")
        self.best_strategy_card = _SummaryCard("Best strategy")
        self.best_generator_card = _SummaryCard("Best generator")
        for card in (
            self.games_card,
            self.payout_known_card,
            self.observed_net_card,
            self.observed_hour_card,
            self.best_strategy_card,
            self.best_generator_card,
        ):
            row.addWidget(card, 1)
        return row

    def _build_body(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_content = QWidget()
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        left_layout.addWidget(self._build_payout_card())
        left_layout.addWidget(self._build_generator_card())
        left_layout.addWidget(self._build_strategy_card())
        left_layout.addStretch(1)
        left_scroll.setWidget(left_content)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_content = QWidget()
        right_layout = QVBoxLayout(right_content)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        self.net_chart = _ChartCard(
            "Observed net per game",
            "No payout-known games yet. Import a recording to see the net distribution.",
        )
        self.end_reason_chart = _ChartCard(
            "End reasons",
            "No games yet. The end-reason counts appear after the first import.",
        )
        self.strategy_chart = _ChartCard(
            "Simulated net per hour",
            "No simulation yet. Run the analysis to compare strategies.",
        )
        right_layout.addWidget(self.net_chart)
        right_layout.addWidget(self.end_reason_chart)
        right_layout.addWidget(self.strategy_chart)
        right_layout.addStretch(1)
        right_scroll.setWidget(right_content)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([700, 700])
        return splitter

    def _build_payout_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Payout model")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.payout_hint = QLabel("No payout fit yet.")
        self.payout_hint.setProperty("tone", "muted")
        self.payout_hint.setWordWrap(True)
        layout.addWidget(self.payout_hint)

        self.payout_table = QTableWidget(0, len(PAYOUT_COLUMNS))
        self.payout_table.setHorizontalHeaderLabels(list(PAYOUT_COLUMNS))
        self.payout_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.payout_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.payout_table.verticalHeader().setVisible(False)
        self.payout_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.payout_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.payout_table.setMinimumHeight(240)
        layout.addWidget(self.payout_table)
        return card

    def _build_generator_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Generator evidence")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.generator_hint = QLabel("No generator comparison yet.")
        self.generator_hint.setProperty("tone", "muted")
        self.generator_hint.setWordWrap(True)
        layout.addWidget(self.generator_hint)

        self.generator_table = QTableWidget(0, len(GENERATOR_COLUMNS))
        self.generator_table.setHorizontalHeaderLabels(list(GENERATOR_COLUMNS))
        self.generator_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.generator_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.generator_table.verticalHeader().setVisible(False)
        self.generator_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.generator_table.horizontalHeader().setStretchLastSection(True)
        self.generator_table.setMinimumHeight(170)
        layout.addWidget(self.generator_table)
        return card

    def _build_strategy_card(self) -> QWidget:
        card, layout = _card()
        heading = QLabel("Simulated strategies")
        heading.setObjectName("SectionTitle")
        layout.addWidget(heading)
        self.strategy_hint = QLabel("No simulation yet.")
        self.strategy_hint.setProperty("tone", "muted")
        self.strategy_hint.setWordWrap(True)
        layout.addWidget(self.strategy_hint)

        self.strategy_table = QTableWidget(0, len(STRATEGY_COLUMNS))
        self.strategy_table.setHorizontalHeaderLabels(list(STRATEGY_COLUMNS))
        self.strategy_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.strategy_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.strategy_table.verticalHeader().setVisible(False)
        self.strategy_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.strategy_table.horizontalHeader().setStretchLastSection(True)
        self.strategy_table.setMinimumHeight(170)
        layout.addWidget(self.strategy_table)
        return card

    def apply_preferences(self, preferences: UserPreferences) -> None:
        """Adopt saved analysis defaults when no analysis is running."""
        if self._worker is not None:
            return
        self.games_per_hour_spin.setValue(preferences.games_per_hour)
        self.simulations_spin.setValue(preferences.simulations)

    def refresh(self) -> None:
        """Reload the database and rerun the analysis with the current settings."""
        self.start_analysis()

    def start_analysis(self) -> None:
        """Start one background analysis run; ignore the request while already busy."""
        if self._worker is not None:
            return
        request = AnalyticsRequest(
            games_per_hour=self.games_per_hour_spin.value(),
            simulations=self.simulations_spin.value(),
            seed=self.seed_spin.value(),
        )
        worker = AnalyticsWorker(self._service, request)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker

        self._set_controls_enabled(False)
        self.progress_bar.setRange(PROGRESS_IDLE_MIN, PROGRESS_IDLE_MIN)
        _set_tone(self.status_label, "Starting analysis…", "muted")
        self._pool.start(worker)

    def _on_progress(self, message: str) -> None:
        _set_tone(self.status_label, message, "muted")

    def _on_finished(self, payload: object) -> None:
        self._finish_worker()
        if not isinstance(payload, AnalyticsSnapshot):
            self.progress_bar.setRange(PROGRESS_IDLE_MIN, PROGRESS_IDLE_MAX)
            self.progress_bar.setValue(PROGRESS_FAILED)
            _set_tone(
                self.status_label,
                f"Unexpected analysis result: {type(payload).__name__}.",
                "error",
            )
            return
        self.progress_bar.setRange(PROGRESS_IDLE_MIN, PROGRESS_IDLE_MAX)
        self.progress_bar.setValue(PROGRESS_DONE)
        self._apply_snapshot(payload)
        tone = "success" if payload.games else "warning"
        _set_tone(
            self.status_label,
            f"Analyzed {payload.games} games at bet {_money(payload.bet)}.",
            tone,
        )

    def _on_failed(self, message: str) -> None:
        self._finish_worker()
        self.progress_bar.setRange(PROGRESS_IDLE_MIN, PROGRESS_IDLE_MAX)
        self.progress_bar.setValue(PROGRESS_FAILED)
        _set_tone(self.status_label, f"Analysis failed: {message}", "error")

    def _finish_worker(self) -> None:
        worker = self._worker
        self._worker = None
        self._set_controls_enabled(True)
        if worker is not None:
            worker.dispose()

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.run_button.setEnabled(enabled)
        self.refresh_button.setEnabled(enabled)
        self.games_per_hour_spin.setEnabled(enabled)
        self.simulations_spin.setEnabled(enabled)
        self.seed_spin.setEnabled(enabled)

    def _apply_snapshot(self, snapshot: AnalyticsSnapshot) -> None:
        self._snapshot = snapshot
        self.bet_value_label.setText(_money(snapshot.bet))

        self.games_card.set_metric(str(snapshot.games), "rounds in the database")
        self.payout_known_card.set_metric(
            str(snapshot.payout_known),
            "with a resolved payout",
        )

        observed = snapshot.observed
        if observed is None:
            self.observed_net_card.set_metric("—", "no payout-known games", "muted")
            self.observed_hour_card.set_metric("—", "no payout-known games", "muted")
        else:
            net_tone = "success" if observed.mean_net >= 0 else "error"
            self.observed_net_card.set_metric(
                _money(observed.mean_net),
                f"95% CI {_money(observed.ci_low)} to {_money(observed.ci_high)}",
                net_tone,
            )
            hour_tone = "success" if observed.net_per_hour >= 0 else "error"
            self.observed_hour_card.set_metric(
                _money(observed.net_per_hour),
                f"{snapshot.games_per_hour} games/hour",
                hour_tone,
            )

        best = _best_simulation(snapshot.simulated)
        if best is None:
            self.best_strategy_card.set_metric("—", "no simulation result", "muted")
        else:
            tone = "success" if best.net_per_hour >= 0 else "error"
            self.best_strategy_card.set_metric(
                _money(best.net_per_hour),
                _strategy_label(best.summary.strategy_name),
                tone,
            )

        generator = snapshot.generator_fit
        selected = (
            None
            if generator is None
            else getattr(generator, "selected_hypothesis", None) or generator.best_hypothesis
        )
        if generator is None or selected is None:
            self.best_generator_card.set_metric("—", "not enough bomb boards", "muted")
        else:
            selected_fit = next(
                candidate for candidate in generator.candidates if candidate.hypothesis is selected
            )
            self.best_generator_card.set_metric(
                selected.value,
                f"distance {selected_fit.distance:.3f}, p "
                f"{selected_fit.posterior_predictive_p:.3f}",
            )

        self._apply_warnings(snapshot.warnings)
        self._populate_payout(snapshot.reward_fit)
        self._populate_generator(snapshot.generator_fit)
        self._populate_strategies(snapshot.simulated)
        self._update_net_chart(snapshot.observed_nets)
        self._update_end_reason_chart(snapshot.end_reason_counts)
        self._update_strategy_chart(snapshot.simulated)

    def _apply_warnings(self, warnings: tuple[str, ...]) -> None:
        if not warnings:
            self.warnings_label.setVisible(False)
            self.warnings_label.clear()
            self.warnings_label.setToolTip("")
            return
        full_text = "Warnings:\n" + "\n".join(f"- {warning}" for warning in warnings)
        shown = [
            warning if len(warning) <= WARNING_CHARS else f"{warning[: WARNING_CHARS - 3]}…"
            for warning in warnings[:WARNING_LIMIT]
        ]
        text = f"{len(warnings)} warning(s):\n" + "\n".join(f"- {warning}" for warning in shown)
        if len(warnings) > WARNING_LIMIT:
            text += f"\n- … and {len(warnings) - WARNING_LIMIT} more (hover for all)"
        _set_tone(self.warnings_label, text, "warning")
        self.warnings_label.setToolTip(full_text)
        self.warnings_label.setVisible(True)

    def _populate_payout(self, fit: RewardConfigFit) -> None:
        self.payout_table.setRowCount(0)
        config = fit.config
        if config is None:
            self.payout_table.setVisible(False)
            self.payout_hint.setText(
                "The per-bet payout model needs at least five non-bomb wins with known payouts."
            )
            return

        rows = (
            ("Base bet fraction", f"{config.base_bet_fraction:.4f}"),
            ("Bag bet fraction", f"{config.bag_bet_fraction:.4f}"),
            ("Diamond multiplier", f"{config.diamond_multiplier:.4f}"),
            ("Diamond probability", f"{config.diamond_probability:.1%}"),
            ("Perfect-clear bet fraction", f"{config.perfect_clear_bonus_bet_fraction:.4f}"),
            ("Nine-mine bet fraction", f"{config.mine_count_9_bonus_bet_fraction:.4f}"),
            ("Usable rows", str(fit.n_obs)),
            ("R-squared", "n/a" if fit.r_squared is None else f"{fit.r_squared:.4f}"),
            ("RMSE", "n/a" if fit.rmse is None else f"{fit.rmse:,.2f}"),
        )
        for row, (label, value) in enumerate(rows):
            self.payout_table.insertRow(row)
            self.payout_table.setItem(row, 0, QTableWidgetItem(label))
            self.payout_table.setItem(row, 1, QTableWidgetItem(value))
        self.payout_table.setVisible(True)
        self.payout_hint.setText(
            f"Fitted from {fit.n_obs} non-bomb wins. Bomb rows are excluded by rule."
        )

    def _populate_generator(self, report: GeneratorFitReport | None) -> None:
        self.generator_table.setRowCount(0)
        if report is None:
            self.generator_table.setVisible(False)
            self.generator_hint.setText(
                "Generator comparison needs final boards with visible bomb cells."
            )
            return
        for row, candidate in enumerate(report.candidates):
            self.generator_table.insertRow(row)
            roles: list[str] = []
            selected = getattr(report, "selected_hypothesis", None) or report.best_hypothesis
            if candidate.hypothesis is selected:
                roles.append("Selected")
            if candidate.hypothesis is report.best_hypothesis:
                roles.append("Closest summary")
            values = (
                candidate.hypothesis.value,
                f"{candidate.distance:.3f}",
                f"{candidate.posterior_predictive_p:.3f}",
                ", ".join(roles),
            )
            for column, value in enumerate(values):
                self.generator_table.setItem(row, column, QTableWidgetItem(value))
        self.generator_table.setVisible(True)
        self.generator_hint.setText(
            f"{getattr(report, 'selection_reason', '')} {report.conclusion}".strip()
        )

    def _populate_strategies(self, simulations: tuple[SimulatedProfitability, ...]) -> None:
        self.strategy_table.setRowCount(0)
        if not simulations:
            self.strategy_table.setVisible(False)
            self.strategy_hint.setText(
                "Simulated strategies need a fitted reward config and at least one run."
            )
            return
        for row, simulation in enumerate(simulations):
            summary = simulation.summary
            self.strategy_table.insertRow(row)
            values = (
                _strategy_label(summary.strategy_name),
                _money(summary.mean_net),
                f"{_money(summary.ci_low)} to {_money(summary.ci_high)}",
                _money(simulation.net_per_hour),
                f"{summary.bomb_rate:.1%}",
                f"{summary.cash_out_rate:.1%}",
                f"{summary.perfect_clear_rate:.1%}",
            )
            for column, value in enumerate(values):
                self.strategy_table.setItem(row, column, QTableWidgetItem(value))
        self.strategy_table.setVisible(True)
        self.strategy_hint.setText(
            f"{len(simulations)} strategies at bet {_money(simulations[0].bet)}, "
            f"seed {simulations[0].summary.seed}."
        )

    def _update_net_chart(self, nets: tuple[Decimal, ...]) -> None:
        self.net_chart.prepare("Net per game", "Games")
        values = [float(net) for net in nets]
        if not values:
            self.net_chart.show_empty(
                "No payout-known games yet. Import a recording to see the net distribution."
            )
            return
        bins = min(12, max(1, len(set(values))))
        counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins)
        width = float(edges[1] - edges[0]) if len(edges) > 1 else 1.0
        centers = edges[:-1] + width / 2.0
        bars = pg.BarGraphItem(
            x=centers,
            height=counts,
            width=width * 0.9,
            brush=pg.mkBrush(self._palette.accent),
            pen=pg.mkPen(self._palette.accent_hover),
        )
        self.net_chart.plot.addItem(bars)
        self.net_chart.show_plot()

    def _update_end_reason_chart(self, counts: dict[GameEndReason, int]) -> None:
        self.end_reason_chart.prepare("End reason", "Games")
        values = [counts.get(reason, 0) for reason in END_REASON_ORDER]
        if sum(values) == 0:
            self.end_reason_chart.show_empty(
                "No games yet. The end-reason counts appear after the first import."
            )
            return
        labels = [END_REASON_LABELS[reason] for reason in END_REASON_ORDER]
        positions = np.arange(len(labels), dtype=float)
        bars = pg.BarGraphItem(
            x=positions,
            height=values,
            width=0.6,
            brush=pg.mkBrush(self._palette.warning),
            pen=pg.mkPen(self._palette.warning),
        )
        self.end_reason_chart.plot.addItem(bars)
        self.end_reason_chart.plot.getAxis("bottom").setTicks(
            [[(float(index), label) for index, label in enumerate(labels)]]
        )
        self.end_reason_chart.show_plot()

    def _update_strategy_chart(self, simulations: tuple[SimulatedProfitability, ...]) -> None:
        self.strategy_chart.prepare("Strategy", "Net per hour")
        if not simulations:
            self.strategy_chart.show_empty(
                "No simulation yet. Run the analysis to compare strategies."
            )
            return
        labels = [_strategy_label(simulation.summary.strategy_name) for simulation in simulations]
        values = [float(simulation.net_per_hour) for simulation in simulations]
        positions = np.arange(len(labels), dtype=float)
        brushes = [
            pg.mkBrush(self._palette.success if value >= 0 else self._palette.error)
            for value in values
        ]
        bars = pg.BarGraphItem(
            x=positions,
            height=values,
            width=0.6,
            brushes=brushes,
            pen=pg.mkPen(self._palette.border),
        )
        self.strategy_chart.plot.addItem(bars)
        self.strategy_chart.plot.addLine(y=0, pen=pg.mkPen(self._palette.border))
        self.strategy_chart.plot.getAxis("bottom").setTicks(
            [[(float(index), label) for index, label in enumerate(labels)]]
        )
        self.strategy_chart.show_plot()


def _best_simulation(
    simulations: tuple[SimulatedProfitability, ...],
) -> SimulatedProfitability | None:
    if not simulations:
        return None
    return max(simulations, key=lambda simulation: simulation.net_per_hour)


__all__ = ["AnalyticsScreen"]
