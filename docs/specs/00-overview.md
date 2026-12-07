# 00 — Overview, goals, and open questions

## Purpose

Build a local, reproducible analytics application for the Discord bot "sweeper" mini-game. The
app reconstructs recorded rounds, models the game, solves boards, and answers whether the game
is profitable under optimal play.

## Questions the project must answer

1. **Profitability.** Is expected value positive? If yes, at what currency per hour under a
   stated bet policy and games-per-hour assumption (default 20/hour)?
2. **Generator.** How are mines placed? Confirm 8 vs 9 mines, the 3 guaranteed-clear cells, and
   first-click generation. Fit a generator hypothesis to observed boards.
3. **Payout.** Recover the payout function from bet, opened cells, mine count, and reward types.
   Determine whether wages are linear in bet and whether the number of mines changes value.
4. **Strategy.** Compare first-click policies (corner meta vs optimal) and continuation
   policies. Quantify the win-rate and EV difference.

## Facts supplied by the user

- Board 4×7, numbers count orthogonal neighbors only (0..4).
- Historical rounds have 8 or 9 mines. Since the 2026-12-07 version change, live rounds always
  have exactly 8.
- 3 cells are 100% clear; the board is generated on the first click.
- Every non-mine cell shows a money bag or a diamond; diamond pays more.
- Green = opened by the player, gray = non-mine cells revealed after a loss, red = mines.
- Payout depends on the bet amount; linearity to be verified.
- Bets are bounded: minimum 100, maximum 30,000. All-in is impossible even with a large
  bankroll.
- Developer notes: a perfect clear gives an extra bonus and general gain was slightly
  increased; diamonds are slightly rarer but pay 16.7%–20% more coins.
- A player may cash out after any safe click and keep the accumulated cell rewards. Hitting a
  bomb ends the round: the bet is lost and accumulated rewards are not paid. Cash-out pays only
  the accumulated rewards, not the stake. If the accumulated rewards are below the bet, a
  cash-out is still a net loss, just smaller than a bomb loss — this risk/reward trade-off is
  central to the game.
- A perfect clear means every safe cell was opened; it earns the extra bonus.
- Opening a zero reveals **only that cell**: there is no flood fill; every other cell must be
  opened separately by the player.
- The bot shows the whole final board after every round end (loss, cash-out, or perfect clear):
  green cells were opened by the player, gray cells are the remaining safe cells, and red cells
  are mines. This makes mine count and perfect clear derivable from a complete board.
- The first click opens all **3 guaranteed-clear cells**; the board is generated on that first
  click. The clear set is the first click plus two orthogonal neighbours (H2); `SINGLE` is a
  legacy hypothesis only (Q13, Q19).
- Cell rewards depend partly on the bet; the exact fixed/scaled split is fitted (Q14).
- Across 131 reconstructed final boards there is **no orthogonal run of 4+ mines**, and
  3-runs/3-of-4 2x2 blocks are less frequent than a uniform placement; plain adjacency is normal.
  H4 (no four-in-a-row) is a proxy for the stronger H5 constraint.
- **Era-dependent generator rules.** The 131 recorded video boards and the pre-2026-12-07 live
  version are the **hardened version**: both forbid any safe cell with 3 or 4 adjacent mines
  (hard H5) and have no four-in-a-row mine run. A much older version, long before the recording,
  could show number 3. The **2026-12-07 night-time live version changed**: safe cells with 3
  adjacent mines are back, four-runs are no longer strictly forbidden (3 of 103 boards have one),
  and mine placement is more dispersed. That era is modelled by H8 (connectivity plus soft
  mine-edge dispersion); H5/H6 stay as the legacy models. Generator/solver rules must be
  version-aware, and H8 is statistical, not a confirmed original algorithm.
- **2026-12-08 follow-up sample.** A second production recording (53 games, all exactly 8
  mines) was ingested after a further generator tweak. It is statistically indistinguishable from
  the 2026-12-07 sample on the H8 features (H7 still 53/53; no five-runs; safe three-adjacent
  cells and two four-runs present) and does not justify a new rule. A finer λ grid on the
  combined 156 all-8 boards moves the H8 edge penalty from the coarse 0.45 to 0.48; the 0.48–0.50
  region is flat, so this is a minor refit, not a recovery of the original algorithm.
- **All non-mine cells are 4-connected (H7, observed).** Across all 642 observed final boards
  (new 8-mine, legacy 8-mine, legacy all-9), the numbered-safe and zero cells form exactly one
  orthogonal component. Uniform, H5 and H6 simulations violate this often, so connectivity is
  treated as a real constraint and is part of H7/H8.
- Live numbers are color-coded: 0 = no digit, 1 = blue, 2 = purple, 3 = red; 3 is unused in the
  hardened (pre-2026-12-07) version and is expected again in the new era.
- The sample has 81 nine-mine and 50 eight-mine boards; the newest old time bucket is all
  nine-mine. The 2026-12-07 and 2026-12-08 samples are all eight-mine.
- Recordings scroll Discord chat and show final boards plus bet/win text; some rounds are won
  early, some mid-round, some at the end.
- Recordings include other players' rounds, not only the user's.

## Non-goals

- Discord automation, self-bots, automatic clicking, token use, or network calls to Discord.
- Predicting future boards beyond the modeled generator; the game is random.
- Real-money gambling advice; all values are the bot's in-game currency.

## Glossary

- **Cell**: one of 28 positions, `(col, row)`, 0-based.
- **Revealed**: opened by the player during the round.
- **Post-loss reveal**: avoid this historical name when possible; gray cells are non-mine cells
  revealed by the bot after any round end (loss or cash-out), not opened by the player. The
  `POST_LOSS` enum value keeps its name for compatibility.
- **Reward type**: `money_bag` or `diamond` on a non-mine cell.
- **Diamond bonus**: diamonds pay 16.7%–20% more than bags; the exact value is fitted.
- **Perfect clear**: a win where every non-mine cell was opened by the player; earns an extra
  bonus.
- **Cash-out**: stopping voluntarily after a safe click and receiving the accumulated rewards.
- **Accumulated rewards**: the cell rewards collected so far in the round; paid on cash-out or
  perfect clear, not on a bomb.
- **Flood fill**: a zero cell opens connected zero cells and their numbered border automatically.
- **Mine count**: 8 or 9 in historical data; exactly 8 in the current live version.
- **Clear set**: the three cells guaranteed to be non-mines.
- **Game record**: one round with board, bet, payout, outcome, and provenance.

## Open questions (resolve from data, do not guess silently)

| ID | Question | Impact | Resolution |
|----|----------|--------|------------|
| Q1 | Are the 3 clear cells random, or fixed/relative to the first click? | Generator and solver prior | Resolved from live screenshots: first click + 2 orthogonal neighbours (H2). H1 is legacy. |
| Q2 | ~~Is payout gross or net?~~ Resolved by user: cash-out pays accumulated only, bomb pays 0, perfect clear pays accumulated + bonus; net = payout - bet. | Profitability | Confirmed |
| Q3 | ~~Do gray post-loss cells show reward icons?~~ Resolved from the sample fixtures: yes. | Vision and reward stats | Confirmed |
| Q4 | Is mine count independent of bet/size/era? | Generator, EV | Historical sample 81 nine / 50 eight; newest old bucket all nine; live version now always eight. The all-8 payout fit and H8-aware live default are implemented. |
| Q5 | Does the payout depend on the number of mines and on a perfect clear? | Payout model | Observed: 9-mine wins pay about +0.34 bet more; perfect-clear coefficient is positive but not significant after reward counts; small sample |
| Q6 | Are diamonds distinguishable from bags at video resolution? | Vision | Calibration |
| Q7 | Is the first click always safe, and is it always part of the clear set? | Generator | First click opens the 3 clear cells; confirmed |
| Q8 | Do the recordings contain enough wins to estimate win-condition payouts? | Statistics | Count after parse |
| Q9 | What is the exact diamond coin bonus in the observed 16.7%–20% range? | Reward model, EV | Fit from payouts and reward counts; sample diagnostic is ~1.32, outside the developer band |
| Q10 | What is the perfect-clear bonus formula? | Payout model, EV | Per-bet coefficient ~0.26 in the sample; not significant after counts |
| Q11 | ~~On a cash-out, does the final board show unopened safe cells?~~ Resolved: the bot shows the whole board after every round end. | Vision, end-reason detection | Confirmed |
| Q12 | ~~Does cash-out pay accumulated only?~~ Resolved: yes, accumulated only. | Profitability | Confirmed |
| Q13 | ~~Does the first click open one cell or the 3-cell clear area?~~ Resolved: it opens the 3 clear cells: the click and two orthogonal neighbours (H2). | Generator, EV | Confirmed |
| Q14 | How do cell rewards split between a fixed value and a bet fraction? | Payout model, EV | Regression |
| Q15 | ~~Are flood-filled cells colored/counted as player-opened?~~ Resolved: there is no flood fill; opening a zero reveals only that cell. | Payout features, perfect clear, EV | Confirmed |
| Q16 | Is there a no-four-in-a-row or anti-cluster generator constraint? | Generator, solver prior, EV | Legacy: H4 no-four is a proxy; H5 no-3-adjacent/no-four is the hard rule; H6 adds a soft 3-run fit. New era (2026-12-07 and 2026-12-08): no hard four-run/3-adjacent ban; H8 connectivity plus soft mine-edge dispersion (λ refit to 0.48 on 156 all-8 boards). |
| Q17 | Does the current/recorded version forbid any safe cell with 3+ adjacent mines? | Generator, EV | Legacy: yes on all 131 boards (H5). New era: no, 21 of 103 2026-12-07 boards and 11 of 53 2026-12-08 boards contain a safe cell with 3 adjacent mines. Era-aware H5/H8 required. H2 clear set confirmed. |
| Q20 | Do all non-mine cells form one 4-connected component? | Generator, solver prior | Observed 642/642; modelled as H7 hard connectivity inside H8. Statistical upper bound on violations ~0.47%, not a proof. |
| Q18 | Are live number colors and rules version-dependent? | Solver, generator | 0 none, 1 blue, 2 purple, 3 red; 3 unused in the legacy hardened version and allowed again in the 2026-12-07 era |
| Q19 | ~~Does the live first click open the 3 clear cells, and does live flood fill?~~ Resolved: first click opens the click + 2 orthogonal neighbours; no flood fill. | Solver, generator, EV | Confirmed from 4 live screenshots |

Any new uncertainty that changes behavior is added here and to `IMPROVEMENTS.md`, then raised
to the user.

## Constraints

- Offline. No Discord API. Videos and databases stay local and are git-ignored.
- Money as `Decimal`, persisted as text/numeric; never binary float.
- Reproducibility: deterministic seeds, saved config snapshots, provenance per game.
- Heavy vision/UI dependencies are optional extras so core tests stay fast.

## Definition of success

A user can open `NikoSweeper.exe`, import a recording (with a confirmed crop profile), review and
correct parsed rounds, open the solver on a screenshot or manual board, and read a report that
answers the four questions with confidence intervals and stated assumptions.
