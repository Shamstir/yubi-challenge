# Development & Bug Audit Log

Mandatory log of bugs, wrong assumptions, root-cause diagnoses, and fixes encountered during development.

---

*(Entries will be added chronologically whenever an issue or incorrect assumption is discovered and fixed.)*

## Entry 1 — Unnormalized Ratio Excess vs. NAV Fee Shrinkage in Cure Monotonicity
- **What was wrong**: Initial design of `MaxPositionWeightRule`, `MaxSectorWeightRule`, `MinCashBufferRule`, and `AssetClassBandRule` computed `excess` as unnormalized `val * 10_000 - nav * cap_bps` (`int`).
- **How diagnosed**: When analyzing micro-sells during passive drift cure where `fee_minor > 0` shrinks `nav_post < nav_pre`, we found a corner case (`Delta_val / Delta_nav < val / nav`) where the actual portfolio weight `val / nav` slightly *increased* (worsened) while unnormalized `val * 10_000 - nav * cap_bps` appeared to *decrease* because `nav` decreased.
- **Fix**: Updated `RuleEvaluation.excess` to allow exact `Fraction` and expressed ratio-rule excess as exact `Fraction(num, nav * 10_000)` (exact weight deviation `|w - limit|`), which is scale-invariant under NAV shrinkage from fees/slippage and matches the independent `Fraction` oracle (`tests/oracle.py`) identically.

## Entry 2 — Conservative Bond Universe Capacity vs. 40% Minimum Bond Band
- **What was wrong**: Initial `config/universe.yaml` had only 4 investment-grade (`risk_rating <= 2`) bonds across 2 sectors (`SOVEREIGN`, `CORPORATE_BOND`). With `CONSERVATIVE` `max_position_bps=1200` and an `0.80` initial allocation haircut (`9.6%` per bond), max deployable bond allocation was `38.4% < 40.0%` (`BOND min_bps=4000`).
- **How diagnosed**: First end-to-end 50-client simulation failed on `CL_001` (`CONSERVATIVE`) with `RuntimeError: Initial portfolio for CL_001 failed compliance: ['BOND weight below min 4000 bps']`.
- **Fix**: Rebalanced the 25-instrument universe (`config/universe.yaml`) to 12 equities + 8 bonds (adding 2 `AGENCY` bonds with `risk_rating <= 2`) + 2 gold + 3 cash-like, and tuned `build_initial_portfolio` position/sector headroom to `88%`/`89%` of caps (just below the `90%` soft trigger).

## Entry 3 — RiskAgent Cash-Starved Minimum-Band Cure in `high_vol`
- **What was wrong**: When `band_equity` breached its lower bound while `cash_minor` sat just under `min_cash_bps + 100` (above the hard `min_cash_bps` floor, below `RiskAgent`'s +100 bps soft floor), `RiskAgent` emitted zero cure orders because it had no spare cash above `cash_floor` and did not sell non-equity headroom to fund the cure.
- **How diagnosed**: Inspected `CL_003` event stream on days 500–503 in `high_vol` (`cash = 4.98%`, `min_cash_bps = 4.00%`, `band_equity` breached at day 500 with no subsequent trades).
- **Fix**: In `RiskAgent`, during a hard minimum-band breach, lowered the cash floor margin to `+15 bps` above `min_cash_bps` and added a donor-trim pass that sells eligible non-breached asset classes with headroom above their own `min_bps + 100` to fund the `:MIN` cure buy.

## Entry 4 — RiskAgent Over-Trimming Non-Breaching Positions During Hard `max_position_weight` Cure
- **What was wrong**: During a hard `max_position_weight` breach (after mid-run rule tightening), `RiskAgent` trimmed all positions exceeding the 88% soft threshold (including compliant positions below the hard cap) down to 85% of the cap, unnecessarily draining `BOND` headroom and blocking subsequent sells of truly breaching bonds against `BOND min_bps`.
- **How diagnosed**: Observed in `test_mid_run_ruleset_change_logged_and_cured` where `CL_001` trimmed 4 compliant bonds below `6%` while leaving 2 breaching bonds at `8.85%` stuck against the `40%` `BOND` floor.
- **Fix**: During a hard `max_position_weight` breach, `RiskAgent` now trims only positions actually exceeding `hard_cap_val` (targeting `94%` of cap), reserving `89% -> 85%` soft trimming strictly for non-breached soft-trigger mode.

## Entry 5 — `DailyTurnoverRule` Pre-Trade vs. Post-Trade NAV Denominator Divergence
- **What was wrong**: `DailyTurnoverRule.evaluate` used `pre_nav_minor` when called inside `evaluate_order()`, whereas `inspect_portfolio()` (post-fill) evaluated against `post_nav_minor` (smaller by slippage + fee).
- **How diagnosed**: Caught by `BoundaryHuggingAgent` across 1.4M orders (`calm` & `high_vol`, seed 2, `CL_019` on day 170): `CL_019_d170_bnd_turn_over_5` landed within `1,417` minor units of `15% * pre_nav`, passed the gate, paid `17,914` minor units in fees, and exceeded `15% * post_nav` by `1,270` minor units in post-fill `inspect_portfolio()`.
- **Fix**: Standardized `DailyTurnoverRule` (and `tests/oracle.py`) to evaluate against `post_nav_minor` (`ctx.nav_minor()`), ensuring gate evaluation and post-fill inspection are 100% identical even at exact turnover boundaries (`0` active violations across all 1.4M boundary orders).
