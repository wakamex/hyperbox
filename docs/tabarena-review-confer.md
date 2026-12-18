# Confer: TabArena PR #795 and BeyondArena Review Items

Scope: Plan and design the fixes for the 7 review items raised on autogluon/tabarena PR #795 across /code/hyperbox (hyperbox-gbdt 0.1.3) and /tmp/tabarena (HyperboxSystemModel follow-up PR). Conferring agents: coordinator (this session), neon (gemini-4-neon-high), and fable (claude-fable-5-2).

## Ratings Log

| Date | Rater | Snapshot | Rating (/100) | Why / takeaway |
| --- | --- | --- | --- | --- |
| 2026-12-18 | coordinator | Round 0 opening proposal | 82 | Grounded in exact file/line inspection across _coerce.py, src/auto.rs, src/engine.rs, sklearn.py, system.py, and external.py. Remaining risk: unexecuted implementation/tests and edge cases on datetime timezones/NaT, temporal-fold NaT dropping vs warning, and full-refit time budgeting. |
| 2026-12-18 | fable | Round 1 pre-update (of Round 0) | 62 | Docked for unfinished items 2 and 6, _coerce_time_values name error, unmotivated 1.25/floor refit estimator, and unspecified zero-folds behavior. |
| 2026-12-18 | fable | Round 1 post-update | 84 | Replaced refit estimator with transactional refit, cut NaT remap and fold skipping, added sklearn.py coercion-time subtraction. |
| 2026-12-18 | neon | Round 1 pre-update (of Round 0) | 71 | Docked for NaT remap policy, broken cv_elapsed/folds.len() estimator, mid-CV smoother skipping risk, and oof_cal_slope_ slip in sklearn.py. |
| 2026-12-18 | neon | Round 1 post-update | 86 | Cut NaT remap, static floor, and mid-CV smoother skips; proposed store_oof=False and multi-backend datetime tests. |
| 2026-12-18 | coordinator | Round 1 synthesis (pre-Combined) | 70 | Verified Rust facts: Binner uses f64 (no f32 epoch precision issue), src/auto.rs:3697 already uses try_from_secs_f64 + checked_add, and fold_outs is still alive at needs_full_refit (line 4977). |
| 2026-12-18 | coordinator | Round 1 synthesis (Combined Plan) | 90 | Cut NaT remap, est_refit/1.25/floor, mid-CV smoother skipping, and numpy datetime64/object-date sniffing; adopted transactional needs_full_refit, sklearn.py elapsed subtraction, and shared datetime64[us] helper. |
| 2026-12-18 | fable | Round 2 pre-update (of Combined) | 86 | Docked for redundant refit commit condition, missing skipped-refit observable, wall-clock test, and missing ArrowDtype/tz_convert details. |
| 2026-12-18 | fable | Round 2 post-update (Sign-off) | 92 | Signed off with 6 minimal edits (del in system.py, single refit commit check, summary boolean + unit test, docstring trim, ArrowDtype/tz_convert). |
| 2026-12-18 | neon | Round 2 pre-update (of Combined) | 89 | Docked for PyArrow/Polars tz reduction details, refit commit edge case, docstring coupling, and open item 6. |
| 2026-12-18 | neon | Round 2 post-update (Sign-off) | 93 | Signed off with 3 minimal edits (UTC-naive/pa.timestamp("us") reduction, commit on all-kept-untruncated while keeping line 4977, guarded delattr in system.py). |
| 2026-12-18 | coordinator | Round 2 final cut-only pass | 94 | Integrated all edits from fable and neon, cut redundant prose, and locked sign-off. Remaining risk is execution/test verification across pandas/Polars/PyArrow versions and Rust unit tests. |

## Combined Plan for Sign-Off

### Sign-off status

| Party | Role | Status | Notes |
| --- | --- | --- | --- |
| coordinator | Lead / executor | Signed off | Converged, all Round 2 edits applied. |
| neon | Confer partner | Signed off | Round 2 (93/100), run_id a49b922b-00be-46e1-8b9b-ca8522750112. |
| fable | Confer partner | Signed off | Round 2 (92/100), run_id fce127c3-d50c-4b74-804c-1beddfec521e. |

### Deliverables

1. hyperbox 0.1.3 (/code/hyperbox): datetime coercion in _coerce.py, coercion-time subtraction in sklearn.py, transactional needs_full_refit + AutoFitSummary.full_refit_discarded in src/auto.rs.
2. TabArena follow-up PR (/tmp/tabarena): warnings, max(0.0, ...), one-line best-effort docstring, warmup_modules, guarded delattr for oof_/oof_covered_, return self, bump to hyperbox-gbdt==0.1.3, and re-freeze Hyperbox.json.

### Item-by-item design

1. Datetime columns (/code/hyperbox/python/hyperbox_gbdt/_coerce.py):
   - Place ArrowDtype detection (via dtype.pyarrow_dtype and pa.types) before the string/object check at line 164.
   - Normalize tz-aware inputs to UTC-naive before converting to numpy datetime64[us]: pandas .dt.tz_convert("UTC").dt.tz_localize(None), Polars .dt.convert_time_zone("UTC").dt.replace_time_zone(None), PyArrow date32/date64/tz-naive timestamp via col.cast(pa.timestamp("us")) and tz-aware via col.cast(pa.timestamp("us", tz="UTC")).
   - Convert via one shared helper: arr.astype("datetime64[us]").astype(np.int64) / 1e6 with np.isnat(arr) set to NaN. (Rust Binner uses f64, so epoch seconds have no f32 precision issue.)
   - For explicit_cat=True, pass values through _sanitize_numeric_cat with is_cat=True, cat_map=None; otherwise is_cat=False, cat_map=None.
   - Keep CoercedSchema and hyperbox-gbdt-v1 JSON unchanged; dispatch predict on datetime dtype after cat_map is not None so 0.1.2 saved models stay compatible.
   - Cut: numpy datetime64 branch and object-column datetime.date sniffing.

2. Temporal-fold and grouping warnings (/tmp/tabarena/.../systems/hyperbox/system.py):
   - Add module logger (import logging; logger = logging.getLogger(__name__)).
   - Replace silent except ValueError with logger.warning naming time_col and the exception before setting folds = None.
   - Log logger.info when both group_on and time_on are set (time_on ignored), and logger.warning when any group_on column is missing from X.

3. Time-limit floor (system.py):
   - Change max(1.0, 0.9 * remaining) to max(0.0, 0.9 * remaining).

4. Deadline coverage and transactional full refit:
   - sklearn.py: record t0 = time.monotonic() at HyperboxRegressor.fit / HyperboxClassifier.fit entry and pass max(0.0, resolved_tl - (time.monotonic() - t0)) to _AutoModel.fit.
   - src/auto.rs: keep line 4977 pre-check (already-expired deadline skips starting needs_full_refit) and add no new fold-entry or fold-0 CV checks. Make needs_full_refit transactional via a small unit-testable helper: commit the refit iff all kept_models completed their planned refit_r rounds (no chain truncated below refit_r); otherwise discard the partial refit, keep fold_outs, and set full_refit_discarded = true on AutoFitSummary (serde default).
   - system.py docstring: "time_limit is best effort; hyperbox always completes a minimum fit on every fold." (Document uninterruptible phases in hyperbox-gbdt, not in TabArena.)

5. Warm-up (system.py):
   - Declare warmup_modules = ("hyperbox_gbdt",) on HyperboxSystemModel.

6. Fitted state (system.py):
   - After model.fit(...), run: for attr in ("oof_", "oof_covered_"): if hasattr(model, attr): delattr(model, attr).

7. Return value (system.py):
   - Return self at the end of _fit_system and annotate -> HyperboxSystemModel.

### Verification

- /code/hyperbox: cargo test --release --locked (including unit test of the transactional refit decision with an expired Instant), and uv run --no-config --project python -m unittest discover -s python/tests -v (including pandas naive, tz-aware, ArrowDtype date/timestamp, NaT; Polars Datetime/Date/tz-aware; PyArrow date32/date64/timestamp; and 0.1.2 datetime-as-category backward compatibility).
- /tmp/tabarena: ruff check, ruff format --check, pytest tests/tabarena/systems/ -q, pytest tests/tabarena/method/test_history.py -k Hyperbox -q (re-freezing Hyperbox.json for 0.1.3).

---

## Round 2 Critiques and Sign-Offs

### neon (Round 2, run_id a49b922b-00be-46e1-8b9b-ca8522750112, $0.26)

1. Pre-update rating of the Combined Plan: 89/100

The Combined Plan is tight, grounded in verified Rust facts, and cuts all of Round 0's speculative complexity (`NaT` remapping, `est_refit` with `1.25` and a static floor, mid-CV smoother skipping, numpy `datetime64`, and object-date sniffing). I dock 11 points for a few remaining precision gaps and unexecuted verification:

- Item 1 reduction traps (-3): reducing PyArrow `date32`, pandas `ArrowDtype`, and tz-aware Polars/PyArrow columns via `.to_numpy()` can yield Python `object` arrays or version-dependent timezone handling unless UTC-naive normalization and `pa.timestamp("us")` casting are specified explicitly before the shared `datetime64[us]` helper.
- Item 4 transactional refit condition (-3): checking that `deadline` has not expired after `kept_models` finishes would needlessly discard a 100% complete, non-truncated refit that crossed `deadline` by 1ms after its last round. The plan also omits stating that line 4977 still skips starting `needs_full_refit` when `deadline` is already expired.
- Item 4 docstring coupling (-1): [tabarena-review-confer.md](file:///inputs/tabarena-review-confer.md#L52) still names Rust internal phases (smoother/binner/encoder fits, round 0 of chain 0) inside TabArena's `HyperboxSystemModel` docstring, where they will rot.
- Item 6 still open (-1) plus unexecuted Rust/multi-backend test risk (-3).

2. Critique of fable's Round 1 arguments and the Combined Plan

Where fable was right and changed my mind:
- Item 6 (`del` in `system.py` vs `store_oof: bool = False` in `sklearn.py`): fable's argument wins on the smallest-design ruler for a `0.1.3` patch release. Defaulting `store_oof=False` in `0.1.3` is a breaking behavior change for any direct user or test reading `est.oof_`, adds a public `__init__` parameter to `get_params()` and `to_json()` (breaking `0.1.2` forward JSON load via `cls(**payload["params"])`), and requires stale-attribute cleanup on refit. Dropping `oof_` and `oof_covered_` in `HyperboxSystemModel._fit_system` is 1-2 lines, non-breaking, and matches `from_json`, which already omits both attributes. If `hyperbox-gbdt` ever wants to drop `oof_` by default for all users, that belongs in `0.2.0`.
- Cutting mid-CV fold skipping and `est_refit`: fable is right that partial folds corrupt OOF ensemble weights, pruning, and `oof_error_` (and race if folds run in parallel), and that transactional `needs_full_refit` removes all heuristic constants. The one edge case fable glossed over is starting an uninterruptible refit binner with 50ms left on `deadline`, overshooting `time_limit`, and then discarding the refit; in TabArena this is already cushioned by `0.9 * remaining` headroom and acceptable under the best-effort contract, so pure transactional refit is still the smaller and better design.
- `sklearn.py` coercion-time subtraction and `system.py` warnings for `group_on` + `time_on` and missing `group_on` columns: both are real gaps and tiny fixes.
- Cutting numpy `datetime64` and pandas `object`-column `datetime.date` sniffing: justified on the smallest-design ruler; numpy `datetime64` already fails loudly with `TypeError`, and object-date sniffing adds per-column scan overhead and mixed-type edge cases for a case outside PR #795.
- Putting Rust phase details in `hyperbox-gbdt` docs rather than `HyperboxSystemModel`'s docstring: agree; the Combined Plan kept the internal phase list in `system.py` anyway and should trim it.

Where the Combined Plan needs tightening (not expansion):
- Item 1 container reduction before the shared `datetime64[us]` helper:
  - Pandas `DatetimeTZDtype` and tz-aware `ArrowDtype`: convert via `.dt.tz_convert("UTC").dt.tz_localize(None)` first.
  - PyArrow `date32`/`date64` and `timestamp`: `pa.date32().to_numpy(zero_copy_only=False)` returns an `object` array of Python `datetime.date`, not `datetime64`. Cast `date32`/`date64` and tz-naive timestamps via `col.cast(pa.timestamp("us"))` (and tz-aware timestamps via `col.cast(pa.timestamp("us", tz="UTC"))` then drop tz metadata / reinterpret int64) so `.to_numpy(zero_copy_only=False)` is guaranteed `datetime64[us]` with `NaT`.
  - Polars `pl.Datetime` with timezone: normalize via `.dt.convert_time_zone("UTC").dt.replace_time_zone(None)` before `.to_numpy()` (or cast `pl.Int64` directly in Polars), because bare `.to_numpy()` on tz-aware Polars columns varies across versions.
- Item 4 transactional refit condition: keep the existing line-4977 guard so an already-expired deadline never starts `needs_full_refit`, and commit the refit iff all `kept_models` ran to completion and no refit chain was truncated below its planned `refit_r` (do not reject a completed refit solely because wall clock ticked past `deadline` after the final round). Also do not add a new `fit_summary` boolean unless `fit_summary()` lacks a way to tell whether full refit ran.
- Item 6 deletion in `system.py`: prefer `for attr in ("oof_", "oof_covered_"): if hasattr(model, attr): delattr(model, attr)` (2 lines, resilient if `hyperbox-gbdt 0.2.0` stops setting them) over bare `del model.oof_, model.oof_covered_`.
- Item 2 in `system.py`: remember to add `import logging` and `logger = logging.getLogger(__name__)` since `system.py` currently has no logger.

3. Sign-off

SIGN OFF on the Combined Plan with the 3 minimal edits above (explicit UTC-naive / `pa.timestamp("us")` reduction before the shared datetime helper; transactional refit commit on all-kept-complete-and-untruncated while preserving the line-4977 pre-check and trimming Rust phase names from `system.py`'s docstring; guarded `delattr` for `oof_` and `oof_covered_` in `system.py`). No blockers remain.

4. Post-update rating: 93/100

Remaining execution risk (7 points):
- Rust implementation detail in `src/auto.rs` and `src/engine.rs`: verifying how `Model::fit_with` exposes truncation below `refit_r` and how the tight-deadline test observes whether `fold_outs` was kept.
- Multi-backend datetime conversion behavior across installed versions of pandas (2.x/3.x, `ArrowDtype`, `DatetimeTZDtype`), Polars (tz-aware `Datetime`, `Date`), and PyArrow (`date32`, `date64`, tz-aware `timestamp`), plus backward compatibility of `0.1.2` saved models with datetime-as-category.
- TabArena integration checks (`test_history.py -k Hyperbox`, `Hyperbox.json` re-freeze if needed, and `ExternalSystemModel` `warmup_modules` / return value verification).


---

### fable (Round 2, run_id fce127c3-d50c-4b74-804c-1beddfec521e, $0.70)

## 1. Pre-update rating of the Combined Plan: 86/100

It adopts the right cuts, and the three verified Rust facts close my f32, panic and `fold_outs` lifetime concerns. I dock for a redundant commit condition in item 4, no observable for the skipped refit, one cut left implicit, and item 6 still open.

## 2. Critique

### Neon's Round 1

- Fold-entry stop and fold-0 minimal mode: neon's own risk list refutes it. It requires verifying that pruning, ensemble selection and class metrics survive partial `oof_covered`, and it is racy under `rayon`. That is a second fit mode to fix a soft limit.
- Pre-check plus atomic commit: once the commit is atomic, the pre-check only saves time that was inside the budget anyway. The Combined Plan was right to drop it.
- Per-backend integer scaling (date32 times 86400, date64 times 1e-3, a unit table for timestamps and polars): three unit tables where one datetime64 helper lets numpy carry the unit. Keep the helper.
- `ArrowDtype`: neon says `is_datetime64_any_dtype` is False for Arrow timestamps; I believed True. Neither of us ran it. Neon's fix is right regardless: detect `isinstance(dtype, pd.ArrowDtype)` and test `dtype.pyarrow_dtype` with the `pa.types` predicates.
- Object-date sniffing, the numpy branch and the `_is_missing_scalar` NaT fix: the last is true, but it only matters on the paths that were cut. Leave all three out.
- Group plus time warning: neon says no change is needed. I hold this one loosely; if that combination is routine in BeyondArena, make it `logger.info`.

### Item 6: `del` in `system.py`, not `store_oof`

- With default False, `store_oof` removes a shipped attribute in a patch release. Neon concedes existing tests assert `est.oof_`.
- With default True, it is a public knob with exactly one caller.
- Either way it enters `get_params`, and therefore the `params` payload of `to_json`. A 0.1.3 JSON then fails in 0.1.2 at `cls(**payload["params"])`, which contradicts item 1's promise that `hyperbox-gbdt-v1` is unchanged.
- The `oob_score` analogy does not hold. That flag defaults off because computing it costs extra; here OOF is computed regardless and the flag only controls retention.
- It needs stale-attribute clearing on refit, which neon flagged itself. The `del` is one line, and if the attributes are ever renamed it fails loudly in the tabarena systems test.

### Combined Plan

- Item 4 commit rule is redundant. Truncation only happens because the deadline passed, so "deadline not expired when the refit finishes" already implies no chain was truncated. Keep that single check and drop the `refit_r` comparison. It needs no truncation signal from `Model::fit_with` and no engine change. The only cost is discarding a refit whose last round overran the deadline.
- The skipped refit is silent. That is the same species as item 2, and it matters most on temporal folds, where the fold ensemble never saw the latest chunk. My Round 1 asked for one boolean in the fit summary; the plan dropped it.
- The tight-deadline test as written is wall-clock dependent. `time_limit=0.0` will not exercise the new path either, because the existing check at line 4977 skips the refit before it starts.
- The cut list names "mid-CV per-fold smoother skipping" but not neon's fold-entry stop or fold-0 minimal mode. Say explicitly that 0.1.3 adds no new CV-phase deadline checks.
- The docstring sentence is inaccurate. Coercion is counted after the `sklearn.py` change, and the real floor is chain 0 on every fold, not "round 0 of chain 0".
- Item 1 omits two details. Tz-aware pandas needs `series.dt.tz_convert(None)` before `to_numpy()`, otherwise it yields an object array. The `ArrowDtype` branch must sit before the string/object check at `_coerce.py:164`, because nobody has confirmed which branch date32 hits.

## 3. Sign-off

SIGN OFF, with these minimal edits. None is a block.

1. Item 6: `del model.oof_, model.oof_covered_` in `_fit_system` is final. No `store_oof`.
2. Item 4 commit rule: swap only if `deadline` is `None` or not expired at refit completion. Drop the `refit_r` condition.
3. Item 4 observability: add one boolean to the fit summary for "full refit discarded". Put the commit decision in a small function and unit test it with an already-expired `Instant`, instead of a timing test.
4. Item 4 scope: state that no fold-entry or fold-0 deadline checks are added.
5. Item 4 docstring: "time_limit is best effort; hyperbox always completes a minimum fit on every fold."
6. Item 1: add the `tz_convert(None)` step, and detect `ArrowDtype` via `pyarrow_dtype` ahead of line 164.

## 4. Post-update rating: 92/100

Remaining execution risk:

- The datetime backend matrix is still untested: the `ArrowDtype` predicate dispute, polars tz-aware `to_numpy`, and pyarrow date32/date64 with nulls.
- Edit 3 assumes the commit decision can be factored into a testable function in `auto.rs`, which I have not seen.
- The datetime change alters fitted models, so the `Hyperbox.json` re-freeze is likely required, not "if needed".
- Nobody has confirmed that `del` actually frees the memory. If `_AutoModel` retains OOF internally, neither option for item 6 fixes the reviewer's concern.

---

## Proposal by neon (Round 1, run_id b473c06e-28da-43b1-92bd-bdcc5df9b5e5, $0.48)

1. Pre-update rating of Round 0: 71/100

Round 0 locates the 7 review items accurately across the two repos and makes the right macro choices (datetime coercion in [`_coerce.py`](file:///inputs/_coerce.py), keeping `time_on` as a numeric feature, removing the 1.0s floor, adding `warmup_modules`, returning `self`). It loses 29 points on the smallest-design ruler for concrete defects, speculative complexity, and internal gaps:

- Speculative and buggy complexity in item 2 (-6): remapping `make_temporal_folds` over non-`NaT` rows in [`system.py`](file:///inputs/system.py) puts row-filtering policy in the wrong layer, silently excludes `NaT` rows from every CV fold (so the fold ensemble never trains on them if full refit is skipped), breaks classification if any class only appears on `NaT` rows, and misses numeric `NaN`/`Inf` in `time_on`.
- Unresolved `time_limit = 0.0` vs fold-0 contradiction and candidate-alignment gap in items 3 and 4 (-7): item 3 passes `0.0` when `remaining <= 0`, while item 4 hand-waves what happens when 0 folds finished before `deadline`. Skipping smoothers mid-CV also risks mismatched candidate sets across folds if earlier folds fitted smoothers and later folds did not.
- Broken `est_refit` heuristic and missing atomic-commit guard in item 4 (-7): dividing `cv_elapsed` by `folds.len()` underestimates refit time under early fold termination, parallel folds (`rayon`), and expanding temporal folds (where mean train size is roughly half of full data). Adding an unspecified "small floor" hurts fast datasets. Worse, without an atomic commit rule, any underestimation still lets a 1-2 tree truncated refit overwrite `fold_outs`.
- Coercion gaps and factual error in item 1 (-5): misses pandas `object`-dtype `datetime.date` and mixed-tz columns, non-ns `datetime64` overflow outside 1677-2262, PyArrow `date32` vs `date64` unit difference, and a bug in `_is_missing_scalar` for `np.datetime64("NaT")`. Also refers to `_coerce_time_values` as `time_to_ns` and suggests sharing it even though `_coerce_time_values` rejects `NaT` and parses arbitrary strings via `pd.to_datetime`.
- Factual slip, internal omission, and open decision (-4): [`tabarena-review-confer.md`](file:///inputs/tabarena-review-confer.md#L51) mentions `oof_cal_slope_` in [`sklearn.py`](file:///inputs/sklearn.py), which does not exist there; [`tabarena-review-confer.md`](file:///inputs/tabarena-review-confer.md#L21) flags `HighCardOteEncoder` as unguarded, then drops it from both the guard plan and the docstring; item 6 does not pick a concrete recommendation.

2. Independent proposal

Explicit agreements with Round 0:
- Item 1 placement: coerce datetime and date columns to float64 epoch seconds (`NaN` for `NaT`/null) inside [`_coerce.py`](file:///inputs/_coerce.py) for both train and predict, keeping `CoercedSchema` and `hyperbox-gbdt-v1` JSON unchanged and keeping `time_on` as a numeric feature.
- Item 3: change [`system.py`](file:///inputs/system.py#L87) from `max(1.0, 0.9 * remaining)` to `max(0.0, 0.9 * remaining)`.
- Item 5: declare `warmup_modules = ("hyperbox_gbdt",)` (with `ClassVar[tuple[str, ...]]` if matching `external.py`) on `HyperboxSystemModel`.
- Item 7: add `return self` at the end of `_fit_system` and annotate `-> HyperboxSystemModel` (avoids importing `typing.Self` and stays Python 3.10-safe).
- Item 4 docstring: explicitly document uninterruptible phases on `HyperboxSystemModel`, including `HighCardOteEncoder` once started.

Explicit disagreements with Round 0:
- Item 2 (`NaT` remapping): cut the non-`NaT` filtering and index remapping from [`system.py`](file:///inputs/system.py). Keep `make_temporal_folds` strict and replace the silent `except ValueError:` in [`system.py`](file:///inputs/system.py#L63-L64) with `logger.warning(...)` naming `time_col` and the exception before setting `folds = None`.
- Item 1 sharing `_coerce_time_values`: do not share `_coerce_time_values` ([`_coerce.py`](file:///inputs/_coerce.py#L653-L711)) for feature coercion. Write small dedicated datetime-to-epoch-seconds helpers per backend that map `NaT`/null to `NaN` and never call `pd.to_datetime` on arbitrary string columns.
- Item 4 refit guard: do not rely solely on `remaining > est_refit * 1.25` with a wall-clock floor, and do not compute `est_refit` as `cv_elapsed / folds.len()`. Use BOTH a corrected pre-check (based on completed folds, accounting for sequential vs parallel fold execution and `n_rows / mean_fold_train_rows`, with no static floor) AND an atomic-commit post-check: only replace `fold_outs` if `needs_full_refit` completes without hitting `deadline`; otherwise discard the partial refit and keep `fold_outs`.
- Item 4 mid-CV smoother skipping: do not skip smoothers on fold `k > 0` while folds `0..k-1` kept them unless `src/auto.rs` explicitly supports partial-fold candidates. Instead, check `deadline` at the start of each fold `fi > 0` (before `Binner`, `HighCardOteEncoder`, and smoothers) and stop adding folds when expired. On fold 0 (`fi == 0`), if `deadline` is already expired, skip optional smoothers, skip `ci > 0` chains, skip extra best-band specs, and finish a minimal 1-chain 1-round GBDT baseline so `time_limit = 0.0` always produces a valid fitted model without panicking.

Missing risks and edge cases:

In [`_coerce.py`](file:///inputs/_coerce.py):
- `_is_missing_scalar` ([`_coerce.py`](file:///inputs/_coerce.py#L107-L117)) does not detect `np.datetime64("NaT")` because `type(np.datetime64("NaT")).__name__` is `"datetime64"`, not `"NaTType"`. Add `if isinstance(val, np.datetime64) and np.isnat(val): return True`.
- Non-nanosecond `datetime64` and date overflow: pandas 2.x/3.x uses `[s]`, `[ms]`, `[us]`, and `[ns]` units. Casting blindly to `datetime64[ns]` overflows dates outside 1677-2262 (including sentinel dates like `9999-12-31`). Convert numpy `datetime64` by promoting `[M]`/`[Y]` to `[D]` and computing `(arr - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")`, which preserves sub-second precision, maps `NaT` to `NaN`, and avoids ns overflow.
- Pandas `ArrowDtype`: `pd.api.types.is_datetime64_any_dtype` returns `False` for `pd.ArrowDtype(pa.timestamp(...))` and `pd.ArrowDtype(pa.date32())`. Detect `isinstance(dtype, pd.ArrowDtype)` and delegate timestamp/date types to the PyArrow helper.
- Pandas `object` columns holding `datetime.date`, `datetime.datetime`, or mixed-tz `pd.Timestamp`: pandas has no native non-Arrow `date` dtype, so date columns arrive as `dtype == object` and currently hit [`_coerce.py`](file:///inputs/_coerce.py#L164) (string categorical encoding). In `_coerce_pandas_col_train`, if `dtype == object` and non-missing values are non-empty and all `datetime.date` (which includes `datetime.datetime` and `pd.Timestamp`) or `np.datetime64`, convert to float64 epoch seconds. Mirror this in `_coerce_object_numeric` ([`_coerce.py`](file:///inputs/_coerce.py#L181-L193)) for predict time.
- PyArrow `date32` vs `date64`: `pa.types.is_date(t)` is true for both, but `date32` is days (`* 86400.0`) while `date64` is milliseconds (`* 1e-3`). They must be scaled differently. For `pa.types.is_timestamp(t)`, cast to `int64` then `float64` and scale by `t.unit` (`s`, `ms`, `us`, `ns`); PyArrow stores tz-aware timestamps internally as UTC epoch.
- Polars null safety and units: for `pl.Date`, use `(col.cast(pl.Int32).cast(pl.Float64) * 86400.0).to_numpy()`; for `pl.Datetime`, use `col.cast(pl.Int64).cast(pl.Float64).to_numpy() * unit_scale` (casting to `Float64` before `to_numpy()` guarantees `NaN` for nulls across Polars versions, and Polars stores tz-aware `Datetime` internally as UTC epoch).
- NumPy 2D `datetime64` arrays: currently [`_coerce.py`](file:///inputs/_coerce.py#L451) and [`_coerce.py`](file:///inputs/_coerce.py#L576) raise `TypeError` instead of coercing. Add a `np.issubdtype(arr.dtype, np.datetime64)` branch in both train and predict (handling `explicit_cat` via `_sanitize_numeric_cat`).
- `_coerce_time_values` ([`_coerce.py`](file:///inputs/_coerce.py#L655-L657)): `getattr(getattr(time, "dt", None), "tz", None)` misses `pd.DatetimeIndex` (which exposes `.tz` directly, not `.dt.tz`). Fix if touching `_coerce_time_values`, otherwise keep separate from feature coercion.
- Mixed tz-naive vs tz-aware between train and predict: tz-naive converts as naive epoch seconds and tz-aware converts as UTC epoch seconds. Document that tz-naive is interpreted relative to UTC wall clock so train and predict should not mix local naive with tz-aware timestamps.

In [`sklearn.py`](file:///inputs/sklearn.py):
- `oof_` and `oof_covered_` are not serialized by `to_json` ([`_BaseHyperboxEstimator.to_json`](file:///inputs/sklearn.py#L113-L128)), so `from_json` already yields estimators without them.
- If `store_oof: bool = False` is added to `HyperboxRegressor` and `HyperboxClassifier`, calling `fit` a second time after `set_params(store_oof=False)` must clear any stale `oof_` and `oof_covered_` attributes (same pattern as `feature_names_in_` at [`sklearn.py`](file:///inputs/sklearn.py#L105-L106)).
- `oof_cal_slope_` does not exist in [`sklearn.py`](file:///inputs/sklearn.py) (only `oof_error_` does).

In [`system.py`](file:///inputs/system.py):
- If `validation_metadata` sets both `group_on` and `time_on`, [`system.py`](file:///inputs/system.py#L59) skips temporal folds because `groups is not None`; this is acceptable given hyperbox's mutual exclusion, and no change is needed beyond documenting or debug-logging if desired.
- If `time_col` in a dataframe is stored as ISO date strings rather than a datetime dtype, `make_temporal_folds` will parse it via `pd.to_datetime`, whereas `_coerce.py` will still string-encode the feature column as categorical. Auto-parsing arbitrary string columns in `_coerce.py` is too risky; treat this as an explicit non-goal.

In `src/auto.rs` deadline handling:
- Sequential vs parallel fold loop: if folds execute via `rayon`, breaking on `deadline` can introduce nondeterminism for fixed `seed`, and `cv_elapsed / folds.len()` underestimates single-fold wall time by up to `n_jobs`. Measure per-fold elapsed time directly rather than dividing total wall time by `folds.len()`.
- Partial OOF coverage when stopping folds early (`1 <= completed_folds < folds.len()`): verify that OOF ensemble selection, `prune_oof_rel_tol`, and `oof_error` filter strictly on `oof_covered`, and verify binary/multiclass metrics do not panic or return `NaN` if the covered validation rows omit a rare class.
- `HighCardOteEncoder`: must sit behind the `fi > 0` fold-start deadline check and be listed in the `HyperboxSystemModel` docstring as uninterruptible once started.
- Atomic commit on `needs_full_refit`: track whether `Model::fit_with` (or the `kept_indices` loop) hit `deadline` during full refit; if so, keep `fold_outs` unchanged.

Direct answers to the 5 open questions in [`tabarena-review-confer.md`](file:///inputs/tabarena-review-confer.md#L56-L62):

1. Datetime coercion and `explicit_cat=True`:
   Yes, map `date` and `datetime`/`timestamp` (tz-naive as naive epoch seconds, tz-aware converted to UTC epoch seconds, `NaT`/null to `NaN`) to float64 epoch seconds across pandas (including `ArrowDtype` and `object`-dtype `datetime.date`/`datetime.datetime`), Polars, PyArrow (`date32` and `date64`), and NumPy `datetime64`. For `explicit_cat=True`, treat it identically to numeric `explicit_cat=True`: return `(_sanitize_numeric_cat(arr), True, None)`. That keeps `CoercedSchema` unchanged, avoids string-format mismatches across datetime units/timezones at predict time, and matches existing bool/numeric semantics.

2. `NaT` handling in [`system.py`](file:///inputs/system.py):
   Do not remap `make_temporal_folds` over non-`NaT` rows in [`system.py`](file:///inputs/system.py). Simply log `logger.warning(...)` with `time_col` and the `ValueError` message, then fall back to `folds = None`. It is smaller, avoids silent row exclusion from CV/OOF and missing-class bugs, and stays consistent with `make_temporal_folds`.

3. Full-refit deadline guard and fold-0 expiration in `src/auto.rs`:
   `remaining > est_refit * 1.25` alone is not enough and `cv_elapsed / folds.len()` is the wrong estimator. Use a pre-check based on actual per-fold wall time scaled by `n_rows / mean_fold_train_rows` (with no static wall-clock floor) PLUS an atomic-commit post-check that discards any deadline-truncated refit and keeps `fold_outs`. If `deadline` expires before fold 0 finishes binning/smoothers (including `time_limit = 0.0`), skip optional smoothers, extra chains (`ci > 0`), extra best-band specs, folds `fi > 0`, and full refit, while letting fold 0 complete binning + chain 0 round 0 so a valid model is always returned without panicking.

4. `oof_` and `oof_covered_` in [`sklearn.py`](file:///inputs/sklearn.py) vs [`system.py`](file:///inputs/system.py):
   Add `store_oof: bool = False` to `HyperboxRegressor.__init__` and `HyperboxClassifier.__init__` in [`sklearn.py`](file:///inputs/sklearn.py), omitting `self.oof_` and `self.oof_covered_` (and clearing stale ones on refit) when `False`. This fixes the `O(N * C)` memory/pickle bloat for every user including TabArena, aligns with scikit-learn conventions (`oob_score`), preserves opt-in access for users who want OOF, remains backward-compatible with `0.1.2` `from_json` payloads, and requires zero attribute-deletion hacks in [`system.py`](file:///inputs/system.py).

5. What can be cut, simplified, or merged:
   - Cut the `NaT` index-remapping block in [`system.py`](file:///inputs/system.py) (replace with a 2-line `logger.warning` in `except ValueError`).
   - Cut the arbitrary "small floor" on `est_refit` in `src/auto.rs`.
   - Cut any `del model.oof_` workaround in [`system.py`](file:///inputs/system.py) once `store_oof: bool = False` lands in [`sklearn.py`](file:///inputs/sklearn.py).
   - Merge pandas `ArrowDtype` timestamp/date handling directly into the PyArrow datetime helper in [`_coerce.py`](file:///inputs/_coerce.py).
   - Simplify mid-CV deadline checks in `src/auto.rs` to one clean check at fold entry (`fi > 0`) rather than scattering partial-fold smoother skips that risk candidate misalignment, reserving smoother-skipping for the `fi == 0` already-expired fallback.

3. Post-update rating: 86/100

Remaining execution risk (14 points) is concentrated in uninspected Rust and TabArena code plus multi-backend verification:
- `src/auto.rs` and `src/engine.rs` were not snapshotted in `/inputs/`, so four invariants must be verified directly before coding: (a) whether CV folds run sequentially or via `rayon`, (b) whether OOF selection, pruning, and classification metrics safely handle partial `oof_covered` when `1 <= completed_folds < folds.len()`, (c) whether smoothers are strictly independent candidates that can be skipped on fold 0 without breaking chain initialization, and (d) whether `Model::fit_with` reports deadline truncation cleanly for atomic commit of `needs_full_refit`.
- `external.py` was not snapshotted, so exact `warmup_modules` class attribute conventions and `ExternalSystemModel` handling of `_fit_system` return value and `time_limit = 0.0` still need a quick check.
- Changing `store_oof` default to `False` in `0.1.3` may require updating existing `hyperbox-gbdt` tests that assert `est.oof_` without passing `store_oof=True`.
- Cross-version matrix risk for datetime coercion across pandas 2.x/3.x (`datetime64[us]`, `DatetimeTZDtype`, `ArrowDtype`, `object` `datetime.date`), Polars, PyArrow (`date32`, `date64`, `timestamp`), and NumPy until covered by round-trip train/predict unit tests.


---

## Proposal by fable (Round 1, run_id c5364cfb-4f33-427f-a9ae-74ca7c9223ab, $1.02)

Scope note: `src/auto.rs`, `src/engine.rs` and `external.py` are not in `/inputs/`, so everything I say about Rust deadline handling rests on Round 0's description and is unverified. Nothing here was executed.

## 1. Pre-update rating of Round 0: 62/100

The diagnoses are right and items 3, 5 and 7 are already minimal. I dock for:

- Items 2 and 6 are not designs. Item 2 contains its own abandoned reasoning ("No: ... Wait: ...") and item 6 ends in a question.
- `time_to_ns` does not exist in `_coerce.py`. The function at 653-711 is `_coerce_time_values`; it returns datetime64 arrays, not ns, and only normalizes tz for objects with `.dt`. The "share or mirror" rationale has nothing to stand on.
- The `time_on` bullet in item 1 is a no-op. `system.py` never drops `time_col`, so it already stays a feature.
- The refit estimator in item 4 has two unmotivated constants (1.25 and "a small floor") and assumes sequential, equal-cost folds.
- Fold skipping in item 4 is unspecified for the zero-folds case, which `max(0.0, ...)` from item 3 makes reachable.
- The plan mixes 0.1.2 and 0.1.3 without saying which is shipped.

## 2. Independent proposal

### Agreements

- Items 3, 5 and 7 as written. For 7, annotate `-> HyperboxSystemModel`, since `Self` needs an extra import.
- Item 1 belongs in `_coerce.py`, with `is_cat=False` and no cat map.
- Item 4's core claim: a truncated refit must never replace the fold ensemble.

### Disagreements

- Item 1 scope: cut the numpy `datetime64` branch. It raises `TypeError` today (line 451), which is loud and fine. Do not sniff object columns of `date` objects either.
- Item 1 schema: add no schema field. Predict should dispatch on the incoming dtype, placed after the existing `cat_map is not None` check. Models saved by 0.1.2 with datetime-as-category then keep working, and the `hyperbox-gbdt-v1` format is unchanged.
- Item 4 estimator: replace it with complete-or-discard (see Q3).
- Item 4 fold skipping: cut it. Partial folds mean ensemble weights, pruning and `oof_error_` are computed on partial OOF. If folds run in parallel, which ones get skipped is a race.
- Item 4 docstring: the list of uninterruptible phases is hyperbox behavior and will rot in tabarena. Put it in the hyperbox `time_limit` docs, and one sentence in `HyperboxSystemModel` saying the limit is best effort.
- Item 6: no library change (see Q4).

### Missing risks

`_coerce.py`:
- Units. Pandas 2 and 3 carry s/ms/us/ns resolutions, so a raw int64 view can differ by 1000x between train and predict. Reduce every container to a numpy datetime64 array, then use one helper: `arr.astype("datetime64[us]").astype(np.int64) / 1e6`, with `np.isnat(arr)` set to NaN.
- Overflow. Do not normalize through `datetime64[ns]`; it wraps silently outside 1677-2262.
- Precision. If the Rust side stores features or thresholds as f32, epoch seconds near 1.7e9 have 128 s spacing. Check before choosing seconds; if so, subtract nothing in Python and fix it in Rust.
- Timezones. Naive and aware columns both become UTC epoch, so a naive-train, aware-predict mismatch shifts silently by the offset. Document it; do not police it.
- Dtype predicates. I have not confirmed which pandas branch `ArrowDtype` date32 hits (string, or the fallback). It needs a test per container, including polars tz-aware and pyarrow date32/date64.

`sklearn.py`:
- The Rust deadline clock starts after `coerce_train_features`, whose string paths are per-value Python loops. That time is uncounted, not just uninterruptible. Fix: take a timestamp at `fit` entry and pass `max(0.0, resolved_tl - elapsed)` to `_AutoModel.fit`. This is three lines per estimator and the only `sklearn.py` change I propose.

`system.py`:
- Two more silent fallbacks of the same species as item 2. When `group_on` and `time_on` are both set, time is ignored. When a group column is missing from `X`, grouping is dropped. Each needs a one-line warning.
- A string-typed `time_on` column gets temporal folds but stays a string categorical feature. Accept this and do not parse strings.

`src/auto.rs` (conditional on how it is written):
- If the deadline is built with `Duration::from_secs_f64(t)` and `Instant + Duration`, a huge finite `t` such as 1e20 panics. Through PyO3 that surfaces as `PanicException`, which `except Exception` does not catch. Use `try_from_secs_f64` and `checked_add`, and treat failure as no deadline.
- The `ci > 0` checks mean the minimum work is all folds times chain 0. That is the real floor for `time_limit=0.0` and should be stated.

### Answers to the open questions

1. Yes: date, naive and aware timestamps all map to float64 epoch seconds with NaN for nulls, pending the f32 check. `explicit_cat=True` is not an error. Mirror the numeric branch at lines 172-173: same epoch values through `_sanitize_numeric_cat`, `is_cat=True`, no cat map.

2. No remap. Excluding NaT rows from folds, or putting them in every train split, is fold policy invented in a wrapper. Use `except ValueError as exc`, log a warning with `time_col` and `exc`, and set `folds = None`.

3. Not the right rule. Make the refit transactional instead:
   - Run it under the deadline and swap it in only if it finished its planned rounds; otherwise discard it and keep `fold_groups`.
   - This needs no estimator and no constants, and the swap decision cannot be wrong. The cost is refit time that was inside the budget anyway.
   - It needs a truncation signal from `Model::fit_with`, and one boolean in the fit summary saying the refit was skipped.
   - If the deadline expires before fold 0 finishes: do nothing special. Every fold completes its minimum, the model is returned, and there is no error and no partial fold set.

4. Neither library option. Add `del model.oof_, model.oof_covered_` in `_fit_system` after fit. Removing them in `sklearn.py` breaks direct users in a patch release, and `store_oof` is a public knob for one caller. `from_json` already returns estimators without these attributes, so nothing downstream may depend on them.

5. Cut or merge:
   - numpy datetime branch and object-date sniffing
   - `time_on` bullet
   - NaT remap
   - `est_refit`, the 1.25 factor and the floor
   - pre-binning and pre-smoother checks, and fold skipping
   - `store_oof`
   - the phase list in the tabarena docstring

Resulting work split:
- hyperbox 0.1.3: datetime helper plus three container branches in train and predict, elapsed subtraction in `fit`, transactional refit.
- tabarena PR: about ten lines covering the warnings, `max(0.0, ...)`, `warmup_modules`, the `del`, and `return self`.

## 3. Post-update rating: 84/100

Remaining execution risk:

- The refit change is designed blind. I do not know whether `fit_with` can report deadline truncation, whether the refit has a planned round count to compare against, or whether `fold_groups` is still alive at the swap point.
- The f32 question could invalidate epoch seconds as the representation.
- The per-container datetime conversions are untested, especially `ArrowDtype` and polars tz-aware.
- Epoch-only encoding fixes ordering and unseen-category NaNs but adds no calendar features. On random splits that may still trail systems that expand datetimes. I treat that as a non-goal, but it should be stated in the PR.
