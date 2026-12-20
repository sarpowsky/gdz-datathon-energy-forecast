# Leaderboard ledger

The only fold-to-test calibration that exists. **Tracked deliberately** — at the
time the rest of `docs/`, `NEXT-STEPS.md` and `submissions/` were untracked,
which is how this table drifted into four mutually inconsistent versions before
2026-08-28.

*First actually committed 2026-08-30, in the same commit as the `.gitignore`
negation that permits it.* Between 2026-08-28 and then this header asserted a
tracking status the repository did not have, and the un-ignore rule existed only
in one working tree — so a fresh clone would have dropped both the file and any
evidence it was meant to survive. That is the exact failure mode this file was
un-ignored to prevent, reproduced one level up. **Commit the ledger in the same
session you write a row into it.**

One row per Kaggle notebook run. Record it at upload time, not later.

*Publication note.* This file was a working log. It cites `NEXT-STEPS.md` and
`NEXT-SESSION.md`, the project's day-to-day notes, which are not published.
Every such citation backs a claim that is already stated here in full. Paths
under `models/_an/` in the original log now live in `analysis/`.

| # | date | recipe (delta from the previous best) | feats | RMSLE (public) | private |
|---|---|---|---|---|---|
| 1 | 2026-08-25 | 63 leaves, 1200 rounds, no blend, `noagri` | 145 | 1.06963 | – |
| 2 | 2026-08-26 | 31 leaves, 800 rounds, blend α=0.7 | 152 | 1.09317 | – |
| 3 | 2026-08-26 | 31 leaves, 2000 rounds, no blend, `noagri` | 152 | 1.06782 | – |
| 4 | 2026-08-27 | #3 + the **full** agronomic block (`--features all`) | ~179 | 1.06807 | – |
| 5 | 2026-08-27 | #3 + `agrilite` + nested prior + `COLD_PRIOR=0.0` | 152 | 1.05316 | – |
| 6 | 2026-08-28 | #5 + `PRIOR_ACTIVE_DAYS = 91` (prior fitted on the active fleet) | 152 | **1.04236** | – |
| 7 | 2026-08-29 | #6 + `DROP_COLD_TRAIN` (cold rows out of the training frame) | 152 | 1.05094 | – |
| 8 | 2026-08-30 | #6 + ordinal `guc` + `tanim_len` in `g_nested_active` | 152 | **1.04212** | – |
| 9 | 2026-08-31 | #8 + `BOUNDARY = True` (partial-read shift on 4,764 rows) | 152 | 1.04214 | – |
| 10 | 2026-08-31 | #8 + **5-seed log-space average** (§k) | 152 | **1.03992** | – |
| 11 | 2026-09-01 | #10 + `ROUNDS` 2000 → 3000 | 165† | 1.03996 | **1.03576** |

† **The `feats` column is stale from #5 onward and 165 is the measured value.**
`len(cols)` — the list actually handed to LightGBM at
`build_kaggle.py:263` — prints **165** at the real cutoff, and §k reports 165
independently. The recipe's feature count did **not** change between #10 and
#11; only `ROUNDS` did. The historical 152s are left as recorded because
reconstructing each upload's count would mean rebuilding each frame, but they
should not be copied into the jury notebook's board table at conversion time.

## Final result (competition closed)

| board | RMSLE | rank |
|---|---|---|
| **private** | **1.03576** | **91 of 493 teams** |
| public | 1.03996 | 98 |

**The private score came from #11**, the `ROUNDS = 3000` arm. This was
confirmed on the Kaggle Submissions page after the competition closed. The
public figure reported with the final standing, 1.03996, is also #11's. The
nominated slate was {#10, #11}. #10's private score was not recorded; the `–`
cells in the table mean *not recorded*, not *not scored*.

**Consequence for the repository: the final recipe is #11.** That is #10's
recipe with `ROUNDS = 3000`, and the Kaggle notebook ships it. This reverses the
post-#11 revert to 2000 described in "Consequence for the shipped artefact"
below. The revert was right on what was known at the time: the two arms
could not be told apart on the public board, and 2000 trains 1.77× faster.
The private board says which arm produced the result. It does not say which
arm is better, because #10's private score is missing.

The private score is 0.0042 better than the public one. A single score's
sampling sd is 0.029–0.064 depending on the public share ("Leaderboard noise,
measured" below), so a public/private gap this small is not evidence about the
model.

## #6: the first transfer estimate that landed

Predicted **−0.005 to −0.012** (§4a, discount applied); realised **−0.01080**.
Inverting it onto the 22.2% cold share, the test's cold RMSLE went
**1.8690 → 1.8415, a gain of −0.0275** — against the fold harness's −0.0264 on
`dec_mar_2026` and a five-cutoff range of −0.022 to −0.038. Near-exact.

The contrast with #5 is the lesson worth keeping. #5's estimate came from a
*fold-relative* gain and was 50% optimistic even at its conservative end. #6's
came from a **model-free measurement whose mechanism (churned-fleet fraction)
could be evaluated directly at the real cutoff, and whose 13.8% interpolated
between measured points rather than extrapolating beyond them.** Prefer that
shape of evidence.

The balance did not move: cold start is still **60–69%** of squared error.

## #10: the seed average landed at 1.03992, and it is still not a test

**Predicted −0.00147 (k=5, σ=0.0701), realised −0.00220.** Best score on record,
and the first move larger than 0.001 since #6. Read it carefully, because it is
easy to read wrongly.

**It still fails gate 2.** 0.00220 is **1.76σ** of paired noise at a 100% public
board and **0.80σ** at 20% — under the 2σ bar both ways. The pre-registration
said *ship it, do not call it a test, do not update the framework on the result*,
and that stands unchanged now that the result is favourable. **This is not a
ninth classified call. The record remains 8 of 8.** Counting a pre-registered
non-test as a success the moment it looks good is precisely the inflation this
framework exists to catch, and the temptation is stronger here than it was for
`--boundary` only because the number came out the other way.

**The 1.5× over-performance is not evidence of anything.** Inverting the realised
gain gives an implied σ of **0.0858** against the measured 0.0701 — and 0.0858
sits **inside the measured σ's own 5-seed sampling band of [0.0453, 0.0949]**
(chi, 4 df, ±35%). The gap between predicted and realised is **0.58σ** of board
noise. No mechanism needs inventing; a five-seed estimate of a standard
deviation is simply this imprecise. Had the notebook not been forced to share
its binning — which *narrows* diversity — the point estimate would have been a
little higher still, which is the direction observed.

**What it does settle, and this part is real.** The sign of a variance reduction
is guaranteed by construction, unlike every bias correction on this board:
averaging k draws cannot raise the expected squared error. So #10's superiority
over #8 does **not** rest on reading a 1.76σ public delta — it rests on the
mechanism. That distinction is what makes the nomination below safe.

**Nomination, revised: #10.** And note the second slot changes shape. #10 is the
seed average *of #8's own recipe*, so it **dominates #8 in expectation** — a
slate of {#10, #8} spends the second slot on a strictly dominated option. The
second slot should hold a genuinely *different* recipe (a capacity arm), not the
single-seed draw #10 was built from.

## #11: ROUNDS 2000 → 3000, and the sign is deliberately NOT predicted

**Pre-registered before the upload.** Recipe is #10 exactly — `agrilite`,
31 leaves, lr 0.02, `feature_fraction` 0.7, `COLD_PRIOR = 0.0`,
`BOUNDARY = False`, `SEEDS = [42, 7, 1337, 2024, 99]` — with the single constant
`ROUNDS` moved 2000 → 3000.

**This is not a ninth classified call, and it cannot become one.** It fails all
three gate-1 clauses, not one: (a) the evidence is a fold-score curve, not a
model-free measurement; (b) "optimal round count" is not measurable at the real
cutoff, because there are no targets there; (c) the real cutoff extrapolates on
both axes — 3,537,347 rows against fold ranges of 430,620 and 1,731,182, and an
Apr–Jul season no fold covers. **The record stays 8 of 8 whatever this scores.**

It is spent anyway, and §k's corrected framework is exactly why: with slots
spare, gate 2 binds and candidates rank by **effect size, not confidence**. The
fold deltas here are 5–10× the entire #6→#8→#9 spread, so this is readable in a
way that nothing else in the queue is.

### The measurement that changed the reason for running it

The original rationale — *2000 was extrapolated from fold-scale curves and the
full fit sees ~2× the rows, so the optimum must be higher* (jury notebook §8
constraint 5) — **is contradicted by numbers already in `models/`.** Warm-only
early-stop `best_iter`, which is the shipped population since `COLD_PRIOR = 0.0`
routes cold rows past the booster; every `agrilite`-family run on record:

| fold | cutoff | valid season | train rows (h=122) | `best_iter` |
|---|---|---|---|---|
| `aug_sep_2025` | 2025-07-31 | **summer** | 430,620 | **3939 – 4990** |
| `sep_dec_2025` | 2025-08-31 | autumn | *more than summer* | **138 – 161** |
| `dec_mar_2026` | 2025-11-30 | winter | 1,731,182 | **230 – 315** |

`sep_dec_2025`'s cutoff is 31 days **later** than `aug_sep_2025`'s, so it trains
on **more** rows — and its optimum falls 30×. Winter has 4× summer's rows and a
*higher* optimum than autumn. The relation to row count is non-monotone in both
directions; it cannot be the driver. **Season is.** The horizon is Apr–Jul.

So the row-count argument was the #7 error in miniature: a monotone extrapolation
past the range where it was measured. The replacement argument is the transfer
rule that has actually been right 8/8 — **match on season** — and it points the
same way, up, for a defensible reason instead of a broken one.

On the season-matched fold 2000 sits **2.5× below the peak**: `best_iter = 4990`
against a 5000 cap with patience 150, i.e. the curve never turned — five of
the seven `agrilite` runs land exactly there, the other two at 4694 and 3939. **This also retires the queue's #12 (`ROUNDS = 1400`) before it
costs a slot** — its stated job was to test whether 2000 was ever near the peak,
and the file already answers no.

### Why the sign is still withheld

Note the jury notebook plots `rmsle_blend0.7` while `BLEND_ALPHA = 1.0` ships.
Unblended — same trajectory truncated at different iterations, so perfectly
paired with zero seed noise between points:

| rounds | `dec_mar_2026` (winter) | `aug_sep_2025` (summer) |
|---|---|---|
| 2000 | 1.0620 | 0.7437 |
| 3000 | 1.0871 (**+0.0252**) | 0.7398 (**−0.0040**) |
| 4420 | — | 0.7358 |

**The winter penalty is 6.3× the summer gain.** Season matching says weight
summer; magnitude says the downside is much larger; and the horizon's first half
(April–May) is shoulder season, not high summer. Two credible readings point
opposite ways, which is the definition of sign-unknown. Blending damps both moves
~45% and changes neither the ordering nor this conclusion.

**Predicted: |Δ| ≳ 0.005, sign not claimed.** No magnitude floor is offered —
§7c's three transfer ratios (0.96×, ~16×, uncomputable) forbid it.

### What each outcome licenses, fixed in advance

- **Score improves.** The season rule extends from feature transfer to capacity.
  `ROUNDS = 4500` becomes the natural follow-up — that is where the
  season-matched fold actually puts the optimum, and 3000 is still short of it.
- **Score worsens.** The two non-summer folds govern at real scale despite the
  season match, and `ROUNDS = 1400` reopens as the arm in the other direction.

Either way it is one measurement of a curve, not a test of the framework.

### Pre-upload validation (local, 2026-09-01)

`run_nb.py` clean, 9/9 cells, all three checks run inside it.

| quantity | #11 (3000 rounds) | reference |
|---|---|---|
| train / test rows | 3,537,347 / 714,688 | identical to §k |
| features (`len(cols)`) | 165 | identical to §k |
| 5-seed fit wall-clock | **2400 s** (480 s/seed) | 267–276 s/seed at 2000 (§k) |
| across-seed sd, all rows | 0.0623 → warm ≈ **0.0706** | 0.0701 warm at 2000 (§k) |
| prediction mean / median / zeros | 1826.9 / 997.6 / 8,479 | — |
| `check_submission` | PASS | — |
| `season_check` | mild under-ramp, within weather noise | — |

Two things worth noting. **The seed lottery did not shrink with capacity**: warm
σ is 0.0706 at 3000 rounds against 0.0701 at 2000, so the 5-seed average is
buying the same variance reduction here and #10's gain is not at risk. And the
per-seed means (1833.0 / 1855.4 / 1858.7 / 1845.8 / 1851.8) all sit **above** the
ensemble's 1826.9, which is Jensen's inequality doing its job — averaging in log
space and exponentiating must land below the mean of the raw means, and it does.

Fit cost scales 1.77× for 1.5× the rounds, so a `ROUNDS = 4500` arm would be
roughly 70 min of local validation and proportionally more Kaggle kernel time.

### #11 landed at 1.03996, and NEITHER pre-registered branch fires

**Realised +0.00004 against #10.** That is **0.016σ** of paired noise at a 100%
public board and 0.007σ at 20% — the smallest move on record by a factor of six,
and the only one that rounds to nothing at every public share in the bracket.

The pre-registration withheld the *sign* and it was right to: the sign is still
unknown, because the board cannot resolve it. What the pre-registration got
wrong is the part it did claim.

**The magnitude prediction failed, and it failed in the framework's own known
failure mode.** `|Δ| ≳ 0.005` came from the unblended fold curve — winter
+0.0252, summer −0.0040 — and the realised board move is **125× below the
floor** that curve implied. Transfer ratio against the winter arm: **0.0016×**.
Against summer: 0.01×. This is a fold-score delta's magnitude being trusted,
which is exactly the clause-(a) evidence §8 constraint 7 already prices as
untransferable. The error is not that the number was wrong; it is that a floor
was offered at all, having written two sections earlier that no floor can be.

So #11 is **not** a ninth classified call — that was fixed in advance and holds
— but it *is* the sharpest retrodictive confirmation of constraint 7 on record.
The four measured transfer ratios now read:

| upload | fold said | board said | ratio |
|---|---|---|---|
| #6 | −0.0264 | −0.01080 | **0.96×** |
| #8 | ≈ −0.000015 | −0.00024 | **~16×** |
| #9 | −0.0017 | +0.00002 | uncomputable (sign flip) |
| **#11** | **+0.0252 (winter) / −0.0040 (summer)** | **+0.00004** | **0.0016×** |

**Four orders of magnitude.** Constraint 7 said clause-passing buys the sign and
not the size; #11 shows the size is not merely imprecise but unbounded in both
directions, and it shows it on a change that fold evidence called the largest in
the queue.

### The branch that was missing from the pre-registration

"What each outcome licenses" enumerated **improves** and **worsens**. The
realised outcome was **neither** — it was *unreadable*, and no branch had been
written for it. That is a real gap, because gate 2 had been applied only to
candidate *selection* (is the expected effect large enough to read?) and the
expected effect was itself a fold delta. A candidate can clear gate 2 on paper
and return an unreadable result whenever the estimate feeding gate 2 comes from
clause-(a) evidence. **Gate 2 inherits the trustworthiness of whatever estimate
it is fed.** Write three branches next time.

Consequences, since neither written branch may be applied:

- **`ROUNDS = 4500` does not become the natural follow-up.** Its licence was
  "score improves"; the score did not improve.
- **`ROUNDS = 1400` does not reopen.** Its licence was "score worsens"; the
  score did not worsen either. Both capacity arms are closed, and not for lack
  of quota — the board has now demonstrated it cannot resolve this axis.
- **What IS settled, and it is worth having:** the score is **flat over
  [2000, 3000] at the real cutoff**, a 1.5× change in effective capacity
  (`leaves × rounds` 62,000 → 93,000). Compare #1→#2, a 0.33× capacity change
  that moved the board 0.0235. Capacity is not globally flat; it is flat *here*.
  §8 constraint 5's "unvalidated at this horizon" is retired — the round count
  is now bracketed by measurement rather than extrapolated from fold scale.

### The nomination, and the second slot resolves itself

**Slot 1 stays #10** (1.03992), unchanged and for the unchanged reason: its
superiority over #8 rests on a variance reduction whose sign is guaranteed by
construction, not on reading a 1.76σ delta. It is also now the **cheaper** of
the two best recipes — 1.77× less kernel time than #11 for a score 0.00004
better.

**Slot 2 is #11.** The trap recorded after #10 was that a {#10, #8} slate spends
the second slot on a strictly dominated option, and that the slot should hold a
genuinely *different* recipe. #11 is exactly that: same features, same seeds,
50% more capacity, and it scored within 0.016σ. A slate of {#10, #11} is two
recipes that differ in a real hyperparameter and are indistinguishable on the
public rows — which is the correct hedge when the private rows are a different
sample.

### Consequence for the shipped artefact

*Superseded after the competition closed: the private score came from #11,
so the final recipe is back at `ROUNDS = 3000` (see "Final result" at the top).
The paragraph below is the decision as it was taken on 2026-09-01.*

`build_kaggle.py` is reverted to `ROUNDS = 2000`, so the scoring notebook once
again generates #10's recipe — the nominated one, and the one the jury notebook
describes. The season/`best_iter` measurement that motivated #11 is **kept** in
the narrative: it is a true measurement and it correctly demolished the
row-count rationale. Only its conclusion changes, from "so the optimum is
higher" to "so the fold optimum is seasonal, and the board cannot see the
difference either way."

## Provenance warning

Rows 1, 2 and 5 are certain. **Rows 3 and 4 are inferred** and need one
confirmation from the Kaggle *My Submissions* page.

Settled: 1.06782 and 1.06807 are two different uploads, and 1.06782 was the
better of the two. Not settled: which recipe produced which.

- **Reading A (the table above).** `NEXT-STEPS.md` §3b quotes "+0.00025" from
  the leaderboard as the agronomy A/B, and 1.06807 − 1.06782 = 0.00025 exactly.
  Since 1.06782 won, it must be the `noagri` control. Implies §0's *number* for
  #3 was wrong.
- **Reading B.** #3 = 1.06807 as recorded, and #4 is a later re-run scoring
  1.06782. Implies §3b's "+0.00025" refers to nothing.

A is preferred — 0.00025 is too specific to be coincidence, and the 152-feature
count on #3 matches the pre-agronomy build, which `features.py` documents having
to repair ("153 features instead of 152"). It is still inference.

The dates are read off artefact timestamps in `models/` and are the least
reliable column.

**Consequence if A is right:** the only agronomic block the leaderboard has ever
scored is the full 27-column one. `agrilite` has never been measured on the
board, and ledger #5 bundles it with the cold-start work.

## Leaderboard noise, measured (2026-08-29)

Every noise claim in these docs previously assumed the public board scores the
whole test set and, more seriously, quoted an **unpaired** sd. The board
compares two submissions on the *same* rows, so the quantity that matters is
the sampling sd of the **difference**.

Bootstrap of the primary fold's predictions, resampling whole meters (errors
cluster within a meter, ~122 rows each), rescaled to the test frame:

| public share of test | sd of a single score | **sd of the difference** |
|---|---|---|
| 100% | 0.0288 | **0.0025** |
| 50% | 0.0407 | 0.0035 |
| 30% | 0.0526 | 0.0044 |
| 20% | 0.0644 | 0.0055 |

The paired sd is ~11x smaller at every share. The ledger's moves against it:

| comparison | delta | vs 100% | vs 30% | vs 20% |
|---|---|---|---|---|
| #2 vs #3 (capacity cut) | 0.02535 | 9.9σ | 5.8σ | 4.6σ |
| #5 vs #3 (cold bundle) | 0.01466 | 5.8σ | 3.3σ | 2.7σ |
| #6 vs #5 (active prior) | 0.01080 | 4.2σ | 2.5σ | 2.0σ |
| #3 vs #1 (capacity) | 0.00181 | 0.7σ | 0.4σ | 0.3σ |
| #4 vs #3 (agronomy) | 0.00025 | 0.1σ | 0.0σ | 0.0σ |

**#5 and #6 survive even a 20% public board.** #3 vs #1 really is inside the
noise, as claimed. And #4 vs #3 is 0.05σ -- see the provenance note below.

Two caveats. This is *sampling* noise only; for an A/B that retrains, seed
noise dominates it (warm RMSLE moves sd 0.005-0.009 across seeds on the primary
fold, i.e. 2-4x the paired sampling sd). And the public/private split is a
fixed partition rather than a resample; if it is split by date rather than by
meter the structure differs.

**Is the public board the whole test set?** The competition's evaluation page
refers to a *Private Leaderboard* ("Private Leaderboard'da ilk 20 sırayı alan
katılımcılar"), so a public/private split exists and the public board is a
subset. The share is not recorded anywhere in this repository; the
competition's data and overview pages were never copied into `docs/`. It is
the last unmeasured constant in the ledger. The
table above brackets the answer in the meantime, and every conclusion the
ledger currently draws holds across the whole 10%-100% range.

## The provenance question is moot

Rows 3 and 4 differ by 0.00025, which the table above prices at **0.05σ**. So
under *both* readings the correct statement is the same: **the leaderboard has
never measured the agronomic block to any useful precision.** Reading A makes
§3b's "+0.00025" refer to a real pair; Reading B leaves it referring to
nothing. Nothing else moves -- the cold-share decomposition shifts 0.1pp
(already checked), `#5 - #3` shifts by 0.00025, and "agrilite has never been
scored alone" is true either way. Confirm it against Kaggle for tidiness, but
no decision depends on it.

## Does the transfer rule generalise, or was #6 n=1?

The rule this ledger proposed after #6: evidence transfers when it is
**(a)** model-free rather than a fold-score delta, **(b)** its mechanism is
measurable at the real cutoff, and **(c)** the real cutoff's value of that
mechanism variable *interpolates* between measured points rather than
extrapolating past them.

Applied backwards to every call on record:

| call | (a) | (b) | (c) | rule says | outcome |
|---|---|---|---|---|---|
| in-sample R²=0.594 for `tanim_p6`+`guc` | no | no | no | fail | **failed** (0.031 out-of-sample) |
| α=0.7 naive blend | no | yes | **no** (0% coverage folds → 36.4% real) | fail | **failed** (+0.023) |
| commissioning-cohort size | no | no | n/a | fail | **failed** (corr ≈ 0) |
| dropping `tanim_p3..p6` | no | n/a | n/a | fail | **failed** (reversed on reorder) |
| #5 routing magnitude (-0.02 to -0.09) | no | no | **no** (243d fold → 455d real) | fail | **failed** (-0.0147) |
| `NEST_LAYERS` | yes | yes | yes | pass | **held** (5/5 cutoffs) |
| `PRIOR_ACTIVE_DAYS` | yes | yes | yes (13.8% between 3.1% and 15.9%) | pass | **held** (-0.0108) |
| **#7 drop cold rows from training** | **no** | yes | **no** (14.0% > 11.3%) | **fail** | **failed** (+0.0086) |

**Six wrong calls and two right ones; all eight were classified correctly.** Two
of the six (the blend and #5) were the cases the rule was *derived* from, so the
genuinely independent score is 4 wrong / 2 right. That is not n=1. Seven are
retrodictions; #7 is the one the rule called *before* the upload.

*Corrected 2026-08-31.* This table previously carried `--boundary` as its eighth
row, marked "untested", and the sentence under it read "five wrong and three
right" — the third "right" was a submission that **had not been scored yet**.
#9 has now scored it at +0.00002, so it could never have been the third right,
and counting a pending upload as a success was the error. #8 and #9 are both
excluded from the table on principle rather than swapped in: both pass all three
clauses, and both returned moves (-0.00024, +0.00002) that gate 2 priced in
advance as unreadable. Scoring either as "held" or "failed" would be reading a
1.6σ and a 0.008σ result. The rule's record is 8 calls, not 10.

Its content is narrower than it looks, though. "Measure out-of-sample on the
population you will apply it to, and do not extrapolate" is just validity; what
is *specific* to this competition is the claim that **fold-score deltas are the
failure mode**, because every fold differs from the real cutoff on model
maturity (212-334 days of history vs 455) and on season (none contain Apr-Jul).

It also earns a live retrodiction this session. `--min-hist 89` was carried in
the queue on a fold-delta of -0.0217/-0.0132, and nobody ran clause (c) on it.
Running it shows the real cutoff extrapolates the wrong way -- see NEXT-STEPS
§6c. The rule caught it; it had simply never been pointed at it.

## #7: the prediction was wrong, and its shape said so in advance

Recording the prediction *before* the upload, as #6 did. **One change**:
`DROP_COLD_TRAIN = True` removes the 493,993 no-history rows (14.0%) from the
training frame. Those rows are routed to the prior at test time either way, so
test-side behaviour for them is unchanged; this is a warm-row intervention.

**Predicted −0.007 to −0.018. Realised +0.00858 — the sign was wrong.**

Inverting it onto the warm rows (cold rows were bit-identical, verified against
the #6 submission): warm RMSLE moved **≈ +0.016**, against a fold prediction of
−0.014 (primary fold as-is) to −0.035 (monotone extrapolation). Against the
paired noise the move is 3.4σ at a 100% public board and 1.6σ at 20%; the
*prediction error* of 0.016–0.027 is 3–11σ on the same scale. This is a real
regression, not a noise draw.

**Roll it back.** `DROP_COLD_TRAIN = False`.

This prediction has a **weaker evidence shape than #6's** and that is stated up
front rather than discovered afterwards:

| clause | #6 | #7 |
|---|---|---|
| (a) model-free rather than a fold-score delta | yes | **no** |
| (b) mechanism measurable at the real cutoff | yes (13.8% churned) | yes (14.0% cold share) |
| (c) real cutoff interpolates measured points | yes (3.1% .. 15.9%) | **no** (folds 6.8/8.6/11.3%) |

So by the rule this ledger proposes, **the sign is the claim and the magnitude
is not a floor.** The sign rests on three fold points that are monotone in the
mechanism variable with a crossover at ~8.7%, and the real cutoff at 14.0% is
well clear of it on the favourable side.

Two confounds were removed first, both larger than the effect being measured:
early stopping driven by the cold rows we discard (worth 0.017-0.072 of
apparent warm performance), and training-frame size (dropping the same *count*
of random warm rows changes nothing: 0.7418 vs 0.7400). Detail in
NEXT-STEPS §6a.

### Post-mortem: two hypotheses tested, both rejected

The pre-registered check was clause (c) — whether the gain keeps scaling past
11.3% cold share. It does not; it reverses. Two mechanisms were then tested and
**neither survives**, which matters more than a plausible story would:

1. **Block reweighting.** Cold rows concentrate in the middle rolling cutoffs
   (20–24% of the autumn-2025 blocks against 0.2–3.8% of the last three), so
   dropping them reweights the frame toward recent, winter-target blocks. Real,
   but the effect runs the *favourable* way: the Apr–Jul target share rises
   12.17% → 13.19%. Rejected as the explanation.
2. **Cold rows anchor the NaN branch that thin-history warm meters also
   traverse.** Warm share with ≤60 observations: `dec_mar_2026` 25.5% (drop
   won), `aug_sep_2025` 16.8% (drop hurt), real 15.7% (drop lost), 
   `sep_dec_2025` 5.5% (neutral). Not monotone either.

**The honest conclusion is that no measured variable predicts the sign.** Three
folds, four candidate explanators and a crossover fitted to them is a
just-so story; the reversal at the real cutoff is the evidence that it was one.
Do not go looking for a fifth variable — the lesson is about the ranking rule
below, not about finding the right axis.

### The actual error was a RANKING error, and it was avoidable

Two candidates were ready in the same session:

| | clauses | evidence | expected |
|---|---|---|---|
| **6b** cold-prior refinement | **(a)(b)(c) all pass** | model-free, 5/5 cutoffs | −0.0039 |
| **6a** drop cold rows | (a) fails, (c) fails | fold delta, sign flips inside the measured range | −0.007 to −0.018 |

6a was ranked first **on expected value**. But the expected value of a
clause-(c)-failing measurement is exactly the number this ledger says cannot be
trusted — so an untrusted estimate was allowed to outrank a trusted one *because
it was larger*. That is the error the rule exists to prevent, committed in the
same session the rule was written down.

**New rule, and it is the main thing this upload bought:**

> Magnitudes from clause-failing evidence are **not comparable** to magnitudes
> from clause-passing evidence. When a clause-passing candidate is ready, it
> ships first, whatever the size of the clause-failing alternative.

### The rule itself is now stronger, not weaker

This is its first **prospective** test. It said clause (c) failed; the call
failed. Its record is now **7 retrodictions (5 of them independent of the
rule's derivation) + 1 prospective confirmation** — a materially better position than at the start of the session,
bought for one upload. The caveat was also written down *before* the score
arrived, which is why the post-mortem is clean rather than a reconstruction.

Queued behind it: the cold-prior refinement (ordinal `guc` + `tanim_len`,
−0.0039, model-free, 5/5 cutoffs, warm rows bit-identical) — already
implemented and switched off in the notebook's config cell as
`F.PRIOR_ACTIVE_ORDINAL_GUC` / `F.PRIOR_ACTIVE_EXTRA_LAYERS`.

## #8: landed, and it is the most instructive flat result on record

Base is #6 (1.04236) again — `DROP_COLD_TRAIN = False`. One change:

```python
F.PRIOR_ACTIVE_ORDINAL_GUC  = True
F.PRIOR_ACTIVE_EXTRA_LAYERS = [(("tanim_len",), 40.0)]
```

Predicted **−0.0039**, on the same evidence shape as #6: model-free,
out-of-sample on genuinely-cold meters, winning **5 of 5** cutoffs
(cold RMSLE 1.9136 → 1.9036, cold R² 0.166 → 0.174).

**The post-processing property is proven, not asserted.** Rebuilding the full
test matrix at the real cutoff with the switches off and on: of the **165
columns the model actually receives, zero change** — `g_nested_active` is not
among them. Only that column moves (mean −0.012, sd 0.344, all 714,688 rows),
and it is consumed solely by `train.cold_prior_log`. So training, the feature
set and `ROUNDS = 2000` all stay exactly as calibrated.

*Caveat on "bit-identical" claims generally:* a file-level diff of two
submissions will not show bit-identity even when the design guarantees it,
because a `train.py --full` run and a notebook run of the same recipe differ by
LightGBM run-to-run float variation (measured here: warm sd 0.0011, max 0.0277).
Verify the property on the **feature matrix**, as above, not on the CSVs.

Gates: `check_leakage` (passes with the switches both off and on),
`check_submission`, `season_check` (Jul−May +0.436, shortfall −0.123 — identical
to #6, as it must be since warm rows are model-unchanged).

**Re-validated 2026-08-30** after the `--early-stop` change to `train.py`. Both
notebooks were regenerated (they embed `src/`) and the shipping notebook was
re-run end to end: config cell unchanged, 3,537,347 train rows / 165 features /
77 external unchanged, leakage all six groups pass, `check_submission` PASS,
`season_check` byte-identical. The harness change touches `run_folds` only —
`run_full` never had a validation set — and `fit()` gained one optional kwarg
that defaults to the previous behaviour. Prediction mean moved 1849.9 → 1849.6,
which is LightGBM run-to-run float variation, not a recipe change.


## Harness note (2026-08-30): every fold warm number before today was low

The fold harness early-stopped on a validation set that included the cold rows
`--cold-prior 0.0` discards. Fixed: `train.py --early-stop`, default `auto`
(warm rows only whenever routing is on). Warm RMSLE, shipping configuration:

| fold | old rule | fixed rule | fixed 2000 rounds (= what ships) |
|---|---|---|---|
| `aug_sep_2025` | 0.6518 | 0.6517 | 0.6518 |
| `dec_mar_2026` | 0.7502 | **0.7152** | 0.7158 |
| `sep_dec_2025` | 0.9466 | **0.8710** | 0.8714 |

The fixed rule lands within 0.001 of the no-early-stopping arm on every fold,
which is the only check that matters — `run_full` uses a fixed `ROUNDS=2000`.

**This does not touch any ledger row.** Nothing on the board was ever selected
by `best_iteration`; `ROUNDS=2000` came from `rounds_curve.py` and the #1/#3
capacity pair. It does change two claims in `NEXT-STEPS.md`: `sep_dec_2025`
beats the naive by 0.060 rather than losing to it, and `--base-margin lvl_est`
never won the fold sum. Detail in `NEXT-STEPS.md` §8a.

## Selecting the final submission is the same problem

Kaggle scores a private subset and lets you nominate finals. #6 = 1.04236, #8
predicted ≈1.0385, a `--boundary` + `--cold-seas` stack ≈1.0359 — the whole
spread is 0.0065, i.e. **2.6σ of paired noise at a 100% public board and 1.2σ
at 20%**, so nominating on the public number is
close to nominating on a coin flip. **Nominate on evidence shape**: the recipe
whose every change passes the three clauses. That is the same rule that governs
what ships, applied at the last decision instead of the first.


## #8 post-mortem: the sign was right, the magnitude was not, and the upload could never have told us

**Predicted −0.0039. Realised −0.00024.** New best, so the *decision* was right.
But look at what the number is worth:

| | vs 100% public | vs 30% | vs 20% |
|---|---|---|---|
| realised −0.00024 | **0.10σ** | 0.05σ | 0.04σ |
| the *prediction* −0.0039 | **1.56σ** | 0.89σ | 0.71σ |

**Both rows are the finding.** The realised move is indistinguishable from
zero. And the predicted move was never more than 1.6σ either — so a result of
−0.00024 does not refute −0.0039 (they are 1.46σ apart at a 100% board, less
at any smaller share). **This upload was not capable of testing its own
hypothesis, and that was knowable before it was sent.**

### The error this session actually made

`NEXT-STEPS.md` §8d, written *in the same session*, says: readability needs
|Δ| ≳ 2σ = 0.005–0.011, so uploading `--boundary` (−0.0017) alone "returns a
number in roughly [−0.006, +0.003] — you learn nothing and you have spent a
run." **The identical argument applies to #8's −0.0039 and nobody applied it.**
The readability test was enforced on the queue and not on the candidate already
in flight.

> **Two gates, not one.**
> **(1) Classification** — does the evidence pass the three clauses? This tells
> you whether to *believe* the estimate.
> **(2) Readability** — is |E[Δ]| ≥ 2σ of paired noise? This tells you whether
> the upload will *teach* you anything.
>
> #8 passed gate 1 and failed gate 2. A candidate that passes 1 and fails 2 is
> still worth shipping when it is free — it is the score-maximising move — but
> it must **not** be described as a test, and the framework must **not** be
> updated on its result.

### Clause-passing is necessary but not sufficient for MAGNITUDE

#6 and #8 are the same shape of evidence — model-free, out-of-sample on
genuinely-cold meters, five cutoffs, warm rows untouched — and they disagree:

| | fold/model-free cold gain | board-inverted cold gain | ratio |
|---|---|---|---|
| **#6** `PRIOR_ACTIVE_DAYS` | −0.0264 (5 cutoffs: −0.022…−0.038) | **−0.0275** | **0.96×** |
| **#8** ordinal `guc` + `tanim_len` | −0.0100 (5/5) | **−0.0006** | **~16×** |

(#8 inverted onto the 22.16% cold share: test cold RMSLE 1.8415 → 1.8409.
The 16× is itself unmeasurable at 0.10σ — the honest range is "somewhere
between 1× and no effect at all.")

So the three clauses buy the **sign** and rule out being wildly wrong in
direction. They do **not** certify the size. The ledger has been treating
"clause-passing" as a licence to quote a magnitude, and #8 says it is not.

### A hypothesis for why, explicitly labelled as one

#6 removed a **bias**: the prior was fitted on a fleet 13.8% of which had gone
dark, under-estimating every cold meter by +0.319 log units. A mean shift on
the whole target population.

#8 improved **resolution**: better grouping inside the prior, cold R² 0.166 →
0.174. Some meters move up, some down.

*Hypothesis:* **bias corrections transfer their magnitude; resolution
improvements at low R² may not**, because at R²≈0.17 the estimator is
dominated by the 83% it does not explain, and re-ranking within the explained
17% barely moves squared error on a fresh population.

This is fitted to **n=2** and §7 explicitly warns against exactly this move
("three folds, four candidate explanators... do not go looking for a fifth
variable"). **Do not rank anything on it.** It is recorded because it is
falsifiable — `--boundary` and `--cold-seas 1.35` are both bias corrections, so
if the hypothesis is right they should transfer at ratio ≈1 — and because it
predicts, correctly and in advance, that no further *resolution* work on the
cold prior is worth an upload.

### What #8 prices, and it is the most useful thing it bought

Cold rows are 22.16% of the test frame. Holding warm error fixed and moving the
cold estimator:

| cold-row RMSLE | board RMSLE |
|---|---|
| 1.8409 — the shipped prior, after #6 and #8 | **1.0421** |
| 0.3480 — an oracle given each meter's own true mean level | **0.6016** |
| 0.2819 — oracle level + its own true month deviation | 0.5939 |

**A perfect cold level estimator is worth 1.042 → 0.602.** That is the whole
remaining game, and NEXT-STEPS §8c shows the information to claim it is not in
the file. Against that scale, #8 moved cold RMSLE by 0.0006 — i.e. **0.04% of
the available cold gap** — for one upload. Every further increment on this
channel is invisible. §8's "stop and reallocate to the notebook" is confirmed
by measurement rather than by argument.


## #9: prediction recorded before the upload

**One change:** `BOUNDARY = True`. A deterministic log-space shift applied to
the 4,764 test rows (0.667%) that are the first or last day of a meter's run —
3,778 starts, 904 ends, 82 single-day. Constants `BOUNDARY_SHIFT`.

**Predicted −0.0017, and the honest interval is [−0.0020, −0.0010].**

Near-arithmetic rather than inferential: a known shift on a counted row set, in
a metric that is a mean of squared log errors. Warm rows off the boundary are
model-unchanged.

| gate | verdict |
|---|---|
| (1) classification | **passes (a)(b)(c)** |
| (2) readability | **fails** — 0.7σ at a 100% board, 0.3σ at 20% |

Clause (c) is satisfied by construction here, which is rarer than it sounds: the
shift constants *are* the full-history estimates, so the real cutoff is the
estimation population rather than an extrapolation from it. Per §9a this is
**ship because it is free, and do not call it a test.** Expect the score
unchanged.

**Gates, run 2026-08-30 on the shipping notebook end to end (9/9 cells clean).**
`check_leakage` all six groups pass — including §6, which asserts the boundary
shift is invariant to post-cutoff targets (3,772 of 444,076 rows shifted, none
on the censored 2026-03-31 frame edge). `check_submission` PASS. `season_check`
shortfall **−0.122** against #8's −0.123: unchanged to rounding, as it must be,
since 0.667% of rows moved. Frame identical to #8 — 3,537,347 train rows, 165
features, 77 external. `boundary correction: 4,764 rows (0.667%) shifted
(start −0.622 / end −0.993 / solo −1.813)`, matching the counted row set
exactly. Prediction mean 1849.6 → **1846.0**, the expected direction: every
boundary shift is negative.

### The stack was cut in half, and that is the session's actual result

§8d/§9c queued `--boundary` **+ `--cold-seas 1.35`**. The second item is
**withdrawn: it fails clause (c).** Full measurement in `NEXT-STEPS.md` §10.

λ\* = 1.35 = 0.838/0.619 comes from 2025 commissioning cohorts. §8b had already
shown that **commissioning batch size modulates how a new cohort behaves** on
the level channel. Decomposing the seasonal channel the same way:

| new-meter cohort, Jul−May 2025 | ramp | se | n | λ\* |
|---|---|---|---|---|
| batch <10 | 0.979 | 0.148 | 94 | **1.57** |
| batch 10–49 | 0.668 | 0.169 | 16 | **1.07** |
| **batch ≥50** | — | — | **0** | **not measurable** |

against a cold **test** population that is 12.9% / 6.4% / **80.7%**.

**λ\* was fitted at 0% big-batch and would have been applied at 80.7%**, on a
dimension already known to modulate the effect. That is not interpolation, and
it is #7's exact configuration — a clause-(c) failure carried in the queue with
nobody having run the clause on it.

Three things make this worth more than the 0.0009 it saves:

1. **It is the rule's second prospective use and its first prevention.** #7
   confirmed the rule by failing. This one stopped an upload before it was sent.
   The record becomes 7 retrodictions + 1 prospective confirmation + 1
   prospective prevention.
2. **The bias fix reversed the sign of the evidence.** Before correcting for
   partial-May denominators, the batch trend ran the other way (bigger batch →
   bigger ramp), which would have made 1.35 an *under*-correction and supported
   shipping. The measurement that decides the call is one bias fix deep.
3. **The harness validated against the doc it then overturned** — it reproduces
   §1's established (0.6245 vs 0.631) and Jan02–Mar14 (0.9336 vs 0.936) before
   disagreeing about what follows from them. §1's own conclusion, *"λ=1.0
   stands"*, was right; §8d promoted 1.35 out of §1's table without re-running
   the clause.

The n=16 cell does not *prove* big batches sit at λ≈1, and is not asked to:
**n=0 at ≥50 settles clause (c) by itself.** What 10–49 adds is that the nearest
measurable neighbour to the application population gives 1.07 ± 0.17 —
consistent with 1.0 — while the 1.57 driving the recommendation comes from the
12.9% tail.


## Final-submission nomination, pre-registered before #9's score

§8e said select on evidence shape, not the public number, and then nobody wrote
down what that yields. Writing it down *before* #9 returns, for the same reason
every prediction here is written before its score.

**The whole spread is 0.0065** — #6 = 1.04236, #8 = 1.04212, #9 ≈ 1.0404 — which
is 2.6σ of paired noise at a 100% public board and **1.2σ at 20%**. And the
private board's *single-score* sd at a 20–30% split is 0.05–0.06, ~8× the spread.
**This decision is nearly free either way**, which is the honest frame: pick on
principle, then stop thinking about it.

Every change in the #6 → #8 → #9 chain passes all three clauses:

| step | change | classification | board |
|---|---|---|---|
| #5 → #6 | prior fitted on the active fleet | passes | **measured**, 4.2σ |
| #6 → #8 | ordinal `guc` + `tanim_len` | passes | unreadable, 0.10σ |
| #8 → #9 | `--boundary` | passes | unreadable, 0.7σ (predicted) |

So evidence shape does not discriminate between them — all three are clean —
and the tie breaks on expected value, which orders them #9 < #8 < #6.

> **Nominate #9. If two slots are allowed, nominate #9 and #6.**

Not #8: it sits strictly between the two and hedges nothing. #6 is the right
second slot because it is the last recipe whose gain the *board* confirmed, so
the pair brackets exactly the one live risk — that a clause-passing sign is
wrong on the two unreadable increments. Two slots, two genuinely different bets.

**Pre-registered override.** If #9 returns worse than **1.0450** — a >2σ surprise
against a near-arithmetic prediction — do not nominate it. That would mean
`--boundary` is wrong rather than merely small, and it is diagnosable offline
against the #8 feature matrix without spending another upload. Nominate #8 (and
#6) instead.

*How many final submissions this competition allows is not recorded anywhere in
this repo.* `docs/evaluation.md` covers the metric and the top-20 jury process
and is silent on it. It is on the Kaggle leaderboard page ("You may select up to
N submissions"); Kaggle's usual default is 2. **Check it before the deadline** —
the recommendation above is written to cover both 1 and 2.


## #9 post-mortem: it did the one thing that was pre-registered — nothing

**Predicted −0.0017. Realised +0.00002.** Not a new best; #8 = 1.04212 stands.

| | vs 100% public | vs 30% | vs 20% |
|---|---|---|---|
| realised +0.00002 | **0.008σ** | 0.005σ | 0.004σ |
| the prediction −0.0017 | 0.68σ | 0.39σ | 0.31σ |
| prediction *error* | **0.69σ** | 0.39σ | 0.31σ |

**This post-mortem is short on purpose, and that is the result.** Gate 2 said
before the upload that −0.0017 could not be read against a paired noise floor of
0.0025–0.0055. It could not. The realised move is indistinguishable from zero,
and the prediction and the observation are **0.69σ apart at worst** — so
+0.00002 does *not* refute −0.0017 any more than #8's −0.00024 refuted −0.0039.

**Nothing here updates the framework, and that was fixed in advance.** §9a:
*gate 1 pass + gate 2 fail = ship it if it is free, but do not call it a test and
do not update the framework on its result.* The upload was correctly classified,
correctly priced as unreadable, correctly shipped anyway because it was free, and
correctly returned nothing. The one thing that would have been an error is
reading the sign flip as evidence against `--boundary`. It is 0.008σ.

### What it does settle: the §9b hypothesis was never testable

§9b proposed — explicitly labelled a hypothesis fitted to n=2, explicitly not
ranked on — that **bias corrections transfer their magnitude while resolution
improvements at low R² may not.** It named its own test: *"`--boundary` and
`--cold-seas 1.35` are both bias corrections, so if the hypothesis is right they
should transfer at ratio ≈1."*

Both halves of that test are now gone. `--cold-seas 1.35` was withdrawn for
failing clause (c) (§10), and `--boundary` returned a result 0.008σ from zero,
which cannot distinguish ratio 1 from ratio 0.

> **The hypothesis is not refuted. It is untestable with the uploads available**,
> and it was untestable *at the moment it was written*, because the only two
> candidates it nominated were a 0.7σ move and a 0.35σ move. A falsifiable claim
> whose only proposed tests both fail gate 2 is not doing any work.

Record it as retired rather than as rejected. Reviving it needs a bias
correction worth ≥2σ, and §9d prices the only channel that large — cold level,
1.042 → 0.602 — as unreachable with the columns in this file.

### The result is weak evidence, but it is not *noise* — a correction

The table above prices +0.00002 in σ of *paired sampling* noise, which answers
"what does this say about the private rows." It is the right instrument for
that. But it understates what was measured **on the public rows themselves**,
and the distinction matters for the nomination.

Both submissions were scored on the same public rows, so the only thing
separating a genuine effect from an artefact there is LightGBM run-to-run float
variation between two full retrains. Using this ledger's own per-row figure
(warm log-prediction sd 0.0011; cold rows are routed deterministically and carry
none), the run-to-run sd of the *RMSLE difference* is ~1.3e-6 at a 100% board
and ~2.9e-6 at 20% — so **+0.00002 is 7–15× the float floor. It is a real
measurement, not a rounding artefact.**

What it is a real measurement *of* is narrower: the effect on the boundary rows
**inside the public board**, which is all 4,764 of them at a 100% board but only
~953 at 20%. So:

> On the rows the public board can see, `--boundary` did **not** produce
> −0.0017. It produced ≈0, marginally the wrong way. That is measured. What it
> implies for the private rows is what the σ column says: not much.

This does not refute the near-arithmetic derivation — a 20% board sees a fifth
of the affected rows, and the shift's benefit is lumpy across them. It does mean
the −0.0017 has now been looked for once and not found.

### The nomination: revising the pre-registration, and saying so

**Revised: nominate #8. With two slots, #8 and #9.** The pre-registered pick was
#9 (and #6). Changing a pre-registration after seeing the result is exactly the
move this ledger distrusts, so the reason has to be stated plainly and be about
a *premise*, not about the number:

- The pre-registered pick rested on one premise: *"the tie breaks on expected
  value, which orders them #9 < #8 < #6."* That ordering came entirely from the
  predicted −0.0017.
- That premise has lost its only support. Not refuted — but the one measurement
  that exists looked for −0.0017 on up to 100% of the affected rows and saw ≈0.
- With the premise gone, #8 and #9 are tied on evidence shape (both fully
  clause-passing) and there is nothing left to order them by.

The tiebreak, stated so it is checkable rather than a dressed-up public number:

> **#8 is the only recipe every one of whose increments was observed
> non-positive on the board.** #6 → #8 was −0.00024, observed favourable.
> #8 → #9 was +0.00002, observed unfavourable. #8 asks you to believe nothing
> the board has not at least seen the right side of.

Both moves are far too small to *mean* anything on their own — that is the whole
point of gate 2 and it has not changed. But when two candidates are genuinely
tied on the criterion that does the work, the residual tiebreak is the only
observation available, and it points at #8.

The pre-registered override (*don't nominate #9 if it returns worse than
1.0450*) **did not fire**: 1.04214 is 0.008σ from #8, not the >2σ surprise that
would have meant `--boundary` is wrong rather than merely small. So #9 stays
eligible and takes the second slot.

**Second slot: #9 over #6.** The increment separating #8 from #9 is
deterministic, understood, confined to 0.667% of rows and revertible in
analysis; the one separating #8 from #6 touches the prior on 22% of them. If
exactly one of the two tiny observed moves is backwards on the private rows,
#9 is the cheaper thing to be wrong about.

### And the spread the whole decision was supposed to be about has collapsed

§8e worried the #6 → #8 → stack spread was 0.0065, *"2.6σ at a 100% public
board."* Measured, the two increments together moved the board by **−0.00022 =
0.09σ.** #6, #8 and #9 are the same score.

The pre-registered override (*don't nominate #9 if it returns worse than
1.0450*) **did not fire** — 1.04214 is 0.008σ from #8, not the >2σ surprise that
would have meant `--boundary` is wrong rather than merely small.

All three recipes are the same score. Whatever is nominated, the private board
decides this on its own sampling, not on anything left in the queue: a 20–30%
private split has a *single-score* sd of 0.05–0.06, **200× the 0.00024 that
separates #6 from #8.** The nomination is close to free, which is the honest
frame for it — pick on principle, then stop.


# Closures that never became uploads (2026-08-31)

**Why these are in the ledger.** They were written in `NEXT-STEPS.md` §12 and
measured by `analysis/q17`–`q20`, and *both of those paths are gitignored*
(`.gitignore` lines 11 and 25). Five closures and four measurements would have
vanished on a fresh clone — the exact failure this file's header warns about,
one level down, for the second time. Recorded here because this is the only
tracked file under `docs/`; the q-scripts were un-ignored in the same commit.

**The reopen that produced them was legitimate, and it is not a precedent.**
§9d closed cold start with the words *"do not reopen without a NEW information
source"*, and external data is precisely the exception that closure named. It
was carried out in full and returned **four measurements and zero uploads**. The
queue is empty and the score is finished; that is the result, not an invitation.

**Nothing below is a prospective prevention.** All five were generated and
closed by measurement inside one session and never reached the queue. The
record stands at **8 classified calls, 8 correct (6 wrong / 2 right; 4 wrong /
2 right independent of the rule's derivation), 7 retrodictive + 1 prospective
(#7), plus 1 prospective prevention (`--cold-seas 1.35`)**. Counting these as
preventions would be the same inflation as counting an unscored `--boundary` as
a success.

## a. `tanim` as an ordinal ID — closed by measurement

#8's content was that treating an *ordered* variable categorically destroys the
axis. `tanim` is a numeric asset ID and had only ever been used categorically
(p5/p6/p7 truncation); nobody applied #8's own lesson to it. ID space is
genuinely spatial — **91.9%** of numerically adjacent len-8 IDs share a district
against a 3.6% random baseline — so the question was real.

k-NN-in-ID-space residual layer on the active fleet, five cutoffs, model-free:
best cell (K=20, k=40) gives **−0.0036 cold, 4/5**; its neighbours give −0.0013
(2/5) and **+0.0018** (2/5).

**Rejected**, and the third reason is the mechanism: the best cell is a sweep
maximum over 8 cells whose neighbours flip sign — no plateau, which is the exact
criterion the nested prior's own k values were accepted on; corr(k-NN
adjustment, true cold residual) = **+0.061**; and `p6` already reaches **91.2%**
of cold meters, **83.6%** of ID-neighbours already share a p6, and the ones that
cross a p6 boundary are *less* alike (|Δlevel| 2.04 vs 1.75). The truncation is
already at the right granularity.

## b. The cold prior's SCALE — and a number in §6 that does not reproduce

§6 dismissed this in one sentence: *"optimal linear shrinkage buys only −0.011
on cold RMSLE."* That deserved a second look, because **−0.011 is a cold delta
and −0.0100 cold is exactly what shipped as #8** — the figure used to dismiss it
was larger than the figure used to justify an upload.

Re-measured at eight cutoffs, shrinking the level channel toward the prior's own
mean and leaving `seas_dev` intact: slope of truth on prior 0.784–0.964 (mean
0.866); gain from each cutoff's **own oracle w\*** = **−0.0034 cold, 5/8**;
board equivalent at #6's transfer ratio ≈ **−0.0013 = 0.5σ**.

**Rejected twice, and the second reason is decisive.** (1) Gate 2, *on the
oracle*: −0.0034 is what hindsight-optimal w buys per cutoff; any real
submission fixes w in advance and gets less. The ceiling is 0.5σ. (2) Gate 1
clause (c): w\* trends with history length, corr = **−0.607**, and the real
cutoff has **455 days against a measured span of 150–364** — 91 days outside
every measured point, on an axis the effect demonstrably moves along. That is
`--cold-seas`'s configuration and #7's before it.

*On the −0.011:* it does not reproduce; this construction gives −0.0034 as the
oracle bound. The two may be shrinking toward different targets (global mean vs
the prior's own mean) and it is not reconciled. It does not matter for the
decision — the smaller number makes §6's *conclusion* ("a better cold estimator,
not a better-calibrated one") **stronger** than the argument it gave for it.
Recorded because the rule here is to prefer the measurement.

## c. The WARM error was never decomposed — and it is not small

Every closure on record prices cold start on the grounds that it is 60–70% of
squared error. **The complement was never audited.** The same oracle ladder q15
ran for cold, run on warm meters at five cutoffs (`q19_warmbudget.py`):

| warm estimator | RMSLE |
|---|---|
| own history mean | 0.9533 |
| ORACLE: own true mean over the horizon | **0.4885** |
| + own true monthly deviation | 0.3469 |

**73.7%** of warm squared error is level *drift*; within-meter-month daily noise
is the remaining floor. That ladder is **measured** — five cutoffs, model-free.

**Two corrections to §12c as first written, both found by re-deriving it.**

1. *The noise floor is 13.2%, not 11.9%, against this ladder.* 11.9% is
   (0.3469/1.0069)², i.e. measured against the **naive** baseline (own mean +
   district×month index, 1.0069). Against the ladder's own first rung — the
   meter's own history mean, 0.9533 — it is (0.3469/0.9533)² = **13.2%**. Both
   are right; they have different denominators, and the notebook quotes the one
   that matches the rungs it prints.
2. *The board translation mixed two different cold inputs and must be a range.*
   §12c quoted warm ≈ 0.605 (which back-solves from cold = **1.90**, the
   fold-measured value) and −0.075 board (which back-solves from cold =
   **1.8409**, §8's board-inverted value). Held consistent:

   | cold input | warm RMSLE | cold share of sq. error | perfect warm *level* |
   |---|---|---|---|
   | 1.8409 (board-inverted, §8) | 0.656 | 69.2% | −0.074 |
   | 1.9036 (fold-measured, #8) | 0.603 | 73.9% | −0.048 |

   So the honest figures are **warm ≈ 0.60–0.66**, **cold 69–74% of squared
   error**, and a perfect warm level estimator worth roughly **−0.05 to −0.13**
   depending on the cold input and on whether the fold oracle transfers in
   absolute or in ratio. All of these are **back-solved, not measured**, and the
   notebook labels them as such. The width is the point: the channel is large,
   and that is all the number is asked to establish.

## d. …but the warm channel is already wired, and that is why it closes

A warm meter's level moves between its history mean and its horizon mean with sd
**0.67–0.81** log units on well-observed meters (≥120d history, ≥60d horizon;
0.88 across all warm meters — different populations, both correct), mean ≈ 0:
dispersion, not bias. Leave-one-cutoff-out OLS on predictors frozen at the
cutoff, 6 cutoffs, 11,979 meter-cutoffs (`q20_warmdrift.py`, reproduced):

| predictor | corr with drift |
|---|---|
| `t28` (28d mean − 365d mean) | **+0.616** |
| `t91` | +0.422 |
| `zf` (zero fraction) | +0.291 |
| `cov`, `lguc`, `stale` | −0.002, +0.022, +0.008 |

**Out-of-sample drift R² = 0.352**, stable across all six held-out cutoffs
(0.19, 0.26, 0.33, 0.39, 0.46, 0.48). Warm level drift is genuinely
predictable — and **every predictor that does the work is already a model
feature**: `m_trend_28_365`, `m_trend_91_365`, `m_zero_frac`, and
`features.py:538` already anchors `lvl_recent` on `m_lt_mean_91` rather than the
full-history mean.

So the finding is *not* headroom. The channel is real, large, and **already
plumbed**. Any claim of remaining warm gain from here would have to be a
**fold-score delta on a model that already holds these columns** — clause (a),
the failure mode this framework exists to catch. Closed on the same rule as
everything else, but with the prize priced instead of assumed.

## e. External data: exhausted for a STRUCTURAL reason

The dominant channel is cold *level* and it needs **per-meter** information.
Every external source is keyed on `(district, date)` or `(date)` alone, and
district is already in the prior and already priced — flat `ilce` as a prior
layer scores **+0.0049, winning 0/5**.

The blocker is a **missing key, not a missing dataset**: `tanim` is a private
utility's internal asset ID and no public source maps it to a location. Only
**6 of 5,344** meters carry a human-readable name (`Sarıgöl TR-67`,
`KISIK DM-1/TR-32`); the other 99.9% are bare numerics. Per-transformer land
use, irrigation-scheme membership or connected load — the columns §6b asks GDZ
for — cannot be joined from outside.

What remains reachable is `(date)`-keyed and cannot touch cold dispersion:
national tariff steps (EPDK), the school calendar, tourism seasonality. Each
shifts every meter on a date by roughly the same amount, so none can move the
*between-meter* level error that dominates; and an elasticity fitted on 2025's
price steps and applied to 2026's is clause (c) again. `s_ilce` already carries
district×month shape, fitted on the target itself, which strictly dominates any
exogenous proxy for it.

**External data is exhausted, and provably so rather than tiredly so.**

## Still open, and neither is a modelling question

- **The finals nomination is decided and not executed.** #8; with two slots, #8
  and #9. Argued above as a revision of a pre-registration. It has to be done on
  Kaggle. How many slots the competition allows is still not recorded anywhere
  in this repo — the leaderboard page says "You may select up to N"; Kaggle's
  default is 2.
- **The public/private split share is still unmeasured.** The noise table above
  brackets it at 10%–100% and every conclusion in this file holds across that
  range.


# Reopened again (2026-08-31, second pass): four measurements, one live lever

Sarp reopened the score after §12 closed it, asking for improvements "in
reasonable scope" with the presentation two days out. Four questions, none of
which had been asked before. **One reframes the problem, three close, and a
fifth finding is a plain code inconsistency that is the only live candidate.**
Reproduction: `analysis/q21`–`q24`.

## f. Zeros are 4% of the rows and 42% of the error — the decomposition nobody ran

Every decomposition on record splits the error by meter (cold vs warm) or by
component (level / month / day). **None split it by the magnitude of the
actual**, and RMSLE is violently asymmetric in that direction: an actual of 0
predicted at a typical cold level of 6.4 log units costs ~41, while a 100,000
predicted at 200,000 costs 0.48.

Scored model-free against the shipped estimators, three cutoffs pooled:

| actual | rows | row share | **share of squared error** | RMSLE in bin |
|---|---|---|---|---|
| **= 0** | 46,905 | 4.1% | **41.9%** | 3.876 |
| 1–10 | 11,839 | 1.0% | 2.4% | 1.855 |
| 10–100 | 102,510 | 9.0% | 6.2% | 1.008 |
| 100–1k | 400,860 | 35.0% | 14.5% | 0.780 |
| 1k–10k | 566,503 | 49.5% | 28.5% | 0.920 |
| > 10k | 16,473 | 1.4% | 6.4% | 2.560 |

Split by population: on **cold** rows zeros are 6.5% of rows and **68.4%** of
cold squared error; on warm rows, 3.6% of rows and 23.0%. Train is 4.69% exact
zeros. **This is the single most useful reframing on record** — "cold level
error" and "zero-ness" are largely the same statement, and the ledger had only
ever said the first.

## g. …but zero-ness IS the level channel, so it opens nothing

The obvious next move — model P(zero) separately and predict
`(1-p) * E[log1p(y) | y>0]` — cannot help, and the reason is measured rather
than argued. For a cold meter over 5 cutoffs (4,624 meter-cutoffs, ≥30 horizon
days):

- The zero rate is **bimodal, not a rate**: **91.8%** of cold meters never read
  zero and **6.8%** read zero more than half the time. Median 0, p90 0, p95 1.
- **corr(zero rate, mean log level) = −0.809.** A dead meter is a meter whose
  level is ~0; these are one variable, not two.
- Out-of-sample (leave-one-cutoff-out) R² on the zero rate: `tanim_p6` group
  mean **0.157**, `ilce` 0.041, `log1p(guc)` −0.004. Against §9d's measured cap
  of **0.174** on cold *level* R² — the same signal, to within noise.
- **No commissioning ramp.** P(zero) by days since first row: 0.051 / 0.051 /
  0.051 / 0.048 / 0.051 / 0.050 / 0.057 for day 0, 1–3, 4–7, 8–14, 15–30,
  31–60, 61+. Flat. New meters do not start dark.

Since RMSLE's optimal point prediction is `E[log1p(y)]` whatever route you take
to it, a two-part model estimates the same quantity from the same signal. The
prior already spends `p6` on it. **Closed — but §3f should carry the table
above, because it explains *why* the level channel dominates.**

## h. The test frame's row pattern carries nothing

Row existence is legal input (`check_leakage` group 6) and `--boundary` already
used the run edges, so: do gaps, run length, or an early stop inside the horizon
separate dead meters from live ones? Correlations with the zero rate are
`density` +0.011, `tail_gap` −0.034, `n` +0.005, `span` +0.003; leave-one-cutoff-out
R² is **−0.008**, worse than predicting the mean. And there is almost nothing to
exploit even in principle: in the **real test frame**, 93.5% of the 7,036 meters
are gapless and 96.6% run to 2026-07-31. **Closed.**

## i. The within-month daily residual really is noise — §3f's label survives

§3f named the 0.2819 rung "within-meter-month daily noise" without testing it,
and `cold_prior_log` is `lvl + lam*seas_dev` with `seas_dev` a district×**month**
index — so cold predictions are constant inside a calendar month and *all*
within-month structure is unmodelled for 22.16% of test rows. Worth checking,
because a perfect within-month daily signal on cold rows prices at −0.0085 board
(3.4σ). Out-of-sample R² on the within-meter-month deviation (sd 0.343), five
cutoffs:

| index fitted on history ≤ cutoff | out-of-sample R² |
|---|---|
| month × day-of-week | 0.0006 |
| day-of-week only | 0.0006 |
| month × day-of-week + holiday | 0.0008 |
| `ilce` × month × day-of-week | 0.0025 |
| month × day-of-month | −0.0032 |

Fitting on everything *except* Apr–Jul 2025 and scoring on Apr–Jul 2025 — the
season that actually matters — gives ≤0.0035. The effects are real but tiny
against a within-month sd of 0.343: holiday −0.029, eve −0.017, Sunday −0.041,
Thursday +0.019. At R² ≈ 0.0025 the −0.0085 becomes **−0.00002**. **Closed, and
this one is a confirmation: the assumption §3f made was correct.**

## j. `run_full` uses ONE seed; every fold number was measured at TWO

Not a hypothesis — a code inconsistency. `src/train.py: run_full` calls `fit()`
once and `model.predict()` once, while the comment at `train.py:278` records the
shipping fold numbers as "fixed 2000 rounds, **2 seeds**", and `feature_fraction
= 0.7` makes the fit genuinely seed-dependent. **Every submission on the board
was a single draw from a distribution the fold harness was averaging over.**

This is the only remaining candidate with a computable expected value, and it is
the rare one that satisfies clause (c) by construction, like `--boundary`: the
quantity that decides it — the per-row across-seed sd of the log prediction, σ —
is measurable **at the real cutoff on the real test frame, with no targets**.

If predictions are `f̄(x) + ε_s(x)` with `Var(ε) = σ²`, then averaging k seeds
removes `σ²(1 − 1/k)` from the warm mean squared error (cold rows are routed
deterministically and carry no seed dependence). Board arithmetic, from
`board² = 0.2216·cold² + 0.7784·warm²` with warm ≈ 0.656:

| per-row seed sd σ | k = 5 | verdict at 2σ = 0.0025 |
|---|---|---|
| 0.05 | −0.0008 | fails gate 2 |
| 0.08 | −0.0019 | fails gate 2 |
| 0.10 | −0.0030 | **passes at a 100% board** |
| 0.15 | −0.0066 | passes at any share |

**Measure σ before spending an upload.** Three `--full` runs at different seeds,
per-row sd of `pred_log` on warm test rows, is ~15 minutes and decides it. Note
this is a *variance* reduction, not a bias correction, so §9b's retired
hypothesis has nothing to say about it either way.

## k. σ measured: the seed lottery is 0.0701, and it fails gate 2 by 27%

§j left `run_full`'s single seed as "the one live lever" and specified the
protocol that decides it. It has now been run. Reproduction:
`analysis/q25_seedvar.py <seed>` (one process per seed) then
`analysis/q25_sigma.py`. Five seeds — 42, 7, 1337, 2024, 99 — at the real
cutoff on the real test frame, shipping recipe (#8: `agrilite`, 2000 rounds,
lr 0.02, 31 leaves, `feature_fraction` 0.7, `COLD_PRIOR = 0.0`,
`BOUNDARY = False`), 3,537,347 train rows / 165 features every time.

**Caveats were written before the run and none of them moved:** this is a
variance reduction, not a bias correction, so §9b's retired hypothesis says
nothing about it; and k seeds cost k× the fit time (267–276s each locally)
with no shared work to amortise.

### The measurement

| quantity | value |
|---|---|
| per-row across-seed sd of the shipped log prediction, **warm rows, rms** | **0.0701** |
| … mean / median / p90 / max | 0.0507 / 0.0365 / 0.1001 / 1.0227 |
| per-row sd, **cold rows** | **0.0000000000** (max, not mean) |
| RMS gap between two single-seed submissions, warm rows | **0.0991** |
| σ sampling error at k=5 (chi, 4 df) | ±35% → σ ∈ [0.0453, 0.0949] |

**The cold row is the one that had to be checked rather than assumed, and it is
exactly zero to ten decimal places.** `COLD_PRIOR = 0.0` routes all 158,369
cold rows (22.16%) to `cold_prior_log`, which never touches the booster. The
arithmetic below is therefore entitled to put the whole of σ on the warm 77.84%.

### What it buys, and the verdict

From `board² = 0.2216·cold² + 0.7784·warm²` with cold 1.8409, warm 0.656
(identity check: 1.04209 against the ledger's 1.04212 — the back-solved
constants are good to 3e-5):

| k | warm | board Δ | at the optimistic end of σ |
|---|---|---|---|
| 2 | 0.6541 | −0.00092 | −0.00168 |
| 3 | 0.6535 | −0.00122 | −0.00224 |
| **5** | 0.6530 | **−0.00147** | −0.00269 |
| 10 | 0.6526 | −0.00165 | −0.00303 |
| **∞** | 0.6522 | **−0.00184** | — |

**Gate 1: passes** — model-free, measured at the real cutoff, no targets, and
clause (c) holds by construction (the estimation population *is* the
application population).

**Gate 2: FAILS, and not marginally.** −0.00147 at k=5 is **0.59×** the 0.0025
threshold at a 100% public board and 0.27× the 0.0055 at a 20% board. The
stronger statement is the k=∞ row: **removing the entire seed lottery is worth
−0.00184, which is 0.73× the threshold.** There is no k that makes this
readable. §j's own table predicted ≈−0.0015 at σ=0.07 by interpolation; the
measurement reproduces its arithmetic.

**So this is §9a's case: gate 1 pass + gate 2 fail.** Ship it if free, do not
call it a test, do not update the framework on the result. **But it is not
free**, and that is the part §j could not price in advance: shipping it means
regenerating both notebooks, re-validating, and spending an upload two days
before the presentation to replace a **known** 1.04212 with an **unmeasured**
recipe whose expected gain is unreadable. The nomination argued in
"Final-submission nomination" rests on #8 being the recipe every increment of
which was observed non-positive; a seed-averaged #10 would not have that
property. **Recommendation: recorded, not shipped. Nomination unchanged.**

> **CORRECTED THE SAME DAY, and the correction matters more than the finding.**
> The clause above is wrong on its load-bearing premise. Sarp pointed out he has
> ~2 days of submission quota left, and **Kaggle keeps every submission — finals
> are selected at the end.** So an upload cannot "swap" #8 for anything; #8
> stays selectable no matter what else is sent. The only real costs are kernel
> time and notebook churn. With that corrected, seed averaging is a free
> variance reduction with positive expected value and **it ships** (notebook
> `a25ea2b`, `SEEDS = [42, 7, 1337, 2024, 99]`, averaged in log space).
>
> **The general lesson, which outlives this row: when submission slots are
> scarce, gate 1 (do I believe the sign?) binds. When slots are spare, gate 2
> (is the effect readable?) binds instead.** They select opposite candidates —
> gate 1 favours small confident changes, gate 2 favours large uncertain ones.
> Four sessions of scarcity thinking had made that inversion invisible. #10 is
> still NOT a test (gate 2 fails at every k); its second value is that removing
> σ=0.0701 of prediction noise makes the *next* comparisons cleaner reads.
>
> One implementation note, found by validation rather than by reading: LightGBM
> **refuses to change `data_random_seed` after a Dataset is constructed**,
> because that seed drives binning — exactly the work the ensemble shares. Only
> the training-time seeds vary in the notebook, so its diversity is a strict
> subset of what this section measured, and the realised gain will sit a little
> under −0.0015. Conservative in the right direction.

### The interpretive point, which is worth more than the lever

Two submissions built from the identical recipe and different seeds disagree by
**0.0991 log units RMS on warm rows — 15.1% of the warm RMSLE of 0.656.** That
sounds decisive and is nearly worthless, because it enters the score **in
quadrature**: √(0.656² − 0.0701²) = 0.6522.

Set that against the board: **#6 → #8 → #9 span 0.00022, and one submission's
own seed noise is worth 0.00184 — 8.3× the entire spread between the three
uploads the last four sessions were spent separating.** The three recipes are
not merely within noise of each other; they are inside the noise of a *single*
recipe run twice. This is the sharpest available statement of why the score is
finished, and it is now measured rather than argued.

### Two loose ends, recorded because the rule is to prefer the measurement

1. **The five seed means are 1822.1 / 1825.0 / 1827.5 / 1841.6 / 1845.5** (mean
   1832.3, sd 10.5), while the shipped #8 notebook produces **1849.4** — that
   is **+1.62 sd** above the five-seed mean and just outside their range. It is
   not an anomaly at n=5, and there is a mechanical reason for it: these runs
   set `seed`, `bagging_seed`, `feature_fraction_seed`, `data_random_seed` and
   `extra_seed` all to the same value, while the shipped config sets only
   `seed` and lets LightGBM derive the rest. **"Seed 42" here is a different
   draw from "seed 42" there.** Nothing depends on it, but it means these five
   draws do not contain the shipped one.
2. **Two earlier attempts at this measurement were OOM-killed** and the cause is
   worth recording, because the box has 15GB with ~10GB held by a browser and
   an editor while the design matrix peaks at **7.6GB**. The first died to a
   concurrently launched `check_leakage.py`; the second to a `shrink()` that
   copied the frame before freeing the original. **One seed per process is the
   design that works** — it rebuilds the frame each time (~75s, cheap against a
   270s fit) and returns every byte to the OS on exit.
