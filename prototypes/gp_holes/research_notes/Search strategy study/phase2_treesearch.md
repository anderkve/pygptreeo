# Phase 2: treesearch

## 1. What I take over

- **Diagnosis, evolution: i.29.16 is a miss of the fit (kind E), not a
  plateau.** My −49.0 for the merge held at −1 was the inherited optimum. I
  withdraw "follow a reduction one step without gain".
- **Sampling: the exchange between g as the condition of line 753.**
  Checked (`treesearch/p2_check_exchange.py`): the merge as the search fits
  it without a function (39.6, 7.9, 45.4 in seeds 0 to 2), handed to the
  root as "outer function" does it, ends at 16.4, −21.8 and 22.1 with 1%
  noise, coefficient held or free: the right optimum in 3 of 3 seeds, by
  the exchange alone.
- **Evolution: `open` with a hole as a new factor of a term.** It writes
  `(x1 + x2)·H(x1, x2)` (354), which I said no rule makes.
- I drop my P3: kind F and my `beam=1` runs say the beam's width is used.

## 2. Doubts, and which version to build

- **Reverse move:** evolution's, as a rule for a model without holes, with
  the floor of "add hole" and in its place. Sampling's sweep is a further
  phase; mine is a part of it. A factor of a merged input should open to a
  hole of that one input first, for `resolve`.
- **Second start (evolution A):** its "noise at 1%" is the noise of every
  benchmark. To settle: the start at 0.1% and 10%, and a target with 10%
  noise. At up to twice the short fits it is the dearest proposal; I would
  build diagnosis's trigger (parent at a bound), after the exchange.

**Is "no new algorithm" right?** For a population or a chain to pay, three
things must hold together: (1) steps where holes say nothing even when
fitted well; (2) a right child that no rule singles out, one of hundreds
(bonus.14, step 3: 138th of 1,074, all at 30% noise); (3) a candidate about
1,000 times cheaper than a fit with a hole, so formulas without holes, as
in PySR. Among the 225 runs only kind G has (1) and (2); `open` gets around
bonus.14, which leaves bonus.20/1. PySR has 0 of 4 on these two targets
(stored: 60 s, inputs in their units). No stored case shows a gain;
bonus.20 is where to test it.

## 3. Questions

- **Diagnosis:** what measure of "unlike" would have kept
  `H(x1 − x2·x3, x2)` among the 79 above it?
- **Evolution:** is the merge still first with the second start at 0.1% and
  10%? Does PySR with scaled inputs find bonus.20? After `open`, is
  `H(log(x5))`, 8 above the formula, the result?
- **Sampling:** with line 753 changed, how many models of a run are handed
  over, and do the `own_*` limits cut their path short?

## 4. What I would back, ranked

1. **A last pass beside the roundings:** new starts of the variances, zero
   for a coefficient inside a sum, `u/v` for `1/(v/u)`. A, B, C: 13 runs.
   Tens of full fits.
2. **`open` and `drop inner`, in place of "add hole".** G (bonus.14), D
   (i.16.6): 4 runs. 5 to 10% of the fits.
3. **Exchange between g.** E: 3 runs. About 20 short and 15 full fits per
   model handed over.
4. **A start of `resolve` with the pole just outside the data.** D
   (i.39.11).
5. **The triggered second start,** if 3 leaves cases like E. Up to twice the
   short fits where it fires.
6. **Recombination within a step** (evolution C): one full fit a step.

Not: a population, a chain, sampling's C, a bandit over rules, a narrower
beam.
