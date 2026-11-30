# Phase 2: evolution

## 1. Taken over

- diagnosis: the kinds A to G; its trigger for a second start; new starts in
  a last pass.
- treesearch: `open` as a rule in `moves`; `beam=1`.
- sampling: the sharpness of the evidence, which closes annealing and MCMC;
  the condition of line 753.

## 2. Disagreements and doubts

**The coefficient is not the cause in E** (sampling, treesearch, the
coordinator's note). My counts, seed 1: with the coefficient held at −1 the
default start ends at −48.0 and 3 of 12 random starts at −22; with it free, 3
of 12 at −25. Treesearch's E3 has the held merge at −49.0. With the
coefficient free and one fixed start (holes smooth, noise 1%) the merge is
first of 132 in three seeds. The start of the variances decides, also for a
model handed from one g to another. To settle: i.29.16 ×3 in a search with
the second start alone, and with line 753 alone.

**Reverse move: the rule in two forms:** a factor becomes a hole, and a term
gets a hole as a new factor. Treesearch's P1 has the first only and misses
D: i.16.6 goes 320 → 354 → 366.2 in 138 fits, so it is no control
(diagnosis). One fit per part.

**Exchange between g: sampling's version**, one condition. P2's forced step
covers a merge at the bad optimum, which the second start repairs.

**"No path falls more than 12 below its parent"** (diagnosis): bonus.14 has
466 under 490.

**"No new algorithm", tested.** A population pays if (1) the right path
trails for some steps, not by a fault of the fit; (2) no later choice at one
place repairs it; (3) the trailing model can be found among its rivals, at
100 to 260 fits an expansion.

- bonus.14 fails (2): `open` repairs it in 67 fits. By rank it was 138th.
- F (i.15.3x/0) meets (1) and (2). Checked now: `x1` → `x1·H(x2)` scores
  513.6 against 518.5, so `open` does not repair it. It fails (3) by rank,
  with 79 models above it. The gain is 9; the run passes as right.
- bonus.20/1 may meet all three: without a function its path has 812, 808,
  1118 while the logarithm leads.

One run of 225, perhaps two. The one choice that changes every term is g,
and there the search has a population already: one line per g, without
migration, which the exchange adds. A case to construct: bonus.7 with
`outer=()`, where NOTES has a wrong merge 56 ahead.

## 3. Questions

- diagnosis: among the 79 models above `H(x1 − x2·x3, x2)`, how many distinct
  sets of hole inputs? Is the 808 of bonus.20 the best unrefined model of its
  line?
- sampling: what does bonus.20 score without a function, with the
  reductions of its logarithm line carried over?
- treesearch: with `beam=1`, are the three lower results of kinds A and B?

## 4. Combined proposal

1. Second start of the short fit where the parent has a length scale or its
   noise at a bound; new starts in the last pass. E, B: 6 runs. One more
   short fit per candidate of such a parent.
2. `open` in two forms, in place of `add hole`. G (bonus.14), D (i.16.6): 4
   runs. 5 to 10%.
3. Last pass: zero as a simple value, `u/v` for `1/(v/u)`, `log(u/v)`. A, C:
   10 runs. Tens of fits.
4. Exchange between g: bonus.20/1, bonus.7. About 20 fits per model.
5. Then, for speed: `beam` 1 or 2, and children composed within a step.

Not: a population, annealing, restarts.
