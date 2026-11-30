# Phase 1 memo: treesearch

E1 to E5: measured here (`search_study/treesearch/`). Other numbers: counts
from the 225 stored runs.

## 1. Diagnosis

**Few misses are for want of look-ahead.** The 26 runs with the right
formula more than 1 above the result, by their paths:

- 14 are the right function in a form that no rule tidies, 2 to 11 below.
  All pass as right.
- 3 keep a wrong function of one input (bonus.14 twice, i.39.11).
- 9 are lost on a plateau or under the wrong function g, or need a form
  that no rule makes (i.29.16, i.16.6, Planck, bonus.20).

Of the 20 results that are wrong by number, 5 are misses of the search.

**The budget.** 95% of the fits are short fits, 70% of them for "factor" and
"linear". One expansion took 116 to 221 short fits (E3); a run has 290 to
1,070 fits per step of its path, so an estimated 3 to 5 expansions per step
that leads on, some tens in a run.

**Other methods:**

- *MCTS, bandits over nodes:* some tens of expansions give no statistics,
  and a node needs no rollout: the hole is its value.
- *Bandit over rules, paths as prior:* "linear", "change input", "power" and
  "no interaction" take 50% of the fits for 11% of the 827 path steps. An
  oracle that skips them in the 169 runs whose path has none saves 27%,
  and "linear" decides i.29.16.
- *Closed-form gains for more rules:* no (E4). The gain of the second hole
  of "linear", from the short fit of its "factor" twin with the rest held,
  ranks the best structure 5th, 18th and 8th of 30 to 44: a twin that does
  not fit takes its misfit for noise. `resolve` works because its hole
  already fits.
- *Optimistic priority:* a hole can still gain about n·log(its noise / best
  noise seen), 318 at 24% against 1%: the same for every hole that does not
  hold its function. It says whether to go on, not where.

**Where the search is greedy:**

1. Edges go one way: no rule turns structure back into a hole.
2. Under each g it is a line: one model per step, 3 full fits (`search`,
   lines 1621–1628, 1671–1672). What one g finds is not used under another.
3. A hole that does not hold its function gives a plateau. i.29.16 under
   the root (E3): the first hole −48.0, its 12 merges −92.6 to −40.8, the
   merge of the angles as `x3 + 2·x4`, its coefficient unseen. i.16.6 (E2):
   516 of 729 fits raise the score by 0.04; as I read `moves`, no rule
   makes `(x1 + x2)·H(x1·x2)`.

## 2. Proposals

**P1. A rule that undoes: "re-open".** For each symbolic factor of one input
`u`, the model with `H(u)` in its place; `resolve` then chooses again with
all else in place. E1, the two results of bonus.14: 657.6 → 880.0 with the
hole → 890.6 after `resolve` (formula 892.9), and 400.9 → 627.9 → 639.4
(641.6), in 11 fits and one `resolve` each. The hole scores higher, so the
search as it is would follow it. About 10 lines in `moves`; it may replace
"power" (5,368 fits for 2 path steps) and the squared sines of the library.
With it, two moves for the 14: drop a summand inside a sum, and `u/v` for
`1/(v/u)`. Expected cost: a few percent.

**P2. Carry reductions from one g to the others and follow them one step
without gain: the look-ahead that pays.** A merge or a dropped input of the
first hole is a property of the target, whatever g. Those with a clear gain
under any g are fitted under the others with the coefficient held, and
expanded once whatever they score. i.29.16: the merge of the angles gains
59 without the root (NOTES), nothing under it. E3, seed 1:
`sqrt(H(x3 − x4, x1, x2))` −49.0 → 134.6 by "linear" with
`cos(b·(x3 − x4))`, noise 24% to 1% → 185.0 → 243.0 (formula 260.9, result
98.1), in 585 fits against 5,992. It takes over part of the `own_*`
settings. Cost: about 190 fits per reduction and g at 4 inputs.

**P3. One model at a time, best first, to a budget** (to be measured
first). Expand the best model, go to its siblings only when it stalls, stop
at a budget (limited discrepancy search), in place of `beam`, `patience` and
the `own_*`. E5, `beam=1` as its lower bound, four runs: 43%, 31%, 31%
and 66% fewer fits; all four the right function, three of them 3, 3 and 11
lower, in a longer form or from a poorer fit. The beam buys several routes
to one formula.

## 3. Cheapest experiments

- P1: the rule in a copy, on the 17 runs above, then the check runs.
- P2: i.29.16 in 3 seeds, and bonus.7, where NOTES has the reverse case.
- P3: `beam=1` and `beam=2` on the check runs, no change of code.

## 4. Unsure

- P1 and P2 were tried by hand at the node where they apply, not inside a
  search.
- P2: one step sufficed for one target. Without a hint from another g, the
  24 held merges of 4 inputs cost about 4,500 fits.
- P1: whether forms within the noise trade places more often (II.11.28).
- Small samples: E4 three nodes, E5 four runs.
