# Phase 2: `sampling`

## 1. What I take over

- *diagnosis:* the kinds A to G, the two test sets, and the cause of E: the
  parent under the root has the length scales of both angles at their bound.
- *evolution:* `open` as the general form of "add hole", with `drop inner`.
  Its i.16.6 moves that target out of kind D.
- *treesearch:* a hole is the value of a node, so no rollouts.

## 2. Disagreements and doubts

- **treesearch P2: "−49.0", "expanded once whatever they score".** That fit
  starts from the root's variances. Checked (`sampling/exchange_check.py`):
  the outer-function rule as it is, applied to the fitted `H(x3 − x4, x1, x2)`
  of the search without a function, gives 16.4, −21.8 and 22.1 under the root
  in seeds 0 to 2, 26 to 59 above the hole of four inputs. So no step without
  gain: 10 fits per model, not 190. I would build this version (line 753).
- **evolution A:** a second start for every candidate with a hole, up to 2,000
  more fits at the median. With the exchange it is needed only where a
  reduction is invisible under every `g`; no such run is known. To settle:
  the hard set with each alone.
- **diagnosis, G as "the hard kind":** three memos find bonus.14 by one
  re-opening of its result (657.6 → 880 → 890). G is then bonus.20/1.
- **treesearch P3:** with `beam=1` three of four runs end 3 to 11 lower, and
  kind F asks for more paths, not fewer. To settle: `beam=1` and `2` on both
  test sets.
- **The reverse move.** I would build evolution's: a rule beside
  "add hole" with the same floor, for models without a hole. `tried` already
  skips a hole the search came from. I withdraw my sweep.

**Would a population or a chain pay anywhere?** It needs one of these:

- *A valley that only a worse model crosses.* The deepest traced is bonus.14:
  the right child is 138th of 1,074 short fits, 18 below the 5th. No
  tournament or temperature keeps it without the hundred before it; the
  reverse move crosses from the other side in one step.
- *Results of like score that restarts tell apart.* Phase 1: no.
- *Fits a thousand times cheaper.* True only inside a hole of one input, where
  `resolve` scores in closed form. A random or evolutionary search over small
  expressions for one hole, where the 60 families end, could pay there:
  i.39.11/1 and Planck, 4 of the 225 runs.
- *More than 5 inputs,* where a seeded part of the candidates might do. No
  stored run tests this.

## 3. Questions

- *diagnosis:* how many first holes have a length scale at its bound under
  every `g`? There the exchange cannot help. Does re-opening move bonus.20/1?
- *evolution:* does `open` work under a function? Does resetting only the
  length scales at their bound, with no second fit, find the merge?
- *treesearch:* with `open` and `drop inner` in, do the runs that `beam=1`
  lowered recover?

## 4. Ranked proposal

1. Exchange between functions (line 753). E, 3 runs. 10 fits per such model.
2. `open`, `drop inner`, and `u/v` for `1/(v/u)`. G (bonus.14), D (i.16.6); C
   and A expected. 5 to 10% of a search.
3. A last refit of the near-best models from new starts of the noise. B, 3
   runs. Tens of fits.
4. A second start in the short fit, for a parent with a parameter at its
   bound, only if 1 leaves E.

Not now: P3, recombination, my seeded perturbation. Open: bonus.20/1,
i.39.11/1, F, Planck.
