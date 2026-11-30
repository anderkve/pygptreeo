# Final: evolution

## 1. What I built

Two changes of `_quick`, each in a copy of the folder (`evolution/gp3`, `gp3r`):

- **Second start** (the assignment): `evolution/second_start.diff`, 29 lines
  added, 4 removed. Where a length scale or the relative noise of a model is
  at its upper bound, each candidate made from it gets a second short fit
  (log amplitudes and length scales 1, noise 1%); the better is kept.
- **Reset** (sampling's question): `evolution/reset_ls.diff`, 5 lines added, 1
  removed. A length scale of a candidate at its upper bound starts at 1. No
  trigger, no second fit.

## 2. What the runs show

Score and fits; `evolution/p3_table.txt` has the verdicts.

```
run          formula   stored        second start   reset
i.29.16/0     257.2    131.3  5612   264.2  8461    264.1  5356
i.29.16/1     260.9     98.1  5992   261.9  9763    261.9  6112
i.29.16/2     284.7    165.2  5013   292.0  8770    291.9  5347
i.12.4/0      702.2    702.2   439   702.2   757    702.2   439
rydberg/0     147.6    147.1  1127   147.1  1153    147.1  1128
ii.21.32/0    515.9    515.9  1343   515.9  2189    515.9  1345
I.6.2/0       271.5    272.5  1497   272.5  1497    272.5  1497
newton/0       43.7     43.7  2315    43.7  3170     43.7  2315
I.10.7/0      297.3    297.4  2404      -     -     297.4  2403
iii.10.19/0   432.6    432.6  2555      -     -     432.6  2551
i.6.20b/1    1083.7   1083.7  2776      -     -    1083.7  2948
toy/0         283.1    283.1  2869      -     -     283.1  2873
i.27.6/0      400.6    401.4  3185      -     -     401.4  3185
I.37.4/0      279.3    279.3  3450      -     -     279.3  3287
bonus.19/0    540.2    540.2  4685      -     -     540.2  4494
I.8.14/0      268.6    268.6  4810      -     -     268.6  4826
I.12.11/0     276.6    276.6  8372      -     -     276.6  7221
```

- **Both find i.29.16 in all three seeds,** right by the rule (stored: one
  of three), by one path: `sqrt`, merge, linear, look inside, factor, resolve.
- **Second start:** 62% more fits on i.29.16, and 0 to 72% more on five easy
  runs, with the same scores. I stopped it there for the budget, once the
  reset did the same.
- **Reset:** 1% more fits on i.29.16 and 3% fewer on the 14 easy runs. Every
  easy score is the same to 0.02, and every verdict. Four results are
  written differently, one for the worse: bonus.19/0 has `(1 + 0.5·x2)^−2`
  for `1/x2²` at the same score. Fits move by up to 14% (I.12.11/0); I
  cannot explain them run by run.
- Used: about 29 minutes of two workers.

## 3. Answers

- **diagnosis:** above.
- **sampling.** The reset alone finds the merge: first of 132 at the node,
  and in three searches. Its window: starts of 0 to 1 work in all three
  seeds, −1 fails in one, 2 in two. `open` under a function: not run; "add
  hole" under the logarithm took i.6.20b from 848 to 920 (README).
- **treesearch.** With the second start at 0.1%, 1% and 10% noise the merge is
  first of 132 in all three seeds. With 10% noise in the data (i.29.16,
  seeds 1 and 0) no start finds it under `sqrt` (8th and 5th of 132),
  because there is nothing to find: 13 random starts end at −54.5 and −50.8,
  the first hole at −53.6 and −48.8. Without a function the merge gains 31
  and 28. One step on under `sqrt`, `H(x1, x2) + cos(x3 − x4)·H(x1, x2)`
  has −15.5 and −16.2, then 8.5, 23.2 and the formula at 35.0. So at 10%
  noise the step without gain is real, and only a model handed over and
  refined once crosses it: your P2. But the search (seed 1, reset) ends at
  41.2, above the formula, 2.9% off outside the data: a miss of the score.
  PySR on bonus.20: not run.

## 4. Final suggestions

1. **The reset of length scales at the bound.** Fixes E (3 runs, in 3
   searches). No cost. Sure for these 17 runs; the check runs are next. The second start is the fallback, at 30 to 60% more fits.
2. **`open` in two forms in place of "add hole".** bonus.14, i.16.6: 4 runs,
   5 to 10%. Sure at the node; treesearch's searches decide.
3. **A last pass:** a refit from new starts, zero as a simple value, `u/v`,
   `log(u/v)`. A, B, C: 13 runs, tens of fits. Not built by me.
4. **The exchange between functions.** Not needed for i.29.16 after 1. Where
   a merge has no better optimum under a function, a model handed over has
   to be refined once to count.

Not: a population, annealing, restarts.

**Where I changed my mind.** From a second start for every candidate, to a
triggered one, to a reset with no second fit. "No stored miss shows the beam
to be too narrow": i.15.3x/0 does. "A forced step is not needed" (phase 2):
at 10% noise it is. Recombination within a step: never measured, withdrawn.

**Unsolved:** bonus.20/1, i.15.3x/0, Planck; 10% noise, where the evidence
prefers an approximation; more than 5 inputs.
