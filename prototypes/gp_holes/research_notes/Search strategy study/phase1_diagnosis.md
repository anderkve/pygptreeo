# Phase 1 memo: diagnosis

Basis: the stored passes (225 runs); a copy of the search that logs every candidate, run on 7 misses ("traced"); single fits of models along the path to a formula. "Read": from stored results and the code. Numbers: `diagnosis/evidence.md`.

## 1. The kinds of miss (26 runs)

**A. The right function at a higher cost: 7** (I.40.1 ×3, isothermal ×3, bonus.20/0; 1.8 to 11.4), as in `log x3 − log x4`. Isothermal/0, traced: the merge to `H(x3/x4)` is 28th of 1,096 short fits; 12 go on. No rule rewrites a form.

**B. The formula is reached and fitted too low: 3** (I.8.14/2, docs/simple ×2; 3.4 to 5.9). I.8.14/2, traced: the search has the formula at 267.8, and 3 new starts of the variances give 271.3, the score of `truth.py`.

**C. A leftover that no rule removes: 3** (I.12.11/2, i.6.20b/0, bonus.4/0; read; 2.3 to 10.2): a summand of no weight in a sum from "look inside".

**D. No way there by the rules: 3** (i.16.6 ×2, i.39.11/1; 11 to 34). i.16.6 needs `x1+x2` and `x1·x2`; a merge uses its inputs up. `(x1+x2)·H(x1,x2)` scores 354, between the first hole (326) and the formula (366), and no rule writes it. i.39.11: `resolve` has no start for `(1−x1)^−1`, which scores 676 where the hole has 379.

**E. A candidate inherits a fit that ignores its inputs: 3** (i.29.16 ×3, seed 1 traced; 120 to 163). Under the root, the first hole has the length scales of both angles at their upper bound, and 23% noise. The merge of the angles, fitted from there, shows no gain (−48.4). With new starts of the variances in its short fit it has 1.1% noise and −21.8, the best under the root by 19; then 135, 185, 243, 261. In a search (traced with new starts in the full fits) it was 10th of 264 short fits, of which 3 go on, and the root was refined once.

**F. Outrun by another path: 1** (i.15.3x/0, traced; 9). `H(x1−x2·x3, x2)` gets a full fit (467.5) and is never refined: 79 unrefined models end above it. Its path trails the one taken by 23 for two steps, and ends 9 higher.

**G. Holes that cannot hold the function on the way: 3** (bonus.14 ×2, bonus.20/1; one traced; 27 to 241). Targets over 6 to 7 decades; every model on the way has relative noise at its 30% bound, also from 6 new starts. bonus.14: of 1,074 short fits `log(x5)` is 5th and the right function of `x5` 138th; in full the two right steps score 466 and 478, their parent 490, the step after 858. bonus.20: 812, 808, then the formula at 1118; under the logarithm, where holes fit to 0.9%, 877, 1014 and a hole at 1091.

**Not analysed: 3** (planck).

Sixteen of the 26 pass as right. Of the 20 wrong results among 186 judged runs, 5 are misses of the search.

## 2. What each kind needs

- **A, B, C (13 runs): no search.** A last pass over the near-best models, beside the roundings: a refit with new starts of the noise, zero as a simple value of a coefficient, identities.
- **D (3): rules.** No search over the present rules finds these; one that edits the symbolic part would.
- **E (3): a fix of the fit.** New starts in the short fit of a candidate whose parent has a length scale or its noise at a bound, and a second refinement for a function that trails.
- **F (1):** a frontier that keeps unlike models, in place of the 4 best.
- **G (3): the hard kind.** bonus.14: a move that makes a factor a hole again; from a model the search refined (656), `log(x5)` → `H(x5)` gives 884 in one step. bonus.20: nothing cheap found.

In no traced case does the right path fall more than 12 below its parent. It trails a rival by 20 to 300 for one to three steps. The need is a second path kept alive, not a worse model accepted.

## 3. Test cases and measurements

- **Hard, 11 runs** (`diagnosis/testcases.txt`; 45,032 fits, 9 minutes on 4 cores): i.29.16 ×3, bonus.14 ×2, bonus.20 ×2, i.15.3x/0, and as controls i.16.6 ×2 and i.39.11/1, which a change of the search alone should not find.
- **Must not get worse, 14 runs** (all right; 41,827 fits, 7 minutes; 2 to 5 inputs, every kind of rule).
- **Per run:** the score of the result less that of the formula (found: above −1); right by the rule, alone and with the alternatives; fits; processor seconds.
- **Judge on counts over a set:** a change in the last digits of the fits moved 12 of 180 searches by more than 0.5 (NOTES). A proposal should say beforehand which kinds it claims.
- `diagnosis/code/valley.py` scores a path without a search.

## 4. What I am unsure about

- E rests on single fits. Two searches on i.29.16/1 with new starts in the full fits only ended at 91.4: the short fit had already moved the coefficient of the merge. New starts in the short fits are untested in a search, and may cost other runs.
- C, I.40.1 and bonus.20/0 are read, not traced. The counts are of one pass; results move between passes.
- Whether any search gets bonus.20 without a better stand-in for a hole over decades.
