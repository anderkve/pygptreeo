# Final: diagnosis

## 1. The targets

The search is the repository's, unchanged, with every candidate logged (`diagnosis/code/phase3.py`; numbers in `diagnosis/phase3/evidence3.md`). 100 points each:

- **`two`**: `−r + d³/r²·g(α)·g(β)`, `g(a) = (a−1)/(a+2)`: bonus.14 with two functions of the kind it gets wrong. 4 inputs.
- **`dist3`, `dist4`**: I.8.14 in 3 and 4 dimensions, 6 and 8 inputs.
- **bonus.7 and bonus.20 with `outer=()`** (* below).

## 2. What the runs show

| Run | Stored | New | Formula | Right | Fits |
|---|---|---|---|---|---|
| bonus.7/0* | 365.4 | 291.4 (hole) | 376.7 | no | 1,757 |
| bonus.7/1* | 404.0 | 311.1 (hole) | 415.9 | no | 2,156 |
| bonus.20/1* | 1090.9 | 919.5 | 1118.1 | no | 1,982 |
| `two`/0 | | 499.7 (hole) | 667.0 | no | 7,229 |
| `dist3`/0 | | 259.2 | 259.2 | yes | 8,895 |

- **More inputs: the search holds, at a cost.** `dist3` takes 8,895 fits where I.8.14 takes 4,810. At 8 inputs the first two steps take 6,527 fits and the right merge; by single fits each of the four merges gains 38 to 51. The full run was beyond my budget.
- **`two`: no way back, repairable at one place.** As in bonus.14, `log(x4)` is fixed in step 2 and `x3` stays a hole. With both functions wrong (423), opening either gains 54 or 71, but the right function of `x3` scores 27 below its hole while `log(x4)` stands, so `resolve` cannot finish. What works is the factor back into the hole of its term: `log(x4)·H(x3)` → `H(x3, x4)` has 590, then 622, then 667. `open` for models without holes does not make this move.
- **bonus.20 without a function: a missing rule.** The right step is 81st of 682 short fits, at 30% noise. With a power of the merged input as a factor while the input stays in the hole, `r²·H(r, x3)` has 911 at 1.4% noise where `H(r, x3)` has 812; then 965, 971, 1118. Single fits; seed 0 agrees.
- **bonus.7 without a function: the one case for more paths.** With correct fits the evidence prefers the merge `x2/x3^0.5` (255) to `x2/x3²` (189), and nothing leads back. Even from the right merge, "look inside" offers no power of a sum: the hole shares its offset with the constant. With the functions on, the root solves it.

## 3. Answers

- **Evolution:** the 79 models above `H(x1 − x2·x3, x2)` have 23 distinct sets of hole inputs. The 808 of bonus.20 is not on the frontier: its parent gets no full fit. Bonus.14 does have a step 24 below its parent.
- **Treesearch:** the set of hole inputs keeps the model, at 39 groups for 169 models. I no longer back a wider frontier: the gain is 9 in one run.
- **Sampling:** of 80 targets, 11 have an input of the formula with its length scale at the bound under every function, 61 under at least one; 8 of the 11 are right, so a bound alone is a poor trigger. Re-opening `r³` of bonus.20 gains nothing; the factor above does.

## 4. Final suggestions

1. **A last pass beside the roundings** (A, B, C: 13 runs; tens of full fits). Measured for B; expected for A and C.
2. **The reverse move in three forms, in place of "add hole":** a factor becomes a hole (bonus.14), a term gets a hole of all inputs (i.16.6), a factor goes back into the hole of its term (`two`). 5 to 10% more fits. The first two pass the search's own short fit; the third rests on single fits.
3. **A power of an input as a factor while the input stays in the hole:** bonus.20, and likely other targets over decades. Single fits; it needs a search.
4. **The fit from a parent that ignores inputs:** the exchange or the second start, as the others' searches decide.
5. **Small repairs:** a start of `resolve` with its zero outside the data; "look inside" reading a hole together with the constant.

**No new algorithm.** On targets built to break the search, every failure but one was a missing way back or a missing rule, with a gain at each step once the move exists. PySR (60 s, scaled inputs) did not find `two` either. The exception is a fitted exponent that the evidence gets wrong.

**Where I changed my mind:** I proposed random new starts and a wider frontier, called i.16.6 out of reach, and found nothing cheap for bonus.20. I withdraw all four.

**Unsolved:** the cost above 6 inputs; a wrong exponent with correct fits; i.15.3x; Planck. Items 3 and 5 and the third form of 2 have not run in a search; `two` and `dist3` have one seed.
