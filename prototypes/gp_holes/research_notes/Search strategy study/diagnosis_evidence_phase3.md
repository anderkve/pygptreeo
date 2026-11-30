# Diagnosis, phase 3: the numbers behind the final memo

The search is the repository's `gpholes.py` (unchanged since phase 1), with a log of every candidate
and `workers=2`. Driver and targets: `code/phase3.py`; logs: `phase3/*.pkl` (read with `code/show.py`);
outputs: `phase3/batch1.log`, `batch2.log`, `batch3.log`, `pysr.log`. "Ladder": hand-written models,
each fitted as `truth.py` fits a formula (simple values held, 6 starts). About 21.5 minutes of runs:
searches 63, 113, 471, 65, 321 and 196 s, PySR 69 s, on a machine at load 7 to 11.

## Targets built

- `two`: `-x1 + x2^3/x1^2 * (x3-1)/(x3+2) * (x4-1)/(x4+2)`; x1, x2 from 0.01 to 1 and x3, x4 from 0.1 to
  10, uniform in the logarithm (the ranges of bonus.14); 100 points, 1% relative noise. Targets over 5
  decades, 80% negative. Formula as five terms: 667.0, relative noise 1.0%.
- `dist3`, `dist4`: `sqrt(sum (x_2i - x_2i-1)^2)` with 6 and 8 inputs from 1 to 5, noise 1% of the
  spread (as I.8.14). Formulas under the root: 259.2 and 266.1.
- `pow15`: bonus.7 with the power 1.5 in place of the root. Built and scored (formula 821.5), not run.

## Runs

| run | stored | new | formula | right | fits | seconds |
|---|---|---|---|---|---|---|
| srsd2/bonus.7/0, outer=() | 365.4, right, 2,427 fits | 291.4, `H(log(x1), x2/x3^0.5)` | 376.7 as `(x1 + c*x2/x3^2)^0.5`; 365.4 under the root | no | 1,757 | 63 |
| srsd2/bonus.7/1, outer=() | 404.0, right, 2,891 fits | 311.1, `H(log(x1), (x2 - c*(x2/x3^0.5)))` | 415.9; 404.0 under the root | no | 2,156 | 113 |
| srsd2/bonus.20/1, outer=() | 1090.9, a hole under the logarithm, 4,794 fits | 919.5, `c*(x1/x2)^3 + c*sin(1.38 + 0.212*(x1/x2)) - c` | 1118.1 | no | 1,982 | 65 |
| two/0 | | 499.7, `log(x4)/x1^2*H(tangle of x2 and x3, x2) - 0.998*x1` | 667.0 | no (relative error 8.8%) | 7,229 | 471 |
| dist3/0 | | 259.2, the formula | 259.2 | yes | 8,895 | 321 |
| dist4/0, max_steps=2 | | -23.0, `sqrt(H(x1, x2, x5, x6, x7, x8, (x3 - x4)))` | 266.1 | | 6,527 | 196 |

PySR 2.7.3 as `run_held_out.py --scaled` (60 s, 2 threads) on two/0: the chosen equation and every
equation of the front have a relative error of 1.0 outside the data.

## dist3 and dist4

- dist3 path: root 6.3, merge 56.5, merge 109.1, "look inside: power of sum" 222.0, "look inside: sum"
  259.2. Short fits per step: 480, 3,568, 2,174, 1,482, 715, 322, 27. I.8.14/0 (4 inputs): 4,810 fits.
- Candidates of the first hole: 268 at 4 inputs, 477 at 6, 738 at 8.
- dist4 ladder under the root: -65.0, -26.8, 21.3, 72.6, 123.6 for 0 to 4 merges; formula 266.1.
  dist3 ladder: 6.4, 56.5, 104.0, 153.8; formula 259.2.

## two/0

- Search: step 2 has `1/x1^2*log(x4)*H(x2, x3) + H(x1, x2, x3)` 411.9; step 3
  `1/x1^2*log(x4)*x2^3*H(x3) + H(x1, x2, x3)` 480.4; step 6 `1/x1^2*log(x4)*x2^3*H(x3) + x1` 493.6,
  refined in step 7 without gain. The rest are changes of input of a hole of two inputs.
- Ladder: both functions wrong, `x2^3/x1^2*log(x3)*log(x4) + x1`: 422.9 (noise 21%). One opened:
  `H(x4)` 476.8, `H(x3)` 493.6. One right and one wrong, `g(x3)*log(x4)`: 466.5. Both in one hole,
  `x2^3/x1^2*H(x3, x4) + x1`: 589.8 (1.0%). Linear in `(1 + 0.5*x3)^-1`, the other a hole: 621.8.
  Formula 667.0.

## bonus.20 without a function

- Search, seed 1: merge 812.0, `(x1/x2)^3*H(x3)` 843.1, `(x1/x2)^3` 846.2, then terms of `x1/x2` beside
  it up to 919.5. The right step `H(r) + sin(a + b*x3)^2*H(r)` is a candidate of step 2: short fits
  631.8 to 632.7, 81st to 98th of 682 (12th: 672.0), no full fit. No model with `sin(x3)^2` and a hole of
  `r` is fitted. Short fits are 150 to 190 below full fits here (the floor on their noise).
- Ladder, seed 1 (seed 0): `H(r, x3)` 812.0 (786.3), both at 30% noise; `r*H(r, x3)` 932.6 (925.9);
  `r^2*H(r, x3)` 910.6 (922.0); `r^3*H(r, x3)` 845.6 (859.7); `x1^2*H(x1, x2, x3)` 685.7 (681.5);
  `r^2*H(r) + r^2*sin^2(x3)*H(r)` 965.1 (971.1); `r^2*H(r) + r^2*sin^2(x3)` 971.0 (977.1); formula
  1118.1 (1109.3). Noise 0.5 to 2.8% from the second model on.
- Openings of `r^3` (842.8): times a hole of all inputs 842.8; `r^3*H(r, x3)` 845.6;
  `r^3*H(log r, x3)` 901.2.

## bonus.7 without a function

- Search, seed 0: the merge `H(x1, x2*x3^p)` from both starting values ends at p = -0.5 (short fits
  259.2 and 250.8, full 255.1 and 256.7), then `H(log(x1), x2/x3^0.5)` 291.4.
- With p held: -4: 45.6; -3: 105.1; -2: 189.0; -1: 240.4; -0.5: 255.1; 0.5: 156.5; 1: 125.6; 2: -27.1.
  Relative noise 1% at -0.5 and below 1% at -2. x2 takes the values -1, 0 and 1, so `x2*x3^p` fixes
  x2 and x3 for any p.
- "look inside" on `H(x1, x2/x3^2)`: one candidate, a sum (29.5); no power of a sum. Its hole has
  values from -2.45 to 1.95 (93% negative) and the model a constant of 2.5; the targets are 0.06 to 4.5.
- Under the root: `sqrt(H(x1, x2, x3))` 45.5, `sqrt(H(x1, x2/x3^2))` 328.5, formula 365.4.

## Questions of phase 2

- i.15.3x/0 (`traces/srsd3_i.15.3x_0.pkl`): the 79 unrefined models above `H((x1 - x2*x3), x2)` have 23
  distinct sets of hole inputs (the inputs of each hole), 12 distinct unions, 7 pairs (holes, inputs of
  holes), 4 numbers of terms. All 169 fitted models: 39 sets of hole inputs, 21 unions. The model is
  alone in its set; by number of terms it is 3rd of 21 and 3rd of the unrefined; by (holes, inputs) 21st.
- First holes (`phase3/first_holes.json`; seed 0 of the 80 targets with a formula and 2 or more
  inputs), fitted without a function and under each as the search does: an input of the formula has its
  length scale at the upper bound without a function in 16, under at least one function or none in 61,
  under every one in 11 (ii.11.20, i.34.14, i.43.16, bonus.19, bonus.20, i.30.3, i.48.2, iii.14.14,
  ii.21.32, ii.34.11, ideal_gas), of which 8 have a right result.
- Phase-2 check of `open` with the search's fits: `code/open_quick.py`, `open_term.py`.
