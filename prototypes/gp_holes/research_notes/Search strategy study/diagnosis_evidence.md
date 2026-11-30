# Diagnosis: the numbers behind the phase 1 memo

All scores are full fits on the data of the run. "Ladder": hand-written models along a path to the
formula, each fitted as `truth.py` fits a formula (simple values held, 6 starts); `code/valley.py`.
"Traced": from a copy of the search that logs every candidate (`code/gpholes.py` with `LOG`,
`code/trace_runs.py`, `code/show.py`; logs in `traces/`). The traced runs give the stored result,
score and number of fits.

## Ladders

srsd4/i.29.16/1 (formula 260.9, result 98.1)
- no function around it: `H(x1,x2,x3,x4)` -52.8, `H(x3-x4,x1,x2)` 7.1
- under the root: `H(x1,x2,x3,x4)` -48.0 (23% noise), `H(x3-x4,x1,x2)` -21.8 (1.1%),
  `H(x1-x2,x3,x4)` -40.8 (the merge the search takes)
- `H(x1,x2) + cos(x3-x4)*H(x1,x2)` 134.6; `x1^2 + x2^2 + cos*H(x1,x2)` 185.0;
  `H(x1,x2) + cos*x1*H(x2)` 176.5; `x1^2 + x2^2 + cos*x1*H(x2)` 242.8; formula 260.9
- the root's hole has length scales (1.27, 1.02, 5, 5) in logarithm: the two angles at the upper bound
- the merge of the angles as a candidate of the search (`_quick`, then `_full`):
  from the parent's parameters: short fit -46.4 with c = 2.87, or -47.5 with c = -23.9; full -48.4, -48.5
  with new starts in the short fit (`fresh`): short fit -18.0, c = -1.01, noise 1.1%; full -21.81
- in the search (traced with 3 new starts of the full fits): 264 candidates under the root in step 2,
  best short fit -41.4, 3rd -42.1, 12th -46.6; the merge of the angles 10th (-46.3). The root is
  refined in step 2 only. With 12 full fits per function as well, its full fit is -48.39 as `x3 + 2*x4`.
  Both searches end at 91.4.

srsd2/bonus.14/0 (formula 892.9, result 660.6)
- `H(x1..x5)` 397.0; `cos(x2)*x1*H(x3,x4,x5)` 489.9; all with relative noise 0.300
- linear in `log(x5)` (the search's step) 491.2; linear in `(1+0.5*x5)^-1` 465.8; linear in `x4^3` 478.3
- `x4^3/x3^2*cos*x1*H(x5) + cos*x1*H(x3,x5)` 858.4 (noise 0.8%); `... H(x5) + cos*x1*x3` 884.4;
  `... log(x5) + cos*x1*x3` 656.3 (noise 16%); formula 892.9
- traced, step 3: 1,074 short fits, all at relative noise 0.300; 12th best 462.2; linear in `log(x5)`
  5th (464.2), linear in `(1 + ?*x5)^?` 138th (446.4)

srsd2/bonus.20/1 (formula 1118.1, result 1090.9 under a logarithm, with a hole)
- no function: `H(x1,x2,x3)` 671.0, `H(x1/x2,x3)` 812.0, `H(r) + sin(x3)^2*H(r)` 796.8,
  `r^2*sin^2 + H(r)` 808.0, formula 1118.1; all but the formula at relative noise 0.300
- under the logarithm: `H(x1,x2,x3)` 785.5, `H(x1/x2,x3)` 876.6, `H(log(x1/x2),x3)` 1013.6 (noise 0.9%)

srsd3/i.15.3x/0 (formula 527.6, result 518.5)
- `H(x1,x2,x3)` 351.1; `H(x1,x2,x2*x3)` 458.4; `H(x1-x2*x3, x2)` 467.5;
  `(1+c*x2^2)^-0.5*H(x1-x2*x3)` 481.5; formula 527.6
- the result, `(1+c*x2^2)^-0.5*x2*x3 + x1`, 518.5; with the factor on `x1` as well, as two terms, 511.9
- traced: the path taken has 468.3, 490.2, 504.5, 509.2, 513.6, 518.5. `H(x1-x2*x3, x2)` gets its full
  fit in step 2 (4th of 819 short fits) and is 99th of the 169 fitted models at the end, not refined

srsd3/i.16.6/0 (formula 366.2, results 332.4 and 338.7)
- `H(x1,x2)` 326.3; `H(x1+x2, x1*x2)` 330.9; `(x1+x2)*H(x1,x2)` 354.0; `(x1+x2)*H(x1*x2)` 362.5;
  `x1+x2` 320.4; formula 366.2. No rule gives a hole both `x1+x2` and `x1*x2`, or a factor that
  stays an input of the hole.

srsd/i.39.11/1 (formula of truth.py 670.3, result 659.1)
- `H(x1,x2,x3)` 277.6 (noise 30%); `x2*x3*H(x1)` 378.9 (14%); `x2*x3/x1*(1-1/x1)^-1` 670.3;
  `x2*x3*(1-x1)^-1` 676.3
- `resolve` on `x2*x3*H(x1)` proposes `(1 + c*exp(r*x1))^-1` (640.5 after a fit), `(1 + c*exp(r*x1^2))^-1`,
  `(1 + c*exp(r/x1))^-2` and two pairs (`code/probe_resolve.py`). x1 runs from 1.0058 to 1.98; the pole is at 1.

## Other traced runs

benchmark/isothermal/0: step 3 refines `x1*x2*H(x3,x4)` (208.2). "look inside: sum" gives
`(log(x3) - log(x4))*x1*x2` 279.6. The merge `x1*x2*H(x3*x4^?)` has a short fit of 226.5, 28th of 1,096
(12th: 241.2), and no full fit.

benchmark/I.8.14/2: `sqrt((x1-x2)^2 + (x3-x4)^2)` is among the fitted models at 267.80 (log evidence
327.06; noise inside the function 2.9e-3, outside 1.4e-4, relative 4.3e-3). Fitted again from its own
parameters: 267.80. With 3 new starts: 271.31 (330.10; 3e-6, 9.0e-3, 2.1e-3), the score of truth.py.
The result, with a factor `(1 - 0.0024*x1)^-0.5`, has 267.92.

docs/simple: `cos(?*x4) + x1^2` over 12 starts of the variances: 787.5 to 807.1 in seed 0,
756.6 to 797.6 in seed 2 (data without noise).

## The first hole of every run

`roots.json`: score and noise levels of the first hole of the 225 runs. A first hole with relative
noise above 20% does not tell a miss: 79 runs have one, and 6 of them are misses (16 of the 125 with
low noise).

## Verdicts of the stored passes

225 runs: 166 right, 34 judged by eye, 13 put down to the score, 10 to the search, 2 without a formula.
Of the 20 wrong among the 186 judged by number: 13 score, 5 search, 2 no formula.
