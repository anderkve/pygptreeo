# GP holes: limitations, issues and ideas

Notes for the further development of the prototype. The README has what the
prototype does and the results.

## Where the prototype stands

Closing notes of the session of 27 November 2026, for the one that takes over.

**Added in this session.** Each has a section in the README, from "A faster
search" on.

- `truth.py` has the right formula of each target as a model that the rules
  can write, and scores it on a data set. For I.30.5 and Planck's law it is a
  model with a hole, and SRSD iii.15.12 has none. `run_baseline.py` runs the
  search on the five sets with that score beside each result, and with
  `--check` on 41 of the runs.
- Speed: the gradient of the evidence without a second kernel matrix, outer
  functions that trail are left alone, and the short fit starts with scaled
  variances and has 20 iterations. A search takes less than half the time it
  took: 31 s against 71 s for `toy`.
- Rules: "add hole", for a model that has no hole left, and "look inside",
  which proposes a sum, a power of a sum or the logarithm of a sum from the
  values of a hole.

**The check runs.** `python run_baseline.py NAME --check` takes 14 minutes
on 4 cores: 19 runs of the benchmark, 11 and 7 of the two SRSD samples and 4
empirical laws. `results/baseline_default_check.txt` has them for the
default, taken from the full pass (1 December, the second of that day): 33
of the 37 runs with a rule are right, and 34 with the alternatives, in
78,054 fits. Not right are II.11.28 in two of its three seeds (in seed 1
another function fits within the noise, and one of the alternatives is
right; in seed 2 the result is the form of the formula, with constants too
far off outside the box of the data), I.30.5 (no arcsin in the library) and
bonus.20 in seed 0, which ends at a hole ("The beam"). The 4 laws are
found.
Earlier: `results/baseline_check.txt` with the rules for a hole of one
input as they were (`--off '^resolve'`, 29 November), 33 and 34 in 134,142
fits; `baseline_join_check.txt` after the three changes that followed the
first pass of 1 December, 34 and 35 in 117,295 fits.
`baseline_window_check.txt` is the same as the check runs of the pass.

These runs are not a test: every change was tried on them, and some were
made for one of them (SRSD i.6.20b, iii.10.19 and i.39.11).

**The full pass.** `python run_baseline.py NAME` runs the searches of all the
sets. `results/baseline_default.txt` has it for the default (1 December,
the code of commit f22c9e9; "The pass of the four changes" below): 180
searches in 70 minutes on 4 cores, alone on the machine, with 349,904 fits.
Right are 46 of 51 on the benchmark and 28, 28 and 24 of 30 on the three
SRSD samples: 126 of the 141 runs that are judged by number, and 127 with
the alternatives. The right formula is more than 1 above the result in 14
of the 180 runs. Without the examples of PySR's documentation it is 168
searches in 54 minutes, with 296,148 fits. The fourth sample with the same
code has 45 of 45 in 56,300 fits (`results/baseline_srsd4_f22c9e9.txt`).
`results/baseline_default_ddad3a7.txt` is the first pass of 1 December,
with the changes of "The search study" and before the four: 125 and 126,
528,204 fits and 101 minutes. Its formulas were scored without the join of
equal weights; with `truth.py` as it is, the formula is above its result
in 38 runs.
`results/baseline_default_dd070ee.txt` is the pass of 30 November: the same
counts, 496,119 fits and 99 minutes.
`results/baseline_default_3c2a415.txt` is the pass of 29 November, before
the changes of "The review of the code" below: 124 and 126, in 125 minutes.
`results/baseline_resolve.txt` has its 168 searches from before "log of sum"
and the look inside with the terms beside a hole went out of the default:
the same result and score in every run, in 416,467 fits against 416,998
(README, "One rule for a hole of one input").
`results/baseline_reference.txt` is that commit with the rules for a hole of
one input as they were (`--off '^resolve'`): 523,315 fits, and 124 and 126
as well (README, "All the sets with the search as it is").
The pass of that morning (`results/baseline_full.txt`, 180 searches in 125
minutes) had 117 and 123, and the one before it 113, with BIC. The tables of
the README before "A faster search" are from the search as it was then.

**Between the two passes of 29 November:**

- *A hole has the cost of a function.* In two runs of the pass a hole had
  taken the place of two weights, 0.3 and 0.5 above the formula (I.37.4,
  seed 2, and bonus.19, seed 1); both are right with the cost.
- *No result under the reciprocal where the noise is not small beside the
  targets.* Hubble's law had come out as `1/(a/(1 + x1) − b)`.
- *Look inside: a hole of one input as a sum of two functions of it.* For
  bonus.20 with the noise given, the search ended at a hole for `r − r²/2`.
  The pair that is closest to the hole was `r` and a slow cosine, so the
  closest pair without a fitted parameter is proposed as well. The pair
  `r, r²` had also been left out for its constant, which was small beside
  the sum; a hole without factors keeps any constant now, since the model
  has one of its own. From the model with the hole, the look inside then
  proposes the formula, at a score of 1099 against 1091 for the hole. The
  search with the noise given ended at the formula in seed 0 when this was
  added; with the changes after it, it ends at an expression of five terms
  that passes as right, 53 below the formula.
- *Full fits without the floor on the noise* ("Targets over many decades"
  below).
- *A rounding goes on along its parameter only.* At the end of a search the
  models near the best were tried with each rounded parameter at the next
  simple value, and so were the models that came of that. A model with a
  term of no weight scores the same for every exponent in that term, and one
  search went through 94,000 such models.
- *The constant of a candidate starts no smaller than in a new model.* A
  candidate starts from the parameters of the model it was made from, and
  where that has a hole, the variance of its constant can be anywhere. For
  II.11.28, seed 2, it was `exp(−7)`, and the short fit of
  `(1 + c·x1·x2)^p`, which needs a constant of the size of the targets, did
  not get there.

With these, 8 runs are gained and one is lost (bonus.20, seed 0, ends at a
hole where it had a long expression that passed as right). In the pass of
the morning the result scored above the right formula in 17 of the 24 wrong
runs, most of them targets over many decades. Now it does, or is within 1 of
it, in 11 of 17: I.30.5 and II.11.28, where other functions fit within the
noise, and three targets of the third sample with a result under the
reciprocal (i.30.3, iii.14.14, bonus.13). In 4 the search misses the formula
(bonus.14 and bonus.20): which candidates get a full fit is decided by short
fits with the floor of 1.6e-4.

**Alternatives.** The search returns the models that score less than 3
below the best (`CFG['within']`), and `run_baseline.py` counts the runs in
which one of them is right: 126 of the 141 runs of the full pass, against
124 for the result alone, with 2.8 models kept on average. At the end of a
search the models near the best are also tried with the other simple values
of their rounded parameters, which brings in the formula of II.11.28.

**The score.** The cost of a fitted parameter is measured from the curvature
of the evidence (`CFG['costs'] = 'curvature'`, the default since 28
November; README, "Score"), each term and each hole costs 3 as a function
does, and a free exponent costs `log 100` in place of 10. `'bic'` gives the
score as it was. `baseline_check_bic` and `baseline_missed` are with BIC
and from before the other roundings, and so is every result of the README
before "All the sets with the search as it is".

**The wrong results of the SRSD samples, by cause** (28 November, with the
noise given; `truth.py` has the formulas of the third sample now):

- *The formula with one hole left.* bonus.14, both seeds:
  `E·cos(θ)·(−r + d³/r²·H(α))`, where the formula has `(α − 1)/(α + 2)`, and
  the result scores 12 and 2 above it. A hole of one input costs less than a
  term and a function with a rate. bonus.20, seed 0: a hole for `r − r²/2`,
  5 below the formula.
- *The search misses a formula that scores higher.* ii.11.3 (by 500 to 600)
  and i.32.17 (by 200 to 240), both seeds, each with a pole inside the data;
  i.16.6, seed 0 (37); iii.14.14, seed 0 (3). In seed 1 of i.16.6 the result
  passes as right and is 22 below the formula.
  *The two with a pole, looked at since.* In both, half of the points lie
  on each side of the pole and one point holds 97 to 100% of the sum of
  squares of the targets. ii.11.3 is found in both seeds now, as
  `1/(x3·(x4² − x5²)/(x1·x2))`: the reciprocal is an outer function for
  targets of both signs as well, and under it the pole is a zero. As
  `(1 + c·v)^−1` it could not be written: `c` is bounded at 50 in units of
  the largest `v`, and with `v = (x5/x4)²` up to 4760 and the pole at 1 the
  right `c` is 95 times that (the formula scores 1387 with `c` held and 194
  with `c` fitted). The bound is as it was: a fit cannot move a pole across
  a point, so a wider bound alone finds nothing. i.32.17 is not found. Its
  targets are positive and the search takes the logarithm, where the
  formula needs `−2·log|1 − (x4/x3)²|`. The look inside proposes
  `log|sum|` of a sum that changes sign now, for a hole of one input, and
  for the model `exp(H(x4/x3) + log(x2) + log|x1|)` it gives exactly that,
  at scores of 1197 and 1052, above the formula as `truth.py` writes it
  (1046 and 980). But the search did not come to that model: where it has
  `H(x4/x3)`, another term of the same input stands beside it
  (`13.9·(1 + 0.0107·(x4/x3)²)^−1` in seed 1, a second hole times `log|x1|`
  in seed 0), so the hole alone is not the logarithm. The look inside
  therefore reads a hole also together with the symbolic terms of the same
  inputs beside it (`beside`), and replaces them with it. Seed 1 is found
  with that, as `exp(2·log|x1| − 2·log|1 − (x4/x3)²| + 2·log(x2) − 4.49)`
  at a score of 1049. Seed 0 is as it was: the term beside its hole is
  another hole, which this does not cover.
- *The formula could not be fitted as the rules wrote it.* bonus.1 has
  `sin⁴(θ/2)`, which the rules wrote as `(3 − 4·cos θ + cos 2θ)/8`. With θ
  down to 0.24 the sum is 5e-7 of its terms, and neither the jitter nor the
  floor of the noise leaves the weights that precision. With the rule
  "power" (below) the formula has a score of 1670 and is found in seed 0,
  from `sin(b·θ)²` in the library by a step to the fourth power; in seed 1
  the search ends 43 below it, at a long expression that passes as right.
- *Out of reach.* i.30.3 (`sin²(n·θ/2)` with `n` up to 1000, on 100 points),
  bonus.13 (one over the root of a sum), iii.15.12 (rounding errors in the
  targets), and iii.14.14, seed 1 (targets over 42 decades).
- bonus.20, seed 1: a form under a logarithm, 18 above the formula.

bonus.14 was wrong for another reason until this was looked at: a sine had
to show half a period over the data, and for an angle between 0 and π the
points span a little less, so `cos θ` was outside the bounds (the fits ended
at a frequency of 1.04). The limit is 0.4 of a period now. On 13 of the
check runs nothing changes with it. `results/baseline_missed_given.txt` is
from before this change.

**Powers of a function** (the rule "power", README "Rewrite rules"). A sine
or a logarithm in a term can be raised to a power: by integer steps, and
with a fitted exponent where the function is positive over the data. A
first version had only the fitted exponent there, and its short fit did not
get from 2 to 4 for bonus.1. The steps reach as far as the bounds of an
exponent. Exponents up to 4 count as simple now (`max_power`; it was 3), and
an exponent is within 6 (it was 4), for a power, for `u·v^p` and for
`(1 + c·u)^p`; on the 17 runs below that changes no count and one result,
II.11.28 in seed 2, where two forms within 1 change places. On 17 of the
check runs (`results/baseline_beside.txt` has 19 of them with the rules as
they are on 29 November: 16 right, and no result changed by the last three
rules but that of i.39.11, which is its formula under a logarithm now)
14 are right against 13, with 13% more fits: I.50.26 comes out as
`x1·x4·cos(x2·x3)² + x1·cos(x2·x3)`, 5 to 7 higher in score, and bonus.20,
seed 0, as a long expression that passes as right. The search also goes on
from a rounding that has become the best model; before, it stopped there,
and a term too many could stay (I.50.26 with the noise given).

What to do next is in "Where to take it" below.

**Added in the session after it** (the same day). The question was whether
the rules can come from one principle in place of a growing list. Each of
these has a section in the README.

- The rule "symmetry" (`CFG['symmetry']`, off by default): candidates from
  linear relations between the values of a hole and its derivatives at the
  data. With `'first'` the listed merges, factors and functions that a hole is
  linear in are kept as a fallback only. `run_baseline.py` has `--symmetry`.
- `run_ode.py`: a differential equation for a hole of one input. It is not
  part of the search.
- A third SRSD sample (`srsd_sample3.json`, the set `srsd3` of
  `run_baseline.py`), drawn after the rule was written and before any run on
  it. It has been used once, for the search without the rule and with
  `'add'` and `'first'`, and nothing was changed afterwards. It is no longer
  held out.

In short: the rule can stand in for most of the list. With `'first'` the
check runs need 29% of the fits and the third sample 36%, and 30 of 37 and 19
of 30 results are right, against 33 and 20 without the rule. It does not
find more than the list does, and where a result changes it is more often
for the worse than for the better. The default is unchanged.

See "The rule symmetry" and "Representations that were weighed" below for
what did not work.

**Added on 28 November**, for data sets of more than a few hundred points.
The README has the measurements, in "Larger data sets".

- `local.py`: `LocalModel`, a model whose holes are GPs within blocks of at
  most 100 points, with the formula one for all points. The evidence is exact
  for this model and its cost grows in proportion to the number of points.
  Taken out on 30 November (Next steps, 1); commit 98cc175 has it.
- `bigdata.py`: `distil`, the predictions of a GPTree of all the points as the
  data of a search on 100 of them, and `validate`, the best models of a search
  fitted to all the points, with a GPTree for each hole, and compared on
  held-out points. `run_scaling.py` runs both.
  They need pygptreeo and scikit-learn, which the prototype did not need
  before.
- `Model.holes` gives what a fit says of each hole, for the rules "look
  inside" and "symmetry"; `search` has `keep`, the number of models it
  returns, and `model`, the class of its models. The search without the rule
  "symmetry" gives the same results as before. With the rule its path can
  differ in the last digits: `'first'` on I.37.4 takes 867 fits in place of
  865, with the same score.
- The text of an expression has parentheses wherever it could be read in two
  ways (`wrap`), and `snap` rounds, each time, the parameter whose rounding
  gives the best score. The 41 check runs give the same 33 of 37 with these,
  with 117,088 fits in place of 117,505, and the same results but for the
  constant beside the hole of SRSD bonus.20. The runs with the rule
  "symmetry" (`results/baseline_symmetry_*`, `baseline_srsd3_*`) are from
  before.

**The review of the code** (30 November). Two reviews, made independently
of each other, looked for time to save and for code to take out with no
loss in the results. Taken from them (README, "A review of the code"):

- *The evidence in fewer passes over its matrices:* the covariance is built
  in place, LAPACK is called directly, and the derivatives that no free
  parameter needs are left out. Each of the 41 check runs has the same
  result, score and number of fits, with 22% less processor time.
- *One thread of the numerical library in the main process,* as in the
  workers. The first fit and the work of each step that is not a fit ran on
  all cores, and a result changed in its last digits with their number. The
  first fit takes a quarter of the processor time now (0.5 s against 1.8),
  and a pass is no slower.
- *Terms made from one term have nodes of their own.* A rule that puts
  several terms in the place of one gave them the same factors, so that the
  fit had one parameter as two variables, each with the gradient of its own
  term, and its cost was counted twice. In four searches that was 12 to 128
  of the 3,000 to 6,000 models fitted. With the fix the 180 searches of the
  pass have the same results, and 159 the same number of fits
  (`results/baseline_default_dd070ee.txt` against
  `results/baseline_default_59fdc6f.txt`, the pass with the first two
  changes).

*How far the last digits of a fit move a search.* The pass with one thread
differs from the pass of 29 November in nothing else. Of its 180 searches 32
are the same in every number, and 168 end with a score within 0.5. Of the
other 12, six are Planck's law, which has its hole in another seed, and an
example of PySR's documentation, both in their three seeds. II.11.28, seed
0, is right where it was not, i.39.11, seed 1, and bonus.4 end 11 and 6
lower and pass as before, and iii.15.12, seed 0, has the term beside its
hole in another form, 7 lower. The counts of the pass change by one run.

*Not taken:*

- Fewer or shorter short fits: one start for each structure, a cut after 5
  iterations, no second start of a full fit. Each loses candidates that the
  results came by, as both reviews measured ("The short fits cannot be cut
  early").
- The jobs handed to the workers in another way, and the kernel computed in
  place: no gain was measured.
- A skip of the work for a hole of one input that the default threw away by
  the name of its rule: that work went with those rules after the fourth
  sample (Next steps, 1).
- The removal of the rule "symmetry", which is off: about 290 lines with
  `kernel2` and the derivatives in `hole_values`, the largest part that
  could go. It is the one part that makes candidates for a hole of several
  inputs from the data, as `resolve` does for one input, and the ideas for
  such holes start from its relations (Ideas). Decided on 30 November: it
  stays for now.
- The removal of options that are off and that other scripts or the README
  use: `'poly'`, the `'rbf'` kernel, `costs='bic'`, noise that is given, the
  outer function `'sqrt'`.

**Practical.**

- The prototype needs numpy, scipy and threadpoolctl; the docs set also pysr
  and scikit-learn. The first import of pysr sets up Julia, which takes some
  minutes.
- A search gives the same result every time for the same data and seed,
  whatever the number of cores. A change that does not alter the path of a
  search leaves its score the same to two decimals, so two versions can be
  compared run by run (`results/baseline_default.json`). A change that
  alters the last digits of a fit does alter paths ("The review of the
  code"), and is judged on the counts of a pass.
- Run times vary by 10% between runs on a shared machine. The number of fits
  is the steadier measure.
- A search on 100 points takes 18 s on 4 cores at the median, 70 s of
  processor time on average, and between 2 s and 2 minutes. By the number of
  inputs, over the 141 runs of the benchmark and the SRSD samples in the
  full pass: 9 s and 700 fits for 2 inputs, 21 s and 1,800 fits for 3, 28 s
  and 2,800 fits for 4, and 49 s and 4,600 fits for 5. The rule "symmetry"
  as `'first'` took a third of the fits when it was measured (README, "The
  symmetries of a hole").
- What is under "Speed" and "The short fit cannot be much shorter" was
  measured with a copy of the search that logged every candidate of every
  step and its short fit. It is not in the repository.

## Where to take it

An assessment of 28 November 2026, from a discussion of what the prototype
is for: a global model of pygptreeo, or a method of its own.

**The order.** First the method on its own: the fixes and the tests below, a
version that is then held fixed, and a fresh held-out sample. A global model
for pygptreeo is measured on the side, with a learner outside the package,
and built only after that. Whether a paper is worth writing is decided after
the full pass and the held-out sample.

**Next steps, in this order.**

1. Done on 30 November, after the fourth sample: the rules that `resolve`
   is in the place of are out of the code, with "log of sum" and the look
   inside with the terms beside a hole, which were off as well. So is the
   search with holes in blocks, which used them: `local.py`, `--local` of
   `run_scaling.py` and `run_benchmark.py`, and what `gpholes.py` had for it
   alone. That is 115 lines of `gpholes.py` and the 233 of `local.py`;
   commit 98cc175 has the code, and the README the record of what both did.
   The 41 check runs are the same without it in every run: result, score,
   alternatives and number of fits.
   Still open, as a later pass: no floor in the full fits, with relative
   noise of at most 15% ("Targets over many decades"), and with it a floor
   for targets without noise that is the same for every model (Issues).
   Decided on 30 November: the floor stays as it is for now.
2. Done: the protocol of the comparison, written down before the data
   were drawn ("The protocol of the fourth sample", below).
3. Done: the fourth SRSD sample, run once with the baselines beside it
   ("The fourth sample: what came of it", below). 37 equations with at most
   5 inputs are left for a fifth; the first four samples are spent.
4. A learner for `GPTree(global_mean=...)` in this folder that runs the
   search on the coverage sample of the tree each time the number of points
   has doubled, compared with `'additive_gp'` and `'net'` on streams of up to
   5 inputs. It is a measurement of which weaknesses matter there.
5. What the two uses both need: a check against formulas that fit within the
   noise and are wrong outside the data, and inputs screened before the
   search, for more than 5. The noise of each point can be given to the
   search (`noise`), as pygptreeo has it.

Later, from the list this replaces: one function of holes with symbolic
terms around it, `y = a(x)·g(H) + b(x)`, which is exact, and a product of
two holes (Ideas).

**Open after the passes of 1 December** ("The search study" and "The
beam"):

- `1/x` at no cost, as `x` is: a change to the score, not made. "Plainer"
  now takes a model of one term out of `1/(…)`, which was the case seen.
- From "The beam": how the functions around the expression share the
  search (bonus.20 in seed 0, and i.26.2 under a root), and `(u·v)^p` for
  `u^p·v^p` as a form of "plainer" (I.37.4).
- From the study, not built: a start of `resolve` with its zero just
  outside the data (i.39.11), the best model without a hole returned beside
  a result that has one, and a factor put back into the hole of its term.
- A fifth sample, drawn from the 37 equations that are left with weight on
  those that are not plain products, and with PySR on scaled inputs in its
  protocol.

**The protocol of the fourth sample** (30 November), fixed before the draw.

- *The method* is the search of `gpholes.py` as of commit dd070ee with its
  default settings and 4 workers, run once. Beside it, also once: the same
  with the rules for a hole of one input in the place of `resolve` (`--off
  '^resolve' 'log of sum$' ', beside$'`). The comparison with PySR is that
  of the default, whichever of the two has more right. Nothing of the search
  or its settings changes after the draw and no run is repeated. A run that
  fails counts as not right.
- *The sample:* `make_srsd_sample.py --sample 4`, which draws 15 of the 52
  equations with at most 5 inputs that are left (clone of the benchmark at
  its commit 7d00b45). For each, 100 points from the ranges of the benchmark
  with 1% relative noise, seeds 0, 1 and 2: 45 runs
  (`run_baseline.py NAME --sets srsd4`).
- *Right:* no hole, and a median relative error below 1% on 2,000 points
  from ranges half a decade wider on each side, as for the three samples
  before (`run_baseline.is_right`). The same rule for PySR. The formulas
  are listed beside their verdicts; their form is not counted.
- *A result with a hole* is not right. It is counted apart as partly right
  if the formula is of the form of the result: with some function of the
  inputs of each hole in the place of that hole, the result is right by the
  rule above. A hole that has all the inputs of the formula can stand for
  any function of them, so a result with such a hole is not partly right.
  This is judged by hand, and each result with a hole is listed with the
  reason.
- *Second numbers:* the runs in which the result or one of its alternatives
  (the models within 3 of its score) is right, and for PySR those with a
  right equation on its front.
- *PySR* 2.7.3 as for the samples before (`run_held_out.py --code pysr`):
  `+ − × ÷`, sin, cos, exp, log, sqrt and square, the targets in units of
  their spread, its own choice of the equation, 4 threads. 60 s for the
  three seeds, which is the time of the search or more (26 s on average on
  the samples before, 2 minutes at most), and 10 minutes for seeds 0 and 1.
- *After the runs* `truth.py` gets the formulas of the sample, for the score
  of the right formula beside each result. It tells a miss of the search
  from one of the score and does not enter the counts.

**The fourth sample: what came of it** (30 November; README, "A fourth
sample, with the search held fixed").

- 41 of the 45 runs are right, with the default and with the earlier rules
  for a hole of one input (the same verdict in every run), and 41 with the
  alternatives. PySR has 23 at 60 s, 27 on its front, and 16 of 30 at 10
  minutes, 22 on its front. No result is partly right: the one result with
  a hole, i.26.2 in seed 2, is `x1·x2·H(x1/x2) + 0.99·x1/x2`, and
  `sin(x1)/sin(x2)` is not of that form.
- *What the number is worth.* Ten of the 15 equations are products of powers
  of their inputs for the ranges of the data, and the search has all their
  runs right. Of the other five it has ii.2.42, ii.15.4 and ii.21.32 in
  every seed and i.26.2 and i.29.16 in one seed each, both by an
  approximation that passes the rule. So the sample says that the search is
  reliable on the easy equations, and little about the hard ones.
- *PySR as a baseline.* In the protocol it has the inputs in their units,
  down to 1e-25, and three equations fail in every run with a relative
  error of 1 or more, all products of inputs of both signs. A pass with
  each input in units of its median size, run after the others and not of
  the protocol (`run_held_out.py --scaled`), has 34 of 45 right and 41 on
  its front: 28 of the 30 runs of the ten products, and 6 of the 15 of the
  other five, 11 on its front. So the units cost PySR 11 runs here, and
  likely on the three samples before as well, whose PySR numbers are with
  the inputs in their units. What holds with scaled inputs: 41 against 34
  for the equation that each code returns, in 14 s against 60 s, and the
  search returns the formula where PySR's choice mostly has further small
  terms. Its front has a right equation as often as the search has one. A
  comparison that is to be published needs the scaled inputs, and PySR's
  settings, fixed before a sample is drawn.
- *i.26.2: a sine over a quarter of a period.* The library has a sine only
  where the data show 0.4 of a period (`sine`), and the angles here go from
  0 to π/2. Some limit is needed, since a sine over a small part of its
  period is not told from a power of its input. Done since: `sin(u)` and
  `cos(u)` at a frequency of exactly 1, with no parameter, where the data
  show 0.2 to 0.4 of their period (`turn`), and the powers −1 and −2 of a
  sine among the families of `resolve`. The formula then scores 443, 400
  and 382 in the three seeds, 46 to 82 above the results of the sample, and
  the search has 441, 396 and 383, right in all three. Two are the formula
  under the reciprocal, 2 and 4 below its plain form, and the third has
  `(1 + c·sin(x2))^−1` with a large `c` for `1/sin(x2)` (Issues). The 41
  check runs have the same result and score in every run.
- *i.29.16: a fit at a second optimum.* The formula under the root scores
  261 in seed 1 and the result 98. Under the root, fitted in full:
  `H(x1, x2, x3, x4)` −48.0 and `H(x3 − x4, x1, x2)` −21.8 with the
  coefficient of `x4` held at −1 (in seeds 0 and 2: −42.2 and 16.4, −10.5
  and 22.1). With the coefficient free the fit of seed 1 ends at −48.4,
  with a coefficient of 3.05 and the misfit taken as relative noise of 23%
  where the data have 1%; the short fits of the search end there as well,
  and it takes `H(x1 − x2, x3, x4)` at −43.0. So the right first step does
  gain, and the fit hides it. A second cause: `moves` offers a function
  around the expression only to a model with no symbolic function, which is
  the first hole, so the merge of the two angles, the best first step
  without a function by 60, is never tried under the root. A first reading
  of this miss, that the step shows no gain, came from the fit at −48.4;
  two agents of the search study found the other optimum independently.

**The search study** (30 November; `research_notes/Search strategy study/`).
The question: is a greedy search the right kind, or should it be
evolutionary, annealed or sampled? Four agents worked on it apart, each from
one starting point (populations, stochastic sampling, tree search, and the
stored failures). Each wrote a memo, read and commented on the other three,
and then built one thing and ran it in searches. The folder has the memos
of the three phases, the diffs, the tables and the scripts.

*The answer of all four: no new algorithm.* What it rests on:

- The evidence is sharp. Over the candidates of one model, `exp(score)` is
  worth 1 to 4 of them (one logged search, 5,670 candidates, 2.2% above
  their parent). A chain that accepts by the evidence takes the best, as
  the search does, and at a temperature that would cross the smaller misses
  it walks at random.
- A search has some tens of expansions and a few thousand fits. An
  evolutionary search over whole expressions lives on very many cheap
  evaluations of blind changes; at 10 to 100 ms a fit every candidate has
  to be a directed proposal, which the rules and the hole give. Tree search
  with statistics over nodes has none at that size, and a hole is the value
  of a node already.
- Restarts buy little: of two stored passes that differ in the last digits
  of their fits, the better removes 2 of 23 misses.
- A population would pay where a right path trails with correct fits, no
  single later choice repairs it, and the trailing model can be told from
  its rivals. Of the 225 stored runs that is i.15.3x in one seed, for a
  gain of 9, and perhaps bonus.20 in one.
- On targets built against the search (two wrong functions at once; 6 and 8
  inputs; bonus.7 and bonus.20 without a function around the expression) it
  fails in 4 of 5 runs, three times for want of a way back or of a rule,
  with a gain at each step once the move is there. PySR with scaled inputs
  does not find the target with two wrong functions either. The one case
  for more paths is bonus.7 without a function, where the evidence prefers
  a wrong exponent of the merge with correct fits; the default solves it
  under the root.

*What the misses are.* 26 of the 225 runs have the right formula more than
1 above the result (`search_misses.txt`); 16 of them pass as right.

| Kind | Runs | What it needs |
|---|---|---|
| A. The right function at a higher cost, as `log x3 − log x4` | 7 | a last pass |
| B. The formula reached and fitted too low | 3 | a refit from new starts |
| C. A leftover that no rule removes, as a summand of no weight | 3 | a last pass |
| D. No way there by the rules (i.16.6, i.39.11) | 3 | a rule |
| E. A candidate inherits a fit that ignores its inputs (i.29.16) | 3 | the fit |
| F. Outrun by another path (i.15.3x) | 1 | more paths |
| G. Holes that cannot hold the function on the way (bonus.14, bonus.20) | 3 | a way back |
| Not looked at (Planck) | 3 | |

Of the 20 wrong results among the 186 runs that are judged by number, 5 are
misses of the search. The search is one-way: but for the drops and "add
hole", every rule refines, and a function that was chosen is not looked at
again.

*What was built and run in searches,* each alone, on its hard runs and on
14 easy ones:

- *The exchange between the functions around the expression*
  (`exchange.diff`, 15 lines): a model of holes only, with the inputs it has
  merged or dropped, is offered the other functions. i.29.16 is right in
  its three seeds (264.1, 261.9 and 291.9, with the formula at 257.2, 260.9
  and 284.7). The 17 other runs end at the stored model and score, and the
  models handed over take 0.75% of the fits.
- *A length scale at its upper bound starts at 1 in the short fit of a
  candidate* (`reset_ls.diff`, 5 lines): i.29.16 is right in its three
  seeds as well, with 1% more fits, and the 14 easy runs keep their scores
  with 3% fewer; one result is in a worse form at the same score. A second
  short fit from another start does the same at 62% more fits
  (`second_start.diff`).
- *"Open" in the place of "add hole", and "drop inner"* (`open.diff`, 39
  lines added and 13 removed): a model with no hole left gets one back,
  beside its terms, as a new factor of a term, or in the place of a factor.
  i.16.6 gains 30 in both seeds, to within 3 of the formula. bonus.14 ends
  at the formula with one hole left, 20 and 6 above the formula: its miss
  of the search becomes a miss of the score. No verdict changes in the easy
  runs; fits rise by 4% there and by 20% in the hard runs.

*Suggested and not yet run in a search:* a last pass beside the roundings
(a refit from new starts, zero as a simple value of a coefficient inside a
sum, `u/v` for `1/(v/u)`, `log(u/v)`: kinds A, B and C, 13 runs); a start of
`resolve` with its zero just outside the data (i.39.11); the best model
without a hole returned beside a result that has one; a factor put back
into the hole of its term (the target with two wrong functions: 500, then
590, 622 and the formula at 667); a power of an input as a factor while the
input stays in the hole (bonus.20 without a function: 812 at 30% noise to
911 at 1.4%).

*Found on the way:* a plain factor from the library is `x^1` and counts as
a function, so one formula has two scores, 3 apart for each such factor
(toy: 283.1 and 286.1). Confirmed and mended (below).

*Unsolved:* bonus.20 in one seed, i.15.3x, Planck's law; the cost above 6
inputs (8,895 fits at 6, and 6,527 for the first two steps at 8); 10% noise,
where the evidence prefers an approximation; an exponent that the evidence
gets wrong with correct fits.

*In the code since* (1 December; commits 465b63b, 9de5a4c and ddad3a7):

- The exchange, as above.
- An input, `u^1` and a product `u·v` are no functions in the score
  (`counts`). One formula did have two scores: `x1·x2·x3` 299.4 and 308.4.
- "Open" in the place of "add hole", "drop inner", and "plainer" for
  `1/(v/u)` and `log(u) − log(v)`.

*Tried and not taken:*

- The length scale at its bound that starts at 1: on the 41 check runs
  bonus.20 in seed 0 ends at a hole and I.37.4 in seed 1 is 11 lower. The
  exchange alone solves i.29.16.
- A refit of the models near the best from new starts, at the end of a
  search: no result changed, and two scores by 0.2 and 0.4.
- The second start of the short fit, for its 62% more fits.

*The pass with the changes* (`results/baseline_default_ddad3a7.txt` against
`baseline_default_dd070ee.txt`; README, "After a study of the search"). No
verdict changes in the 141 runs judged by number. The formula is more than 1
above the result in 12 runs, from 23, with 6.5% more fits. The 12:

| Runs | Below the formula by | What it is |
|---|---|---|
| i.39.11, seed 1 | 7 | no way there by the rules (kind D) |
| bonus.20, both seeds | 11, 32 | a longer expression, and a hole in seed 1 (G) |
| i.15.3x, both seeds | 6, 13 | the factor `(1 − c·x2²)^−0.5` on one of the two terms only |
| i.16.6, seed 0 | 6 | the right function to first order, under `1/(…)` |
| I.37.4, seed 2 | 8 | `x1 + x2` as two terms with a weight each |
| ii.11.3, seed 1 | 4 | the formula under `1/(…)`, with `1/x1` and `1/x2` as factors |
| Planck's law, 3 seeds | 12 | a hole of `log ν` and `log(ν/T)` where the model of `truth.py` has `3·log ν` and a hole of `log(ν/T)` |
| docs/simple, seed 0 | 4 | a factor that is 1; the targets have no noise (Issues) |

Three of them are new, and each shows a side of a change:

- *The candidates of "open" crowd the full fits of a step* (i.15.3x, seed
  1, which was 4 above its formula). A step has full fits for its 12 best
  candidates by the short fit. A hole fits whatever is left, so the
  candidates of "open" are near the top: six of the 12 here, and
  `(1 + c·x2²)^−1·(x2·x3 − x1)`, which led to the formula with a short fit
  of 437.6 and a full fit of 475.0, was left out.
  *Tried alone,* before it went into the code: full fits for the 3 best
  candidates of "open", beside the 12 of the other rules
  (`open_three_full_fits.diff` in the folder of the study, 2 lines). i.15.3x
  in seed 1 is back at 475.1. The other 54 runs it was tried on, the 41
  check runs and all seeds of the targets with a result by "open", end at
  the same result, one of them 0.4 higher, with as many fits
  (`open_three_full_fits_runs.txt`).
- *Two terms of equal weight are not joined* (I.37.4, seed 2; also
  docs/denoising, seed 0, which is at its formula as `truth.py` writes it
  and 6.5 below `1.01·(x2 + x3)`). With an input at no cost, the look inside
  proposes `x1 + x2` as two terms at a higher score than the merged hole
  `H(x1 + x2)` (266.8 against 258.3). Four models without a hole then fill
  the beam, and the merged hole, which would resolve to one term at 274.7,
  is not refined. One weight less is worth 8.
- *`1/x` counts as a function and `x` does not* (ii.11.3, seed 1). Under
  `1/(…)` the roles change: the result has `(1/x1)·(1/x2)·x3·(x4² − x5²)`
  there, 6 for two functions, where the formula has `x1·x2` at no cost. The
  fourth sample has it in i.26.2, as `1/(sin(x2)·(1/sin(x1)))`, 2 and 4 below
  the formula. docs/inverse is `1/(x1 − 3e-11)` now, at the score of `1/x1`.
  "Plainer" does not rewrite a model under `1/(…)`.

Planck's law ends in all three seeds at `c·ν/T + H(log ν, log(ν/T))`, at
521.9; two seeds had an expression without a hole that is not the law, at
529.5. The way on is "no interaction", `H(log ν) + H(log(ν/T))`, which
scores 518 to 520, and from there `3·log ν` for the first hole, as in the
model of `truth.py` at 533.7. The search stops before it: three copies of the best model, with the
constant of `(1 + c·ν²)^0.5` rounded to 0.5, 1 and 2, and three of the next
fill the beam, and after three steps with no gain it ends. With each form
once in the beam the result is the same, and with more patience as well.
With a beam of 8 it is `c·(1/T)·(1 − exp(c/ν))^−1 + 3.01·log ν +
H(log(ν/T))` at 522.7, with 35% more fits: the two terms of the law, and a
leftover in the first.

Results with a hole: 12, from 7. bonus.14 in both seeds is its formula with
one factor left as a hole, 14.6 and 3.3 above the formula; iii.14.14 in seed
0 had the constant `1/(9.33)`; and Planck's law in two seeds.

The fourth sample has 45 of 45 right with this code
(`results/baseline_srsd4_ddad3a7.txt`), and is spent as a test.

*After the pass* (1 December; commit 73aaafe), three changes for the three
new runs:

- Full fits for the 3 best candidates of "open", beside the 12 of the other
  rules, as tried above.
- *"Join"* (`join`): two symbolic terms whose weights are equal or opposite
  to within 10% become one term, `C·(u + v)` or `C·(u − v)`, with `C` the
  factors of the same form in both and the coefficient held at ±1. The
  weights are those of the fit, so only pairs with something to gain are
  proposed: 60 short fits in the 41 check runs.
- *"Plainer" for a model under `1/(…)`* that is one symbolic term: the
  product of its inverted factors (`inverse`), without the function. The
  constant then stands outside, so it is a candidate and not an identity.

Checked on the 41 check runs and on all seeds of I.37.4, ii.11.3, i.15.3x,
i.16.6, i.26.2 and the docs examples `denoising` and `inverse`
(`results/baseline_join_check.txt`, `baseline_join_runs.txt`), 57 runs,
against the pass. No pass was run with them (decided on 1 December).

- Right and kept are the same in every run. No score is more than 1 lower,
  and 22 are more than 1 higher. Fits: 0.7% more in the check runs.
- At their formulas now: I.37.4 in seed 2 (274.8, by "join"), i.15.3x in
  seed 1 (475.1, by the change to "open"), and by "plainer" ii.11.3 in seed
  1 (`x1·x2·(1/x3)·(1/(x4² − x5²))`, 993.5), i.16.6 in seed 0 (372.2) and
  i.26.2 in two seeds, as `sin(x1)·(1/sin(x2))`.
- "Join" does more than the run it was made for: 13 of the 41 check results
  came by it, 12 of them 7 to 12 higher, and all three of `denoising`, 6 to
  13 higher. A formula whose
  terms have one weight is found with one: `q·(Ef + B·v·sin θ)` (I.12.11),
  `x1·(cos(ω·t) + α·cos²(ω·t))` (I.50.26), `√((x1 − x2)² + (x3 − x4)²)`
  (I.8.14), `1/(1/d1 + n/d2)` (i.27.6), `log(m1·m2)` in Newton's law (with
  "plainer" after it), `1/x1² − 1/x2²` in Rydberg's, and
  `w·(exp(x1) + x2 + x3)` for `denoising`.
- `truth.py` joins the terms of its formulas in the same way, where that
  scores higher, so that its score stays the best that the rules can write.
  With it the formula is more than 1 above the result in 2 of the 57 runs:
  bonus.20 in seed 0, by 19 (11 before, against the formula with separate
  weights), and i.15.3x in seed 0, by 4.
- What a pass would likely show: by the scores of `truth.py` now, the
  formula is more than 1 above the stored result in 31 of the 168 runs of
  the pass without the docs examples, where it was 11. The 20 more are
  right results with separate weights (10 of the benchmark, 4 of the SRSD
  samples, Newton's and Rydberg's law in three seeds each), 5 to 16 below
  the joined formula, at the median 8. One of them is bonus.14 in one seed,
  whose result with a hole would be below its formula again.

**The beam** (1 December; in the folder of the search study:
`beam_refinements.txt`, `beam_variants.txt`, `beam_window.diff`,
`beam_log.diff`, `beam_results/`, `scripts/beam/`). Planck's law comes out
with a beam of 8 in the place of 4. The question was whether something is
better founded than a wider beam. The first three points below are in the
code since commit f22c9e9, with two models on the way back.

*What the beam of 4 does,* in 55 logged searches (the 41 check runs and 14
hard runs; 410 steps, 1,187 models refined by the beam and 413 as the best
model of a function around the expression):

- The best model is on the path to the result in 228 of its 324
  refinements (70%), the other three places in 79 of 863 (9%). A quarter
  of the refinements are of models more than 10 below the best.
- In 78 of the 410 steps a place among the 4 best is taken by a copy of a
  form above it, with a constant rounded to another value. In 55 of them
  three of the four are copies.
- A model that has been refined keeps its place. 43 of the 55 searches end
  because the 4 best have all been refined, and 12 by `patience`. 14 end
  with a model within 3 of the result that was never refined, 30 such models
  in all, 18 with a hole: the search returns alternatives that it has not
  tried to improve. Planck's law in its three seeds is among them.
- In 27 of the 55 runs the path to the result has a model that was more
  than 3 below the best of its function when it was refined (42 refinements,
  26 of them the third or a later one among the forms not yet refined). The
  path is the one that was taken: a model on it can often be reached another
  way, so this is an upper bound on what the three places are needed for.
- The score is the right order. Of the 326 refinements on a path, 255 were
  of the model at the front of its function by the score. With the price of
  a hole of one input given back (8.4 or 12 for each) it is 225 and 200,
  and with that of every hole 185.
- The 12 full fits of a step are shared by all the models refined in it, so
  what a model yields depends on what is refined beside it. With four models
  refined in the last steps, the candidate of "join" for the best model of
  bonus.20 is not among the 12.

*Two variants,* on 68 runs: the 41 check runs and all seeds of 13 targets
(`beam_variants.txt`). "Window": the models that score less than 3 below
the best, each form once and only if not refined yet; with none left, the
best one of the others; `patience` ends it. "Four distinct": the 4 places
as they are, for forms that differ and are not refined yet.

| 68 runs, 55 judged by number | Now | Window | Four distinct |
|---|---|---|---|
| Right | 47 | 47 | 48 |
| With the alternatives | 48 | 48 | 49 |
| Results with a hole | 8 | 8 | 7 |
| Formula more than 1 above the result | 8 | 14 | 8 |
| Fits | 238,306 | 154,661 (−35%) | 273,756 (+15%) |
| Processor time | | −30% | +29% |
| Scores more than 1 higher, lower | | 6, 9 | 3, 1 |

- Both have `3·log ν` of Planck's law as a term beside the hole of
  `log(ν/T)`, in the three seeds (524.7 to 524.9 and 522.7 to 523.1,
  against 521.9).
- *Window.* bonus.14 is right in both seeds, without a hole. Lost are
  bonus.20 in seed 0, which ends under `exp(…)` with a hole, and i.32.17 in
  seed 0, which stops at a hole of two inputs (785.6 for 1215.0). Lower by 3
  to 14 are I.37.4 in two seeds, with `x1^0.5·x2^0.5` for `(x1·x2)^0.5`,
  i.15.3x in both, and i.26.2 in two, as `√(sin²(x1)/sin²(x2))`.
  Without the way back it stalls early: Planck's law ends at 395.9 in 795
  fits.
- *What the losses are.* With two models on the way back, i.32.17 is found
  at 1217.6 in 3,869 fits (6,981 now); bonus.20 is not. The window is
  around the best model of all, so the other functions around the
  expression have their best model refined and no more: bonus.20 and i.26.2
  are results of another function. With the window for each of the three
  best functions, i.26.2 is its formula again in 1,464 fits (1,712 now), and
  bonus.20 has its result without a hole; that search went on for 33 steps
  and 11,256 fits, since a gain of any function keeps it going.
- *Four distinct* loses nothing and gains bonus.14 in one seed, for 15%
  more fits: the steps are as many, and the last ones have four models
  where they had fewer. One score is lower, bonus.20 without its "join"
  (above).

*What follows from it.* The order of the models is right and the width of
4 is not what failed for Planck's law: copies and refined models held the
places. A search by these rules would have no width of its own:

1. One place for a form, whatever its rounded numbers.
2. Refined are the models that the evidence does not tell from the best
   one, within `CFG['within']` of it: the number that makes a model an
   alternative. Then every alternative that is returned has been refined.
3. With none left, back to the best models not refined yet, two in a step,
   until `patience` steps have brought no gain. This is the hedge that the
   three other places are now in every step.
4. Each function around the expression by the same rule, with an end of
   its own.
5. Full fits for each refined model, not for the step.

Measured at that point were 1 to 3 with one model on the way back
("window"); 4 and 5 came from its losses. Not solved by any of it: a path
that needs a model far below the best early in the search.

*The five points together* (`beam_combined.diff`; the same 68 runs, agreed
for 40 minutes). The run was stopped after 46 runs, the 41 check runs and 5
others, with one search in its twelfth minute. As built, the five together
are no gain over the search as it is:

- Right are 38 of the 46, as now: bonus.14 in seed 0 is gained and bonus.20
  in seed 0 lost. Three scores are more than 1 higher and three lower.
- 9% fewer fits and 12% more processor time. The saving of the window is
  gone: the near models of each function and full fits for each refined
  model cost what the narrower step saves. In this run a model of the best
  function has 12 full fits and a model of another function 3, as a
  function has now. With 12 for every model the first 7 runs had 54% more
  fits and 2.7 times the processor time.
- Point 4 does not find bonus.20 in seed 0 in any form that was tried. Its
  result is of the expression without a function, which is 170 below
  `exp(…)` from step 4 on and rises slowly (855 to 920 in six steps). With
  6 steps for a function that is not the best, as now, it ends at 920. With
  steps for as long as it gains, and 3 full fits a model, it is not there
  after 19 steps and 6,168 fits. With the 12 full fits shared and no end of
  its own it was, in 33 steps and 11,256 fits.
- The rule had no end for near models: they were refined whether or not
  they brought a gain, and `patience` counted only the steps on the way
  back. bonus.14 in seed 1 ran for more than 11 minutes, against 2 now.
  Every step without a gain has to count, as in the "window".

*Points 1 to 3 with two models on the way back* (`beam_variants.txt`, its
last part; `results/baseline_window_check.txt` and
`baseline_window_runs.txt` against `baseline_join_check.txt`,
`baseline_join_runs.txt` and `baseline_join_hard.txt`). In the code since
commit f22c9e9: the search has `back=2`, the window is `CFG['within']`, and
`beam` is the most models of the window in a step.

| 68 runs, 55 judged by number | The 4 best | Window, 2 back |
|---|---|---|
| Right | 47 | 48 |
| With the alternatives | 48 | 49 |
| Results with a hole | 8 | 7 |
| Formula more than 1 above the result | 8 | 13 |
| Fits | 238,306 | 161,594 (−32%) |
| Processor time | | −19% |
| Scores more than 1 higher, lower | | 6, 8 |

- Gained: bonus.14 in both seeds, without a hole (seed 1 at 654.1, 2.8
  below its result with one). Planck's law is
  `c·(1/T)·(1 + ν²)^0.5 + 3·log T + H(log(ν/T))` in the three seeds, at
  525.1, 8.6 below the model of `truth.py` for the form of its first term.
  i.32.17 in seed 0 is kept, at 1217.6 in 3,869 fits for 6,981.
- Lost: bonus.20 in seed 0, which ends under `exp(…)` with a hole at 1091.7.
- Lower and right: i.26.2 in two seeds, `√(sin²(x1)/sin²(x2))`, 11 and 13
  below its formula; i.15.3x in seed 1, 8.4 below; I.37.4 in two seeds,
  `x1^0.5·x2^0.5` for `(x1·x2)^0.5`, 3 below.
- The 13 with the formula above: these six, bonus.14 in seed 1 (right
  now), and as before i.39.11 in seed 1, bonus.20 in seed 1, i.15.3x in
  seed 0 and Planck's law.

*Where it stands.* Points 4 and 5 as built do not pay for themselves. Open
is how the functions around the expression share the search: bonus.20 in
seed 0 and the form of i.26.2 are results of a function that is not the
best one for most of the search.

**The pass of the four changes** (1 December; `results/baseline_default.txt`
against `baseline_default_ddad3a7.txt`, the code of commit f22c9e9): full
fits of its own for "open", "join", "plainer" for a model under `1/(…)`,
and the choice of the models to refine.

| 180 searches | Before | After |
|---|---|---|
| Right of 141 | 125 | 126 |
| With the alternatives | 126 | 127 |
| Results with a hole | 12 | 11 |
| Formula more than 1 above the result, by `truth.py` as it is | 38 | 14 |
| Fits | 528,204 | 349,904 (−34%) |
| Minutes, processor minutes | 101, 356 | 70, 233 |

- Right changes in three runs: bonus.14 is gained in both seeds, without a
  hole, and bonus.20 in seed 0 is lost. 37 scores are more than 1 higher
  and 7 lower.
- 41 results came by "join", 15 by "plainer" and 14 by "open". Of the 20
  runs that a joined formula had beaten ("After the pass"), 19 are at it:
  I.12.11, I.18.4 and I.50.26 in their three seeds, I.8.14, i.27.6,
  i.34.14, and Newton's and Rydberg's law. So is the docs example
  `denoising`. The twentieth is bonus.14 in seed 1.
- The 14 with the formula above: Planck's law in its three seeds (8.6, with
  its logarithm as a term now), bonus.20 in both (35 and 46, with a hole),
  bonus.14 in seed 1 (19, right), i.15.3x in both (4 and 8), i.39.11 in
  seed 1 (7), I.37.4 in two seeds (3, `x1^0.5·x2^0.5`), ii.13.34 in seed 1
  (1.5), and the docs examples `simple` in seed 1 (4, a factor that is 1)
  and `selection` in seed 0 (24, under a logarithm).
- Lower: bonus.20 in seed 0, I.37.4 in seed 0 and ii.13.34 in seed 1 as
  above; iii.14.14 in both seeds, which is not right either way; bonus.14
  in seed 1, right now; and `simple` in seed 1, by 33, which had
  `−4·sin²(x4/2) + x1²` and has `x1²·exp(−2e-10·x2) + 2·cos(x4) − 2`. Its
  targets have no noise (Issues).
- Not right, 15: I.30.5 in three seeds (no arcsin), II.11.28 in two,
  iii.15.12 in two (cannot be written), bonus.20, i.30.3, iii.14.14 and
  bonus.13 in two each.
- The check runs of the pass are those of the 68-run test in every number.

**Proposal: one mechanism for a hole of one input** (29 November). Built
as the rule `resolve`, which is the default since the full pass with it;
what came of it is below the proposal and in the README ("One rule for a
hole of one input").

*Why.* The rules have a core that follows from the model (split a hole, pull
out a factor, merge two inputs, drop a part, a function around the
expression) and a layer of special cases, each added for one run that had
failed. Most of that layer is about a hole of one input: the library tried
on it without a look (the rules "factor" and "peel"), the rule "power", the
squares of sines, and the look inside with its sum, its two functions, its
power and its logarithm of a sum and its `log|sum|`. Of the 24 wrong results
of the full pass, 14 end with a hole of one input.

*What.* For a hole `a(x)·H(u)` of one input, a list of families of functions
of `u`, each with at most two parameters, and every candidate scored by the
evidence in closed form. A term `w·a·f(u)` with a Gaussian weight changes
the covariance of the targets by a matrix of rank one. So with `C` the
covariance without the hole, and the other parameters held, the gain in log
evidence at the best variance of the weight is `½(ρ − 1 − log ρ)` with
`ρ = (v'C⁻¹y)²/(v'C⁻¹v)`: one solve, with a factor of `C` that is computed
once. The parameters of a family are fitted to that gain. The candidates are
single terms, pairs of functions without a parameter, and pairs of one such
function and one family. The best few, by the gain less the costs of the
score, get the fits that every candidate gets now, and the evidence decides
as before. Nothing is read off the values of the hole, so what the hole has
taken up from the terms beside it, and the correlation of its errors, do
not come into it.

*The families* are what stays written by hand, in one place: `u^p` for the
simple `p`, `log|u|`, `exp(r·v)` with `v` one of `u`, `u²` and `1/u`,
`sin(b·u)` and `cos(b·u)`; `(1 + c·f)^p` and `log|1 + c·f|` for each of these
`f`, also with the zero of `1 + c·f` between two neighbouring points; and
the powers 2 to 4 and the logarithm of a sine. About 60 families.

*What it would replace,* for a hole of one input: the rules "factor" and
"peel", the rule "power", the squares of sines in the library, and every
proposal of the look inside. The rules for holes of more inputs, the
functions around the expression, the drops and the roundings stay.

*The probe* (`run_one_input.py`, with its output in
`results/one_input_probe.txt`) takes nine fitted models with a hole of one
input whose content is known.

- The right function is the best single term, above the hole itself, in
  four: `exp(r·u²)` with `r = −0.5001` (I.6.2), `cos(0.9996·u)` (I.37.4),
  `sin(0.5·u)⁴` (bonus.1) and `log|1 − 1.0·u²|` (i.32.17). Where another
  family ties, it is the same function written with one more parameter.
- It is the best pair in two. bonus.14: `1` and `(1 + 0.5003·u)^−1`, 20
  above the hole, where the best single term is 17,700 below it. bonus.20:
  `u` and `u²`, by 35 the best pair without a parameter and 3.4 below the
  hole; a pair with two fitted parameters is 1.3 above that pair.
- In two the answer is within the noise, as it is in the search:
  `(1 − 0.336·u)^−1` is third for II.11.28, 0.7 below the best, and for
  I.30.5, whose arcsin no family has, `log|1 − 0.16·u|` is 5 above the hole.
- Planck's law is not resolved. Its hole of `ν/T`, an input over decades,
  gains 3 over no hole at all, so there is nothing to compare with.

The single terms take about 1 s for a hole and the pairs 10 s (120,000 to
140,000 solves of a system of 100 points in all), in a script that solves
for one candidate at a time and ran beside a full pass.

*What the probe does not show.* (1) Whether the search comes to these
models: the probe starts from them. (2) The time in a search, which has such
a hole in most steps: the pairs have to be about ten times faster, by
solving for many candidates at once. (3) Functions of depth three, sums of
three terms, and an input that has to be changed first (Planck's law needs
`exp` of the logarithm that the hole has as its input). (4) The gains are
with the noise held at that of the model with the hole. Where that model
fits badly, they are small for every candidate.

*How to judge it.* The mechanism is one more rule, and `CFG['off']` leaves
out what it replaces, so the same pass can be run with it in place of them:
the counts, the fits, and the number of rules and of lines that go. Then
both on the fourth SRSD sample, which neither has seen.

*As built.* `resolve` and `families` in `gpholes.py`, about 170 lines. The
rules it is in the place of had "one input" in their names and were off by
default (`'one input'` and `'^peel$'` in `CFG['off']`) until they were taken
out; "power" and the squares of sines are still on, since they also act
where a hole has several inputs. Four things were not in the proposal:

- The parameters of a family are fitted, from the best of a few starting
  values. With a grid of values in their place the ranking was poor: with
  the noise held at 1%, `exp(−0.58·u²)` for `exp(−0.5·u²)` loses by
  thousands to a function of two parameters that makes up for the rate.
- The constant of the model has to be free while a candidate is scored. In
  the model with the hole its variance can be `exp(−14)`, and `3/(1 − u/3) −
  2` without its constant is no fit.
- Of candidates that agree to a part in a thousand only the first is kept,
  among single terms and among pairs apart. Compared across the two, the
  formula of SRSD ii.13.34, a single term, was dropped for a pair `1`, `u³`
  that fits as well: the correction is 1% of the term, and every curve that
  bends upward fits.
- Its candidates get a full fit whatever their rank after the short fit.
  The evidence has ranked them already, and the short fit, with its floor on
  the noise, cannot tell `u`, `u²` from a hole for SRSD bonus.20: the pair
  was ranked below the 12 that go on, and seed 0 ended at the hole. With the
  full fit it ends at the formula, and the fits of the 41 check runs are the
  same to 0.03%.

*The check runs* have 33 of 37 right with it, against 33, and 35 against 34
with the alternatives, with 18% fewer fits (README).

*The full pass* (`results/baseline_resolve.txt` against
`results/baseline_reference.txt`, the same commit): 124 of 141 right with
the rule and 124 without, 126 and 126 with the alternatives, and 20% fewer
fits. So the rule does not find more; it finds the same with one mechanism
and fewer fits, and it is the default since. In six runs its result is the
formula where the other is not (ii.13.34 and i.48.2 in both seeds, bonus.1
and bonus.20 in one), and in three the other way (II.11.28, and the two
with `(1 + c·u)^p` for `u^p`, see Issues). Planck's law is no better.

What goes if the rules for a hole of one input are taken out: 57 lines of
`moves` and `inside`, and seven names of rules. A copy of `gpholes.py`
without them gives the same results, fits and counts of rules on 8 runs.
Both were run on the fourth sample, with the same verdict in every run, and
the rules were taken out after it.

*The special rules that remain,* each left out on the targets with a result
that came by it (README, the same section; `results/baseline_loo_*.txt`):

- Needed: "add hole" (3 of 8 runs lost without it) and "power of sum"
  (iii.10.19).
- For one formula each, with the result right either way or the run one
  that changes with any change: "power" (bonus.1, seed 1) and the squares of
  sines in the library (bonus.20, seed 0; bonus.1, seed 1).
- Not needed on these sets: "log of sum" and the look inside with the terms
  beside a hole, which no result came by and which were each added for one
  target (bonus.1 and i.32.17), and "no interaction", which follows from the
  model. Without the three the check runs have the same results, with 1%
  fewer fits. The first two were off by default from then on, and the full
  pass has the same result and score in each of its 168 searches
  (`results/baseline_default_3c2a415.txt`). They are out of the code since
  the fourth sample.

*Tried and left out:* the families also for what the input of a hole is the
logarithm of, `x1/x2` for `log(x1) − log(x2)`. The hole that Planck's law
ends at is `log|1 − exp(−c·u)|` in `u = x1/x2`, which is a family, and the
search has `log(u)` as its input. With that, one of the three seeds has no
hole left, at 526.3 against 522.7, with `(1 − exp(a/x1))^−1/x2` from an
earlier step still in the place of `x1/x2`, and the other two are the same.
That is one result, and not the law, so it is not in the rule.

**A full fit from two starts** (29 November). The short fit of a candidate
has a floor on its noise, and the full fit started from where the short fit
ended. For the formula of SRSD bonus.14, as `resolve` proposes it, that fit
ended at 676, with the noise of the same size still at the floor. It starts
a second time now, with the constant and the noise levels of the model that
the candidate was made from, and keeps the better: 865, where the model with
the hole has 884 and the formula with its simple values held 893. On the 41
check runs no result changes, five scores rise by 0.6 to 6, and the
processor time is 8% more.

**The short fits cannot be cut early** (29 November). The rules for a hole
of several inputs make their candidates without a look at the data
("factor", "linear", "merge", "change input"), and these are 89% of the
short fits. The test: on 21 of the check runs, with `resolve` on, the score
of every such candidate where its short fit starts and after 3 and 6 of its
20 iterations (70,277 candidates in 140 steps). In 67 steps one of them is
on the way to the result. After 20 iterations it is among the 12 best, or
the 3 best of its outer function, in all 67, which is how it went on. After
0, 3 and 6 iterations it is in 48, 53 and 56. A candidate ranks low until
its fit has moved its parameters: the step of SRSD bonus.19 by "linear" is
1245th of 1296 after 3 iterations, 553rd after 6 and 2nd after 20. To keep
the best third after 6 iterations would save about half of the iterations
and lose a step in 2 of the 21 runs. So the evidence where the fit starts is
no ranking, a fit in rounds is not safe, and the short fit stays as it is.
For these rules the saving has to come from fewer candidates.

**Why not a global model in pygptreeo yet.**

- The number of inputs does not fit. The global model of pygptreeo is for
  targets of about ten inputs, where a leaf of 100 points cannot learn the
  shape. The search takes up to 5 and is out of reach at 30.
- A wrong formula is used with confidence. The search prefers a formula that
  fits within the noise to a hole, and a global model is what the tree
  falls back on ahead of the stream.
- The prototype is not settled: the rules and the costs were set on the
  benchmark, and it fits a noise level of its own where pygptreeo has the
  noise of each point.

A learner outside the package is possible as it is: `global_mean` takes an
object of a subclass of `GlobalMeanLearner`, whose `observe` sees every point
and publishes fitted models with a `predict`.

**The method on its own.** The search needs numpy, scipy and threadpoolctl
only, so it can be a package of its own. The literature was read on 28
November 2026, by agents and checked in part by hand: the report is
`reports/Symbolic regression state of the art.md` and the reading notes are
in `research_notes/`. The nearest published work, nearest first:

- The search over kernels of Duvenaud et al. (2013, arXiv:1302.4922) and the
  Automatic Statistician (Lloyd et al. 2014, arXiv:1402.4304): greedy, by
  rewrite rules, every candidate a GP that is scored by its evidence with
  BIC. The expression is a kernel and not a formula, its base kernels have
  one input each, and the search grows from the simplest model.
- Zhu et al. (2022, doi:10.1016/j.ymssp.2021.108717): terms of a library plus
  a GP plus noise, with the weights and the GP integrated out and the terms
  chosen by the evidence. The library is fixed and linear in its weights. The
  GP is added to the terms, has inputs chosen by hand and is never refined.
- NestyNet III (Ibata et al., arXiv:2608.21051, a preprint of August 2026):
  expression trees with unknown functions of symbolic inputs, which rewrite
  rules replace step by step. The surrogate is a neural network fitted to
  2,000 + 2,000 points without noise, and candidates are compared by loss.
- AI Feynman (Udrescu & Tegmark 2020, arXiv:1905.11481 and 2006.10782): a
  neural network tested for symmetry and separability, which divide the
  problem into data sets of their own.
- SHAREs (arXiv:2404.09788): unknown functions of one input inside
  expressions, also in products and nested, kept in the result by design.
  They are neural networks, fitted by gradient descent for every candidate
  of a genetic search and scored by the fit.
- Planas et al. (2021, doi:10.1115/1.4050746): symbolic terms for the mean of
  an ordinary GP, found by another code on values of the GP, subtracted, and
  the GP fitted again.
- With one element each: NEAR (arXiv:2007.12101), a search over partial
  programs with a network for the part that is not known; Kahlmeyer et al.
  (arXiv:2506.19537) and DDRSR (arXiv:2608.02628), merges from ratios of
  derivatives; SJEPA (arXiv:2608.04060, section 6.2), a formula plus a GP
  that is integrated out, written down and not run; Liu et al. (2021,
  doi:10.1007/s40747-020-00240-6), a GP as the surrogate of a test for
  separability; Kennedy & O'Hagan (2001); universal differential equations
  (arXiv:2001.04385); Kolmogorov–Arnold networks (arXiv:2404.19756).

No paper was found that puts a GP prior on the part of an expression that is
not known, integrates it out, and scores every partial expression of a search
by that evidence. The readers put the chance that nothing closer exists at 75
to 80%. Not searched: submissions under review, Google Scholar, and the
statistics literature on the choice of semiparametric models.

**To check by hand:** Cohrs et al., "Semiparametric inference and equation
discovery with the Bayesian machine scientist" (ICLR 2024 workshop,
https://openreview.net/forum?id=7YqV4deFAc), which could not be opened from
here. Its abstract and the code of its first author point to a symbolic
search for the unknown part, with no GP. The question is whether a GP or a
network is fitted inside the search, and what the score is.

Not new, though the prototype came to them by itself:

- The rule "symmetry". NestyNet III (section 6, eq. 8) requires
  `∇f·(A·x + b) − α − β·f = 0`, finds the solutions as the null space of one
  matrix by SVD, in the coordinates `x`, `log x` and `1/x`, and gets the
  forms `exp(β·s)·H(z)` and `α·s + H(z)`. The relations of one to three
  inputs of the rule are this equation with `A = 0`. Narrower forms are in
  DDRSR and AI Feynman 2.0. Not found there: the relations with second
  derivatives (a sine factor, a hole that is linear in `u^p`), derivatives
  of a GP posterior, and relations as proposals that the evidence judges.
  The tests of that section have exact derivatives, and the paper states
  that the relations hold up for errors of the gradient of about 1e-3.
- A hole in the result: SHAREs by design; the GPs that Zhu et al., Planas et
  al. and Otte (ESANN 2013) add to a formula; and one example of NestyNet
  III (section 11.4), by a test on held-out points. Not found: a hole inside
  a product or behind a merged input, kept because the evidence prefers no
  refinement of it.
- The model class: `a·H(u)` is a GP with the kernel `a(x)·k(u, u')·a(x')`.

What still looks new:

- the evidence as one score for every state of the search, from plain GP
  regression to a formula, with holes also in products and behind symbolic
  inputs;
- about 100 points with noise, where no method with a surrogate reports a
  result. AI Feynman needs 100 to 1e6 points for the steps that use its
  network, NestyNet has 4,000. Its authors set a GP aside for its cost at
  5,000 points (arXiv:2608.05862, section 8.3), which does not bind at 100.

Two objections to expect. "NestyNet or AI Feynman with a GP for the network,
scored as in the Automatic Statistician": the answer is in the two points
above and has to be shown on data. And the costs of 3 and 10, which decide
between a hole and a formula: Zhu et al. and SJEPA both state that the
evidence alone does not prefer the symbolic part where the GP fits as well.

What a paper needs and is not there:

- a method that is held fixed and a held-out set that is fresh;
- symbolic recovery as the criterion: after simplification the difference or
  the ratio to the right formula is a constant (SRBench, arXiv:2107.14351),
  by one procedure for every code, with a look at the near misses. The
  results then need exact exponents and constants. The error outside the
  range of the data, the present criterion, is a second number in the
  literature;
- a rule, set beforehand, for how a result with a hole counts. No benchmark
  has one;
- baselines as published comparisons have them: PySR, Operon and one of uDSR
  or DSO with the same operators, at the time of the search and at about one
  hour, and 5 to 10 seeds or more. Published comparisons give 30 minutes to
  24 hours and 5 to 30 seeds; the comparison of the README has 60 s and 3.
  Of the family of the method: AI Feynman 2.0, or NestyNet if its code runs
  on 100 points; the search over kernels; a Bayesian method; a plain GP;
- recovery against the number of points, 20 to 500, with noise of 0.1%, 1%
  and 10%, for all the codes. No such curve is published, and no benchmark
  scores recovery at 100 noisy points;
- for each target and noise level, whether the right formula has the best
  score at all (`truth.py`), and how often the evidence prefers a wrong
  refinement to the hole it came from. Above some noise no method can find
  the formula (Fajardo-Fontiveros et al., arXiv:2204.02704), so a failure
  there is one of the data;
- the search with a rule or a cost left out, one at a time, and fewer
  numbers set by hand (the costs of 3 and 10, the thresholds);
- failures shown, and one target where a result with a hole is the point.

**From the literature, in the order to try.** None has been tried here.

1. A test in closed form for a linear term beside a GP (Zhu et al., section
   5). With `C` the covariance of the model without the term `φ`,
   `q = φᵀC⁻¹(y − m)` and `s = φᵀC⁻¹φ`, the term raises the evidence where
   `q² > s`. One Cholesky factor then orders every term of the library for
   "peel", the sum in "linear" and "drop term", in place of a short fit for
   each. Short fits are 90% of a run. It covers terms without parameters of
   their own; a function with an inner parameter needs a grid.
   It can save a quarter of a run at most. Counted on 8 searches of the
   check runs (27,028 fits): the candidates in which a term enters linearly
   are 25% of the fits and 24% of their time ("factor" and "linear" for a
   hole of one input 19%, "peel" 5%, "drop term" 1%). "Factor" and "linear"
   for a hole of more inputs are 51%, "change input" 10%, "merge" 4% and the
   full fits 3% (6% of the time); in these the hole stays, with another
   kernel, and there is no closed form.
2. The costs of a constant and of an exponent from the Fisher information,
   in place of ½·log n and 10: `log(|θ|/Δ) + log 2` with `Δ = (12/I)^½`, and
   `log c` for a natural number `c` (Bartlett et al., arXiv:2211.11461,
   eq. 6). A free exponent then costs 2 to 4 more than an integer one near
   100 points. The 10 was set against formulas that fit within the noise,
   and a smaller cost can let more of them through.
   Measured on the right formulas of toy, I.6.2, I.10.7 and II.11.28 (100
   points, 1% noise), with the cost of a parameter as the logarithm of the
   range of its bounds over `√(2π)` times its width, the width from the
   second derivative of the evidence in that parameter alone: a free
   exponent 6 to 8 (range 8, width 0.001 to 0.008); a rate or a frequency
   inside `exp`, `sin` or `(1 + c·u)^p` 10 to 11 with its bounds as they
   are, and 4 to 8 by the formula of Bartlett et al.; the weight of a
   symbolic term 1.8; the amplitude or a length scale of a hole 3.3 to 3.9;
   the noise 4.0; a parameter at its bound 0. BIC has 2.3 for each. So of
   the 12.3 that a free exponent costs now, 6 to 8 follow from the data and
   the rest is a preference for simple values, and BIC charges a rate or a
   frequency 2 to 9 too little, which nothing makes up for.
   Built as `CFG['costs'] = 'curvature'`, with the formula of Bartlett et
   al. for rates and frequencies and prior odds of 100 for a simple
   exponent. What the measured cost takes away is BIC's charge for a
   parameter that the data do not narrow: a hole or a term too many, with
   an amplitude at its lower bound, then costs nothing, and 4 of 13 results
   had one. Each term therefore costs 3, as a function does. That number
   was chosen on these runs. Not tried: the second derivatives of all the
   parameters together in place of one at a time, which costs no more and
   charges less for parameters that trade against each other.
3. Fractions in `snap`, from the continued fraction of a parameter, as in
   AI Feynman (arXiv:1810.10525, section II.4), which rounds the parameter
   nearest to a round value first and fits the others again.
4. For a sum of holes, kernels whose parts each integrate to zero (Lu et
   al., arXiv:2206.09861). A hole then cannot trade with a constant or with
   another hole, and the share of each in the variance orders the pairs for
   "no interaction".
5. For the rule "symmetry": relations weighted by the posterior covariance
   of the derivatives (arXiv:2401.11825); the directions that a hole does
   not depend on from `∫∇H∇Hᵀ` of its posterior, in closed form with an
   interval (Wycoff et al., arXiv:1907.11572); a whole monomial from the
   rank of the columns `uj·∂H/∂uj` (NestyNet III, section 4.3); and "no
   interaction" on values, `H(u1, u2) − H(u1, c2) − H(c1, u2) + H(c1, c2)`,
   which is linear in the hole and so has an exact posterior. At 100 noisy
   points these can save fits and are not likely to find more.
6. The units of the inputs, where they are given, to reduce the inputs
   before the search. The baselines then need them too.
7. For the last few models, an integral over the constants in place of BIC
   below about 25 points (Ideas).

**Larger data sets, in the order to try** (see also "Larger data sets" under
Limitations).

1. Propose on few points and decide on all. A formula without a hole costs
   in proportion to the points (3 ms for an evaluation at 10,000), so every
   candidate without a hole can be fitted to all the points at each step,
   while the short fits stay on about 100.
2. Compress in place of taking a part, as `distil` does, which gave 13 of 26
   against 9. Further: the error of each compressed point given to the
   search, the residual compressed again once a formula is found, and
   several sets of compressed points.
3. A hole of one or two inputs as 20 to 50 basis functions. The cost is then
   in proportion to the points, without blocks and what they do to the order
   of models. For a hole of many inputs, each point conditioned on its
   nearest neighbours in place of blocks. Neither has been tried.
4. The relations of the rule "symmetry" from all the points, which costs in
   proportion to them.
5. A score for the size: the costs of a function and of an exponent were set
   for 100 points. With many points the likelihood of held-out points can
   decide. In the published scores the cost of the structure does not depend
   on the number of points, and that of a constant grows with ½·log n or
   with the Fisher information.

Not blocks as they are, and not a GPTree for each candidate.

**Continual learning with pygptreeo.** Ideas, none of them built.

- The search runs on the coverage sample of 500 points that the tree keeps
  for its global models, in another process, each time the number of points
  has doubled.
- A formula is a third kind of global model, whose residual the leaves fit.
  A result with a hole helps as well: if the hole has `x1/x2` as its input,
  the leaves learn in that one input in place of two.
- The stream scores the candidates. Each point is predicted before it is
  added, and the sum of the log densities of these predictions is the
  evidence. A few formulas can be kept, updated at each point, and dropped
  when they fall behind.
- A new search when the points have doubled, or when the error of the
  formula at new points is above its noise. The residuals of the leaves show
  where it fails.
- A stream that moves covers a small region at first, where every function
  looks like a polynomial: in half of the box of I.37.4 the search found the
  formula in 0 of 8 runs. Early formulas are provisional. The few best can be
  kept, with their disagreement as the uncertainty ahead of the data.
- Where the formula is right to within the noise, the leaves can go, which
  helps under a memory limit.

## Limitations

### A hole cannot sit inside a function

A hole may be multiplied by symbolic factors, `x3·H(…)`, and take symbolic
inputs, `H(x1/x2)`. In both cases it enters the model linearly, so the model
is a GP and its evidence is exact. A hole inside a function, `log(H(x))`, is
not a GP.

**Around the whole expression** the prototype has it (`CFG['outer']`): for
`y = g(m(x))` the inner expression `m` is fitted to `g⁻¹(y)`, with the
Jacobian of the transform in the score, as in a warped GP (Snelson et al.
2003). This is exact for noise inside the function. Noise outside it is
carried through the transform to first order, as a second noise term with a
variance for each point. The same would work for one hole in one function
when the rest of the expression is symbolic, `y = a(x)·g(H) + b(x)`.

**From the values of a hole** the rule "look inside" proposes a sum of
functions of the inputs, a power of such a sum or its logarithm, with least
squares for the sum. Such a formula has no hole, so its evidence is exact.
The sum has one function for each input of the hole, so a product of
functions of two inputs inside it is out of reach. So is the logarithm of a
sine with its zeros at the ends of the data, as in SRSD bonus.1: with a
frequency that is a little off, the sine is negative there.

**In the interior**, `x1·log(H(x2, x3)) + H(x4)`, it is missing. The evidence
is then an integral over the values of the inner hole at the data points,
without a closed form. A way that keeps the structure of the search, as a
hierarchy of holes:

- Linearise the function around the current estimate ĥ of the inner hole,
  `g(H) ≈ g(ĥ) + g'(ĥ)·(H − ĥ)`. The hole then enters linearly, with the
  numerically evaluated factor `g'(ĥ(x))`: a term that the prototype already
  scores exactly.
- Iterate, with the posterior mean of the hole as the next ĥ (Gauss–Newton).
  At convergence ĥ is the posterior mode, and the evidence of the linearised
  model is the Laplace approximation of the evidence.
- Nested functions, `log(H1 + exp(H2))`, are linearised by the chain rule, so
  the holes of all levels end up in one GP, with factors that are products of
  derivatives at the current estimates. There is one evidence for the whole
  hierarchy: the data enter only at the top, so a level has none of its own.
- The approximation is good where `g` is close to linear over the spread of
  the inner hole, and poor for `H²` or `sin(H)` (several modes) and for
  `log(H)` with `H` near 0. Its error differs between models, so it should be
  checked against a numerical integral (e.g. importance sampling around the
  mode) on small problems before linearised and exact models are compared.
- Related: the extended GP (Steinberg & Bonilla 2014), the same linearisation
  in a variational framework; deep GPs (Damianou & Lawrence 2013) and chained
  GPs (Saul et al. 2016), with variational bounds on the evidence; Laplace
  evidence with a Gauss–Newton Hessian for model selection (Immer et al. 2021).

### The rule "symmetry"

The rule reads the structure of a hole off its fit, so it is as good as the
fit. Three ways in which it fell short of the listed rules on the check
runs:

- **A hole that the GP cannot fit has no relations.** Under the logarithm,
  the hole of SRSD i.6.20b is `−(θ − θ1)²/(2σ²) − log σ`, with `σ` down to
  0.1: it scores 268 where the formula scores 920, and no relation has a
  residual below the threshold. The listed merge to `x1 − x2` is tried
  without looking, and the evidence takes it. With `'first'` the listed rules
  come in once the rule has nothing new, and the formula is found.
- **The evidence can prefer a wrong merge.** SRSD bonus.7 is
  `√(a·x1 − b·x2/x3²)`, with inputs over two decades and `x2` of both signs.
  In seed 1 the hole `H(log(x1), x2/x3^0.5)` scores 313 and
  `H(log(x1), x2/x3²)` 257: the right input is spread over four decades, and
  a hole that is not linear in it is fitted worse. The search follows the
  wrong merge and does not come back. Under the square the order is the other
  way, 348 against 290, and the listed rules reach the formula there.
- **A relation tells less apart than the evidence does.** The hole
  `H(x1·x2)` of II.11.28 is `3/(1 − u/3) − 2`. The relation of `exp(c·u)`
  holds within the accuracy of the second derivatives, and the fit of
  `(1 + c·u)^p` from the values that they give ends at `(1 − 0.5·u)^−0.19`, 7
  below the exponential. From the listed starting values, `c = ±0.5` and
  `p = −1`, it ends at the right formula, 4.5 above the exponential.

Also:

- The residual of a relation does not use the uncertainty of the
  derivatives. A Bayes factor of the relation from the posterior of the hole
  would, and would not need the thresholds.
- Relations of more columns have smaller residuals by chance. They are
  limited to one coordinate for all inputs for this reason.
- "No interaction" is still listed. Its relation is a single column, the
  mixed second derivative, which needs a scale to be judged by.

### Larger data sets

- **The search with local holes found less than the search on distilled
  points** in its first test, 3 of 7 results against 6 of 7 for the same
  cases, and it lost two results that the search on 100 points has. With the
  same 300 points in blocks of 100 and in one block, the blocks cost one
  result of four (I.6.2 at 10% noise), so a part of this is the blocks
  themselves (next point). Not tested: the costs of a symbolic function and
  of a free exponent are fixed numbers that were set for 100 points, while
  differences in the evidence grow with the number of points, so with 1,000
  points the costs hold back less.
- **A search with local holes costs in proportion to the points.** With 1,000
  points a fit takes about 10 times as long as with 100, so a search of 10,000
  points would take hours. More points than about 1,000 have to come in
  another way: through a tree before the search (`distil`), or by fitting
  most candidates to a part of the points and only the best to all of them,
  which has not been tried.
- **Blocks lower the evidence of a hole.** A hole in blocks has no
  covariance between points of different blocks. With the same parameters,
  the evidence of a hole of three inputs on 240 points is 48 lower in 4
  blocks than in one. A formula does not change, so with blocks a formula
  that fits within the noise is preferred to a hole more than before. The
  loss also depends on how the inputs of a hole are cut, so it differs
  between models with different holes and changes their order.
- **One set of blocks for a model.** The blocks are the leaves of cuts
  through the inputs of all the holes of a model together, so in
  `x1·H(x2) + H(x3)` the hole `H(x2)` is also cut along `x3`, and learns
  less from the points than it could. Blocks of its own for each hole would
  make the covariance a sum of block matrices in different orders, whose
  evidence has no cheap exact form.
- **The blocks are made anew for each fit**, from the inputs of the holes as
  they are at its start, so two fits of the same structure can have different
  blocks, and their scores differ a little.
- **A hole is predicted from one block**, the one whose points are nearest
  in the mean, without the blending of pygptreeo in the overlap.
- **The predictions of a tree are not independent.** In `distil` their
  errors are smooth within a leaf, and the search takes them for noise. The
  choice between the best models is therefore made on the points themselves
  (`validate`).
- **`validate` drops a model that it cannot evaluate at every point.** With
  strong noise some targets of a positive function are not positive, and a
  model with a logarithm, a root or an inverse around the expression is
  dropped. A model without a hole could be fitted by least squares to the
  targets as they are.
- **`validate` does not refit the symbolic parameters of a model with a
  hole**, and its score is a likelihood of held-out points with the costs of
  the search subtracted, not an evidence. The numbers of models it compares,
  10 and at most 2 with a hole, were set once.
- **The noise is not given to a GPTree here.** Each leaf learns its own
  level, through a white-noise term in its kernel. From a start at 1% of the
  variance of the leaf's targets the fit often stays there: for points with
  30% noise the predictions are then off by 19% of the spread, against 9%
  from a start at 50%.

### Other limitations

- **A hole times a hole** is not a GP either. The rules get around a product
  only when one factor is in the library. A logarithm around the whole
  expression (above) turns a product of positive functions into a sum.
- **Inputs that change sign.** A fitted exponent is undefined for negative
  numbers, so such inputs get the integer powers 1, 2, 3, −1 and −2, `log|x|`,
  and the product and ratio with another input, but no fitted power `|x|^p`.
- **Relative noise.** The variance of the relative noise at a point is in
  proportion to the square of the observed value, not of the model's
  prediction, which is close for small noise only. A constant can therefore
  explain any data as relative noise of about 100%: on SRSD sample 2, i.43.16,
  it scored 309 against 297 for a single hole, and the search stalled. The
  relative noise is bounded at 30% for this reason; a variance from the
  model's own prediction would not need the bound. Without the term, a hole
  stayed beside the right formula for targets that change sign and have
  relative noise (SRSD sample 1: i.12.4, ii.11.20, ii.34.29b, bonus.18); with
  it, the formula alone scores higher on i.12.4 (608 against 603).
- **Inputs over many decades.** A hole takes its inputs as they are
  (standardised), or the logarithm of a positive input. Inputs that change
  sign and span decades remain a poor fit for the GP.
- **Targets over many decades.** Until 29 November the noise of the same
  size could not go below 1.6e-4 of the spread of the targets (its bound,
  and a jitter of 1e-8 on the variances). The targets of SRSD bonus.20 span
  7.6 decades, and 63% of them lie below that; its formula scored 670 where
  a model under a logarithm scored 1102. With noise of 1% of each target
  the log likelihood could be 775 for SRSD ii.35.21 (targets over 6.5
  decades), 1763 for bonus.1 (11.2) and 1232 for bonus.20 (7.6); with the
  floor the right formula had a log evidence of 622, 1431 and 715, with 12%,
  32% and 63% of the targets smaller than their noise.
  **The full fits have a floor of 1e-7 now** (README, "Score"): a bound of
  `exp(-25)`, and a jitter of 1e-8 of the model's own variance at each
  point, which with the smallest variance of the constant is 9e-8 of the
  spread. The right formulas score 731, 1668 and 1109, above the results of
  the full pass (701, 1628 and 1099), and scores of targets with noise of
  one size are as they were. The short fits keep the floor of 1.6e-4. So
  the ranking of the candidates of a step is still blind to targets below
  that, and between the functions around the expression it still favours
  the logarithm: an expression without a function then gets its 3 full fits
  per step, and is refined in at most 6 steps unless a full score brings it
  among the 4 best. bonus.20 ends under a logarithm for that reason, 26 to
  29 below its formula.
  **The 12 runs of six targets over many decades** (ii.35.21, i.39.11,
  bonus.1, bonus.14, bonus.20, i.32.17) were used to compare the versions
  below. They do not tell much: between 5 and 9 of them were right over the
  versions of 29 November, and a version that gains one run often loses
  another (the two traced, i.32.17 in seed 0 and II.11.28 in seed 2, parted
  from the search before them within the first three steps). Comparing
  versions on targets like these needs more runs than 12.
  **Tried and not kept, for the full fits:**
  - No floor at all: a bound of `exp(-150)` for the noise of the same size
    and for the variance of the constant. The formulas then score 933 for
    i.6.20b without a logarithm (590 with the floor of 1e-7; its targets
    span 35 decades), 1162 for bonus.20, 1716 for bonus.1 and 1576 for
    iii.14.14. 6 of the 12 runs were right. In the search on i.32.17 the
    best model of 8 steps was `sqrt(0)`, a model without a term and with
    relative noise of 30%, at a score of 818. The relative noise at a point
    is in proportion to the observed target, so a model that says zero is
    3.3 standard deviations off at every point, however small the target,
    which costs 5.6 per point. A model with a hole that is off by δ at the
    small targets needs noise of size δ there, and scores
    `log(δ/(0.3·|y|)) − 5` below the model that says zero at each of them. A
    floor caps that. With relative noise of at most 15% the model that says
    zero costs 22 per point, and it was gone from the search on i.32.17
    (which ended at the same wrong result). That cap with no floor is the
    version to try next; it changes every search, so it needs a full pass.
  - Ranking the candidates of a step by an estimate of their score after a
    full fit: the score of the model they were made from plus what their
    short fit gains over a short fit of that model. With no floor in the
    full fits, 6 of the 12 runs were right with it as without it (bonus.1,
    seed 0, gained and i.32.17, seed 1, lost), with 8% more fits.
  **Tried and not kept, for the short fits:**
  - No jitter and a lower bound of -25 for the logarithm of the noise of
    the same size, in every fit, inside and outside a function
    (the relative noise is at least `exp(-9)` of a target, so the matrix
    stays as well conditioned as it was). The right formulas then have a log
    evidence of 754 (ii.35.21), 1606 (bonus.1), 388 (bonus.7), 602 (bonus.14,
    as before) and 1177 (bonus.20), with relative noise of 1.0%, and those of
    ii.35.21 and bonus.20 score above the results of the search. But on 13 of
    the check runs the search does worse: 8 right against 9, 20% more fits,
    and bonus.20 is still not found. In the second step of the search on SRSD
    i.39.11 the candidate `(1 + c/x1)^p·x2·H(x3) + x2·H(x3)` has a full fit of
    553, against about 300 for all but a few of the 519 structures. With the
    floor as it is, its short fit is the 5th best and it gets a full fit.
    With the floor lowered its short fit does not move from its start: the
    first line search meets a covariance matrix that cannot be factorised, for
    which the evidence is returned as a large number with no gradient, and
    L-BFGS gives up. It is then the 32nd, and none of the few structures that
    lead to the formula gets a full fit. A jitter in proportion to the
    variance of the model at each point (1e-8 of it) lets the fit run, but it
    then ends at relative noise of 30% and a score of 225. So there are two
    optima, misfit taken as noise and the right factor with noise of 1%, and
    which one a fit reaches depends on details of the numerics. Even where it
    works, the evidence of that candidate is 370 after the 20 iterations of
    the short fit and 552 after 32. `plot_noise_floor.py` draws this.
  - The noise of the model that the candidate was made from, times one
    fitted factor between 1/e and e, in place of noise levels of its own (as
    with given noise). On 12 runs of six targets over many decades 9 were
    right, against 5 in the full pass and 6 or 7 with the floor kept in the
    short fits. But of the first 11 check runs 3 were wrong where all were right,
    and I.37.4 stopped at its first model. Its candidate
    `H(x1, x2) + sin(a + b·x3)·H(x1, x2)` has a short fit of 180 with noise
    levels of its own and of -170 with the noise held. With its own, the
    noise first rises to 30% of the targets, the frequency of the sine finds
    its place, and the noise comes down again: taking misfit for noise is
    what lets a short fit move.
  **With the noise given** (`search(..., noise=...)`, README "Score") the
  floor and the two optima are both gone for data whose noise is known: the
  fitted factor on the noise comes out at 1.03, i.39.11 is found at a score
  of 599, ii.35.21 in seed 0 at 732, the score of its formula, and bonus.20
  ends at the formula with a hole for `r − r²/2`, `r = x1/x2`. The 13 check
  runs have the same 9 right. On the 26 runs of the SRSD targets with a
  wrong result in the full pass, 9 are right against 5, but only one of the
  four is gained by the noise (README, "Score"): the other three are right
  with the present score and the other roundings alone. Still wrong with the
  noise given: ii.11.3 (the result is 500 to 600 below the right formula,
  so the search misses it), bonus.1 and bonus.14 (the right formula as
  `truth.py` fits it scores below the result, by 35 to 500), bonus.20 and
  10 of the 12 runs of the third sample, for which `truth.py` has no
  formulas. Not run with it: the full set of check runs.
- **A constant is always added** to the expression, also inside an outer
  function. It comes out small but not zero, e.g. `1/(1/d1 + n/d2 + 0.048)`.
- **Few points.** Below about 15 points the score (BIC for the parameters)
  lets spurious terms in, or the search stays at a hole.
- **A formula that fits within the noise is preferred to a hole**, also when
  it is wrong outside the data. The costs per function and per free exponent
  reduce this. They were chosen on the benchmark targets.
- **Greedy search.** A step that does not raise the score by itself is rarely
  followed up, so structure that pays off after two steps is missed, e.g. a
  series built one term at a time. The result depends on the seed for the
  harder targets, and on small changes to the search: for Newton's law, with
  30 points, one version went on from the law to `√(H(log(r/√(m1·m2))))`,
  which scores 1.7 higher, and the versions before and after it return the
  law. The search can also miss a model that scores higher, though in the
  check runs no result is now more than 0.3 below the right formula.
- **Number of inputs.** The candidates per step grow with the square of the
  number of inputs of a hole. 5 inputs take one to four minutes, 30 are out
  of reach.
- **The score decides alone.** The search returns its 5 best models, but no
  Pareto front of accuracy against complexity as PySR does; PySR's paper
  counts a law as found if it is anywhere on the front.
- **Speed.** A run fits thousands of candidates, and these short fits take
  90% of its time. All but 3% of the candidates are dropped after their fit.
  Half of them are further starting values of a structure that is in the
  step already, and a quarter come from the refinement of outer functions. An
  evaluation of the evidence takes about 1 ms for 100 points.
- **The short fit cannot be much shorter.** The score after fewer iterations
  is a poor guide to the score at the end of the short fit. Of the candidates
  that went on to a full fit and were refined later, one in ten would not
  have gone on had all short fits stopped after 10 iterations, and one in
  forty after 20 (of 25, without the scaling of the variances). With the
  scaling and 10 iterations, one search of 28 stopped at the first hole.

## Issues

- With the costs from the curvature, the two or three noise parameters of a
  model are charged one at a time, and they trade against each other: a fit
  that ends with noise of the same size costs `log(10/…)`, one with
  relative noise `log(7.8/…)`, one with both the sum. The difference is of
  the size of the gaps between forms that fit equally well (II.11.28), and
  it grows if the bounds of the noise are widened. Every model has the same
  noise parameters, so a fixed cost for them, as BIC has, would not do this.
- A family of `resolve` with a parameter that the data do not fix stands in
  for a simpler function: `(1 + 42.9·x2)^0.5` for `x2^0.5` (I.37.4, seed 1)
  and `(1 + 9.2e29·x1)^−1` for `1/x1` (i.38.12, seed 1), 0.6 and 3.4 above
  the formula. The cost from the curvature is small for such a parameter.
- On targets without noise the score of a full fit is set by the jitter of
  the covariance and not by the data. The noise goes to its bound, and what
  is left on the diagonal is 1e-8 of the model's own variance at each point,
  which depends on the form of the model and on the variances of its
  weights. One function then scores differently in two forms, and in two
  fits of one form. In the pass of the default of 29 November
  (`results/baseline_default_3c2a415.txt`), 3 of the 12 results for the
  examples of PySR's documentation are the formula in a form that is not
  plain. `2·cos(x4) + x1² − 2`, seed 2, has a factor `(1 − 2e-10·x2)^−1` at
  793.9, where the search has the plain formula at 791.2 and the fit of
  `truth.py` has it at 797.6. `x4² − x20² + 1.5` is under a logarithm in two
  seeds, `c − log(w·exp(x5²)·exp(−x1²) + 4e-14)`, 2.7 and 16 above the
  formula, and its rms error outside the box of the data is 0.03 and 0.2,
  where the constant under the logarithm matters. With the rules for a hole
  of one input as they were the three are the same, but for the factor,
  which is `exp(6e-10·x2)`, and a constant under the logarithm that is
  negative in one seed (`results/baseline_docs_old.txt`). In the pass of 30
  November, which differs in the last digits of its fits, the first target
  has such a factor in two seeds, `(1 ± 3e-10·x4)^−2`. The pass of
  the morning of 29 November, with the floor of 1.6e-4 in the full fits, had
  the plain formula in all 12 runs. A floor that is the same for every
  model, set by the targets and not by the model, would take this away; it
  changes the score, so it belongs with the pass without a floor (Next
  steps, 1). Left as it is for now (decided on 30 November), to return to.
- The benchmark has not been run with the polynomial in the library.
- A numerical criterion of success (an error below the noise outside the
  range of the data) also counts close approximations as right, for both
  codes, e.g. `exp(log(x1) + log(x2) + 8.3e-26·x2³)` for `x1·x2/√(1 − x2²/c²)`.
  The results need a look at the formulas as well.
- The rules, the library and the costs were developed on the benchmark
  targets, so the benchmark overstates how well the search does.
- A sine inside a sum keeps a phase of −π/2, as in
  `(1 − sin(−1.57 + 2·u))` for `1 + cos(2·u)`: `snap` rounds a phase to
  π/2 with the sign of a weight changed, and here there is no weight.

## Ideas

- Alternatives that differ in one rounded parameter only, shown as one line
  with the values of that parameter: where an exponent does not matter in
  the range of the data, each of its simple values is an alternative (SRSD
  ii.13.34 has 10).
- Models without the constant, for the evidence to decide.
- Functions of holes in the interior by linearisation (see above).
- A score for few points that integrates over the parameters in place of BIC.
- A hole of one input that the library cannot fill could be handed to another
  symbolic regression code, with the GP posterior as data.
- More from the values of a hole: products of functions of two inputs in the
  sums of the look inside, and a product of two holes where the values of a
  hole of both inputs, on a grid, have rank one. As a relation, a hole is a
  product of a function of `uj` and one of `uk` where
  `H·∂²H/∂uj∂uk = ∂H/∂uj·∂H/∂uk`.
- For the rule "symmetry": the relations of a hole whose inputs span decades
  from a fit of the hole in their logarithms; the listed starting values
  beside those of a relation; a continuous coordinate `u^μ` in place of the
  four.
- The differential equation of a hole of one input as a rule of the search
  (`run_ode.py`). For noisy data, relations between integrals of the hole
  in place of its derivatives. Equations with other coefficients than
  polynomials, e.g. `sin(u)` and `cos(u)` for the pendulum. For a hole of
  several inputs, the same columns for one input at a time give the function
  of that input that the hole has as a factor.
- A hole inside a function as its values at a few knots, with a GP prior,
  fitted as an exponent is. The rest of the model stays a GP.
- New points where the candidate formulas disagree most (active learning).
- For many points: the quick fits of a search on a part of the points and the
  full fits on all of them, with local holes; the relations of the rule
  "symmetry" from the derivatives of a tree of all the points; and in
  pygptreeo itself, a formula as a third kind of global model, whose
  residual the leaves fit.
- On the pygptreeo tree: one symbolic skeleton shared by all leaves, the holes
  local to each leaf, and the summed evidence of the leaves as score. The
  global model becomes a mean, a factor and an input map.
- A kernel from the grammar: the second moment of the prior over expressions
  as the kernel of a hole, so that refining a hole does not change the prior.
- A GP over expressions as a surrogate for an expensive score, with a distance
  between the functions two expressions can represent, not between their
  syntax. Only worth it when the score is expensive.

## Representations that were weighed

- **Kolmogorov–Arnold.** The theorem writes any continuous function as
  `Σ Φq(Σ φqp(xp))`, but with inner functions that are not smooth, so it says
  nothing about formulas. What is of use is its shape, a function of a sum of
  functions of one input each: the merges, the factors, the look inside and
  the function around the expression are all of this shape. The rule
  "symmetry" finds such nodes where a hole stays a hole (an input
  `sk + c·sj`, a factor `exp(γ·s)`), with the coordinates `u`, `log(u)`,
  `u²`, `1/u` as the functions of one input. A node with a hole below a
  function in the interior is where the evidence stops being exact, as
  before.
- **EML**, `eml(x, y) = exp(x) − ln(y)` with the constant 1 (Odrzywołek,
  arXiv:2603.21852), builds every elementary function from one operator. A
  hole in either argument is inside `exp` or `log`, so no partial expression
  is a GP. Its measure of simplicity is also far from that of a formula of
  physics: multiplication is a tree of depth 8, and its own search by
  gradient recovers formulas in 100% of runs at depth 2, 25% at depths 3 to 4
  and under 1% at depth 5.
- **A continuous function around the expression.** The score of the first
  hole was computed for `z = (y^λ − 1)/λ`, with `log(y)` for `λ = 0`, for 8
  values of `λ` from −2 to 3 and the targets of the check runs of one sign.
  The best `λ` is that of a right formula where the function matters most
  (`λ = 2` for I.8.14, by 122; the logarithm for SRSD i.6.20b), but not for
  SRSD bonus.7 (`λ = −1`, with the right `λ = 2` lower by 78) or i.27.6 (flat,
  with the right `λ = −1` lower by 21), and for products it prefers a root or
  the logarithm, in which the hole is simpler. So the function cannot be
  chosen from the first hole, and following several of them for some steps,
  as the search does, is needed. This was a scratch script and is not in the
  repository.

## Questions to discuss

- **The search.** (Looked into on 30 November: "The search study" above.)
  It is greedy: a beam of the best models, refined step by
  step, so it can stop at a form that is only locally best. Alternatives to
  weigh: moves that make a part of a model a hole again (so that a step can be
  undone), stochastic search over models (simulated annealing, MCMC),
  sequential Monte Carlo over models with the data added in batches, a wider
  beam with more diversity, and proposals from the posterior of a hole. One
  move of the first kind is in: a new hole beside a model that has none left.
  `run_baseline.py` has the score of the right formula beside that of each
  result, which tells failures of the search from failures of the score.
- **Against handing the data to an AI agent.** What does the algorithmic way
  give that asking an agent for the formula does not, and what must hold for
  it to stay useful? Points raised: it should stay light enough to run inside
  other computations, e.g. live during the calibration of a large model or a
  simulation, or in continual learning.

## Tests still to do

- The benchmark with the polynomial in the library.
- More inputs.
- Noise levels other than 1%, and noise that is not relative.
- PySR with tuned settings and longer runs, and the other baselines of
  "What a paper needs".
- Recovery against the number of points, with noise.
- A fresh held-out sample: the three SRSD samples have been used (see "Where
  to take it").
