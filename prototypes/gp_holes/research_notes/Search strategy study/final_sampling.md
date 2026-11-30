# Final report: `sampling`

## 1. What I built

The exchange between the functions around the expression, alone:
`search_study/sampling/exchange.diff`, 15 lines of `moves` (6 out, 9 in), no
second start. A model of holes only, with merged, dropped or changed inputs,
is offered every other function and none. Before, only a model with no
symbolic node got the functions: in effect the first hole. The runs used
that file with logging added (`sampling/gp3/`).

## 2. What the runs show

20 searches, 2 workers; all rows in `sampling/runs3_table.txt`.

```
run          stored     new  formula  right     fits
i.29.16/0     131.3   264.1    257.2  yes>yes   5,612>5,383
i.29.16/1      98.1   261.9    260.9  no>yes    5,992>5,959
i.29.16/2     165.2   291.9    284.7  no>yes    5,013>5,446
bonus.7/0     365.4   365.4    365.4  yes>yes   2,427>2,564
bonus.7/1     404.0   404.0    404.0  yes>yes   2,891>2,642
bonus.20/1   1090.9  1089.3   1118.1  no>no     4,794>3,718
14 easy       same model and score in each      41,827>42,090
```

- **Better: i.29.16 in all three seeds**, by the path merge (without a
  function), handed under the root, "linear", and on to `resolve`. Seed 1 is
  the formula. Seeds 0 and 2 are
  `sqrt((x1 + x2)² − 4·x1·x2·sin²((x3 − x4)/2))`, the same function in two
  terms, 7 above the form of `truth.py`.
- **Worse: nothing.** The 14 easy runs end at the stored model, with the
  score to 0.05 and 0.6% more fits. bonus.7 is unchanged.
- **bonus.20/1** ends at the stored model by a shorter path (the merge
  `x1/x2` handed under the logarithm), with 22% fewer fits, and 1.6 lower:
  another optimum of the same model, which I did not trace.
- **Cost.** After the first step 95 models were handed over in the 20 runs (0
  to 11 a run), with 349 short and 161 full fits: 0.75% of 67,802. Only
  handovers from no function to a function led to a result. The others were
  38% of these fits and gave nothing.
- The runs took 32 minutes on a loaded machine, over the 25 allowed.

## 3. Answers

- *diagnosis: does the exchange find i.29.16 with the search's own starts?*
  Yes, 3 of 3. The model handed over starts from the fit without a function,
  whose length scales are sound, and ends at 16.4, −21.8 and 22.1 under the
  root, as in the single fits.
- *treesearch: how many models, and do the `own_*` limits cut the path?*
  5 or 6 models a run for i.29.16 (22 to 24 short, 11 to 14 full fits).
  `own_steps` does not bind: the counter of the root reaches 6 only because
  it also counts steps where its model is in the beam. `own_best` is the
  limit that matters: a model handed over is refined only if its function is
  among the best 3. The root was in all three seeds, 27, 9 and 12 above the
  fourth function, `exp(H(x3 − x4, x1, x2))`, which was cut. In seed 1 the
  root was third: no cut, by one rank.
- *evolution: bonus.20 without a function, with the reductions of its
  logarithm line?* `H(log(x1/x2), x3)` handed to no function scores 734.4,
  below the 812.0 of `H(x1/x2, x3)` that this line has itself (1012.5 under
  the logarithm). It opens no path to the formula.

## 4. Final suggestions

1. **The exchange.** Fixes kind E: i.29.16, the clearest miss of the 225
   runs, 3 of 3 in real searches, with no result lost in 17 other runs and
   under 1% of the fits. Sure for this target; it is one target. I would
   take the one-way form, from no function to a function: one condition in
   `moves`. I ran the two-way form only. It helps only where some function
   fits the reduction well; evolution's triggered second start covers the
   rest, at more fits. If both pass, the exchange first.
2. **`open` in place of "add hole"** (bonus.14, i.16.6). Four of us measured
   it at the node; treesearch has the searches. Fairly sure.
3. **A last pass**: a refit from new starts, a summand dropped, `u/v` for
   `1/(v/u)`. 13 runs that pass as right already. Measured by others, at
   single models.
4. **No population, chain, annealing or restarts.** My evidence is thin for
   a general claim: one logged search (the evidence over a model's candidates
   is worth 1 to 4 of them) and two stored passes (restarts remove 2 of 23
   misses). Diagnosis's harder targets are the real test.

**Where I changed my mind.** I began with stochastic search and found
nothing for it to do. For i.29.16 I first blamed the coefficient of the
merge; the cause is the inherited fit (diagnosis, evolution). I withdrew my
sweep for evolution's `open`, and my seeded perturbation: no case needs it.

**Unsolved.** bonus.20/1, i.39.11/1, i.15.3x/0 and Planck's law. Seen and
not followed up: the best model of a function can be one without terms
(`sqrt(0)` at 240 in bonus.20/1), which then holds that function's line.
