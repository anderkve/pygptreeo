# Phase 1 memo: evolution

Scripts: `evolution/gp/exp_*.py`. Single fits and emulated steps, no full
search.

## 1. Diagnosis

As an evolutionary algorithm, `search` has 4 parents and the best model of
each outer function, and every one-step refinement of a parent is a child
(100 to 260 in the steps I ran). Unlike PySR, a child starts from its
parent's fitted parameters (`_quick`), and variation goes one way: holes
shrink.

The 26 runs of `search_misses.txt` (my reading):

- About half are the right function in a longer form: one function too many
  (I.40.1 and isothermal, 3.0 below), or a piece that no move removes, as
  `x4 − 0.0189/x2^0.5` (I.12.11/2, I.8.14/2, i.6.20b/0, bonus.4/0,
  docs/simple). `moves` drops terms, factors and inputs, not one part of a
  sum inside a factor.
- Six to eight have a wrong or missing function that only a step back
  repairs: bonus.14, i.16.6, probably i.15.3x/0, i.39.11/1, bonus.20/1.
- i.29.16, the case put down to greed.

**i.29.16 is a miss of the fit, not of the greedy choice** (measured, seeds 0
to 2). In seed 1 the root under the square has log length scales of 5, their
bound, for both angles: it books their effect as 23% relative noise, and
every child starts there. From that start the right merge `H(x3 − x4, x1, x2)` ends at
−48.4, 8th of 132 structures. Its evidence has a second optimum, with 1.1%
noise, at −21.8 (root −48.0; the merge the search takes −40.8), which 3 of
12 random starts reach. With one fixed second start of the short fit (holes
smooth and large, noise at 1%; four variants agree) the right merge is first
of 132 in all three seeds, 26 to 60 above all but two variants of itself.
From there the present rules go greedily to the formula in 4 steps and 600
fits: −22, 135, 185, 243, 262 in seed 1 (formula 261); 257 and 292 in
seeds 0 and 2 (formula 257, 285). Emulated under the square only, without
the turns between outer functions.

So no stored miss shows the beam to be too narrow. Where the score misled,
the fit did, and a population whose children inherit their parents'
parameters is misled alike.

**From PySR** the engine does not carry over: millions of cheap evaluations
of blind mutations (my estimate). At 2,300 fits every child must be a
directed proposal, which the rules and the hole give. Islands, tournaments
and age layers need more parents than the ten to thirty a search can expand.
What carries over: a mutation that simplifies, a way back, and
recombination.

## 2. Proposals

**A. A second start for the short fit of a candidate with a hole,** the
better of the two kept: 8 lines in `_quick`. Cost: at most twice the short
fits (2,300 to about 4,300 at the median); less if used only where the
parent's fitted relative noise is above a few percent. Any search needs it.

**B. The reverse move `open`, with `drop inner`.** The individual stays a
model with holes: a hole lets one fit score a family of formulas. For a
model without holes, each factor becomes a hole of its inputs, and each term
gets a hole as a new factor. One fit each, kept only above the model, as
`add hole`. The evidence then says which part of a formula it doubts before
any replacement is tried. Measured, both seeds:

- bonus.14: `log(x5)` → `H(x5)` lifts 657.5 to 880.9 (401 to 628), and
  `resolve` gives the formula at 890.5 (638.0), against 892.9 (641.6), in 67
  fits. `H(log(x5))` scores 8 higher still (a miss of the score, as in
  NOTES.md). Opening a right factor costs about 10.
- i.16.6: `(x1 + x2)` → `(x1 + x2)·H(x1, x2)` lifts 320 to 354; `merge` and
  `resolve` reach 366.2 and 368.4 (formula 366.1, 367.2) in 138 fits. The
  additive hole of `add hole` gains 10 and ends there.

`drop inner` puts one part of a sum or product inside a factor in its place.
About 25 lines in `moves`; `add hole` goes, as the case of the term 1.
Expected cost: 10 to 30 fits per model without a hole and 70 to 140 per
opening followed, 5 to 10% of a search.

**C. Recombination within a step.** Where the best children of a parent
change different terms, the child with both changes gets one full fit. In
i.29.16, step 2 has `x1² + x2²` for one hole (185) and `x1·H(x2)` for the
other (176); their composite is what step 3 finds after 116 more short fits.
About 12 lines in `search`. Expected, not measured.

## 3. Cheapest experiments

- A: the patched `_quick` on i.29.16, three seeds (does the full search
  follow the path?), then the 41 check runs for losses and fits.
- B: on the 26 misses, then the check runs.
- C: no new fits: in logged candidates of check runs with 4 or 5 inputs,
  count the steps where two improving children change different terms.

## 4. Unsure

- Whether A changes rankings for the worse elsewhere (NOTES.md: a sine that
  has to pass through high noise).
- How often the optimum with misfit as noise decides steps in other runs
  (the "wrong merge" of bonus.7?).
- `open` gains only where the wrong part costs evidence.
- Real blind steps may exist with more inputs. I found none to test a
  population on.
