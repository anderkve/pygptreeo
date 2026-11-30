# Phase 1 memo: `sampling`

Scripts and logs: `search_study/sampling/`. "Measured" means there or in a
stored result.

## 1. Diagnosis

**A chain that accepts by the evidence would be the present search, made
slower.** On one logged search (i.29.16, seed 1: 26 refinements,
5,670 short fits): 2.2% of the candidates beat the model they came
from, and the weights `exp(score)` over the candidates of one model are worth
1.0 to 3.7 candidates. On 100 points the evidence is so sharp that sampling by
it is taking the maximum. At a temperature of 10, the size of the smaller real
misses, the choice spreads over 30 to 200 candidates in 18 of the 26
refinements: a random walk. A chain of 2,300 fits would make about 50 moves,
none of them chosen as the best.

**Restarts buy little.** Measured on two stored passes that differ only in the
last digits of their fits (`baseline_default_3c2a415`, `baseline_default`): 9
of 180 searches differ by more than 1 in score, the better of the two removes 2
of 23 misses, and 124 or 125 of 141 are right either way. The misses are
systematic.

**The misses have three causes** (`search_misses.txt`).

- *Notation*, 6 runs (I.40.1, isothermal): the same function, 3.0 apart.
- *A choice that is never looked at again.* All rules but the drops and "add
  hole" refine. bonus.14 (232 and 241 below its formula) has `log(x5)` for
  `1 − 1.5/(1 + 0.5·x5)`. Measured on the stored result of seed 0: with each of
  its 8 factors made a hole again in turn, 7 lower the score (by 5 to 120) and
  `log(x5)` raises it by 223. `resolve` on that hole gives the function of the
  formula, at 890.7 (formula: 892.9). The sweep took 116 fits, the search
  5,334.
- *i.29.16 is not a step without gain.* Measured under the root:
  `H(x3 − x4, x1, x2)` with its coefficient held at −1 scores −21.8, 16.4 and
  22.1 in seeds 1, 0 and 2, against −48.0, −42.2 and −10.5 for the hole of four
  inputs, with relative noise of 1%. The −48.4 of NOTES.md is a fit that leaves
  −1 for 3.05 and takes the misfit as noise of 23%. In the search both short
  fits of this merge under the root end that way (−46.4 and −47.5, 8th of 132
  structures). Without a function the same merge is the best candidate of
  step 1, by 60. But `moves` offers the functions only to a model with no
  symbolic node at all (line 753, `n_nodes() == 0`), in effect to the first
  hole, so what is learnt without a function never reaches the root. From
  `sqrt(H(x3 − x4, x1, x2))` a greedy probe with the search's candidates, one
  model a step, reaches the formula in 4 steps and 576 fits, at 261.9
  (formula: 260.9; seed 1).

## 2. Proposals

**A. Exchange between the functions around the expression.** A merge or a
dropped input is a statement about the target, whatever `g`. Offer the
functions to every model of holes only, merged inputs included, with its
rounded coefficients held; the evidence under each `g` decides. In
`gpholes.py` this is the condition of line 753. Cost: 5 short fits and up to
15 full fits for each such model that is refined.

**B. Re-open: the reverse of the refining rules, as a sweep.** For the best
models, at a stall and at the end: each factor in turn becomes a hole of its
input (the reverse of "factor" and `resolve`), and each term gets a hole as a
factor (the reverse of "drop factor"). One full fit each. A hole model that
scores above the formula marks the part that is wrong, on the scale of every
other score; a search over whole expressions has nothing like it. The rules
then refine it. Cost: about 15 fits a factor, 100 to 300 a sweep. Expected,
untested: "power" can go, since `resolve` has the powers of a sine.

**C. Randomness only as a seeded perturbation.** Where A and B gain nothing
and a hole is left: re-open two or three parts drawn at random (the `rng` of
`search`, so results stay reproducible), refine, keep what scores higher. A
round costs 600 to 1,200 fits. I have no evidence that it is needed.

Not proposed: MCMC, annealing, sequential Monte Carlo on growing subsets of the
data. The sharpness above leaves nothing to sample, and fewer points make a
large hole worse (expected, not measured).

## 3. Cheapest experiments

- A: the changed condition in a copy, on i.29.16 in three seeds; then the 41
  check runs, for losses and fits. bonus.7 is the case to watch: without the
  square the evidence prefers a wrong merge there.
- B: the sweep at the end of `search`, on the 26 runs of `search_misses.txt`;
  then the check runs. I expect bonus.14 in both seeds, perhaps i.16.6,
  i.39.11 and bonus.4.

## 4. Unsure

- A is a probe from the model it would hand over, in one seed. Seeds 0 and 2
  have only that model's score; the search with the change has not been run.
- The cause behind A is a fit with two optima, the misfit taken as noise.
  Better starts for the noise may be the more basic fix; NOTES.md reports that
  holding the noise broke I.37.4.
- B is measured on one result; models under a function are untried.
