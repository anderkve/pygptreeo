# Search study: is the greedy search the right algorithm?

## The question

The prototype in `/home/user/pygptreeo/prototypes/gp_holes` does symbolic
regression with Gaussian-process "holes". Its search is greedy: a small beam,
refined step by step by rewrite rules. The owner of the project asks whether
this is the right type of search, and how to make it more robust on harder
problems and/or more efficient: non-greedy in some way, an evolutionary
algorithm combined with the evidence, annealing, or something else.

Four agents work on this independently, each from a different starting point
(yours is in your prompt; it is a starting point, not a fence). The process:

1. Phase 1: explore alone and write a memo.
2. Phase 2: read the other three memos, comment on them.
3. Phase 3: work alone again, with small experiments if useful, and write
   your final suggestions.

The coordinator then weighs the four reports and reports to the owner.

## What the method is (read the sources, this is only a map)

- Model: `y = g(sum_i a_i(x) * H_i(u_i(x)) + sum_k w_k * b_k(x) + c)`. `H_i` are
  holes (GPs) with symbolic factors `a_i` and symbolic inputs `u_i`; `b_k` are
  symbolic terms with Gaussian weights; `g` an optional function around the
  expression. The whole model is one GP, so its evidence is exact. A fit is one
  joint L-BFGS maximisation of the evidence over all parameters.
- Score: log evidence minus costs (3 per function, term and hole; a cost per
  fitted parameter from the curvature of the evidence).
- Search (`gpholes.search`): starts from one hole of all inputs. Each step
  refines the 4 best models and the best model under each function `g`.
  Rewrite rules (`moves`, `inside`, `resolve`) give candidates. Each candidate
  gets a short fit (20 iterations); the 12 best of these, 3 per function `g`
  and the candidates of `resolve` get a full fit. It stops when nothing has
  improved for 3 steps. At the end the near-best models are tried with their
  parameters at other simple values.
- `resolve` scores a candidate for a hole of one input in closed form (a
  rank-one change of the covariance), without a fit.
- Cost: on 100 points a search takes 2,300 fits and 18 s at the median on 4
  cores, up to 12,000 fits and several minutes; 3 steps at the median, 13 at
  most. A full fit of a model takes roughly 10 to 100 ms. Results are
  deterministic for given data and seed.

## Where to look

- `README.md`: "Rewrite rules", "Score", "One rule for a hole of one input",
  "A fourth sample, with the search held fixed".
- `NOTES.md`: "Where the prototype stands"; "The fourth sample: what came of
  it" (a miss traced step by step); "Questions to discuss" (the search);
  "Limitations"; "Ideas"; and the notes on the literature from line 640 on
  ("From the literature, in the order to try").
- `gpholes.py`: `search` (line 1576), `moves` (746), `inside` (914),
  `families` and `resolve` (976, 1048), `_quick` and `_full` (1517, 1538),
  `Model.fit` (573), `Model.cost` (542), `roundings` (1471).
- `truth.py`: the right formula of each target as a model the rules can write.
- `results/baseline_default.txt` and `.json`: 180 searches. Each run has the
  result, its score, its alternatives, and the score of the right formula.
  `results/baseline_srsd4_default.*`: 45 more, on a held-out sample.
- `search_misses.txt` in this folder: the 26 runs where the right formula
  scores more than 1 above what the search returned. The clearest:
  SRSD i.29.16, `sqrt(x1^2 + x2^2 + 2*x1*x2*cos(x3 - x4))`, where the formula
  scores 120 to 160 higher. Under the square root, merging the two angles
  gains nothing in the score (-48 before and after), and the model two steps
  further scores 166: a hole of three inputs on 100 points does not hold the
  squared targets, so the right first step is invisible. PySR finds this
  formula in 2 of 3 runs (60 s, scaled inputs).
- For comparison, PySR is an evolutionary search over whole expressions
  (populations, mutation and crossover, tournament selection, a front of the
  best expression at each complexity), with no holes and no evidence.

## What a suggestion has to respect

- The evidence stays the score, and holes stay: they are what the method is.
- A typical search on 100 points should stay within a minute or two on 4
  cores. Harder problems may take longer if the cost grows gracefully.
- The code is to stay simple. A suggestion that replaces or simplifies part
  of the search is worth more than one that adds a layer on top of it.
- Results should stay reproducible for given data and seed.

## Rules for working

- Do not edit or add files in the repository, and do not commit. For any
  experiment, copy the folder to your own scratch directory (given in your
  prompt) and work there. A search is started as in `run_baseline.run` or
  `run_held_out.py`; `run_baseline.problems('srsd4')` and the other sets give
  the data.
- The machine has 4 cores, shared with the other agents and the
  coordinator's own runs. Use `workers=2`, and keep experiments in phase 1 to
  a few minutes in total. Results do not depend on the number of cores, but
  timings do, so do not report timings as measurements.
- In web searches use generic terms only: no names of the project, its
  owner or its files.
- Say what you measured and what you only expect. A claim about how the
  current search behaves should come from the code or from a stored result.
- Write plainly, for a physicist who knows the method well and is not a
  specialist in search algorithms.
