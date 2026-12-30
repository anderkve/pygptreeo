# Benchmarks of StreamGP

The scripts behind [`docs/benchmarks.md`](../docs/benchmarks.md). They
compare `StreamGP` with the tree of pygptreeo, so they need the `pygptreeo`
package and the test functions in the repository's `examples/`.

    python bench.py SUITE METHOD[,METHOD...]       # runs a suite, stores the runs in results/runs/
    python report.py SUITE --methods tree,stream   # tables of the stored runs
    python emulate.py SUITE METHOD[,METHOD...]     # the emulator test of section 3
    python figures.py                              # the figures of docs/figures/
    python several_outputs.py                      # several outputs of one learner, section 5
    python memory_limit.py                         # the points to drop at the memory limit, section 6
    python variants.py off                         # parts switched off and alternatives, section 7
    python spread.py starts                        # an input whose spread grows, section 7
    python curves.py                               # curves as outputs, section 8
    python periodic.py                             # a periodic input as a point on a circle, section 7
    python left_regions.py                         # regions the stream has left, section 9
    python steps.py                                # steps of the predictions along a path, section 11
    python away.py                                 # sigma away from the points of the stream, section 12

* `bench.py` passes the points of a stream to a learner, which predicts each
  point before it learns it, and stores every prediction. A suite is a set of
  targets and streams:
  * `dev`, `scan_dev`, `dev_many`, `dev_moving`: the development targets;
  * `test`, `scan_test`, `test_noise`, `test_dim`, `test_many`, `test_long`:
    the held-out targets;
  * `fresh`, `scan_fresh`: a second set of held-out targets
    (`fresh_targets.py`);
  * `long`, `long_many`, `long_nested`: streams of 100 000 points;
  * `time`, `time_dim`: the runs for the time per point (`--jobs 1`);
  * `physics_dev`, `physics_test`, `physics_corrected`, `physics_long`: the
    physics targets, for the problem-specific priors of section 10.

  The methods are `stream` (`StreamGP()`), `stream_no_network`,
  `stream_real_noise`, and configurations of the tree: `tree`, `neighbours`,
  `oblique`, `oblique_neighbours`, `hybrid`, `hybrid_neighbours` and
  `hybrid_at_once`. `prior_KIND` is `StreamGP` with the prior of the
  target in `priors/KIND/`, and `prior_KIND+coordinates`, `+baseline`,
  `+swapped` and `+alone` are parts and misuses of it (see `make` in
  `bench.py`).
* `priors/` holds the problem-specific priors of section 10: `by_hand` for
  the four development targets, and `described` and `from_code`, which AI
  agents wrote from the descriptions in `priors/descriptions.py` and from
  the source code of the targets. Each prior is a module with a
  `coordinates` function and, where it has them, a `baseline` function and
  `settings` for other arguments of `StreamGP`.
* `report.py` takes `--by_target` for the late error per target, and
  `--chosen` for a prior that is used only where it is better than the
  default learner over points 500 to 1000.
* `emulate.py` takes `--audit 0.02` for the share of points that are evaluated
  as a check, and `--relative` for a tolerance relative to the value.
* `figures.py` draws the figures from `figure_data.npz`, which
  `python figures.py collect` makes from the stored runs.
* `variants.py` runs `StreamGP` with a part switched off or replaced, and
  stores each run like a run of `bench.py`. `spread.py` has four tests:
  `starts`, `growth`, `moving` and `sweeps`. The top of each file lists the
  calls behind the tables.
* `away.py` has three tests, `edge`, `gap` and `scanner`, and takes the
  variants of `variants.py` as learners.
* The scanner streams `'de'` and `'nested'` are in
  `examples/target_functions.py` of the repository.
