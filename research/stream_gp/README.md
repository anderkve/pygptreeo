# Benchmarks of StreamGP

The scripts behind section 12 of [`docs/benchmarks.md`](../../docs/benchmarks.md).

    python bench.py SUITE METHOD[,METHOD...]       # runs, stored in results/runs/
    python report.py SUITE --methods tree,stream   # tables of the stored runs
    python emulate.py SUITE METHOD[,METHOD...]     # the emulator test of section 12.3 (--relative: tolerance relative to the value)
    python figures.py                              # the figures of docs/figures/

* `bench.py` streams the points of a target into a learner, which predicts each
  point before it gets it, and stores every prediction. Its suites are the
  sets of targets and streams of section 12: `dev` and `scan_dev` (the
  development targets), `test`, `test_noise`, `test_dim`, `test_long` and
  `scan_test` (the held-out targets), `fresh` and `scan_fresh`. The methods are
  `stream` (`StreamGP()`), `stream_no_network`, `stream_real_noise`, and
  configurations of the tree: `tree`, `neighbours`, `oblique`,
  `oblique_neighbours`, `hybrid`, `hybrid_neighbours` and `hybrid_at_once`.
  `test_many` has three more held-out targets with 20 and 40 inputs, `long`,
  `long_many` and `long_nested` have streams of 100 000 points, and
  `time` and `time_dim` are the runs for the time per point (`--jobs 1`).
* `figures.py` draws the figures from `figure_data.npz`, which
  `python figures.py collect` condenses from the stored runs.
* `fresh_targets.py` has the twelve test functions that were set aside.
* The streams of scanners are `'de'` and `'nested'` of
  `examples/target_functions.py`.

The prototype of the learner, with the leaves of section 12.7, is in the
history of the repository up to commit `041a8a5`
(`prototypes/stream_gp/`).
