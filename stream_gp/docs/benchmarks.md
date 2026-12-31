# Benchmarks of StreamGP

`StreamGP()` with its default settings against the tree of pygptreeo
(`GPTree`), which is in the same repository. The scripts are in `research/`,
and the test functions in the repository's `examples/`. "The tree's
benchmarks" are `docs/benchmarks.md` of the repository.

* Every point is predicted before the learner gets it. A stream has 5000
  points and one seed unless stated. **Late** means the last quarter of a
  stream.
* Errors and the **CRPS** (a score for a prediction together with its sigma)
  are relative to `GPTree()` with its default settings, as geometric means
  over the runs. Lower is better.
* **Coverage** is the fraction of the late errors within one sigma, and
  **within 2 sigma** the fraction within two (0.68 and 0.95 for normally
  distributed errors).
* The tables and figures of sections 1 to 10 were made before the outermost
  neighbours of a prediction faded out (`design.md`). Section 11 has what
  that changes: the errors by about 1%, the coverage by less than 0.01, and
  a point takes about 0.25 ms longer.
* Sections 1 to 11 were made before the outside of a point's neighbours
  was set by the last new points (section 12). That changes sigma only: the
  share of the late errors within two sigma by less than 0.01, and the CRPS
  by 1 to 2%.
* There are three sets of targets. The settings of `StreamGP` were chosen on
  nine **development** targets: `gaussian_peaks`, `rotated_rosenbrock`,
  `step_ridge` (6D), `chirp` (4D), `eggholder` (3D), `relic_density`,
  `resonance_xsec`, `branching_ratio` and `oscillation_probability`. The
  tables are for 14 **held-out** targets (`ackley`, `griewank`, `levy` (6D),
  `michalewicz` (5D), `rastrigin`, `himmelblau` (4D), `active_peaks` (10D)
  and the other seven of `examples/target_functions_physics.py`) and for 12
  **fresh** targets, a second held-out set of standard test functions
  (`research/fresh_targets.py`: borehole, piston, OTL circuit, wing
  weight, robot arm, Hartmann, Friedman, Shekel, Schwefel, Styblinski-Tang,
  Gramacy-Lee and Dette-Pepelyshev, with 2 to 10 inputs).
* "Neighbours" is `predict_from='neighbours'`, "oblique leaves"
  `Default_GPR(oblique=True)`, and `'net'` the hybrid, trained at once when a
  refit is due unless `steps_per_update=1` is given.

**In figures.** `research/figures.py` draws these from the runs
behind the tables: the 223 streams of 5000 points of sections 1, 2 and 4
with the first seed, 130 of them from scanners.

![Overview of the errors](figures/stream_gp_overview.png)

From the left: the late error of every run, the error of `StreamGP` relative
to that of `GPTree()` along the stream, and the share of the runs with an
error below 1% and below 0.1% of the range of the target. Before 100 points
the tree with its default settings has no fit yet.

![Learning curves](figures/stream_gp_learning_curves.png)

Twelve of the runs, with the hybrid as a third learner.

![Accuracy and calibration along the stream](figures/stream_gp_metrics.png)

The share of the predictions with an error below 1% of the range, within two
sigma and within one sigma, for four of the runs.

## 1. Uniform, random-walk and sweeping streams

The 14 held-out targets on the three kinds of stream (42 runs):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 | 0.90 | 1.7% |
| oblique leaves, neighbours | 0.72 | 0.65 | 0.80 | 0.87 | 0.71 | 0.90 | 1.5% |
| `'net'`, `steps_per_update=1`, neighbours | 0.66 | 0.63 | 1.12 | 1.02 | 0.70 | 0.88 | 2.4% |
| `'net'`, neighbours | 0.56 | 0.60 | 1.05 | 0.84 | 0.71 | 0.89 | 2.6% |
| `StreamGP()` | **0.22** | **0.14** | **0.68** | **0.47** | 0.78 | 0.96 | 0.2% |
| `StreamGP(network=False)` | 0.47 | 0.33 | 0.72 | 0.85 | 0.77 | 0.96 | **0.1%** |

The means contain a few very large gains: the median late error of `StreamGP`
is 0.47 of that of `GPTree()`, with a lower error in 41 of the 42 runs.
Against the best of the four tree configurations of each run the median is
0.75, with a lower error in 35 runs, and at 100 to 1000 points 0.99 (23
runs). Its largest losses to the best tree configuration are factors of 1.14
(`signal_yield_mc`, random walk) and 1.07. Over three seeds (126 runs) the
late error is 0.21 and the CRPS 0.14, with a lower late error than
`GPTree()` in 123 runs.

By kind of stream, `StreamGP` relative to `GPTree()`:

| stream | late error | CRPS | error on uniform test points | coverage | coverage on the test points |
|---|---:|---:|---:|---:|---:|
| uniform | 0.28 | 0.20 | 0.26 | 0.77 | 0.80 |
| random walk | 0.14 | 0.08 | 1.10 | 0.78 | 0.76 |
| sweeping | 0.28 | 0.17 | 0.36 | 0.78 | 0.71 |

After a random walk the learner is no better than the tree away from the
stream.

The 12 fresh targets on the same streams (36 runs):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.68 | 0.89 | 2.3% |
| oblique leaves, neighbours | 0.66 | 0.72 | 0.92 | 0.82 | 0.68 | 0.90 | 1.7% |
| `'net'`, neighbours | 0.51 | 0.88 | 1.00 | 0.66 | 0.68 | 0.87 | 4.2% |
| `StreamGP()` | **0.06** | **0.04** | **0.65** | **0.17** | 0.75 | 0.95 | **0.1%** |

Its late error is below that of `GPTree()` in all 36 runs and below that of
the best of the three tree configurations in 34, with a median of 0.07 of
it. The two losses are a factor of 1.4 (`shekel`, sweeping) and 1%.

## 2. Streams of a scanner

The points in the order a scanner evaluates them while it minimises an
energy, as in a parameter scan: `'de'` (differential evolution, all trial
points; a population that has converged is replaced by a new random one),
`'nested'` (nested sampling, all points proposed from an ellipsoid around the
live points) and the random walk. The energy is the target itself, or
("measured") half the squared distance of the target from its value at a
hidden point, in units of 3% of its range: the scan then settles on a contour
of the target, as for an observable that enters a likelihood. The spread of a
differential evolution or nested sampling stream falls by a factor of up to
a few hundred over the 5000 points.

`StreamGP` relative to `GPTree()`, and the coverage of `GPTree()`:

| targets | stream | runs | late error | CRPS | coverage | within 2 sigma | beyond 5 sigma | tree: coverage | tree: within 2 sigma | tree: beyond 5 sigma |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| held-out | de | 14 | 0.07 | 0.06 | 0.78 | 0.95 | 0.1% | 0.71 | 0.91 | 1.0% |
| | nested | 14 | 0.01 | 0.01 | 0.76 | 0.96 | 0.1% | 0.70 | 0.91 | 1.4% |
| | de, measured | 14 | 0.15 | 0.11 | 0.77 | 0.95 | 0.2% | 0.70 | 0.89 | 1.9% |
| | nested, measured | 14 | 0.18 | 0.12 | 0.77 | 0.95 | 0.2% | 0.69 | 0.89 | 1.9% |
| | random walk, measured | 14 | 0.23 | 0.18 | 0.78 | 0.95 | 0.1% | 0.72 | 0.91 | 1.9% |
| | all | 70 | 0.09 | 0.07 | 0.77 | 0.95 | 0.1% | 0.70 | 0.90 | 1.6% |
| fresh | de | 12 | 0.02 | 0.01 | 0.73 | 0.95 | 0.1% | 0.67 | 0.90 | 1.6% |
| | nested | 12 | 0.02 | 0.01 | 0.74 | 0.96 | 0.1% | 0.66 | 0.88 | 3.5% |
| | de, measured | 12 | 0.02 | 0.01 | 0.75 | 0.95 | 0.2% | 0.67 | 0.89 | 1.3% |
| | nested, measured | 12 | 0.04 | 0.02 | 0.76 | 0.95 | 0.1% | 0.66 | 0.88 | 1.7% |
| | random walk, measured | 12 | 0.08 | 0.07 | 0.74 | 0.95 | 0.2% | 0.67 | 0.89 | 2.7% |
| | all | 60 | 0.03 | 0.02 | 0.74 | 0.95 | 0.1% | 0.67 | 0.89 | 2.2% |

The late error of `StreamGP` is below that of `GPTree()` in 69 of the 70
held-out runs and in all 60 fresh ones. On uniform test points after the
stream its error is 0.32 and 0.09 of that of the tree.

Against the stronger configurations of the tree, on the held-out targets
with three of the five streams (de, nested measured and random walk
measured, 42 runs):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 0.90 | 1.6% |
| oblique leaves, neighbours | 0.75 | 0.72 | 0.87 | 0.91 | 0.71 | 0.90 | 1.8% |
| `'net'`, neighbours | 0.60 | 0.64 | 1.01 | 0.66 | 0.70 | 0.89 | 2.0% |
| `StreamGP()` | **0.14** | **0.11** | **0.70** | **0.37** | 0.78 | 0.95 | **0.1%** |

The late error of `StreamGP` is below that of the best of the three tree
configurations in 35 of these runs, with a median of 0.72 of it and largest
losses of factors of 1.4 (`loop_decay_width` on the random walk) and 1.2.

## 3. Emulator use

A point of the stream is evaluated, and given to the learner, only if the
predicted sigma is above a tolerance of 1% of the range of the target along
the stream; otherwise the prediction is used in its place. The first 50
points are always evaluated. The 130 runs of section 2, counted after the
first quarter of each stream:

| | not evaluated | of these, error above 2 tolerances | above 5 tolerances | worst run, above 2 tolerances | RMS error of these, in tolerances |
|---|---:|---:|---:|---:|---:|
| `GPTree()` | 59.0% | 12.1% | 5.8% | 100% | 8.3 |
| `StreamGP()` | 66.3% | 0.35% | 0.04% | 7.1% | 0.44 |
| `GPTree()`, 2% audited | 57.0% | 3.1% | 0.80% | 55% | 1.41 |
| `StreamGP()`, 2% audited | 65.3% | 0.25% | 0.03% | 5.3% | 0.38 |

"Audited" means that a random 2% of the points with a sigma below the
tolerance are evaluated all the same. Without audits a learner gets no
feedback once it stops evaluating: in the worst run of `StreamGP`
(`neutralino_mass` under differential evolution) 261 of its 3700
unevaluated points were above 2 tolerances. Without audits, no unevaluated
point of `StreamGP` was above 2 tolerances in 70 of the 130 runs, and more
than 5% were in four runs (56 runs for the tree). The worst run in the table
is the worst of those with at least 20 unevaluated points.

![Emulator use along the stream](figures/stream_gp_emulator.png)

The same test with the 2% of audits along the stream: the share of the points
that are not evaluated, the share of these that are wrong by more than 2
tolerances, and the evaluations skipped in two of the scans.

**Long runs.** On the first 12 streams of 100 000 points of section 4, with
a tolerance relative to the value: a point is evaluated if the predicted sigma
is above 1% of the predicted value, and the error of a prediction that is used
is its relative error. Counted after the first quarter of each stream:

| | not evaluated | of these, relative error above 2% | above 5% | worst run, above 2% | RMS relative error of these, in % |
|---|---:|---:|---:|---:|---:|
| `GPTree()` | 54.2% | 2.6% | 0.56% | 31% | 1.70 |
| `StreamGP()` | 97.7% | 0.21% | 0.01% | 1.1% | 0.38 |
| `GPTree()`, 2% audited | 53.1% | 2.3% | 0.45% | 30% | 1.52 |
| `StreamGP()`, 2% audited | 96.1% | 0.18% | 0.01% | 1.0% | 0.28 |

With the audits `StreamGP` evaluated 7500 of the 100 000 points of a stream
on average, and the tree 50 200. In six of the runs `StreamGP` evaluated
fewer than 3000 points, of which 2000 are the audits. Without audits it
evaluated 350 to 770 points in these six runs.

![Emulator use along streams of 100 000 points](figures/stream_gp_long_emulator.png)

**The share of audits.** `StreamGP()` with an audit for 0.5% of the points
with a sigma below the tolerance, in place of 2% (`emulate.py --audit
0.005`):

| | not evaluated | of these, error above 2 tolerances | above 5 tolerances | worst run, above 2 tolerances | RMS error of these, in tolerances |
|---|---:|---:|---:|---:|---:|
| the 130 runs, 0.5% audited | 66.1% | 0.39% | 0.04% | 9.2% | 0.43 |
| the 12 long runs, 0.5% audited | 97.2% | 0.18% | 0.01% | 0.9% | 0.31 |

* On the long runs the share of wrong predictions is that with 2%, and the
  learner evaluates 6500 of the 100 000 points of a stream on average, in
  place of 7500. In the six runs in which it evaluates the fewest points
  these are 1000 in place of 2460, of which about 500 and 2000 are audits.
* On short streams fewer audits cost a little. With the 45 development runs
  of the same kind added to the 130, 0.41% of the predictions that are used
  are above 2 tolerances with 0.5% audited, and 0.24% with 2%. On the 45
  alone these are 0.46% and 0.22%, with 0.43% without audits and 0.27% with
  5%.
* **A share that changes along the stream** was not clearly better than a
  fixed share with as many audits. Four rules on the 175 runs, all with
  audits that pass only stored (next point): a fixed 0.5% leaves 0.36% of
  the predictions that are used above 2 tolerances, with 12 audits per run
  after the first quarter, and a fixed 2% leaves 0.27% with 48. A share that
  starts at 10%, is multiplied by four after an audit whose prediction was
  off by more than the tolerance and halved after one that was within it,
  down to 0.5%, leaves 0.28% with 13 audits. A share of a tenth of the share
  of the last points that were evaluated for their sigma, 0.5% at least,
  leaves 0.29% with 29 audits. A few runs hold a large part of the wrong
  predictions: with other draws of the 175 runs each of these numbers moves
  by 0.04 to 0.09, and without the run that has the most they are 0.28%,
  0.25%, 0.25% and 0.25%. On the 12 long runs the share that starts at 10%
  ends at its 0.5%, with the same numbers as the fixed 0.5%.
* An audit whose prediction was within the tolerance can be added with
  `train=False` (section 9). On the 130 runs that changes little: with 2%
  audited 65.2% are not evaluated, and 0.26% of these are above 2
  tolerances.

## 4. Noise, number of inputs and long streams

With noise of 20% of the standard deviation of the target, declared to the
learner, on uniform streams of 13 held-out targets. Errors are against the
noise-free target, and so are the coverages:

| | late error | CRPS | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 0.83 | 0.96 | 0.4% |
| oblique leaves, neighbours | 0.92 | 0.98 | 0.84 | 0.96 | 0.3% |
| `'net'`, neighbours | 0.71 | 0.85 | 0.86 | 0.97 | 0.4% |
| `StreamGP()` | **0.71** | 0.82 | 0.90 | 0.98 | 0.0% |
| `StreamGP(noise_is_real=True)` | **0.71** | **0.65** | 0.82 | 0.96 | 0.5% |

Late error in % of the range of the target against the number of inputs, for
`GPTree()` / `'net'` with neighbours / `StreamGP()`, on uniform streams
(`step_ridge` with 6 inputs was a development target):

| target | 5 inputs | 10 inputs | 20 inputs | 40 inputs |
|---|---:|---:|---:|---:|
| active_peaks | 1.14 / 0.03 / **< 0.01** | 4.51 / 0.24 / **0.09** | 12.95 / 0.84 / **0.08** | 12.97 / 1.17 / **0.25** |
| levy | 9.80 / 6.93 / **4.87** | 13.09 / **9.73** / 10.84 | 15.34 / **11.32** / 11.72 | 15.37 / **11.55** / 13.00 |
| ackley | 6.31 / 5.40 / **4.92** | 8.92 / **6.18** / 6.65 | 13.86 / **6.69** / 7.66 | 15.76 / **8.09** / 9.82 |
| step_ridge | 3.72 / **1.38** / 1.43 | 7.00 / 1.73 / **0.85** | 11.91 / **1.93** / 2.01 | 15.20 / **4.58** / 6.45 |
| michalewicz | | | **17.13** / 19.24 / 17.18 | **14.31** / 16.13 / 15.39 |
| griewank | | | 11.41 / **0.56** / 0.66 | 14.71 / **1.55** / 4.71 |
| rastrigin | | | 15.08 / **11.77** / 12.14 | 15.08 / **12.32** / 13.45 |

With 20 and 40 inputs `StreamGP` is ahead of `GPTree()` in 12 of the 14 runs
and behind the hybrid in ten, by up to 41% in nine of them and by a factor
of 3.0 (`griewank`, 40 inputs).

**Long streams.** The errors of the long runs are given as relative errors,
`|prediction - value| / |value|`: the share of the predictions with a relative
error below 1% and below 0.1%.

After 40 000 points, over the last quarter of the stream, for `GPTree()` /
`'net'` with `steps_per_update=1` and neighbours / `StreamGP()`:

| target, stream | relative error below 1% | below 0.1% |
|---|---:|---:|
| eft_signal_strength, uniform | 96.6% / 100% / **100%** | 39.7% / 94.4% / **100%** |
| eft_signal_strength, random walk | 94.6% / 100% / **100%** | 34.8% / 85.8% / **100%** |
| dilepton_spectrum, uniform | 77.4% / 76.4% / **95.4%** | 58.4% / 49.4% / **83.2%** |
| dilepton_spectrum, random walk | 85.7% / 88.6% / **99.2%** | 67.9% / 56.5% / **95.2%** |
| active_peaks (10D), uniform | 9.8% / 87.7% / **99.9%** | 1.0% / 28.8% / **99.8%** |
| active_peaks (10D), random walk | 7.4% / 100% / **100%** | 0.6% / 83.1% / **100%** |
| ackley (6D), uniform | 16.7% / 19.1% / **98.4%** | 1.6% / 1.7% / **36.0%** |
| ackley (6D), random walk | 68.6% / 99.0% / **100%** | 9.7% / 69.6% / **99.3%** |

After 100 000 points, over the last quarter of the stream, with the median
relative error, for `GPTree()` / `StreamGP()`:

| target, stream | relative error below 1% | below 0.1% | median relative error |
|---|---:|---:|---:|
| eft_signal_strength, uniform | 98.6% / **100%** | 52.4% / **100%** | 9.3e-4 / **6.4e-7** |
| eft_signal_strength, random walk | 97.1% / **100%** | 43.9% / **100%** | 1.2e-3 / **5.5e-7** |
| eft_signal_strength, differential evolution | 92.4% / **100%** | 44.9% / **99.9%** | 1.4e-3 / **2.8e-10** |
| dilepton_spectrum, uniform | 84.6% / **97.4%** | 67.5% / **89.4%** | 2.0e-4 / **5.3e-6** |
| dilepton_spectrum, random walk | 94.8% / **99.9%** | 85.3% / **98.9%** | 1.1e-5 / **6.8e-8** |
| dilepton_spectrum, differential evolution | 93.6% / **98.9%** | 78.4% / **96.0%** | 3.8e-5 / **9.9e-8** |
| active_peaks (10D), uniform | 12.7% / **100%** | 1.3% / **99.9%** | 4.8e-2 / **9.9e-8** |
| active_peaks (10D), random walk | 8.3% / **100%** | 0.8% / **100%** | 7.0e-2 / **2.5e-8** |
| active_peaks (10D), differential evolution | 8.1% / **100%** | 0.7% / **100%** | 7.0e-2 / **1.2e-8** |
| ackley (6D), uniform | 19.5% / **99.9%** | 1.9% / **75.2%** | 2.7e-2 / **5.3e-4** |
| ackley (6D), random walk | 78.4% / **99.5%** | 13.9% / **98.0%** | 4.3e-3 / **8.3e-6** |
| ackley (6D), differential evolution | 66.3% / **99.1%** | 13.7% / **75.5%** | 5.1e-3 / **3.8e-4** |
| step_ridge (20D), uniform | 5.5% / **94.2%** | 0.6% / **17.0%** | 9.9e-2 / **3.1e-3** |
| step_ridge (20D), differential evolution | 3.1% / **71.0%** | 0.3% / **9.2%** | 1.9e-1 / **6.0e-3** |

* Over the whole of the first 12 streams, the start included, 96.9% of the
  predictions of `StreamGP` have a relative error below 1% and 88.6% one below
  0.1%, as means over the streams. For the tree these are 58.2% and 28.6%.
* `dilepton_spectrum` passes through zero, and the differential evolution on
  `ackley` settles at its minimum, where the value falls to 0.004: a relative
  error is large there for any prediction.
* Of the late errors of `StreamGP` on the first 12 streams 95 to 96% are
  within 2 sigma (85 to 94% for the tree) and at most 0.12% beyond 5 sigma
  (0.06 to 3.8%), except for `active_peaks` and `ackley` on the uniform
  streams with 0.5% and 0.4%.
* With 20 inputs 95% of the late errors of `StreamGP` are within 2 sigma,
  but 1.0 and 1.3% beyond 5 sigma, against 0.03 and 0.4% for the tree: this
  target has a jump across a plane, and the sigma of `StreamGP` is too small
  for the errors at the jump.
* A nested sampling of `eft_signal_strength` that is not stopped converges
  to a point: over the second half of its 100 000 points the inputs spread
  over 2e-6 of the box. Both learners stayed finite, with all relative errors
  there below 0.1%. Their median was 6e-13 for `StreamGP`, with 98% of the
  errors within 2 sigma, and 2e-8 for the tree, with 93%.

The same shares along the first 12 streams, in batches of 1000 points:

![Relative error below 1% along streams of 100 000 points](figures/stream_gp_long_1pct.png)

![Relative error below 0.1% along streams of 100 000 points](figures/stream_gp_long_01pct.png)

## 5. Several outputs

Four held-out targets with the same four inputs as the outputs of one
learner (`dilepton_spectrum`, `jet_spectrum`, `loop_decay_width` and
`neutralino_mass`), on a uniform stream and on two scans whose energy is the
sum of the "measured" energies of the four (section 2), with the measured
values of all four taken at one true point. Late error relative to
`GPTree(n_outputs=4)`, as the geometric mean over the outputs, and the time
per point for an update and a prediction, with one run at a time
(`research/several_outputs.py`):

| | uniform | de | nested | within 2 sigma | ms per point |
|---|---:|---:|---:|---:|---:|
| `GPTree(n_outputs=4)` (`'independent'`) | 1.00 | 1.00 | 1.00 | 0.84 to 0.97 | 4.6 to 6.8 |
| `GPTree(n_outputs=4, output_model='shared')` | 1.78 | 2.61 | 1.72 | 0.81 to 0.95 | 1.5 to 1.9 |
| four `StreamGP()` | 0.20 | < 0.01 | < 0.01 | 0.94 to 0.96 | 10.8 to 13.1 |
| `StreamGP(n_outputs=4)` | **0.14** | < 0.01 | 0.01 | 0.95 to 0.96 | 6.8 to 8.3 |
| `StreamGP(n_outputs=4, network=False)` | 0.84 | 0.02 | 0.21 | 0.95 | 0.9 |

The outputs of one `StreamGP` share the kernels. This is as accurate here as
a learner per output, at two thirds of its time. Most of the time goes to
the networks, which are accurate on these targets and train at every point:
with a step per six points throughout the learner with four outputs takes
3.0 to 3.2 ms per point, and its errors are 0.24, < 0.01 and 0.02. Up to 32
outputs have a network each; with more outputs, 8 networks learn components
of the outputs (section 8).

## 6. Cost, memory and the memory limit

Milliseconds per point for an update + a prediction, one thread on an idle
machine, on uniform streams of 3000 points of `ackley`:

| inputs | `GPTree()` | `'net'`, `steps_per_update=1`, neighbours | `StreamGP()` | `StreamGP(network=False)` |
|---:|---:|---:|---:|---:|
| 6 | 0.91 + 0.17 | 9.0 + 1.3 | 1.19 + 0.87 | 0.57 + 0.47 |
| 10 | 1.89 + 0.19 | 9.8 + 1.3 | 1.21 + 0.94 | 0.62 + 0.54 |
| 20 | 4.06 + 0.19 | 11.9 + 1.4 | 1.27 + 0.98 | 0.65 + 0.57 |
| 40 | 14.9 + 0.18 | 22.2 + 1.6 | 1.55 + 1.37 | 0.83 + 0.81 |

Repeated runs differed by about 10%, and by 30% for the tree with 40 inputs.

![Time per point](figures/stream_gp_time.png)

* Over 100 000 points with 6 inputs the times were 1.09 + 0.20 ms for
  `GPTree()` and 1.77 + 1.09 ms for `StreamGP()`. On the points of a
  differential evolution scan (`relic_density`, 4 inputs, 100 000 points) they
  were 1.51 + 0.22 ms and 2.40 + 1.15 ms.
* An update of `StreamGP` costs more during the first 1000 points, which are
  used for training again: 1.9 to 2.3 ms. After them it costs 0.75 ms on the
  first of these streams, where the network takes a step for every third
  or fourth point, and 2.4 to 2.5 ms once the network is accurate and takes
  a step at every point: from about 60 000 points on the first stream, and
  from about 8000 on the second. Of the 0.75 ms, about 0.15 ms is the stored
  point that is predicted again for every 8 updates, for the growth of sigma
  with the age of the neighbours.
* A prediction of `StreamGP` took 0.75 to 0.9 ms over the first 1000 points,
  0.9 to 1.0 ms from there to 10 000 and 1.2 ms over the last 10 000 of
  100 000.
* Its slowest single call took 77 to 108 ms, when the cells of the neighbour
  search are made again. That of the tree took 210 to 220 ms, for the fit of
  a leaf.
* A search among 100 000 points with 6 inputs takes 0.07 ms when all points
  are in cells, and 0.9 ms when half of them were stored after the cells were
  made (0.19 and 2.5 ms with 20 inputs). Making the cells takes 76 ms (158
  ms). This is why the cells are made again when 2500 points are new.
* With 6 inputs `StreamGP` takes 0.31 kB per point at 5000 points and 24 MB
  after 100 000 points, and 26 MB in a saved file. `GPTree()` takes 2 kB per
  point: 215 MB after 100 000 points, and 186 MB in a saved file.

**The memory limit** (`research/memory_limit.py`). Streams of 8000 points
of four development targets (`relic_density`, `resonance_xsec`, and
`gaussian_peaks` and `step_ridge` with 6 inputs) with room for 2000 points,
for several rules to choose the tenth of the points that is dropped at the
limit. Late error relative to the learner without a limit, as the geometric
mean over the targets:

| the points that are dropped | de | nested, measured | random walk | uniform | all | error on uniform test points |
|---|---:|---:|---:|---:|---:|---:|
| the oldest | 1.50 | 1.15 | 1.51 | 1.27 | 1.35 | 2.06 |
| random | 1.20 | 1.19 | 1.39 | 1.31 | 1.27 | 1.39 |
| predicted most accurately on arrival | 2.90 | 0.74 | 0.97 | 0.76 | 1.12 | 0.85 |
| the same, of all but the newest quarter | 2.11 | 0.82 | 0.91 | 0.79 | **1.06** | 0.84 |
| half most accurate, half random (in use) | 1.56 | 0.93 | 1.25 | 1.02 | 1.17 | 1.00 |

The coverage (0.77 to 0.78, and 0.76 without a limit) and the time per point
did not change with a limit. The numbers depend on the seed of the learner:
for the rule in use the `de` column is 0.9 to 1.6 over three seeds, the
nested column 0.93 to 1.12 and the column for all streams 1.05 to 1.17.
Dropping only the points that were predicted most accurately is the best
rule on three kinds of stream and the worst on the differential evolution,
which is why half of the points that the rule in use drops are random
(`design.md`).

## 7. What each part adds, and alternatives

Late error relative to `StreamGP()` on three sets of development runs: 15
with 3 to 6 inputs on uniform, random-walk and sweeping streams, 45 on
scanner streams, and 12 with 20 and 40 inputs on uniform streams. Differences
of a few percent are within the noise of these comparisons. The variants are
in `research/variants.py`.

Parts of the learner switched off:

| switched off | 3 to 6 inputs | scanner streams | 20 and 40 inputs |
|---|---:|---:|---:|
| the factors on the length scales at the start | 0.99 | 1.02 | 0.99 |
| the common matrix `L` at 200 points | 1.01 | 0.99 | 1.00 |
| the training on stored points in the first 1000 | 1.04 | 1.03 | 1.00 |
| these three together | 1.01 | 1.05 | 0.99 |
| the limit on a step of the kernels | 1.00 | 1.00 | 1.00 |
| the Matern 3/2 kernel | 1.10 | 1.07 | 1.01 |
| the separate treatment of the third kernel in the training | 1.01 | 1.09 | 1.00 |
| the least share of a point for each kernel in the training | 1.06 | 1.05 | 1.00 |
| the scaling of each kernel's sigma at the neighbours | 1.00 | 1.00 | 1.00 |
| the growth of sigma outside the neighbours | 1.00 | 1.00 | 1.00 |
| the growth of sigma with the age of the neighbours | 1.00 | 1.00 | 1.00 |

* The three parts for the start matter early on. Without them the error over
  points 100 to 1000 is 1.34 and 1.24 times as high on the first two sets.
* The limit on a step makes no difference on these streams of 5000 points.
  Without it the matrices of the kernels diverged on streams of 100 000
  points with 20 inputs (`step_ridge`).
* The last three rows change sigma only. Without the scaling of each
  kernel's sigma, 0.36% of the late errors on the first two sets are beyond
  5 sigma, against 0.25%. Of the errors at uniform test points, 90.4% are
  within 2 sigma, and 89.7%, 88.4% and 88.0% without each of the three.
  Section 9 has the test for the growth with age.
* With many inputs the network does most of the work, and no single part of
  the kernels matters much.
* Without the separate treatment of the third kernel the error is 9% higher
  on the development scanner streams. On the 327 held-out and fresh runs of
  sections 1, 2 and 4 it is 1% higher, and 2 to 3% higher on the fresh
  targets.
* The least share of a point matters on one of the curve families of
  section 8, where a squared exponential kernel is added to the default
  ones. Without it the error is 1.7 times as high on `jet_spectrum`, and
  0.84 to 1.18 times on the others.

Alternatives:

| alternative | 3 to 6 inputs | scanner streams | 20 and 40 inputs |
|---|---:|---:|---:|
| learning rate of the kernels 0.01, in place of 0.03 | 1.03 | 1.13 | 1.00 |
| learning rate 0.02 | 1.01 | 1.06 | 1.00 |
| learning rate 0.05 | 1.04 | 1.03 | 1.00 |
| learning rate 0.08 | 1.08 | 1.11 | 1.00 |
| Matern 1/2 in place of 3/2 | 1.08 | 0.98 | 1.00 |
| squared exponential in place of 5/2, for the target function | 0.99 | 0.97 | 1.00 |
| squared exponential as the third kernel | 1.00 | 1.11 | 1.00 |
| Matern 3/2 as the third kernel | 1.00 | 1.06 | 1.00 |
| a third kernel for the target function, squared exponential | 1.02 | 0.98 | 0.99 |
| a third kernel for the target function, Matern 1/2 | 1.01 | 1.00 | 0.99 |
| two Matern 5/2 kernels for the target function | 1.12 | 1.08 | 1.00 |
| in the training, the full weight of a point to both kernels for the target function | 1.09 | 1.07 | 1.00 |
| sharper mixing weights (0.2 in place of 0.05) | 1.00 | 1.00 | 1.03 |
| 100 neighbours in place of 64 | 0.97 | 0.96 | 1.02 |
| three steps of the network at a time in the first 300 points | 1.03 | 1.08 | 1.03 |
| tanh units in the network | 1.32 | 1.33 | 1.36 |
| 64 units per layer in place of 48 | 1.06 | 1.04 | 0.92 |
| 96 units per layer | 1.08 | 1.06 | 0.93 |
| a step of the network per six points throughout | 1.32 | 1.34 | 1.00 |
| a step at every point throughout | 1.04 | 1.03 | 1.22 |

* **Learning rate.** With a rate of 0.01 the error over points 100 to 1000
  is 1.15 times as high on the first two sets, and with 0.02 it is 1.03
  times.
* **Kernels.** Two kernels of the same kind learn the same, so two Matern
  5/2 kernels do as one. A squared exponential kernel next to the two
  default ones changes little here and halves the error on curves
  (section 8).
* **Time**, with one run at a time on three of the development runs: 100
  neighbours take about 30% more time per point, a third kernel for the
  target function and 64 units per layer about 10% more, and 96 units per
  layer 20 to 40% more.
* **The steps of the network** are the subject of a part of their own below.
* **Tried with an earlier version of the learner and dropped**: a second
  score in the mixing weights, for how well each kernel predicted the nearer
  half of the neighbours (0.98 to 1.05 on five sets of runs), and leaves of
  a tree with kernels of their own (0.93 to 0.99, at 40% more time per
  point).

**A periodic input as a point on a circle** (`research/periodic.py`). An
input with a known period is given as it is, or as the two coordinates of a
point on a circle with the period as its circumference. NRMSE of the last
quarter of 5000 predictions:

| target | as it is | on a circle |
|---|---:|---:|
| `oscillation_probability`, uniform stream (`delta_CP`, one period in its range) | 3.2e-3 | 4.4e-3 |
| the same on a random walk | 6.9e-4 | 6.5e-4 |
| 4 inputs, one period of the first in its range | 1.1e-6 | 7.5e-7 |
| 4 inputs, four periods | 2.6e-5 | 8.4e-7 |
| 6 inputs, four periods | 6.9e-3 | 3.1e-5 |

It lowers the error 30 and 220 times where the target goes through four
periods within the range of the input, and changes little with one.

**How often the network trains.** The network takes a training step after
six new points at most, and sooner the smaller its error on new points is:
after 30 times that error, as a share of the spread of the targets, so at
every point below 3% and per six points above 20% (`design.md`). Which fixed
number of points per step is best depends on how accurate the network is.
A step at every point relative to a step per six points, on the 72
development runs of the two tables above:

| error of the network on new points, in % of the spread of the target | runs | late error with a step at every point |
|---|---:|---:|
| below 1 | 16 | 0.48 |
| 1 to 3 | 6 | 1.01 |
| 3 to 10 | 15 | 0.83 |
| 10 to 30 | 11 | 0.99 |
| above 30 | 24 | 1.08 |

The runs with 20 and 40 inputs are in the last two rows (1.00 to 1.50). The
others in the last row have few inputs, and the kernels do the work in them
(0.89 to 1.13). With 20 and 40 inputs the network's error on stored points
is about half its error on new points, and a quarter of it with a step at
every point. Late error with the rule, relative to a step per six points
throughout. Where the network's error stays above 20% the two are the same
run:

| runs | | late error | CRPS | lower late error in | the same run in |
|---|---:|---:|---:|---:|---:|
| development, 3 to 6 inputs | 15 | 0.76 | 0.73 | 53% | 33% |
| development, scanner streams | 45 | 0.75 | 0.72 | 53% | 24% |
| development, 20 and 40 inputs | 12 | 1.00 | 1.00 | 8% | 92% |
| held-out, the streams of section 1, three seeds | 126 | 0.78 | 0.75 | 57% | 29% |
| held-out, the streams of section 2 | 70 | 0.71 | 0.73 | 57% | 34% |
| fresh, the streams of section 1 | 36 | 0.64 | 0.61 | 81% | 11% |
| fresh, the streams of section 2 | 60 | 0.58 | 0.57 | 78% | 13% |
| held-out, 40 000 points (section 4) | 8 | 0.43 | 0.49 | 100% | 0% |
| held-out, 5 to 40 inputs (section 4) | 16 | 0.90 | 0.87 | 31% | 56% |
| held-out, 20 and 40 inputs (`michalewicz`, `griewank`, `rastrigin`) | 6 | 0.97 | 0.97 | 17% | 83% |
| held-out, noise of 20% (section 4) | 13 | 1.00 | 1.00 | 0% | 100% |

* Over the 292 held-out and fresh runs of 5000 points the late error is
  0.70. By held-out target it is between 0.39 (`jet_spectrum`) and 1.02
  (`signal_yield_mc`, whose values are noisy). Single runs are between 0.04
  and 4.0; with another seed of the learner alone they are between 0.66 and
  2.7.
* The error over points 100 to 1000 is the same (0.98 to 1.00), and so is
  the coverage: 95.0 to 95.6% of the late errors are within two sigma in
  each row, and 98.3% with noise, as with a step per six points.
* **100 000 points.** On `ackley` with a uniform stream 75.2% of the late
  predictions have a relative error below 0.1%, against 46.2%, and on the
  differential evolution of `dilepton_spectrum` 96.0%, against 94.0%. The
  late error is 0.53 and 0.51 times as high, and 0.91 and 0.95 times on the
  two streams of `step_ridge` with 20 inputs.
* **Emulator use** (section 3, 2% audited). Before this rule and the one for
  the scale of the network below, 93.7% of the points of the 12 streams of
  100 000 points were not evaluated after the first quarter, and the learner
  evaluated 9900 of the 100 000 points of a stream. Now these are 96.1% and
  7500, with 0.18% of the predictions that are used above 2% in place of
  0.17%. On the 130 runs of 5000 points little changed: 65.3% are not
  evaluated (64.7%), and 0.25% of these are above 2 tolerances (0.24%).
* **Time**, one run at a time, on streams of 5000 points. An update takes
  2.2 ms in place of 1.0 ms where the network trains at nearly every point
  (`rotated_rosenbrock` with 6 inputs: 4321 steps in place of 828), 1.45 ms
  in place of 0.99 ms on a differential evolution of `relic_density`, and
  the same where its error stays above 20% (`ackley`, `eggholder`, and
  `gaussian_peaks` with 20 inputs). A prediction takes up to 0.1 ms longer.
  The networks of a learner with several outputs each follow the rule: with
  the four outputs of section 5 on a uniform stream an update takes 5.4 ms
  in place of 1.85 ms, and the late error is 0.56 times as high (0.44 to
  0.85 by output).

Other rules for the steps, on the three sets of development runs, relative
to a step per six points:

| | 3 to 6 inputs | scanner streams | 20 and 40 inputs |
|---|---:|---:|---:|
| a step per 12 points | 1.29 | 1.29 | 1.00 |
| a step per 3 points | 0.96 | 0.90 | 1.03 |
| a step at every point | 0.79 | 0.77 | 1.22 |
| the rule with 15 in place of 30 | 0.75 | 0.76 | 0.99 |
| the rule | 0.76 | 0.75 | 1.00 |

Measured before the rule for the scale of the network below, on the same
sets: two steps at every point gave 0.67 and 0.76 on the first two, at 3.7
times the time of an update with a step per six points. A step at every
point on 64 points in place of 192 gave 1.08 and 1.13, and one with six
times the damping 0.85 and 1.02 on the first and the third set. Steps
steered by the ratio of the errors on stored and new points gave 1.09 and
0.94 on these two: that ratio is low where a network memorises, but also on
`rotated_rosenbrock`, where more steps give 0.29. The rule with 64 units
per layer gave 0.80, 0.79 and 0.93.

**An input whose spread jumps** (`research/spread.py`). Uniform streams of
4000 points of `relic_density`, `resonance_xsec`, `oscillation_probability`
and `gaussian_peaks` with 4 inputs, two seeds, in which the first input
starts oddly. Error relative to the same stream with an ordinary start,
without and with the two rules of `design.md`: the length scales that follow
a jump of the spread, and the network that keeps its weights along an input
whose spread grew.

| the first input | without: points 300-1000 | 3000-4000 | uniform test points | with: points 300-1000 | 3000-4000 | uniform test points |
|---|---:|---:|---:|---:|---:|---:|
| has the value 0.5 over the first 100 points | 1.30 | 0.88 | 0.83 | 1.29 | 0.89 | 0.82 |
| has the value 0.3 there | 1.38 | 1.96 | 1.97 | 1.41 | 0.87 | 0.89 |
| varies over a tenth of its later range there | 1.03 | 1.19 | 1.25 | 0.98 | 0.86 | 0.93 |
| over a thirtieth | 1.11 | 1.78 | 1.96 | 1.01 | 0.91 | 0.90 |
| over a hundredth | 1.23 | 2.02 | 2.23 | 1.13 | 0.90 | 0.87 |
| over a thousandth | 3.17 | 2.26 | 2.29 | 1.60 | 0.96 | 0.87 |
| varies by a millionth of its later spread there | 13 | 23 | 17 | 1.58 | 1.02 | 0.97 |
| the same over the first 500 points | 14 | 12 | 8.7 | 10 | 1.39 | 1.33 |
| has one value there, then a spread a million times that of the other inputs | 14 | 81 | 99 | 1.31 | 0.92 | 0.93 |
| has one value there, then a spread a millionth of that of the other inputs | 8.8 | 57 | 66 | 3.0 | 2.6 | 2.4 |

* Most of the error that stays without the rules is the network's. It keeps
  its values through the change of scale, with weights up to 1e5 times as
  large for that input, and the training does not undo them. In the row of a
  hundredth the weights of the first layer for that input were 60 times
  those for the other inputs at 200 points and 80 to 90 times at 4000 points
  (two of the targets), and 1.0 to 1.7 times with the rule, as with an
  ordinary start. A start within a thirtieth of the later range leaves the
  late error 1.8 times as high.
* The kernels find the new scale by learning, slowly where the jump is
  large. With the network's rule alone the three columns are 2.07, 0.91 and
  0.87 in the row of a thousandth, 3.2, 1.66 and 1.08 in the row of a
  millionth, and 3.5, 2.4 and 2.4 where the spread ends a million times that
  of the other inputs. With a threshold of 30 in place of 300 the kernels'
  rule also acts in the row of a hundredth, with 1.46, 1.01 and 1.00 there
  in place of 1.13, 0.90 and 0.87.
* The value 0.3 differs from 0.5 without the rules because the spread of 30
  equal values of 0.3 is 5.6e-17 in floating point, not zero, and the
  network standardised the input by it.
* The last row is the case that remains (`design.md`, limits). While the
  input has one value it gets the largest width of the others, and the
  kernels hardly see it afterwards.
* In the 480 streams behind this document the spread of an input grows at
  most 8 times between two looks of the kernels (on a random walk, from 10 to
  16 points), so their rule acts in none of them.
* **Tried in their place:** a limit of 30 length scales on the distance of
  the neighbours from an input point, beyond which the matrix `L` was
  shortened at once. It repaired the same rows. It also acted in a
  differential evolution of `relic_density` when the population was
  replaced, and the late error was then five times as high. With 20 and 40
  inputs the neighbours are further away than that for 3200 to 4700
  consecutive points of the 5000, in all 12 development runs: there the
  kernels have no correlation left, and the network does the work.
* **Also tried:** a threshold of four for the kernels' rule. It acted in
  four random walks of the 327 runs of sections 1, 2 and 4, where nothing was
  wrong, and in the row of a tenth, where it raised the error over points 300
  to 1000 from 1.03 to 1.38. And a network whose weights follow the growth of
  the spread up to a factor of four and no further: its late error was 1.5 in
  the row of a thousandth, in place of 0.96.

**The scale of the network on streams that move** (`research/spread.py`).
On a random walk the spread of the stored points grows as the walk moves on,
and a network that keeps its values at every rescaling ends with large
weights. Late error with the rule of `design.md`, by which the network keeps
its weights along an input whose spread grew by more than half, relative to
a threshold of four, which acts in 5 of the 122 random walks behind this
document:

| | runs | late error | CRPS | error on uniform test points |
|---|---:|---:|---:|---:|
| random walks, development targets, two seeds | 36 | 0.75 | 0.73 | 0.97 |
| held-out, section 1, three seeds | 42 | 0.82 | 0.81 | 0.95 |
| held-out, section 2 | 14 | 0.84 | 0.82 | 0.89 |
| fresh, section 1 | 12 | 0.58 | 0.51 | 0.93 |
| fresh, section 2 | 12 | 0.48 | 0.46 | 0.58 |
| sweeping streams, development targets, two seeds | 18 | 1.16 | 1.22 | 1.07 |
| held-out, three seeds | 42 | 1.07 | 1.04 | 0.93 |
| fresh | 12 | 1.15 | 1.10 | 0.97 |

* The rule acts in 112 of the 122 random walks and in all 57 sweeping
  streams, where the spread of an input grows up to 6.2 and 1.8 times
  between two rescalings. In the 301 uniform, differential evolution and
  nested sampling streams it grows 1.23 times at most, and neither rule
  acts: the predictions of the 250 such runs of sections 1, 2, 4 and 7 are
  the same bit for bit as without the rules.
* On the 80 held-out and fresh random walks the late error is lower in 56
  and higher in 17. The error over points 100 to 1000 is the same (0.98 to
  1.01), and 95% of the late errors are within 2 sigma, as before.
* When the network keeps its weights, its values are off until it has
  trained again, so a rescaling near the end of a stream costs. By the last
  rescaling at which the rule acts on the 116 random walks of the table: the
  late error is 0.68 where that is at 1840 points or before (95 runs), 0.95
  at 2761 points (7) and 1.11 at 4142 points (5). On the sweeping streams the
  spread of an input grows 1.6 to 1.8 times at one of these two rescalings.
  On sweeps of twice the length (the same path continued, 18 development
  runs) the error is 1.01 over points 4142 to 5000 and 0.97 to 0.98 from 6213
  on.
* On the random walks of 40 000 points of section 4 the late error is 0.68,
  1.11 and 0.05 (`active_peaks`), and the same on `ackley`, where the rule
  does not act.
* **Other thresholds.** With a threshold of 2 the sweeping streams are left
  alone and the random walks gain less: 0.86 on the development runs and
  0.88 on the held-out and fresh ones. With a threshold of 1, at which the
  weights never follow a growing spread, the rule acts in every stream: 0.67
  on 29 of the development random walks, 1.12 on 14 of the sweeps, and 1.00
  to 1.02 on the 57 other development runs.

## 8. Curves as outputs

The streams of section 10.1 of the tree's benchmarks: 800 curves of a family
on a grid of 48 to 128 points, with three or four parameters as the inputs,
each predicted before it is learned (`research/curves.py`). NRMSE of the last
400 predictions, as the geometric mean of three seeds. `StreamGP` has
`kernels=('matern32', 'matern52', 'rbf')` and no networks, and the tree has
Matern 5/2 leaves (section 10.8 there). Five points of this section were
measured with earlier versions of the learner and not again: the alignment
that was tried, the components on unrelated functions, the components that
are computed again, the start without the ten mixed curves, and the parts
of 128. The first table:

| family | points in x | `StreamGP` | with its default kernels | with networks | tree, `'shared'` | tree, `'aligned'` |
|---|---:|---:|---:|---:|---:|---:|
| `matter_power` | 64 | **4.7e-6** | 4.8e-6 | 5.0e-6 | 1.4e-5 | 1.4e-5 |
| `eft_distribution` | 48 | **2.8e-6** | 7.6e-6 | 2.9e-6 | **2.8e-6** | **2.8e-6** |
| `jet_spectrum` | 64 | 3.7e-5 | 8.6e-5 | 5.0e-5 | **1.3e-5** | **1.3e-5** |
| `dust_sed` | 64 | 1.3e-6 | 2.4e-6 | **1.2e-6** | 3.0e-6 | 3.0e-6 |
| `z_lineshape` | 64 | **4.5e-6** | 2.3e-5 | 4.7e-6 | 3.6e-5 | 2.1e-5 |
| `zprime_spectrum` | 128 | 7.0e-3 | 7.5e-3 | 6.7e-3 | 8.8e-3 | **2.2e-3** |
| `kinematic_edge` | 64 | 1.3e-3 | 1.9e-3 | 1.6e-3 | **8.2e-4** | **8.2e-4** |
| `kinematic_edge`, 128 points | 128 | 1.4e-3 | 2.0e-3 | 1.5e-3 | 8.5e-4 | **4.8e-5** |
| `oscillation_probability` | 96 | **1.0e-4** | 3.5e-4 | 1.1e-4 | 5.2e-4 | 5.2e-4 |
| `cmb_peaks` | 128 | **1.1e-5** | 3.2e-5 | **1.1e-5** | 3.8e-5 | 2.3e-5 |
| `form_factor` | 96 | 3.5e-3 | 3.5e-3 | **3.4e-3** | 4.4e-3 | 4.4e-3 |
| `ringdown` | 128 | 1.0e-4 | 4.7e-4 | **9.9e-5** | 1.1e-3 | 3.7e-4 |
| `peak_counts_mc` | 60 | 3.7e-3 | 3.7e-3 | 3.7e-3 | 3.7e-3 | 3.7e-3 |

* **The squared exponential kernel halves the error.** With the two default
  kernels the error is 1.95 times as high in the geometric mean, and 2.3 to
  5 times on six families. It is the same on `matter_power`,
  `zprime_spectrum`, `form_factor` and `peak_counts_mc`.
* **Against `'aligned'` the error is about the same in the geometric mean**
  (0.91), and it differs by family. It is 2 to 5 times lower on six
  families and 1.3 times lower on one more. It is 3 times higher on
  `zprime_spectrum`, 1.6 times on `kinematic_edge` and 29 times with 128
  grid points: a narrow peak or a sharp edge that moves across the grid
  needs an alignment, which `StreamGP` does not have. It is also 2.9 times
  higher on `jet_spectrum`.
* **An alignment was tried and is not in the learner.** With a warp fitted
  to the neighbours, as in the leaves of the tree, the error on
  `kinematic_edge` with 128 grid points was that of the tree, and an update
  took at least as long as with the tree.
* **Against `'shared'`** the error is 1.8 times lower in the geometric mean,
  lower on eight families and the same on two. With the tree's default
  Matern 3/2 leaves the factors are 5.3 for `'shared'` and 3.0 for
  `'aligned'`.
* **Networks make no difference with three or four inputs**: 1.04 in the
  geometric mean, and 0.92 to 1.36 by family.
* **Coverage** of the exact curves is 0.68 to 0.83, against 0.64 to 0.67 for
  the tree, and 0.99 for the noisy ones.
* **Time**, with one run at a time: an update takes 2.0 to 3.3 ms and a
  prediction 0.9 to 1.4 ms. With networks they take 5.2 to 8.7 ms and 1.7 to
  2.9 ms. The tree takes 3.4 to 9.1 ms and 0.2 to 0.3 ms with `'shared'`, and
  6.2 to 22 ms and 0.2 to 3.2 ms with `'aligned'`.

More inputs, with 3000 curves and two seeds. `eft_10d` and `eft_20d` are a
distribution on 48 bins that is quadratic in 10 and 20 coefficients, and
`eft_width_10d` and `eft_width_20d` the same divided by a total width that
depends on the coefficients. NRMSE of the last 1500 predictions:

| family | inputs | `StreamGP` | with networks | tree, `'shared'` | with the additive GP | with `'net'` |
|---|---:|---:|---:|---:|---:|---:|
| `eft_distribution_6d` | 6 | 1.2e-5 | **3.6e-7** | 4.4e-5 | 1.8e-6 | 1.1e-4 |
| `zprime_spectrum_6d` | 6 | **3.4e-3** | 3.5e-3 | 3.5e-3 | 3.6e-3 | 4.0e-3 |
| `eft_10d` | 10 | 2.8e-3 | 2.5e-5 | 1.1e-3 | **2.8e-6** | 6.5e-4 |
| `eft_20d` | 20 | 3.4e-2 | 1.5e-3 | 3.4e-2 | **1.0e-5** | 3.3e-3 |
| `eft_width_10d` | 10 | 5.5e-3 | **9.0e-5** | 6.2e-3 | 1.8e-3 | 6.9e-4 |
| `eft_width_20d` | 20 | 3.3e-2 | **2.4e-3** | 3.4e-2 | 5.3e-3 | 3.8e-3 |

* **With 10 and 20 inputs the networks lower the error 14 to 120 times**,
  and 34 times on `eft_distribution_6d`. There are 8 of them, for the
  leading principal components of the curves.
* **The components are for curves.** With 12 unrelated functions of 10
  inputs as the outputs, 8 networks for components had 10 times the error of
  a network per output, which up to 32 outputs get.
* **The additive GP of the tree is exact for a quadratic** (section 10.7
  of the tree's benchmarks), and 9 and 150 times more accurate than
  `StreamGP` with networks on `eft_10d` and `eft_20d`. Where the
  distribution is not a polynomial, `StreamGP` with networks has an error
  2.2 to 20 times lower than the tree with the additive GP, and 1.6 to 7.7
  times lower than with `'net'`.
* **Time** on `eft_10d`, with one run at a time: an update takes 1.1 ms and a
  prediction 1.0 ms, and 11.9 ms and 2.3 ms with networks, which train at
  every curve here. The tree takes 5.9
  ms and 0.2 ms, 56 ms and 1.6 ms with the additive GP, and 14 ms and 2.4 ms
  with `'net'`.
* **The components are computed again as the curves come in.** On a stream
  whose region moves through the input space, the error of
  `zprime_spectrum_6d` was 20% lower than with the components of the first 30
  curves, and the same on two other families.

**The grid coordinate as an input.** The streams of the first table with a
single-output `StreamGP()` that has the parameters and the grid coordinate as
its inputs, and gets each grid point of a curve as a data point (`grid` and
`grid_together` in `curves.py`). The points of the first ten curves are added
in random order. From then on a curve is predicted, and its points are added
one by one or with `batch_update(..., together=True)`:

| family | the curve as outputs | grid as an input, points one by one | added together | tree, `'aligned'` |
|---|---:|---:|---:|---:|
| `matter_power` | 4.7e-6 | **1.6e-6** | 3.9e-6 | 1.4e-5 |
| `eft_distribution` | 2.8e-6 | **1.6e-7** | 2.7e-7 | 2.8e-6 |
| `jet_spectrum` | 3.7e-5 | 4.0e-5 | **1.2e-5** | 1.3e-5 |
| `dust_sed` | 1.3e-6 | **1.7e-7** | 2.1e-7 | 3.0e-6 |
| `z_lineshape` | 4.5e-6 | 5.2e-8 | **3.4e-8** | 2.1e-5 |
| `zprime_spectrum` | 7.0e-3 | 5.4e-3 | **2.4e-4** | 2.2e-3 |
| `kinematic_edge` | 1.3e-3 | 5.1e-5 | **4.4e-5** | 8.2e-4 |
| `kinematic_edge`, 128 points | 1.4e-3 | 3.1e-4 | **4.4e-5** | 4.8e-5 |
| `oscillation_probability` | **1.0e-4** | 7.1e-4 | 4.5e-4 | 5.2e-4 |
| `cmb_peaks` | **1.1e-5** | 1.1e-4 | 3.6e-5 | 2.3e-5 |
| `form_factor` | 3.5e-3 | 2.8e-3 | **2.6e-3** | 4.4e-3 |
| `ringdown` | **1.0e-4** | 3.1e-3 | 2.7e-3 | 3.7e-4 |
| `peak_counts_mc` | 3.7e-3 | **1.9e-3** | **1.9e-3** | 3.7e-3 |

* **Added together, the error is lower than with the curve as outputs on
  ten families**: 130 times on `z_lineshape`, 29 to 32 times on
  `zprime_spectrum` and `kinematic_edge`, 10 times on `eft_distribution` and
  1.2 to 6.1 times on five others. It is higher where the curve oscillates
  along the grid: 3.2 times on `cmb_peaks`, 4.4 on `oscillation_probability`
  and 26 on `ringdown`.
* **Against `'aligned'`** it is 9 times lower on `zprime_spectrum` and about
  the same on `kinematic_edge` with 128 points.
* **One by one**, the error on `zprime_spectrum` is 1.3 times lower than
  with the curve as outputs, and coverage is 0.47 to 0.67 on seven of the
  twelve exact families. Added together it is 0.70 to 0.80.
* **With 10 inputs** (`eft_width_10d`, 3000 curves, two seeds) the error is
  2.7e-4 added together and 3.8e-3 one by one, against 9.0e-5 for the curve
  as outputs with networks.
* **Without the ten mixed curves at the start**, the error stays at half
  the range of the family (`z_lineshape` and `zprime_spectrum`, one seed).
* **Time**, with one run at a time over 200 curves: a curve of 64 grid
  points takes 40 ms to predict and 170 to 190 ms to add, and one of 128
  points 90 ms and 400 ms. With the curve as outputs these are 0.9 to 1.4 ms
  and 2.0 to 3.3 ms.
* **Parts of 128.** With 2000 points added together as one part, the kernels
  take 250 steps on predictions made before the batch, and the error on new
  points is 5e-5. In parts of 128 it is 9e-7, and 8e-7 with the points added
  one by one.

## 9. Regions the stream has left

The kernels and the network are shared by all points and keep learning from
the new ones, so predictions change where no new point arrives
(`research/left_regions.py`). The test is the stream of the README's
animation: a cluster of points moves through a 2D input space for 825
points. Then 19 175 points arrive in the small region where it ended. Means
over 8 seeds, at the places further than 0.3 from that region:

| the 19 175 points | rms relative error at the places that were below 1%: before | after | still below 1% | all places below 1%: before | after |
|---|---:|---:|---:|---:|---:|
| every point learned | 0.21% | 1.19% | 96.7% | 69.7% | 72.6% |
| emulator use | 0.21% | 0.62% | 96.1% | 69.7% | 69.0% |
| emulator use, checks that pass only stored | 0.21% | 0.26% | 99.2% | 69.7% | 69.7% |

"Emulator use" is that of section 3, with a tolerance of 1% of the value and
2% of the accepted points checked. In the last row a checked point whose
prediction was within the tolerance is added with `train=False`.

* With every point learned, about one in thirty of the places that were
  accurate is no longer, and more others have become accurate: the share of
  all places below 1% rises from 69.7% to 72.6%.
* In emulator use the learner gets about 390 of the 19 175 points, and the
  predictions change less. About as many places are lost as gained.
* With the checks that pass only stored, the kernels and the network stay as
  they are, and so do the predictions.

Then the stream returns: 3000 points spread like the first 825, in emulator
use. Of the predictions that are accepted:

| before the return | points asked for | wrong by more than the tolerance | by more than 3 tolerances |
|---|---:|---:|---:|
| no points in the small region | 7.0% | 0.37% | 0.06% |
| 19 175 points, every point learned | 7.5% | 0.05% | < 0.01% |
| 19 175 points in emulator use | 6.2% | 0.12% | < 0.01% |
| the same, checks that pass only stored | 6.1% | 0.16% | 0.02% |

The time in the small region does not raise the share of wrongly accepted
predictions. Without the growth of sigma with the age of the neighbours
(`design.md`), the last two rows are 0.31% and 0.37%, with 0.06% and 0.09%
wrong by more than 3 tolerances: sigma is scaled to the last errors, which
come from the small region, and is then too small elsewhere.

## 10. Problem-specific priors

`StreamGP(coordinates=..., baseline=...)` against `StreamGP()`, on the eleven
targets of `examples/target_functions_physics.py`
([`problem_specific_priors.md`](problem_specific_priors.md) describes the two
arguments). The arguments and that guide were developed on four of the
targets, `relic_density`, `resonance_xsec`, `branching_ratio` and
`oscillation_probability`. The other seven are held out.

* Each target has a uniform stream, a differential evolution and a
  "measured" random walk (section 2), with 5000 points and two seeds: 24 runs
  on the development targets and 42 on the held-out ones.
* Errors are relative to `StreamGP()`, as geometric means over the runs.
* **To evaluate** is the share of the points after the first quarter of a
  stream whose sigma is above 1% of the range of the target. These are the
  points that an emulator with that tolerance would still evaluate.
* The priors are in `research/priors/`, and the runs are the suites
  `physics_dev`, `physics_test` and `physics_corrected` of `bench.py` with
  the methods `prior_by_hand`, `prior_described` and `prior_from_code`.
* The tables are for the current learner. Five points were measured with
  earlier versions of it and not again: where the coordinates act, a kernel
  with coordinates of its own, basis functions, length scales to start
  from, and the time.

**Priors made by hand**, with the formulas of the four development targets
at hand, and what happens with a prior that does not fit: that of another
target with as many inputs.

| | late error | error, points 100-1000 | error on uniform test points | CRPS | worst run | to evaluate |
|---|---:|---:|---:|---:|---:|---:|
| `StreamGP()` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 8.5% |
| coordinates and baseline | **0.26** | **0.35** | **0.28** | **0.15** | 1.78 | **2.5%** |
| coordinates | 0.36 | 0.48 | 0.44 | 0.27 | 3.72 | 3.3% |
| baseline | 0.76 | 0.87 | 0.70 | 0.62 | 1.35 | 8.0% |
| the prior of another target | 1.19 | 1.03 | 1.35 | 1.20 | 2.07 | 10.4% |
| its coordinates, beside the inputs | 1.16 | 0.96 | 1.14 | 1.11 | 1.93 | 9.1% |
| its coordinates, in place of the inputs | 14.0 | 2.46 | 4.64 | 24.0 | > 1000 | 65.1% |
| its baseline | 1.08 | 1.06 | 1.19 | 1.19 | 1.64 | 10.1% |

* By target the late error with coordinates and baseline is 0.02
  (`resonance_xsec`), 0.48, 0.52 and 0.78 (`branching_ratio`, where the
  share of points to evaluate falls from 24% to 9%). `branching_ratio` has
  no baseline.
* Coordinates that do not fit cost 16% when they are given beside the
  inputs, since the learner finds a weight for every direction. In place of
  the inputs they leave the learner without what the target depends on.
* **Where the coordinates act.** With a variant of the learner in which
  only the kernels get the coordinates, the late error is 0.86 and the error
  over points 100 to 1000 is 0.48. With only the network getting them these
  are 0.52 and 0.80. The kernels gain early and the network late, so both
  get them.
* **A kernel with coordinates of its own**, beside the default kernels on
  the inputs, gave a late error of 0.53 to 0.64 in six forms on the first
  seed, against 0.58 for the coordinates beside the inputs. Its largest
  losses were of the same size: factors of 1.2 to 1.8, against 2.1.
* **Basis functions**, with coefficients fitted to the neighbours of every
  prediction. With the added coordinates given as basis functions in their
  place, the late error was 0.80 on the six runs of two targets with the
  first seed, against 0.26 with the same functions as coordinates. Given
  as both, the error was 8 to 37% higher than with the coordinates alone.
* **Length scales to start from.** `relic_density` with six more inputs of
  small effect, and the starting length scales of these inputs made 3, 10
  and 30 times longer: the late error was 1.00, 0.97 and 0.99 of that
  without, over eight runs each, and between 0.84 and 1.45 in single runs.

**Priors made by AI agents.** One agent per target and kind (22 agents,
Claude) was given the guide and wrote the prior in one go, without data
from the target and without running the learner. For `described` it had a
description of the target as a user would give it
(`research/priors/descriptions.py`: the quantity, the inputs and their
ranges, and a few expectations) and was told not to read the code of the
target. For `from_code` it also had the source code of the target, and was
told to treat the computation as expensive: to use combinations of inputs,
thresholds, prefactors and powers, and not to rebuild the result. The
descriptions were written with the code of the targets at hand, so they may
name more of what matters than a user would. The guide has since been
revised with what the test showed: the rules on the limits of the input
range, on coordinates that saturate, on inputs that are left out and on
looking at the default learner first.

| target | `StreamGP()`, late error in % of the range | described | from the code | to evaluate: default / described / from the code |
|---|---:|---:|---:|---:|
| relic_density | 0.091 | 0.79 | 0.35 | 1.2% / 1.1% / 0.3% |
| resonance_xsec | 0.059 | < 0.01 | < 0.01 | 6.1% / 0.0% / 0.0% |
| branching_ratio | 2.1 | 0.03 | 0.04 | 24.4% / 0.3% / 0.4% |
| oscillation_probability | 0.11 | 0.01 | 0.01 | 2.3% / 0.0% / 0.0% |
| dilepton_spectrum | 0.74 | 0.07 | < 0.01 | 13.2% / 1.1% / 0.0% |
| jet_spectrum | 2e-5 | 18.1 | 0.03 | 0.0% / 0.0% / 0.0% |
| loop_decay_width | 0.16 | 0.02 | 0.29 | 12.1% / 0.1% / 8.7% |
| neutralino_mass | 0.020 | 0.01 | 0.30 | 0.2% / 0.0% / 0.0% |
| eft_signal_strength | 0.0005 | 1.61 | 1.63 | 0.0% / 0.0% / 0.0% |
| signal_yield_mc | 0.24 | 0.89 | 0.95 | 36.6% / (8.0%) / 35.9% |
| global_fit_loglike | 1.9 | 0.32 | 0.21 | 18.9% / 8.1% / 4.4% |

The first four are the development targets. Over the runs:

| | runs | late error | median | runs with a lower error | more than 10% higher | error, points 100-1000 | error on uniform test points | CRPS | to evaluate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development targets, by hand | 24 | 0.26 | 0.40 | 88% | 12% | 0.35 | 0.28 | 0.15 | 2.5% |
| development targets, described | 24 | 0.03 | 0.02 | 96% | 4% | 0.09 | 0.06 | 0.02 | 0.4% |
| development targets, from the code | 24 | 0.02 | 0.02 | 100% | 0% | 0.10 | 0.04 | 0.01 | 0.2% |
| held-out targets, described | 42 | 0.26 | 0.37 | 71% | 26% | 0.29 | 0.16 | 0.19 | 2.5% |
| held-out targets, from the code | 42 | 0.12 | 0.30 | 69% | 24% | 0.20 | 0.09 | 0.10 | 7.0% |

`StreamGP()` leaves 8.5% of the points of the development targets to
evaluate and 11.6% of those of the held-out targets.

* **Where the default learner leaves room**, the priors help in nearly all
  runs. In the 23 held-out runs in which the late error of `StreamGP()` is
  above 0.1% of the range, the error is 0.14 (described) and 0.07 (from the
  code) of it, and more than 10% higher in one of these runs each, by
  factors of 1.1 and 1.4.
* **Where it leaves none**, a prior costs accuracy. On `jet_spectrum` and
  `eft_signal_strength` the default error is below 0.002% of the range, and
  more coordinates give the learner more length scales to find. The largest
  ratio, 5400 on a differential evolution of `jet_spectrum`, is an error
  of 3e-8 of the range against 5e-12. The described prior of `jet_spectrum`
  also has a coordinate with a singularity on the edge of the input range,
  from a kinematic limit that is not quite that of the target.
* **Sigma.** Of the late errors 95% are within two sigma with every prior,
  as with `StreamGP()`. The exception is the described prior of
  `signal_yield_mc`, whose agent set `noise_is_real=True`: 79% are within
  two sigma, as for `StreamGP(noise_is_real=True)` without a prior on this
  target (79%), whose noise varies from below a percent to order one. The
  sigma is then that of the noise-free function, so the share to evaluate
  is in brackets.
* **A prior that is used only if it does better on a pilot**, here if its
  error over points 500 to 1000 is below that of `StreamGP()`: the late
  error on the held-out targets is 0.21 (described) and 0.12 (from the
  code), and it is more than 10% higher than that of `StreamGP()` in 14% and
  12% of the runs instead of 26% and 24%.
* **The agents know the textbook formulas.** The targets are schematic
  formulas, and several described priors come close to them: a linear
  function of the coordinates, added to the baseline, leaves less than 5%
  of the standard deviation of the target for four targets
  (`relic_density`, `resonance_xsec`, `branching_ratio`, `neutralino_mass`)
  and 8 to 14% for three more. The agent for `loop_decay_width` wrote the
  loop functions from memory, which the agent with the code was not allowed
  to copy. A real computation is expensive because it is more than such a
  formula, so these gains are upper bounds.
* **With a part that no prior knows of.** The suite `physics_corrected` adds
  to each target a smooth function of all inputs with 10% of the standard
  deviation of the target, and uses the same priors (33 runs, one seed):

  | | late error | median | more than 10% higher | worst run among the 21 with a default error above 0.1% of the range | to evaluate |
  |---|---:|---:|---:|---:|---:|
  | `StreamGP()` | 1.00 | 1.00 | | | 11.8% |
  | described | 0.26 | 0.33 | 21% | 1.00 | 2.8% |
  | from the code | 0.62 | 0.96 | 36% | 19.3 | 19.2% |

  The described priors, which keep the inputs (one leaves out an angle that
  it gives as cosine and sine), lose nothing. Seven of the priors from the
  code leave out inputs, because the code shows that they enter through a
  few combinations only. With the added part this is no longer true, and
  the error is 10.8 times that of `StreamGP()` on `relic_density` and 10.5
  times on `oscillation_probability`, and 96% of the points of
  `branching_ratio` are left to evaluate.
* **Emulator use**, as in section 3: a point is evaluated, and learned, only
  if its sigma is above 1% of the range of the target, and 2% of the other
  points are evaluated as audits. The share of the points after the first
  quarter of each stream that are not evaluated:

  | | development targets | held-out targets | with the added part |
  |---|---:|---:|---:|
  | `StreamGP()` | 85.4% | 82.6% | 82.7% |
  | by hand | 91.9% | | |
  | described | 96.5% | **93.4%** | **92.6%** |
  | from the code | **97.1%** | 89.5% | 78.3% |

  With the described priors the learner evaluates 6.6% of the points of the
  held-out targets, against 17.4% without, and 2% of the points are audits
  in both. Of the predictions that are used, 0.1 to 0.4% are off by more
  than two tolerances, with and without a prior. The exception is the
  priors from the code on the targets with the added part: 0.76%, and 24%
  in the worst run. The worst run of the described priors has 12%, on
  `signal_yield_mc` with its `noise_is_real=True`.
* **Longer streams.** The described priors on a uniform stream and a
  differential evolution of 40 000 points for each target (22 runs, suite
  `physics_long`). Over the last quarter of these streams the error is 0.09
  of that of `StreamGP()`, against 0.17 after their first 5000 points, so
  the gain grows with the stream. It is lower in 17 of the 22 runs and more
  than 10% higher in four, all on `jet_spectrum` and `eft_signal_strength`
  (by up to 1.8). The share of points to evaluate is 1.5%, against 5.2%.
* **Time.** The priors add 10 to 20% to the time per point, for the calls
  of the two functions and the larger number of coordinates.

**A learner from an earlier scan as the prior**, for a target that has
changed a little since. The earlier learner has learned 5000 uniform points
of one of the four development targets. The new target is that target plus
a smooth function of all inputs with 10% of its standard deviation, as in
the suite `physics_corrected`. A uniform stream and a differential evolution
of 3000 points for each target, with two seeds: 16 runs. Errors in % of the
range, as geometric means over the runs:

| | error, points 20-100 | 100-300 | 300-1000 | last third | sigma below 1% of the range, points 100-1000 | after the first quarter |
|---|---:|---:|---:|---:|---:|---:|
| `StreamGP()` | 7.2 | 4.6 | 2.0 | 0.20 | 59% | 88% |
| the prediction of the earlier learner as the `baseline` | 0.62 | 0.53 | 0.52 | 0.30 | 85% | 85% |
| the same as a coordinate beside the inputs | 1.2 | 0.55 | 0.52 | 0.19 | 93% | 94% |

* The earlier learner alone has an error of 2.4% of the range on the new
  target.
* As a coordinate it gives a head start without a cost later on average. An
  emulator with a tolerance of 1% of the range would evaluate 7% of points
  100 to 1000 in place of 41%.
* As a baseline, its own errors are part of what is left to learn, and the
  late error is 1.52 times that of `StreamGP()`.
* By target the late error with the coordinate is 0.37
  (`oscillation_probability`), 0.67 (`branching_ratio`), 0.65
  (`resonance_xsec`) and 5.4 times that of `StreamGP()` (`relic_density`,
  with 0.4% of the range against 0.08%): it costs accuracy where the default
  learner leaves little room, as the other priors do.
* In all three rows 95% of the late errors are within two sigma.
* A prediction also takes one of the earlier learner.

## 11. Steps of the predictions along a path

A prediction is made from the 64 stored points nearest to the input point,
and this set changes as the input point moves. If every neighbour counts in
full, the prediction and its sigma step at each change. With the outermost 8
fading out (`design.md`), a point enters and leaves the set without weight.

`research/steps.py` trains a learner on a stream and follows 40 straight
paths, each from a stored point to its 200th nearest stored point in 1000
steps. Where the set of neighbours differs between two of these, the place
of the change is narrowed down by halving, and the predictions on either
side of it are compared. A step of the mean is in units of the predicted
sigma, and a step of sigma is relative to sigma. The table has means over
the paths, and as the largest step the median over the paths of the largest
step of a path. "Without" is `--fading 0 --cells 16`: every neighbour counts
in full and the search looks through 16 cells, as before the neighbours
faded out.

| target | inputs | stream | points | changes on a path | without: steps of the mean above 0.01 sigma | above 0.1 sigma | largest | steps of sigma above 1% | largest | with: steps of the mean above 0.01 sigma | largest | steps of sigma above 1% | largest |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `himmelblau` | 2 | uniform | 3000 | 91 | 77.5 | 35.9 | 0.99 | 68.8 | 0.58 | 0.0 | 3e-5 | 0.0 | 4e-6 |
| `eggholder` | 3 | walker | 20 000 | 90 | 77.1 | 27.9 | 0.71 | 66.9 | 0.25 | 0.0 | 3e-6 | 0.0 | 7e-7 |
| `resonance_xsec` | 4 | uniform | 20 000 | 92 | 74.2 | 19.0 | 0.53 | 63.5 | 0.50 | 0.0 | 1e-6 | 0.0 | 7e-7 |
| `relic_density` | 4 | de | 20 000 | 96 | 82.6 | 29.7 | 0.65 | 69.3 | 0.26 | 0.0 | 3e-5 | 0.0 | 9e-6 |
| `gaussian_peaks` | 6 | uniform | 20 000 | 95 | 81.2 | 22.0 | 0.42 | 60.4 | 0.23 | 0.0 | 6e-9 | 0.0 | 1e-7 |
| `gaussian_peaks`, noise 0.2 | 6 | uniform | 20 000 | 96 | 46.5 | 0.1 | 0.071 | 54.6 | 0.093 | 0.0 | 2e-13 | 0.0 | 4e-14 |
| `active_peaks` | 10 | uniform | 20 000 | 90 | 86.3 | 57.6 | 1.3 | 83.0 | 0.62 | 0.0 | 2e-4 | 0.0 | 2e-6 |
| `gaussian_peaks` | 10 | uniform | 20 000 | 101 | 62.4 | 4.5 | 0.18 | 56.2 | 0.33 | 1.4 | 0.005 | 1.9 | 0.014 |

* **Without fading the prediction steps at most changes of the neighbours.**
  Of the 90 to 100 changes on a path, 46 to 86 step by more than 0.01 sigma
  and up to 58 by more than 0.1 sigma. The largest step of a path is 0.07 to
  1.3 sigma, and that of sigma 9 to 62% of sigma.
* **In units of sigma the steps are largest where the learner is most
  accurate**: with two inputs, and on `active_peaks`, which depends on two
  directions of its ten inputs. They are smallest with noise. In units of
  the range of the target they are small, as sigma is: the late errors of
  these learners are 2e-4 to 1e-2 of the range. A step cannot be seen in a
  plot of the predicted function. It shows in the error of a prediction, in
  sigma, and in the difference of two predictions at nearby points.
* **With fading no step is left on seven of the eight streams.** The largest
  difference across a change of the neighbours is 2e-13 to 2e-4 sigma, the
  size of the rounding errors of the fits.
* **With ten inputs that all matter, small steps are left**: 1.4 per path
  above 0.01 sigma, and 0.005 sigma at the largest. For some input points
  more than 64 cells lie within reach of the neighbours, and the search
  then misses some of the nearest points.

The tree's benchmarks (section 9.13) measure the steps of a prediction
without looking for the changes of the neighbours. A step of the 1000 on a
path counts by how far the change of the mean over it departs from the mean
of the changes over the steps on either side, in units of sigma. A
prediction that changes abruptly without stepping counts as well. For the
same learners and paths:

| target | inputs | stream | without: uneven steps above 0.1 sigma on a path | largest | with: uneven steps above 0.1 sigma on a path | largest |
|---|---:|---|---:|---:|---:|---:|
| `himmelblau` | 2 | uniform | 73.5 | 1.0 | 0.6 | 0.048 |
| `eggholder` | 3 | walker | 52.2 | 0.73 | 0.0 | 0.030 |
| `resonance_xsec` | 4 | uniform | 33.0 | 0.60 | 0.6 | 0.020 |
| `relic_density` | 4 | de | 54.1 | 0.66 | 0.0 | 0.033 |
| `gaussian_peaks` | 6 | uniform | 36.8 | 0.42 | 0.0 | 0.016 |
| `gaussian_peaks`, noise 0.2 | 6 | uniform | 0.2 | 0.071 | 0.0 | 0.003 |
| `active_peaks` | 10 | uniform | 126.5 | 1.3 | 0.8 | 0.055 |
| `gaussian_peaks` | 10 | uniform | 6.7 | 0.19 | 0.2 | 0.018 |

* On the three streams that the tree's benchmarks follow as well
  (`gaussian_peaks` and `resonance_xsec` on uniform streams and `eggholder`
  on the random walk), `StreamGP` without fading has 33 to 52 such steps on
  a path. The tree's predictions from neighbours had 33 to 39 before its
  neighbours faded out, and have 3 to 6 with them (the tree's benchmarks,
  sections 9.13 and 9.14). The steps that the tree keeps are at the borders
  of its leaves, which `StreamGP` does not have.

**The number of neighbours that fade out.** A prototype of the method with 4
to 32 fading neighbours, on the eight streams of the tables, with 20 inputs
in place of 10 for the last one. The uneven steps are those
of the tree's measure, taken on the error of the prediction and in units of
the median sigma of a path. The errors are relative to the learner without
fading, as geometric means over the streams:

| neighbours that fade out | uneven steps above 0.1 sigma on a path, mean of the streams | largest, median of the streams | late error | median error at uniform test points |
|---|---:|---:|---:|---:|
| none | 49 | 0.73 | 1 | 1 |
| 4 | 2.7 | 0.10 | 1.003 | 1.003 |
| 8 (in use) | 1.6 | 0.045 | 1.006 | 1.023 |
| 16 | 0.9 | 0.020 | 1.011 | 1.070 |
| 32 | 0.9 | 0.015 | 1.015 | 1.215 |

* **Four fading neighbours are enough for a prediction without steps.** With
  more of them the prediction changes more evenly while a neighbour fades.
* **The more neighbours fade out, the fewer count in full**, which costs
  accuracy where the fit is best: the median error at uniform test points
  rises by 2% with 8 fading neighbours and by 21% with 32, while the late
  error hardly changes.

**Errors and coverage.** The 60 development runs, and the 112 held-out runs
of sections 1 and 2 that have the first seed, with the fading neighbours
relative to without them:

| runs | late error | error over points 100 to 1000 | error on uniform test points | CRPS | coverage: without | with | within 2 sigma: without | with | beyond 5 sigma, %: without | with |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development: 15, and 45 of scanners | 1.007 | 1.010 | 1.015 | 1.006 | 0.758 | 0.754 | 0.951 | 0.952 | 0.26 | 0.25 |
| held-out: 42, and 70 of scanners | 1.001 | 1.003 | 1.009 | 0.988 | 0.776 | 0.777 | 0.956 | 0.956 | 0.16 | 0.16 |
| all 172 | 1.003 | 1.005 | 1.011 | 0.994 | 0.769 | 0.769 | 0.954 | 0.954 | 0.19 | 0.19 |

* **The late error is the same** to within the standard error of its
  geometric mean, 0.008, and so are the coverage and the share of errors
  beyond 5 sigma. By the kind of stream it is 0.98 on the random-walk and
  sweeping streams, 1.00 under differential evolution, 1.01 on uniform
  streams and 1.03 under nested sampling. Single runs differ by 0.56 to
  2.49: 4% of them are more than 10% worse and 6% more than 10% better.
* **Emulator use** as in section 3, with 2% audited, on the 175 runs of
  scanners of the development, held-out and fresh targets: 65.0% of the
  points are not evaluated without the fading neighbours and 65.1% with
  them. Of these, 0.27% and 0.28% are wrong by more than 2 tolerances
  (0.35 and 0.28%, 0.21 and 0.27%, and 0.26 and 0.30% on the three sets),
  and 0.02% and 0.03% by more than 5.
* **On two streams of 100 000 points** (`gaussian_peaks` with 6 inputs on a
  uniform stream and `relic_density` under differential evolution) the late
  error and the coverage are the same with and without.

**Time.** On three streams of 20 000 points (`relic_density` under
differential evolution, `gaussian_peaks` with 6 inputs on a uniform stream
and `eggholder` on the random walk), in one process and after the first 5000
points, an update + a prediction take 0.81 to 0.82 + 0.89 to 0.93 ms without
the fading neighbours and 0.96 to 0.98 + 0.99 to 1.05 ms with them (the
faster of two repetitions). The parts of this, switched off in turn within a
stream:

* **The second fit of each kernel when a point is learned**, with all
  neighbours in full for the training of the kernels: 0.11 ms per update.
* **The errors and the ages of the neighbours weighted for sigma**: 0.05 to
  0.07 ms per prediction.
* **The search**: 0.01 ms for the reach of the neighbours. The further cells
  cost nothing on a scan with 4 inputs, 0.03 ms with 6 inputs at 14 000
  points, 0.05 ms at 100 000 points, and 0.10 ms with 10 inputs at 20 000.
* **The weights of the neighbours themselves** cost nothing that can be
  measured.
* **The rest**, about 0.03 ms per prediction, is spread over small things,
  such as the distances that the search returns in order.

**Alternatives.** Two prototypes with 16 fading neighbours, not in the code:

* **Noise that grows for the fading neighbours**, as in the tree (the tree's
  benchmarks, section 9.15), in units of a running mean of the variance of
  the predictions. By the measure of the last table it left 8.5 uneven steps
  above 0.1 sigma on a path on `relic_density` under differential evolution
  and 6.6 on `active_peaks`, where the weights left 0.0 and 0.7. On
  `relic_density` there were none on 11 of the 20 paths, and 14 to 45 on
  five paths through regions that the scan had left early. Sigma is there
  two to three orders of magnitude larger than where the scan ended, and the
  unit far too small for a neighbour to fade gradually.
* **Kernels trained on the fit with the fading neighbours**, with the
  weights put into the formulas of the gradient. On `gaussian_peaks` with 6
  inputs the matrix `L` of the kernel on the network's residual came out 6
  to 8 times as large, with a noise term of 5e-3 against 2e-6. With 10
  inputs the matrices of the two kernels of the target were 3.5 to 7 times
  as large. The late error of the eight streams was 1.008 of that without
  fading, against 1.011 with the second fit.

## 12. Sigma away from the points of the stream

Sigma is scaled to the last errors at new points, most of which have their
neighbours around them. Away from the stored points the errors are larger
than that. Sigma therefore grows for an input point outside its neighbours:
further from their centre, in units of their spread, than nine in ten of
the last 200 new points were (`design.md`). `research/away.py` has three
tests. Each learner gets a stream and then predicts 4000 uniform test
points, which are grouped by how far they are from the stream's points:

* **Edge.** A uniform stream with a first input below 0.6. The groups are
  the test points up to 0.025, 0.05, 0.1, 0.2 and 0.4 beyond it.
* **Gap.** A uniform stream without points whose first input is between 0.4
  and 0.6. The groups are the test points up to 0.0125, 0.025, 0.05 and 0.1
  deep in the gap.
* **Scanner.** A random walk, a sweeping stream, a differential evolution
  and a nested sampling of 5000 points. The groups are the test points up
  to 3, 6 and 12 times, and more than 12 times, as far from the nearest
  point of the stream as the stream's own points are from their nearest
  one (the median).

The targets are the 23 of the development and held-out sets, and for the
first two tests also their 11 test functions with two inputs. A stream of
these two tests has 4000 points, or 2000 with two inputs. "Near" are the
test points in the region of the stream, or within 1.5 times the distance
between its points. "The factor that sigma lacks" is the factor on sigma
with which two sigma would cover 95% of the errors of a group. The second
learner counts a point as outside its neighbours beyond one spread from
their centre, in every stream (`outside_beyond_1` of `variants.py`).

| test | outside its neighbours | runs | within two sigma: late points of the stream | test points near it | away from it | groups with at least 90% | factor that sigma lacks: median of the groups | 90% of the groups |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| edge | beyond nine in ten (`StreamGP()`) | 34 | 0.958 | 0.954 | 0.82 | 51% | 1.20 | 3.8 |
| edge | beyond 1 spread | 34 | 0.952 | 0.944 | 0.69 | 34% | 1.60 | 10.5 |
| gap | beyond nine in ten | 34 | 0.957 | 0.957 | 0.86 | 56% | 1.19 | 3.2 |
| gap | beyond 1 spread | 34 | 0.952 | 0.950 | 0.79 | 51% | 1.27 | 4.7 |
| scanner | beyond nine in ten | 92 | 0.954 | 0.930 | 0.89 | 62% | 1.08 | 4.8 |
| scanner | beyond 1 spread | 92 | 0.953 | 0.910 | 0.87 | 56% | 1.22 | 4.4 |

* The predictions are the same in both rows. Only sigma differs.
* **Where a stream stays in a region** few of its points lie beyond one
  spread from the centre of their neighbours: about 1% in the uniform
  streams, against 6% in the random walks and 12% in the sweeping streams.
  The growth of sigma was then learned from a handful of points, and over
  the first thousand or two not at all. With two inputs the share within
  two sigma beyond the edge rises from 0.52 to 0.78, and in the gap from
  0.58 to 0.76. With 3 to 10 inputs it rises from 0.78 to 0.84 and from
  0.90 to 0.91. Beyond the edge 8 of the 34 targets are below 0.8, against
  17.
* **Around the scanner streams** it rises from 0.85 to 0.87 after a random
  walk, from 0.89 to 0.90 after a differential evolution and from 0.81 to
  0.86 after a nested sampling, and stays at 0.92 after a sweeping stream.
  Every group of distances gains, by 0.01 to 0.03. One target of the 23
  loses more than 0.02.
* **The price** is a sigma that is a little larger at the stream's own
  points outside their neighbours. The CRPS of the late points is 2% higher
  in the edge and gap tests, and 1% lower around the scanner streams.
* **On the 12 fresh targets** (72 streams of six kinds) 87.8% of the errors
  at 1000 uniform test points are within two sigma, against 87.6%: more
  after a uniform stream, a differential evolution and a nested sampling
  (95.2, 93.4 and 87.8%, against 94.6, 91.7 and 84.7%), and less after a
  random walk (74.2%, against 76.8%).
* **In emulator use** nothing changes. In the test of section 3 on the 70
  held-out scanner streams, with 2% audited, 54.9% of the points are not
  evaluated and 0.22% of these are wrong by more than 2 tolerances, against
  54.8% and 0.19%. In the test of section 9, 0.14% of the predictions that
  are accepted on the return of the stream are wrong by more than the
  tolerance, and 0.19% with the checks that pass only stored, against 0.15%
  and 0.17%. If every point of the small region was learned, they are 0.13%
  against 0.04%.
* **On slices** through the best point of a scan, a plane and a line along
  each input, the share within two sigma rises from 0.86 and 0.77 to 0.88
  and 0.82 for `relic_density` after a differential evolution of 5000
  points, and from 0.96 and 0.89 to 0.96 and 0.98 for `global_fit_loglike`
  after one of 20 000 points (not in the scripts).

**What stays too small.** Beyond the edge sigma still lacks most for
`himmelblau` (within two sigma: 0.31 with 4 inputs and 0.55 with 2),
`jet_spectrum` (0.33), `rotated_rosenbrock` and `michalewicz` with 2 inputs
(0.34 and 0.50), `global_fit_loglike` (0.50) and `gaussian_peaks` with 2
inputs (0.55).

* In most of these the kernel on the network's residual has nearly all the
  weight. Beyond the points that the network was trained on, its error
  grows much faster than at their edge, and neither the kernel nor the
  stream's own points show that. For `himmelblau` with 4 inputs the median
  error is 20 times as large 0.05 to 0.1 beyond the edge as inside, and
  1000 times as large 0.2 to 0.4 beyond it.
* `jet_spectrum` and `global_fit_loglike` change their character beyond the
  edge. The values of the first reach twice the range of the stream's
  there, and the second varies far more there than in most of the region
  of the stream.
* A place inside the cloud of points that the stream hardly sampled is not
  outside its neighbours. On slices through the minimum of `ackley` with 6
  inputs, after 40 000 uniform points, 29% of the errors on the plane are
  within two sigma, as before.

**Alternatives.** The same tests with one part changed, and the CRPS of the
late points relative to `StreamGP()`:

| | edge: away from the stream | CRPS | gap | CRPS | scanner | CRPS |
|---|---:|---:|---:|---:|---:|---:|
| `StreamGP()` | 0.82 | 1.00 | 0.86 | 1.00 | 0.89 | 1.00 |
| outside beyond what eight in ten of the last new points had | 0.80 | 1.01 | 0.87 | 1.01 | 0.87 | 1.00 |
| outside beyond 0.6 spreads, in every stream | 0.82 | 1.01 | 0.86 | 1.00 | 0.86 | 1.01 |
| outside beyond 1 spread, in every stream | 0.69 | 0.98 | 0.79 | 0.98 | 0.87 | 1.01 |
| the scale of sigma from the new points inside their neighbours only | 0.83 | 1.00 | 0.85 | 0.99 | 0.89 | 1.00 |
| the growth as the rate that covers 95% of the errors, each at its own distance or age | 0.85 | 1.04 | 0.88 | 1.03 | 0.90 | 1.02 |

* **A fixed distance** suits one kind of stream. One spread is the edge of
  the neighbours of a stream that moves, and 0.6 spreads that of a uniform
  stream with two inputs. With ten inputs the typical new point lies 0.6
  spreads from the centre of its neighbours.
* **The scale from the points inside only** makes two sigma cover 95% of
  the errors inside and outside the neighbours alike. Sigma is then a few
  percent smaller at most points, and in the test of section 9 0.25% and
  0.31% of the accepted predictions are wrong, in place of 0.14% and 0.19%.
* **The rate that covers the errors along the line** is steeper, since the
  errors just outside the neighbours ask for it. It gains most with two
  inputs (0.87 beyond the edge, against 0.78), for a CRPS that is 2 to 4%
  higher.

**What would show the error far from the points** (prototypes, not in the
code). Among the new points of a stream, the factor that sigma lacks is a
straight line in the distance from the centre of the neighbours: about 0.8
at 0.15 spreads, 1.1 at 0.7 and 1.4 at 1.1, in every kind of stream. Test
points beyond an edge lack factors of 3 to more than 60 at 1 to 3 spreads,
on the targets named above.

* **A learner on half of the region**, the points of an edge stream below
  the median of one input, tested on the stored points beyond it. Taking
  the larger of two inputs, the factor that sigma lacked there was within a
  factor of two of that beyond the whole region in 69% of 170 groups, and
  within three in 79%. Where sigma lacked more than a factor of 2 beyond
  the whole region, the half showed it in 85% of the groups.
* **The same test within one learner** did not show it for targets with
  more than two inputs: stored points beyond a plane predicted from the
  points on the other side with the learner's own network, with the kernels
  alone, or with the last layer of the network fitted again to the points
  on the allowed side.
* **The network's own uncertainty**, from its last layer as a linear model
  of its features, was 20 to 700 times smaller than the errors of
  `himmelblau` with 4 inputs beyond the edge.
* **A growth in units of the disagreement of the kernels**, the largest
  distance of a kernel's prediction from the mixture, covered more test
  points far from the scanner streams, and made the log score of the late
  points of the stream worse in every test.

## 13. Predictions beyond the points of the stream

What the learner predicts beyond the region of its stream, and what was
tried to make it continue a pattern there. The test is the edge test of
section 12: a uniform stream with a first input below 0.6, of 4000 points
or of 2000 with two inputs, and uniform test points grouped by how far
beyond 0.6 their first input is. The errors are rms errors in % of the
range of the target. The numbers of this section are from scratch scripts
and prototypes that are not in the repository.

`StreamGP()`, and the mean of the stream's targets as a prediction:

| target | inputs | inside | 0.05 to 0.1 beyond | 0.2 to 0.4 beyond | the mean, 0.2 to 0.4 beyond |
|---|---:|---:|---:|---:|---:|
| `eft_signal_strength` | 6 | 0.00 | 0.01 | 0.04 | 16 |
| `relic_density` | 4 | 0.21 | 0.33 | 0.71 | 12 |
| `resonance_xsec` | 4 | 0.49 | 0.28 | 1.5 | 17 |
| `neutralino_mass` | 4 | 0.00 | 0.06 | 3.4 | 23 |
| `dilepton_spectrum` | 4 | 0.34 | 2.8 | 7.3 | 37 |
| `jet_spectrum` | 4 | 0.00 | 2.4 | 20 | 42 |
| `global_fit_loglike` | 10 | 1.3 | 12 | 25 | 62 |
| `oscillation_probability` | 5 | 0.18 | 1.2 | 25 | 6.4 |
| `loop_decay_width` | 4 | 0.46 | 6.4 | 50 | 31 |
| `branching_ratio` | 5 | 2.7 | 16 | 73 | 29 |
| `gaussian_peaks` | 2 | 0.00 | 0.01 | 0.91 | 11 |
| `levy` | 2 | 0.16 | 4.1 | 20 | 21 |
| `himmelblau` | 2 | 0.05 | 0.67 | 26 | 23 |
| `eggholder` | 2 | 1.1 | 12 | 32 | 20 |
| `ackley` | 2 | 0.02 | 4.0 | 49 | 19 |
| `rastrigin` | 2 | 0.41 | 72 | 93 | 20 |
| `griewank` | 2 | 0.03 | 13 | 112 | 27 |
| `michalewicz` | 2 | 0.01 | 14 | 115 | 13 |
| `chirp` | 2 | 0.06 | 124 | 149 | 26 |

* **Beyond the points a prediction is that of the part that fitted best
  among them.** On a smooth target this is the network. For three of the
  ten physics targets the error 0.2 to 0.4 beyond the edge is below 2% of
  the range, and for five it is 20% or more.
* **A rippled target is not continued.** With two inputs the learner
  resolves the ripples among the points, with a Matern kernel whose length
  scale is two to three of them. Beyond the points that kernel overshoots.
  For `rastrigin`, `griewank`, `michalewicz` and `chirp` the error reaches
  the size of the range, four to nine times that of the mean of the
  stream's targets.
* **With four to six inputs** the ripples of `rastrigin`, `ackley`,
  `griewank` and `levy` are not resolved among 4000 points either (6 to 11%
  inside). Beyond the edge the error is then that of the mean (8 to 20%).
* **With the pattern given as coordinates** (section 10) the learner
  continues it. With each input as a point on a circle of its period, the
  error 0.2 to 0.4 beyond the edge is 0.3% for `rastrigin`, 0.2% for
  `griewank` and 6% for `ackley` with two inputs, and 0.06% for `eggholder`
  with the arguments of its two sines as points on circles. For `levy`,
  whose ripples change along the input, it is 17%, against 20% without.
  For `ackley`, `griewank` and `levy` sigma is then too small beyond the
  edge: a point there has neighbours at the same phase, and does not count
  as outside them.

**Periods found by the learner.** At 500, 1000, 2000 and 4000 points a
periodogram of the stored targets proposes one period per input: of the
targets minus a quadratic trend, and of the square of that, in which a
pattern that multiplies another shows at twice its frequency. The strength
of a peak does not tell a true period from a spurious one (true ones
explain 9 to 49% of what the trend leaves, spurious ones up to 19%), so a
proposal has to be tested. Four uses of the proposals, on 36 streams of
5000 points: a uniform stream and a differential evolution of nine physics
targets, and a uniform stream and a random walk of nine test functions.
The late error and the time are relative to `StreamGP()`, the error as a
geometric mean:

| | all 36 streams | the 18 of physics targets | worst stream | time |
|---|---:|---:|---:|---:|
| a second learner with the periods as coordinates learns the stored points again, and takes over if its error is below 0.3 of the first one's | 0.52 | 1.00 | 1.00 | 1.8 |
| three learners (plain, the periods as coordinates, an additive part as baseline), mixed by their sigma | 0.47 | 0.98 | 1.39 | 4.4 |
| the periods as two more inputs of the network, at once | 0.67 | 1.28 | 54 | 1.2 |
| the same, kept if the network with them has less than half the squared error on new points over a trial of 400 points | 0.52 | 0.99 | 1.02 | 1.2 |

* **Only rippled test functions gain**: `rastrigin` with 4 inputs (to less
  than 0.01 of the error), `ackley` and `levy` with 6, `michalewicz` with 5
  and `chirp` with 4. Of the 18 streams of physics targets none changes
  with the second learner and one with the trial (`jet_spectrum` under
  differential evolution, 0.84). With the three learners they scatter from
  0.74 to 1.39.
* **Without a test a spurious period does harm**: 54 times the late error
  for `jet_spectrum` under differential evolution, 3.7 times for
  `himmelblau` on a random walk and 2.3 times for
  `oscillation_probability`. In the trial the proposals that were kept had
  ratios of 0.02 to 0.49 and the others 0.60 and more, among these true
  periods of `levy` on a random walk at 0.60 and 0.64. The margin at the
  threshold is thin.
* **Far from the points the kernels need the periods too.** After 3000
  points of a random walk on `rastrigin` and of a nested sampling on
  `ackley`, with two inputs, the rms error over the whole square is 46% and
  2.5% with `StreamGP()`, 1.1% and 2.5% with the periods as inputs of the
  network only, 0.15% and 0.53% with the three learners, and 0.12% and
  0.20% with the periods given as coordinates.

**Other ways that were tried.**

* **Periodic units in the network** (`x + sin(a x)^2 / a`, with `a` of 1
  and of 3). 0.2 to 0.4 beyond the edge `rastrigin` with two inputs stayed
  at 67 to 86%, `griewank` fell from 112% to 25 to 67%, and `relic_density`
  rose from 0.8% to 1.1 to 1.2%. The training steps do not find the
  periods.
* **Features of a second network.** A network of twice the width is trained
  on 18 000 evaluations of the learner inside the region of the stream. The
  eight leading components of its last layer become new inputs of the
  learner's network, with weights of zero at first, and that network takes
  1500 more training steps. Error 0.2 to 0.4 beyond the edge, after 2000
  points for every target:

  | target | `StreamGP()` | 1500 more steps, no new inputs | with the features |
  |---|---:|---:|---:|
  | `rastrigin` (2 inputs) | 93 | 83 | 131 |
  | `ackley` (2) | 49 | 99 | 48 |
  | `griewank` (2) | 112 | 110 | 101 |
  | `levy` (2) | 20 | 19 | 76 |
  | `himmelblau` (2) | 26 | 29 | 23 |
  | `eggholder` (2) | 32 | 29 | 31 |
  | `relic_density` | 0.77 | 0.67 | 0.84 |
  | `resonance_xsec` | 1.4 | 1.3 | 1.1 |

  With the true period of `rastrigin` as the new inputs the error is 4%.
  The second network by itself is worse than the learner beyond the edge
  on the rippled targets (254% for `rastrigin`), and training the learner's
  network on the evaluations as well does not help.
* **The learner's values continued along a line.** From a test point a line
  runs to the centre of its neighbours. The learner is evaluated at 48
  steps of 0.01 along the part of it among the stored points, and these
  values are continued to the test point by a linear rule for the next
  value from the last 2 to 16, whose order is chosen on the line itself.
  On 12 targets this lowered the error 0.2 to 0.4 beyond the edge from 112%
  to 3.9% for `griewank` and from 92% to 25% for `rastrigin` (two inputs).
  0.025 to 0.05 beyond the edge it was worse than the learner on 10 of the
  12, and on the four physics targets it gained nothing (`resonance_xsec`
  1.5% to 13%, `oscillation_probability` 23% to 63%, 0.2 to 0.4 beyond).
  The error of the same rule on the last part of the line did not tell the
  good cases from the bad ones. A prediction takes 50 to 160 ms.
* **Directions along which the target stays the same** (`design.md`, open
  ideas). The fields `A x + b` along which the target does not change, or
  changes at a constant rate, are the right singular vectors with the
  smallest singular values of a matrix made of its gradients at 2000
  points. A singular value says how much the target still changes along the
  field, relative to a typical field.
  * From the gradients of the true function the smallest value is below
    0.0001 for `relic_density`, `branching_ratio` (the couplings scaled
    together), `jet_spectrum` and `rotated_rosenbrock` (along its curved
    valley), and 0.2 to 0.7 for `himmelblau` and `rastrigin`.
  * From differences of the learner's own evaluations, at steps of 0.03, it
    is also below 0.0001 for `jet_spectrum` and `rotated_rosenbrock`, and
    0.0009 for `relic_density`. For `branching_ratio` it is 0.02, close to
    the next ones, also after 40 000 points, and for `resonance_xsec` 0.04
    against 0.0009. There the learner is off by 0.5% of the range or more
    inside the region.
  * Test points moved along the fields with a value below 0.01, to a place
    among the stored points: for `jet_spectrum` the error falls from 21% to
    9.6% 0.2 to 0.4 beyond the edge and rises from 0.05% to 1.0% 0.025 to
    0.05 beyond it. For `relic_density` and `rotated_rosenbrock` it stays
    as it is.

**How many points this concerns.** Further than one spread from the centre
of their neighbours lie 1 to 2% of the points of a uniform stream, a
differential evolution and a nested sampling, 6% of those of a random walk
and 12% of those of a sweeping stream (12 to 15 streams of 5000 points of
each kind). In a scan a better prediction beyond the points can thus save
few evaluations.
