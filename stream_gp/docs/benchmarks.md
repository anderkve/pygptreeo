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
| `StreamGP()` | **0.29** | **0.20** | **0.69** | **0.55** | 0.78 | 0.96 | 0.2% |
| `StreamGP(network=False)` | 0.48 | 0.33 | 0.72 | 0.85 | 0.76 | 0.96 | **0.1%** |

The means contain a few very large gains: the median late error of `StreamGP`
is 0.48 of that of `GPTree()`, with a lower error in 40 of the 42 runs.
Against the best of the four tree configurations of each run the median is
0.83, with a lower error in 32 runs, and at 100 to 1000 points 1.00 (22
runs). Its largest losses to the best tree configuration are factors of 1.5
(`loop_decay_width`, sweeping) and 1.2. Over three seeds (126 runs) the late
error is 0.28 and the CRPS 0.19, with a lower late error than `GPTree()` in
121 runs.

By kind of stream, `StreamGP` relative to `GPTree()`:

| stream | late error | CRPS | error on uniform test points | coverage | coverage on the test points |
|---|---:|---:|---:|---:|---:|
| uniform | 0.35 | 0.25 | 0.33 | 0.78 | 0.77 |
| random walk | 0.25 | 0.17 | 1.15 | 0.78 | 0.78 |
| sweeping | 0.28 | 0.18 | 0.43 | 0.79 | 0.69 |

After a random walk the learner is no better than the tree away from the
stream.

The 12 fresh targets on the same streams (36 runs):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.68 | 0.89 | 2.3% |
| oblique leaves, neighbours | 0.66 | 0.72 | 0.92 | 0.82 | 0.68 | 0.90 | 1.7% |
| `'net'`, neighbours | 0.51 | 0.88 | 1.00 | 0.66 | 0.68 | 0.87 | 4.2% |
| `StreamGP()` | **0.10** | **0.08** | **0.66** | **0.25** | 0.74 | 0.95 | **0.1%** |

Its late error is below that of `GPTree()` in all 36 runs and below that of
the best of the three tree configurations in 35, with a median of 0.20 of
it. The one loss is a factor of 1.3 (`shekel`, random walk).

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
| held-out | de | 14 | 0.13 | 0.10 | 0.77 | 0.95 | 0.3% | 0.71 | 0.91 | 1.0% |
| | nested | 14 | 0.02 | 0.02 | 0.78 | 0.96 | 0.1% | 0.70 | 0.91 | 1.4% |
| | de, measured | 14 | 0.22 | 0.16 | 0.76 | 0.95 | 0.1% | 0.70 | 0.89 | 1.9% |
| | nested, measured | 14 | 0.24 | 0.17 | 0.77 | 0.95 | 0.1% | 0.69 | 0.89 | 1.9% |
| | random walk, measured | 14 | 0.33 | 0.26 | 0.78 | 0.95 | 0.2% | 0.72 | 0.91 | 1.9% |
| | all | 70 | 0.14 | 0.11 | 0.77 | 0.96 | 0.1% | 0.70 | 0.90 | 1.6% |
| fresh | de | 12 | 0.03 | 0.02 | 0.74 | 0.95 | 0.1% | 0.67 | 0.90 | 1.6% |
| | nested | 12 | 0.03 | 0.01 | 0.74 | 0.95 | 0.1% | 0.66 | 0.88 | 3.5% |
| | de, measured | 12 | 0.03 | 0.03 | 0.75 | 0.95 | 0.1% | 0.67 | 0.89 | 1.3% |
| | nested, measured | 12 | 0.06 | 0.04 | 0.74 | 0.95 | 0.1% | 0.66 | 0.88 | 1.7% |
| | random walk, measured | 12 | 0.25 | 0.20 | 0.74 | 0.95 | 0.2% | 0.67 | 0.89 | 2.7% |
| | all | 60 | 0.06 | 0.03 | 0.74 | 0.95 | 0.1% | 0.67 | 0.89 | 2.2% |

The late error of `StreamGP` is below that of `GPTree()` in 69 of the 70
held-out runs and in all 60 fresh ones. On uniform test points after the
stream its error is 0.44 and 0.17 of that of the tree.

Against the stronger configurations of the tree, on the held-out targets
with three of the five streams (de, nested measured and random walk
measured, 42 runs):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 0.90 | 1.6% |
| oblique leaves, neighbours | 0.75 | 0.72 | 0.87 | 0.91 | 0.71 | 0.90 | 1.8% |
| `'net'`, neighbours | 0.60 | 0.64 | 1.01 | 0.66 | 0.70 | 0.89 | 2.0% |
| `StreamGP()` | **0.21** | **0.16** | **0.71** | **0.49** | 0.77 | 0.95 | **0.2%** |

The late error of `StreamGP` is below that of the best of the three tree
configurations in 34 of these runs, with a median of 0.82 of it and largest
losses of factors of 1.4 (`loop_decay_width` on the random walk) and 1.3.

## 3. Emulator use

A point of the stream is evaluated, and given to the learner, only if the
predicted sigma is above a tolerance of 1% of the range of the target along
the stream; otherwise the prediction is used in its place. The first 50
points are always evaluated. The 130 runs of section 2, counted after the
first quarter of each stream:

| | not evaluated | of these, error above 2 tolerances | above 5 tolerances | worst run, above 2 tolerances | RMS error of these, in tolerances |
|---|---:|---:|---:|---:|---:|
| `GPTree()` | 59.0% | 12.1% | 5.8% | 100% | 8.3 |
| `StreamGP()` | 65.4% | 0.9% | 0.04% | 56% | 0.49 |
| `GPTree()`, 2% audited | 57.0% | 3.1% | 0.80% | 55% | 1.41 |
| `StreamGP()`, 2% audited | 64.4% | 0.28% | 0.03% | 5.7% | 0.37 |

"Audited" means that a random 2% of the points with a sigma below the
tolerance are evaluated all the same. Without audits a learner gets no
feedback once it stops evaluating. In the worst run of `StreamGP` without
audits (`neutralino_mass` under differential evolution) it stopped evaluating
after the first points and was off by 2.0 tolerances from then on, as was the
tree. With the audits, 12 of its 3644 unevaluated points in that run were
above 2 tolerances. Without audits, no unevaluated point of `StreamGP` was
above 2 tolerances in 65 of the 130 runs, and more than 5% were in 3 runs (56
runs for the tree). The worst run in the table is the worst of those with at
least 20 unevaluated points.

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
| `StreamGP()` | 96.2% | 0.24% | < 0.01% | 1.5% | 0.41 |
| `GPTree()`, 2% audited | 53.1% | 2.3% | 0.45% | 30% | 1.52 |
| `StreamGP()`, 2% audited | 94.0% | 0.22% | < 0.01% | 1.5% | 0.32 |

With the audits `StreamGP` evaluated 10 000 of the 100 000 points of a stream
on average, and the tree 50 200. In six of the runs `StreamGP` evaluated about
2500 points, of which 2000 are the audits. The tree evaluated nearly every
point of `active_peaks`, and of `ackley` on the uniform stream.

![Emulator use along streams of 100 000 points](figures/stream_gp_long_emulator.png)

## 4. Noise, number of inputs and long streams

With noise of 20% of the standard deviation of the target, declared to the
learner, on uniform streams of 13 held-out targets. Errors are against the
noise-free target, and so are the coverages:

| | late error | CRPS | coverage | within 2 sigma | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 0.83 | 0.96 | 0.4% |
| oblique leaves, neighbours | 0.92 | 0.98 | 0.84 | 0.96 | 0.3% |
| `'net'`, neighbours | 0.71 | 0.85 | 0.86 | 0.97 | 0.4% |
| `StreamGP()` | **0.70** | 0.81 | 0.90 | 0.98 | 0.0% |
| `StreamGP(noise_is_real=True)` | **0.70** | **0.64** | 0.82 | 0.96 | 0.6% |

Late error in % of the range of the target against the number of inputs, for
`GPTree()` / `'net'` with neighbours / `StreamGP()`, on uniform streams
(`step_ridge` with 6 inputs was a development target):

| target | 5 inputs | 10 inputs | 20 inputs | 40 inputs |
|---|---:|---:|---:|---:|
| active_peaks | 1.14 / 0.03 / **< 0.01** | 4.51 / 0.24 / **0.09** | 12.95 / 0.84 / **0.06** | 12.97 / 1.17 / **0.40** |
| levy | 9.80 / 6.93 / **2.57** | 13.09 / **9.73** / 10.76 | 15.34 / **11.32** / 11.46 | 15.37 / **11.55** / 13.31 |
| ackley | 6.31 / 5.40 / **5.25** | 8.92 / **6.18** / 6.60 | 13.86 / **6.69** / 7.50 | 15.76 / **8.09** / 10.16 |
| step_ridge | 3.72 / **1.38** / 1.51 | 7.00 / 1.73 / **1.07** | 11.91 / 1.93 / **1.82** | 15.20 / **4.58** / 6.38 |
| michalewicz | | | 17.13 / 19.24 / **17.13** | **14.31** / 16.13 / 15.43 |
| griewank | | | 11.41 / **0.56** / 0.78 | 14.71 / **1.55** / 4.51 |
| rastrigin | | | 15.08 / **11.77** / 11.83 | 15.08 / **12.32** / 13.00 |

With 20 and 40 inputs `StreamGP` is ahead of `GPTree()` in 13 of the 14 runs
and behind the hybrid in nine, by 1 to 40% in eight of them and by a factor
of 2.9 (`griewank`, 40 inputs).

**Long streams.** The errors of the long runs are given as relative errors,
`|prediction - value| / |value|`: the share of the predictions with a relative
error below 1% and below 0.1%.

After 40 000 points, over the last quarter of the stream, for `GPTree()` /
`'net'` with `steps_per_update=1` and neighbours / `StreamGP()`:

| target, stream | relative error below 1% | below 0.1% |
|---|---:|---:|
| eft_signal_strength, uniform | 96.6% / **100%** / **100%** | 39.7% / 94.4% / **100%** |
| eft_signal_strength, random walk | 94.6% / **100%** / **100%** | 34.8% / 85.8% / **99.9%** |
| dilepton_spectrum, uniform | 77.4% / 76.4% / **91.1%** | 58.4% / 49.4% / **76.5%** |
| dilepton_spectrum, random walk | 85.7% / 88.6% / **98.6%** | 67.9% / 56.5% / **92.8%** |
| active_peaks (10D), uniform | 9.8% / 87.7% / **99.9%** | 1.0% / 28.8% / **99.8%** |
| active_peaks (10D), random walk | 7.4% / **100%** / **100%** | 0.6% / 83.1% / **100%** |
| ackley (6D), uniform | 16.7% / 19.1% / **95.0%** | 1.6% / 1.7% / **21.8%** |
| ackley (6D), random walk | 68.6% / 99.0% / **99.7%** | 9.7% / 69.6% / **94.5%** |

After 100 000 points, over the last quarter of the stream, with the median
relative error, for `GPTree()` / `StreamGP()`:

| target, stream | relative error below 1% | below 0.1% | median relative error |
|---|---:|---:|---:|
| eft_signal_strength, uniform | 98.6% / **100%** | 52.4% / **100%** | 9.3e-4 / **1.2e-6** |
| eft_signal_strength, random walk | 97.1% / **100%** | 43.9% / **100%** | 1.2e-3 / **2.1e-6** |
| eft_signal_strength, differential evolution | 92.4% / **100%** | 44.9% / **99.6%** | 1.4e-3 / **5.7e-10** |
| dilepton_spectrum, uniform | 84.6% / **94.8%** | 67.5% / **83.6%** | 2.0e-4 / **1.3e-5** |
| dilepton_spectrum, random walk | 94.8% / **99.8%** | 85.3% / **98.4%** | 1.1e-5 / **2.8e-7** |
| dilepton_spectrum, differential evolution | 93.6% / **98.7%** | 78.4% / **95.9%** | 3.8e-5 / **1.4e-7** |
| active_peaks (10D), uniform | 12.7% / **100%** | 1.3% / **99.9%** | 4.8e-2 / **2.8e-8** |
| active_peaks (10D), random walk | 8.3% / **100%** | 0.8% / **100%** | 7.0e-2 / **2.0e-6** |
| active_peaks (10D), differential evolution | 8.1% / **100%** | 0.7% / **100%** | 7.0e-2 / **4.9e-8** |
| ackley (6D), uniform | 19.5% / **99.5%** | 1.9% / **47.7%** | 2.7e-2 / **1.1e-3** |
| ackley (6D), random walk | 78.4% / **99.1%** | 13.9% / **96.8%** | 4.3e-3 / **2.9e-5** |
| ackley (6D), differential evolution | 66.3% / **92.4%** | 13.7% / **19.1%** | 5.1e-3 / **2.8e-3** |
| step_ridge (20D), uniform | 5.5% / **91.6%** | 0.6% / **14.5%** | 9.9e-2 / **3.7e-3** |
| step_ridge (20D), differential evolution | 3.1% / **68.3%** | 0.3% / **8.5%** | 1.9e-1 / **6.5e-3** |

* Over the whole of the first 12 streams, the start included, 95.0% of the
  predictions of `StreamGP` have a relative error below 1% and 82.4% one below
  0.1%, as means over the streams. For the tree these are 58.2% and 28.6%.
* `dilepton_spectrum` passes through zero, where a relative error is large
  for any prediction: 3.5% of the uniform points have a value closer to zero
  than 1% of the range of the target. The differential evolution on `ackley`
  settles at its minimum, where the value falls to 0.004, against up to 7.5
  elsewhere: a relative error of 0.1% is an absolute error of 4e-6 there.
* Of the late errors of `StreamGP` on the first 12 streams 95 to 96% are
  within 2 sigma (85 to 94% for the tree) and 0.01 to 0.15% beyond 5 sigma
  (0.06 to 3.8%), except for `active_peaks` on the uniform stream with 0.9%.
* With 20 inputs the tree took 6.1 and 4.8 ms per point with a slowest call
  of about 1 s, and `StreamGP` 2.1 ms with a slowest call of 0.2 to 0.4 s and
  62 MB of memory (four runs at a time on four cores). Of the late errors of
  `StreamGP` 95% were within 2 sigma, but 1.0 and 1.6% beyond 5 sigma, against
  0.03 and 0.4% for the tree: this target has a jump across a plane, and the
  sigma of `StreamGP` is too small for the errors at the jump.
* A nested sampling of `eft_signal_strength` that is not stopped converges
  to a point: over the second half of its 100 000 points the inputs spread
  over 2e-6 of the box. Both learners stayed finite, with all relative errors
  there below 0.1%. Their median was 7e-13 for `StreamGP`, with 97% of the
  errors within 2 sigma, and 2e-8 for the tree, with 93%.
* The time per point along such streams is in section 6.

The same shares along the first 12 streams, in batches of 1000 points:

![Relative error below 1% along streams of 100 000 points](figures/stream_gp_long_1pct.png)

![Relative error below 0.1% along streams of 100 000 points](figures/stream_gp_long_01pct.png)

## 5. Several outputs

Four held-out targets with the same four inputs as the outputs of one
learner (`dilepton_spectrum`, `jet_spectrum`, `loop_decay_width` and
`neutralino_mass`), on a uniform stream and on two scans whose energy is the
sum of the "measured" energies of the four (section 2). Late error
relative to `GPTree(n_outputs=4)`, as the geometric mean over the outputs,
and the time per point for an update and a prediction:

| | uniform | de | nested | within 2 sigma | ms per point |
|---|---:|---:|---:|---:|---:|
| `GPTree(n_outputs=4)` (`'independent'`) | 1.00 | 1.00 | 1.00 | 0.84 to 0.97 | 4.3 to 5.2 |
| `GPTree(n_outputs=4, output_model='shared')` | 1.78 | 2.61 | 1.72 | 0.81 to 0.95 | 1.4 to 1.7 |
| four `StreamGP()` | 0.30 | < 0.01 | 0.02 | 0.94 to 0.96 | 6.4 to 6.5 |
| `StreamGP(n_outputs=4)` | **0.24** | < 0.01 | 0.02 | 0.94 to 0.96 | 2.7 to 2.8 |
| `StreamGP(n_outputs=4, network=False)` | 0.95 | 0.02 | 0.18 | 0.94 to 0.96 | 0.8 to 0.9 |

The times are for four runs at a time on four cores. The outputs of one
`StreamGP` share the kernels. This is as accurate here as a learner per
output, at less than half its time. Up to 32 outputs have a network each;
with more outputs, 8 networks learn components of the outputs (section 8).

## 6. Cost, memory and the memory limit

Milliseconds per point for an update + a prediction, one thread on an idle
machine, on uniform streams of 3000 points of `ackley`:

| inputs | `GPTree()` | `'net'`, `steps_per_update=1`, neighbours | `StreamGP()` | `StreamGP(network=False)` |
|---:|---:|---:|---:|---:|
| 6 | 0.89 + 0.17 | 7.8 + 1.1 | 1.14 + 0.81 | 0.56 + 0.46 |
| 10 | 1.76 + 0.18 | 8.4 + 1.2 | 1.16 + 0.84 | 0.57 + 0.48 |
| 20 | 3.84 + 0.19 | 10.4 + 1.3 | 1.23 + 0.93 | 0.65 + 0.56 |
| 40 | 11.9 + 0.19 | 18.2 + 1.4 | 1.39 + 1.19 | 0.74 + 0.68 |

Repeated runs differed by about 10%, and by 30% for the tree with 40 inputs.

![Time per point](figures/stream_gp_time.png)

* Over 100 000 points with 6 inputs the times were 1.00 + 0.18 ms for
  `GPTree()` and 0.79 + 0.91 ms for `StreamGP()`. On the points of a
  differential evolution scan (`relic_density`, 4 inputs, 100 000 points) they
  were 1.36 + 0.20 ms and 0.78 + 0.88 ms.
* An update of `StreamGP` costs more during the first 1000 points, which are
  used for training again: 2.0 ms. After them it costs 0.8 ms, also at
  100 000 points. Of this, about 0.15 ms is the stored point that is
  predicted again for every 8 updates, for the growth of sigma with the age
  of the neighbours.
* A prediction of `StreamGP` took 0.8 ms over the first 1000 points, 0.9 ms
  from there to 10 000 and 1.0 ms over the last 10 000 of 100 000.
* Its slowest single call took 66 to 81 ms, when the cells of the neighbour
  search are made again (100 ms with 10 inputs). That of the tree took 180 to
  210 ms, for the fit of a leaf.
* A search among 100 000 points with 6 inputs takes 0.07 ms when all points
  are in cells, and 0.9 ms when half of them were stored after the cells were
  made (0.19 and 2.5 ms with 20 inputs). Making the cells takes 76 ms (158
  ms). This is why the cells are made again when 2500 points are new.
* With 6 inputs `StreamGP` takes 0.32 kB per point at 5000 points and 24 MB
  after 100 000 points, in memory and in a saved file. `GPTree()` takes 2 kB
  per point: 215 MB after 100 000 points, and 186 MB in a saved file.

**The memory limit.** Streams of 8000 points of four development targets
(`relic_density`, `resonance_xsec`, and `gaussian_peaks` and `step_ridge`
with 6 inputs) with room for 2000 points, for several rules to choose the
tenth of the points that is dropped at the limit. Late error relative to the
learner without a limit, as the geometric mean over the targets:

| the points that are dropped | de | nested, measured | random walk | uniform | all | error on uniform test points |
|---|---:|---:|---:|---:|---:|---:|
| longest unused as a neighbour | 2.34 | 1.26 | 1.88 | 1.36 | 1.66 | 2.17 |
| the oldest | 1.45 | 1.24 | 1.59 | 1.26 | 1.38 | 2.11 |
| random | 1.71 | 1.22 | 1.37 | 1.16 | 1.35 | 1.40 |
| predicted most accurately on arrival | 3.16 | 0.87 | 1.10 | 0.97 | 1.31 | 0.80 |
| the same, of all but the newest quarter | 2.34 | 0.90 | 1.13 | 0.89 | 1.21 | 0.91 |
| half most accurate, half random (in use) | 1.17 | 1.07 | 1.21 | 0.93 | **1.09** | 1.04 |

The coverage (0.76 to 0.77) and the time per point did not change with a
limit.

## 7. What each part adds, and alternatives

Late error relative to `StreamGP()` on three sets of development runs: 15
with 3 to 6 inputs on uniform, random-walk and sweeping streams, 45 on
scanner streams, and 12 with 20 and 40 inputs on uniform streams. Differences
of a few percent are within the noise of these comparisons.

Parts of the learner switched off:

| switched off | 3 to 6 inputs | scanner streams | 20 and 40 inputs |
|---|---:|---:|---:|
| the grid of length scales and noise terms at the start | 1.04 | 0.98 | 0.98 |
| the common matrix `L` at 200 points | 1.06 | 1.19 | 1.00 |
| the training on stored points in the first 1000 | 1.04 | 1.02 | 1.00 |
| these three together | 1.07 | 1.13 | 1.00 |
| the Matern 3/2 kernel | 1.09 | 1.05 | 1.01 |
| both kernels for the target function | 1.25 | 1.36 | 1.03 |
| the separate treatment of the third kernel in the training | 1.16 | 1.08 | 1.00 |
| the weighting of the neighbour metric by the use of the kernels | 0.99 | 1.04 | 1.00 |
| the scaling of each kernel's sigma at the neighbours | 1.00 | 1.00 | 1.00 |
| the least share of a point for each kernel in the training | 1.01 | 1.03 | 1.00 |

* The three parts for the start matter most early on. Without them the error
  over points 100 to 1000 is 1.42 and 1.26 times as high on the first two
  sets.
* Without the scaling of each kernel's sigma, more errors are far outside
  sigma: 0.38% against 0.29% beyond 5 sigma on the first set, and 0.41%
  against 0.25% on the second. In the emulator test of section 3 without
  audits, 0.54% of the unevaluated points are then above 5 tolerances,
  against 0.04%.
* With many inputs the network does most of the work, and no single part
  matters much.
* The least share of a point matters for a kernel of another kind than the
  two default ones, which otherwise stops learning (below, and section 8).
  It is the last row: the other rows, and the table of alternatives, were
  measured without it.

Alternatives:

| alternative | 3 to 6 inputs | scanner streams | 20 and 40 inputs |
|---|---:|---:|---:|
| learning rate of the kernels 0.01, in place of 0.03 | 1.02 | 1.15 | 1.00 |
| learning rate 0.02 | 1.02 | 1.02 | 1.00 |
| learning rate 0.05 | 1.05 | 1.04 | 1.00 |
| learning rate 0.08 | 1.05 | 1.06 | 1.00 |
| Matern 1/2 in place of 3/2 | 1.14 | 1.04 | 1.00 |
| squared exponential in place of 5/2, for the target function | 1.01 | 1.01 | 1.00 |
| rational quadratic in place of 5/2, for the target function | 1.03 | 1.03 | 1.00 |
| squared exponential as the third kernel | 1.06 | 1.06 | 1.00 |
| Matern 3/2 as the third kernel | 1.02 | 1.07 | 1.00 |
| a fourth kernel, squared exponential | 1.01 | 1.00 | 0.99 |
| the same, with the least share of a point for each kernel | 0.94 | 0.96 | 0.99 |
| a fourth kernel, Matern 1/2 | 0.99 | 1.02 | 0.99 |
| two Matern 5/2 kernels for the target function | 1.11 | 1.05 | 1.00 |
| the same, one started at half the length scales | 1.09 | 1.05 | 1.00 |
| the same, one started at twice the length scales | 1.03 | 1.06 | 1.00 |
| two Matern 3/2 kernels, one started at half the length scales | 1.02 | 1.10 | 1.00 |
| in the training, full weight of a point to both kernels for the target function | 1.07 | 1.04 | 1.00 |
| more weight to the worse of the two | 1.12 | 1.09 | 1.00 |
| softer sharing of a point between the two | 0.95 | 0.97 | 1.00 |
| sharper mixing weights (0.2 in place of 0.05) | 0.98 | 0.98 | 1.03 |
| sigma scaled to 68% of the last errors only | 1.00 | 1.00 | 1.00 |
| 100 neighbours in place of 64 | 1.01 | 0.94 | 1.02 |
| tanh units in the network | 1.20 | 1.14 | 1.37 |
| 64 units per layer in place of 48 | 1.05 | 1.00 | 0.95 |
| 96 units per layer | 1.05 | 0.97 | 0.89 |

* **Learning rate.** On the fresh targets, the held-out scanner streams and
  the fresh scanner streams, a rate of 0.02 gives 0.98, 1.01 and 0.94, with an
  error over points 100 to 1000 that is 4 to 10% higher, and a rate of 0.05
  gives 1.00, 1.02 and 1.03. On four streams of 100 000 points, rates of 0.01
  and 0.1 change the share of the late predictions with a relative error
  below 0.1% by less than 2 points, except on `ackley` under differential
  evolution (28% with 0.01, 19% with 0.03 and 18% with 0.1).
* **Kernels.** A fourth kernel takes 15% more time per point. Without the
  least share, a squared exponential kernel is given the length scales of a
  Matern kernel at 200 points. These are too long for it, so it is hardly
  used and no longer trained. With the least share it lowers the error by 4
  to 6% on the first two sets (`kernels=('matern32', 'matern52', 'rbf')`).
  Two kernels of
  the same kind with no other difference are copies of each other. If the
  second kernel is chosen afterwards for each run, as the best of Matern 5/2,
  squared exponential and rational quadratic, the error is 0.97, 0.93 and
  1.00. This bounds what a smoothness that is learned could gain.
* **Softer sharing** in the training gives 0.99 on the fresh targets, 1.01
  and 0.98 on the fresh and the held-out scanner streams, and 0.96 on the
  held-out targets with 5 to 40 inputs. Other degrees of softness give 0.97
  to 1.01 on the first set and 0.96 to 1.12 on the second.
* **Sigma scaled to 68% of the last errors only.** Of the late errors 92 to
  93% are then within 2 sigma, and 0.49%, 0.93% and 0.18% beyond 5 sigma on
  the three sets, against 0.29%, 0.25% and 0.09%.
* **Time.** 100 neighbours take 45 to 55% more time per point, 64 units per
  layer up to 10% more, and 96 units 20 to 30% more.
* **A second score in the mixing weights**, for how well each kernel
  predicted the nearer half of the neighbours when they arrived, together
  with a term in the gradient that keeps the length scales from falling far
  below the distance of the neighbours: 1.03 on the held-out targets (126
  runs), 1.00 on the fresh ones, 0.98 with noise, 1.05 with 5 to 40 inputs,
  and 0.99 on the scanner streams of both sets.
* **Leaves with kernels of their own**, measured with an earlier version of
  the learner. A tree divided the points into leaves of at most 512. Each
  leaf had its own copy of the two Matern 5/2 kernels, trained on the
  predictions whose neighbours lay in the leaf and mixed with the shared
  kernels. On the development, held-out and fresh targets, on the streams of
  sections 1 and 2, the late error was 0.93 to 0.99 of that without
  leaves in the geometric mean, with a median of 0.95 to 1.00, at 40% more
  time per point.

**A periodic input as a point on a circle** (`research/periodic.py`). An
input with a known period is given as it is, or as the two coordinates of a
point on a circle with the period as its circumference. NRMSE of the last
quarter of 5000 predictions:

| target | as it is | on a circle |
|---|---:|---:|
| `oscillation_probability`, uniform stream (`delta_CP`, one period in its range) | 2.8e-3 | 4.2e-3 |
| the same on a random walk | 1.0e-3 | 1.1e-3 |
| 4 inputs, one period of the first in its range | 3.1e-6 | 2.0e-6 |
| 4 inputs, four periods | 4.5e-5 | 2.6e-6 |
| 6 inputs, four periods | 1.3e-2 | 7.0e-5 |

It lowers the error 17 and 185 times where the target goes through four
periods within the range of the input, and changes little with one.

## 8. Curves as outputs

The streams of section 10.1 of the tree's benchmarks: 800 curves of a family
on a grid of 48 to 128 points, with three or four parameters as the inputs,
each predicted before it is learned (`research/curves.py`). NRMSE of the last
400 predictions, as the geometric mean of three seeds. `StreamGP` has
`kernels=('matern32', 'matern52', 'rbf')` and no networks, and the tree has
Matern 5/2 leaves (section 10.8 there):

| family | points in x | `StreamGP` | with its default kernels | with networks | tree, `'shared'` | tree, `'aligned'` |
|---|---:|---:|---:|---:|---:|---:|
| `matter_power` | 64 | 4.6e-6 | 4.5e-6 | **4.4e-6** | 1.4e-5 | 1.4e-5 |
| `eft_distribution` | 48 | **2.6e-6** | 7.8e-6 | 2.8e-6 | 2.8e-6 | 2.8e-6 |
| `jet_spectrum` | 64 | 4.6e-5 | 8.5e-5 | 5.1e-5 | **1.3e-5** | **1.3e-5** |
| `dust_sed` | 64 | 1.2e-6 | 2.4e-6 | **1.1e-6** | 3.0e-6 | 3.0e-6 |
| `z_lineshape` | 64 | **4.5e-6** | 2.3e-5 | **4.5e-6** | 3.6e-5 | 2.1e-5 |
| `zprime_spectrum` | 128 | 6.7e-3 | 6.7e-3 | 6.8e-3 | 8.8e-3 | **2.2e-3** |
| `kinematic_edge` | 64 | 1.5e-3 | 2.0e-3 | 1.7e-3 | **8.2e-4** | **8.2e-4** |
| `kinematic_edge`, 128 points | 128 | 1.6e-3 | 2.1e-3 | 1.7e-3 | 8.5e-4 | **4.8e-5** |
| `oscillation_probability` | 96 | **1.0e-4** | 3.5e-4 | 1.1e-4 | 5.2e-4 | 5.2e-4 |
| `cmb_peaks` | 128 | **1.2e-5** | 3.3e-5 | 1.3e-5 | 3.8e-5 | 2.3e-5 |
| `form_factor` | 96 | **3.5e-3** | **3.5e-3** | 3.7e-3 | 4.4e-3 | 4.4e-3 |
| `ringdown` | 128 | **1.1e-4** | 4.8e-4 | 1.6e-4 | 1.1e-3 | 3.7e-4 |
| `peak_counts_mc` | 60 | 8.0e-3 | 7.9e-3 | 5.8e-3 | **3.7e-3** | **3.7e-3** |

* **The squared exponential kernel halves the error.** With the two default
  kernels the error is 1.9 times as high in the geometric mean, and 3 to 5
  times on four families. It is the same on `matter_power`,
  `zprime_spectrum`, `form_factor` and `peak_counts_mc`.
* **Against `'aligned'` the error is the same in the geometric mean** (1.01),
  and it differs by family. It is 1.9 to 5 times lower on six families, and
  1.1 to 1.3 times lower on two more. It is 3 times higher on
  `zprime_spectrum`, 1.8 times on `kinematic_edge` and 32 times with 128
  grid points: a narrow peak or a sharp edge that moves across the grid
  needs an alignment, which `StreamGP` does not have (`design.md`,
  "Tried and dropped"). It is also 3.6 times higher on `jet_spectrum` and
  2.1 times on the noisy `peak_counts_mc`.
* **Against `'shared'`** the error is 1.65 times lower in the geometric mean,
  and lower on nine families. With the tree's default Matern 3/2 leaves the
  factors are 4.9 for `'shared'` and 2.8 for `'aligned'`.
* **Networks make no difference with three or four inputs**: 1.04 in the
  geometric mean, and 0.73 to 1.46 by family, where both ends come from a
  single seed.
* **Coverage** of the exact curves is 0.69 to 0.80, against 0.64 to 0.67 for
  the tree, and 0.95 for the noisy ones.
* **Time**, with one run at a time: an update takes 1.7 to 3.5 ms and a
  prediction 0.7 to 1.5 ms. With networks they take 4.8 to 7.7 ms and 1.6 to
  2.7 ms. The tree takes 3.4 to 9.1 ms and 0.2 to 0.3 ms with `'shared'`, and
  6.2 to 22 ms and 0.2 to 3.2 ms with `'aligned'`.

More inputs, with 3000 curves and two seeds. `eft_10d` and `eft_20d` are a
distribution on 48 bins that is quadratic in 10 and 20 coefficients, and
`eft_width_10d` and `eft_width_20d` the same divided by a total width that
depends on the coefficients. NRMSE of the last 1500 predictions:

| family | inputs | `StreamGP` | with networks | tree, `'shared'` | with the additive GP | with `'net'` |
|---|---:|---:|---:|---:|---:|---:|
| `eft_distribution_6d` | 6 | 1.2e-5 | 5.3e-6 | 4.4e-5 | **1.8e-6** | 1.1e-4 |
| `zprime_spectrum_6d` | 6 | 3.0e-3 | **2.5e-3** | 3.5e-3 | 3.6e-3 | 4.0e-3 |
| `eft_10d` | 10 | 2.7e-3 | 1.1e-4 | 1.1e-3 | **2.8e-6** | 6.5e-4 |
| `eft_20d` | 20 | 3.4e-2 | 2.1e-3 | 3.4e-2 | **1.0e-5** | 3.3e-3 |
| `eft_width_10d` | 10 | 5.3e-3 | **2.8e-4** | 6.2e-3 | 1.8e-3 | 6.9e-4 |
| `eft_width_20d` | 20 | 3.4e-2 | **3.1e-3** | 3.4e-2 | 5.3e-3 | 3.8e-3 |

* **With 10 and 20 inputs the networks lower the error 11 to 25 times.**
  There are 8 of them, for the leading principal components of the curves.
* **The components are for curves.** With 12 unrelated functions of 10
  inputs as the outputs, 8 networks for components had 10 times the error of
  a network per output, which up to 32 outputs get.
* **The additive GP of the tree is exact for a quadratic** (section 10.7
  of the tree's benchmarks),
  and 40 to 200 times more accurate than `StreamGP` with networks on
  `eft_10d` and `eft_20d`. Where the distribution is not a polynomial,
  `StreamGP` with networks has an error 1.7 to 6.4 times lower than the tree
  with the additive GP, and 1.2 to 2.5 times lower than with `'net'`.
* **Time** on `eft_10d`, with one run at a time: an update takes 0.9 ms and a
  prediction 1.0 ms, and 3.7 ms and 2.1 ms with networks. The tree takes 5.9
  ms and 0.2 ms, 56 ms and 1.6 ms with the additive GP, and 14 ms and 2.4 ms
  with `'net'`.
* **The components are computed again as the curves come in.** On a stream
  whose region moves through the input space, the error of
  `zprime_spectrum_6d` was 20% lower than with the components of the first 30
  curves, and the same on two other families.
* **Without the least share of a point** in the training (section 7), the
  error with the three kernels is 1.15 times as high in the geometric mean
  over the twelve families without the 128-point edge: 2.6 times on `ringdown`, 1.5 on
  `oscillation_probability` and `jet_spectrum`, and 0.9 to 1.2 on the others.

**The grid coordinate as an input.** The streams of the first table with a
single-output `StreamGP()` that has the parameters and the grid coordinate as
its inputs, and gets each grid point of a curve as a data point (`grid` and
`grid_together` in `curves.py`). The points of the first ten curves are added
in random order. From then on a curve is predicted, and its points are added
one by one or with `batch_update(..., together=True)`:

| family | the curve as outputs | grid as an input, points one by one | added together | tree, `'aligned'` |
|---|---:|---:|---:|---:|
| `matter_power` | 4.6e-6 | **2.8e-6** | 3.9e-6 | 1.4e-5 |
| `eft_distribution` | 2.6e-6 | **5.9e-7** | 6.3e-7 | 2.8e-6 |
| `jet_spectrum` | 4.6e-5 | 7.6e-5 | 1.8e-5 | **1.3e-5** |
| `dust_sed` | 1.2e-6 | **3.7e-7** | 4.8e-7 | 3.0e-6 |
| `z_lineshape` | 4.5e-6 | **5.0e-8** | 8.8e-8 | 2.1e-5 |
| `zprime_spectrum` | 6.7e-3 | 7.6e-3 | **7.0e-4** | 2.2e-3 |
| `kinematic_edge` | 1.5e-3 | 1.2e-4 | **9.2e-5** | 8.2e-4 |
| `kinematic_edge`, 128 points | 1.6e-3 | 3.2e-4 | 2.7e-4 | **4.8e-5** |
| `oscillation_probability` | **1.0e-4** | 7.1e-4 | 1.5e-3 | 5.2e-4 |
| `cmb_peaks` | **1.2e-5** | 3.0e-5 | 7.0e-5 | 2.3e-5 |
| `form_factor` | **3.5e-3** | 5.1e-3 | 5.3e-3 | 4.4e-3 |
| `ringdown` | **1.1e-4** | 1.6e-2 | 1.2e-2 | 3.7e-4 |
| `peak_counts_mc` | 8.0e-3 | 2.0e-3 | **1.9e-3** | 3.7e-3 |

* **Added together, the error is lower than with the curve as outputs on
  nine families**: 51 times on `z_lineshape`, 16 and 6 times on
  `kinematic_edge`, 10 times on `zprime_spectrum` and 1.2 to 4.2 times on
  five others. It is higher where the curve oscillates along the grid: 6
  times on `cmb_peaks`, 15 on `oscillation_probability` and 110 on
  `ringdown`.
* **Against `'aligned'`** it is 3.2 times lower on `zprime_spectrum` and 5.6
  times higher on `kinematic_edge` with 128 points. There it is 9e-5 on two
  seeds and 2.4e-3 on the third, where one curve is off by 3.6% of the
  range, with a sigma of that size.
* **One by one**, the error on `zprime_spectrum` is no lower than with the
  curve as outputs, and coverage is 0.46 to 0.66 on eight of the twelve
  exact families. Added together it is 0.72 to 0.79.
* **Without the ten mixed curves at the start**, the error stays at half the
  range of the family or more (`z_lineshape` and `zprime_spectrum`).
* **With 10 inputs** (`eft_width_10d`, 3000 curves, two seeds) the error is
  4.5e-4 added together and 5.1e-3 one by one, against 2.8e-4 for the curve
  as outputs with networks.
* **Time**, with one run at a time over 200 curves: a curve of 64 grid
  points takes 40 ms to predict and 85 ms to add, and one of 128 points 87 ms
  and 170 ms. With the curve as outputs these are 0.8 to 1.5 ms and 1.7 to
  3.5 ms.
* **Parts of 128.** With 2000 points added together as one part, the kernels
  take 250 steps on predictions made before the batch, and the error on new
  points was 8e-4 against 8e-7 with the points added one by one. In parts of
  128 it is 8e-7.

## 9. Regions the stream has left

The kernels and the network are shared by all points and keep learning from
the new ones, so predictions change where no new point arrives
(`research/left_regions.py`). The test is the stream of the README's
animation: a cluster of points moves through a 2D input space for 825
points. Then 19 175 points arrive in the small region where it ended. Means
over 8 seeds, at the places further than 0.3 from that region:

| the 19 175 points | rms relative error at the places that were below 1%: before | after | still below 1% | all places below 1%: before | after |
|---|---:|---:|---:|---:|---:|
| every point learned | 0.21% | 1.36% | 94.5% | 69.6% | 69.2% |
| emulator use | 0.21% | 0.63% | 96.6% | 69.6% | 69.1% |
| emulator use, checks that pass only stored | 0.21% | 0.27% | 99.1% | 69.6% | 69.5% |

"Emulator use" is that of section 3, with a tolerance of 1% of the value and
2% of the accepted points checked. In the last row a checked point whose
prediction was within the tolerance is added with `train=False`.

* About one in twenty of the places that were accurate is no longer, and
  about as many others have become accurate: the share of all places below
  1% hardly changes.
* In emulator use the learner gets about 370 of the 19 175 points, and the
  predictions change less.
* With the checks that pass only stored, the kernels and the network stay as
  they are, and so do the predictions.

Then the stream returns: 3000 points spread like the first 825, in emulator
use. Of the predictions that are accepted:

| before the return | points asked for | wrong by more than the tolerance | by more than 3 tolerances |
|---|---:|---:|---:|
| no points in the small region | 7.1% | 0.32% | 0.06% |
| 19 175 points, every point learned | 7.6% | 0.05% | < 0.01% |
| 19 175 points in emulator use | 6.2% | 0.16% | < 0.01% |
| the same, checks that pass only stored | 6.3% | 0.15% | 0.01% |

The time in the small region does not raise the share of wrongly accepted
predictions. Without the growth of sigma with the age of the neighbours
(`design.md`), the last two rows are 0.32% and 0.42%, with 0.06% and 0.11%
wrong by more than 3 tolerances: sigma is scaled to the last errors, which
come from the small region, and is then too small elsewhere.

