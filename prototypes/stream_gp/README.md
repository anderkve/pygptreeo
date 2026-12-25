# StreamGP

A prototype of an online regressor that keeps no fitted GPs. It has one memory
of all points and conditions every prediction on the stored points nearest to
the query. A tree only says which kernels to use where. The `pygptreeo` package
does not use it.

```python
from stream_gp import StreamGP

learner = StreamGP(d=6)
for x, y, sigma in stream:              # one point at a time
    mean, std = learner.predict(x)
    learner.update(x, y, sigma)
```

`sigma` covers the observed values. With `noise_is_real=True`, for targets
that do have the declared noise, it is that of the noiseless function.

## Method

**Nothing is stored but the points.** A prediction solves one GP of the 64
nearest points. No factorisation is kept, so the kernels and the network below
can change with every point and all predictions use the latest version. In
`GPTree`, a changed kernel or global mean means refitting leaves.

**The kernels learn from the predictions of new points.** Each new point is
predicted before it is stored. The gradient of the log density of that
prediction, a Student t since the amplitude is integrated out, trains the kernel. This is
the quantity the learner is judged on, and it costs little more than the
prediction itself. All points train the same kernels, so a full
metric `L` in `|(x - x') L|` can be learned from few points. The step is `L <- L (1 + S)`, with `S` in the coordinates of
the kernel, so it does not depend on the units or on a rotation of the inputs.

**The kernels are mixed at every query.** Two model the target (Matern 3/2 and
5/2) and one the residual of the network (Matern 5/2). Their weights come from
how well each describes the neighbours when these are left out in turn, and
from how well it predicted those neighbours when they arrived. The second part
protects against the network, which has been trained on the neighbours and
makes their residuals look too small. The weights are soft: one kernel rarely
gets more than 95% of the weight.

**Leaves have kernels of their own.** A tree divides the points into leaves of
at most 512, by cuts across the direction in which a leaf's points spread most
in the metric of its kernels. A leaf has its own version of the two Matern 5/2
kernels. It starts as a copy of that of the leaf that was cut (the first two
leaves copy the kernels above), learns from the predictions whose neighbours
lie in the leaf, and is drawn back to the copy it started from, less so the
more points the leaf has seen. At a query the kernels of the leaves are
averaged by the share of the neighbours in each leaf, so they change gradually
across a cut. The result is mixed with the kernels above like any other
kernel. `leaf_size=None` turns the leaves off.

**The network is small and trained with second-order steps.** It has three
layers of 48 units. For every six points it takes one damped Gauss-Newton step
on 192 stored points, with momentum. The damping is the squared error of the newest points before they are
trained on, so that it falls as the network improves and stays at the noise
level for noisy targets.

**Sigma is calibrated locally.** The sigma of each kernel is scaled so that it
covers 68% of the errors the kernel made at the query's neighbours when they
arrived, and that of the mixture so that it covers 68% of its errors at the
last 200 points. Beyond the neighbours it grows with the distance from their
centre, by a slope learned from the last predictions made there.

**Extrapolation is limited.** A prediction leaves the range of the targets seen
so far by at most the width of that range.

`stream_gp.py` has the kernels and the learner, `network.py` the network and
`nearest.py` the search for neighbours.

## Results

Every point is predicted before the learner gets it, on streams that are
uniform, follow a random walk or sweep through one input, with 5000 points
unless stated. There are three sets of targets:

* nine **development** targets (`DEV` in `bench.py`), on which all settings
  were chosen;
* 14 **held-out** targets from `examples/`, first run after the first version
  was committed. The leaves were added after these runs had been studied;
* 12 **fresh** targets (`fresh_targets.py`), standard test functions that were
  set aside before the leaves were built and first run after the version with
  leaves was committed.

"Late" is the last quarter of the stream, and CRPS a score of the prediction and
its sigma together. Errors and CRPS are relative to `GPTree()` with its
defaults, as geometric means over the runs; lower is better.

### Held-out targets

42 runs (one seed, all kinds of streams):

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | coverage on test points | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 | 0.69 | 1.7% |
| oblique leaves (1) | 0.72 | 0.65 | 0.80 | 0.87 | 0.71 | 0.68 | 1.5% |
| network, `steps_per_update=1` (1) | 0.66 | 0.63 | 1.12 | 1.02 | 0.70 | 0.54 | 2.4% |
| network, trained at once (1) | 0.56 | 0.60 | 1.05 | 0.84 | 0.71 | 0.54 | 2.6% |
| **StreamGP** | **0.31** | **0.20** | **0.68** | **0.54** | 0.70 | 0.67 | 0.8% |
| StreamGP without leaves | 0.33 | 0.21 | 0.68 | 0.59 | 0.70 | 0.64 | 0.8% |
| StreamGP without the network | 0.44 | 0.29 | 0.69 | 0.70 | 0.70 | 0.69 | 0.9% |
| StreamGP, one Matern 3/2 kernel only, no leaves | 0.60 | 0.46 | 0.79 | 0.95 | 0.70 | 0.68 | 0.7% |

(1) With `predict_from='neighbours'`; the network is `global_mean='net'`.

* The means contain a few very large gains. The median late error is 0.54 of
  that of `GPTree()`, and 0.79 of that of the best of the four pygptreeo
  configurations in each run, which StreamGP beats in 33 of the 42 runs.
* Over three seeds (126 runs) the late error is 0.30 and the CRPS 0.20 of those
  of `GPTree()`, with a lower late error in 97% of the runs.
* With 20% noise (13 runs) the late error is 0.73, against 0.71 for the network
  trained at once, and the CRPS 0.80 against 0.85.

### Fresh targets

36 runs (one seed, all kinds of streams). "Before" is the learner of commit
`6fe346d`, without leaves and with weights four times sharper.

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | coverage on test points | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.68 | 0.62 | 2.3% |
| oblique leaves (1) | 0.66 | 0.72 | 0.92 | 0.82 | 0.68 | 0.57 | 1.7% |
| network, trained at once (1) | 0.51 | 0.88 | 1.00 | 0.66 | 0.68 | 0.50 | 4.2% |
| **StreamGP** | **0.15** | **0.12** | **0.68** | **0.31** | 0.69 | 0.69 | 0.2% |
| StreamGP without leaves | 0.15 | 0.12 | 0.68 | 0.31 | 0.69 | 0.70 | 0.3% |
| StreamGP before | 0.16 | 0.13 | 0.68 | 0.32 | 0.72 | 0.69 | 0.2% |

The late error is below that of `GPTree()` in 35 of the 36 runs, and below that
of the best of the three pygptreeo configurations in 29, with a median of 0.41
of it.

### What the leaves add

The late error and the CRPS with leaves, relative to those without:

| targets | late error, geometric mean | median | runs with a lower error | CRPS |
|---|---:|---:|---:|---:|
| development (settings chosen here) | 0.94 | 0.95 | 12 of 15 | 0.91 |
| held-out | 0.96 | 1.00 | 21 of 42 | 0.93 |
| fresh | 0.99 | 1.00 | 21 of 36 | 0.98 |

* The typical run does not change. On the held-out targets the gain comes from
  a few runs, the largest a factor of 3 on `jet_spectrum`, where a handful of
  points decide the error.
* On the fresh targets the leaves help the streams of a random walk (0.95, a
  lower error in 11 of 12 runs) and not the uniform ones (1.01).
* Leaves whose kernels do not learn, and stay the copies they started as, give
  about two thirds of the gain on the development targets. Much of the gain is
  that a region keeps a kernel that worked there.
* The leaves cost about 40% more time (below).

The softer weights, without leaves, lower the late error by 6% on the held-out
and by 3% on the fresh targets against the learner before.

### Long streams

Late error in % of the range of the target after 40000 points (network with
`steps_per_update=1`):

| target | `GPTree()` | with the network | StreamGP |
|---|---:|---:|---:|
| eft_signal_strength, uniform | 0.129 | 0.015 | **0.001** |
| eft_signal_strength, walker | 0.201 | 0.027 | **0.003** |
| dilepton_spectrum, uniform | 1.071 | 0.637 | **0.087** |
| dilepton_spectrum, walker | 1.627 | 0.801 | **0.111** |
| active_peaks, 10 inputs, uniform | 2.230 | 0.239 | **0.062** |
| active_peaks, 10 inputs, walker | 2.781 | 0.028 | **0.004** |
| ackley, 6 inputs, uniform | 4.960 | 4.219 | **0.520** |
| ackley, 6 inputs, walker | 0.820 | 0.133 | **0.055** |

### Number of inputs

Late error in % of the range for `GPTree()` / network trained at once /
StreamGP, on uniform streams. `step_ridge` with 6 inputs was a development
target.

| target | 5 inputs | 10 inputs | 20 inputs | 40 inputs |
|---|---:|---:|---:|---:|
| active_peaks | 1.14 / 0.03 / **0.01** | 4.51 / 0.24 / **0.09** | 12.95 / 0.84 / **0.09** | 12.97 / **1.17** / 1.71 |
| levy | 9.80 / **6.93** / 7.54 | 13.09 / **9.73** / 11.34 | 15.34 / **11.32** / 12.98 | 15.37 / **11.55** / 13.83 |
| ackley | 6.31 / 5.40 / **4.12** | 8.92 / **6.18** / 6.52 | 13.86 / **6.69** / 8.85 | 15.76 / **8.09** / 14.14 |
| step_ridge | 3.72 / **1.38** / 1.42 | 7.00 / 1.73 / **1.16** | 11.91 / **1.93** / 3.94 | 15.20 / **4.58** / 13.19 |

### Cost

Milliseconds per point for an update + a prediction, one thread on an idle
machine. The first row is for 5000 points, the others for 1500.

| inputs | `GPTree()` | network, `steps_per_update=1` | StreamGP | without leaves |
|---:|---:|---:|---:|---:|
| 6 | 0.96 + 0.19 | 8.2 + 1.1 (3000 points) | 0.93 + 1.05 | 0.73 + 0.71 |
| 10 | 1.80 + 0.18 | 10.7 + 1.2 | 1.50 + 0.93 | 1.23 + 0.70 |
| 20 | 5.85 + 0.17 | 11.9 + 1.3 | 1.61 + 1.02 | 1.43 + 0.83 |
| 40 | 11.9 + 0.19 | 20.8 + 1.4 | 1.83 + 1.18 | 1.44 + 0.88 |

An update costs almost three times as much during the first 1000 points, which
are used for training again. With 6 inputs a saved learner takes 0.4 kB per
point, against 2 kB for `GPTree()`.

### Where it is worse

* **Time with few inputs.** With 6 inputs a point costs 2.0 ms, against 1.15 ms
  for `GPTree()`, and a prediction about five times as much.
* **Many inputs.** With 20 and 40 inputs it beats `GPTree()` on all four
  targets, but the network of pygptreeo is more accurate in seven of the eight
  runs, by up to a factor of 2.9.
* **Few points.** At 100-1000 points it is level with the best pygptreeo
  configuration of each run, not ahead.
* **Single runs.** Its late error is up to 1.7 times that of the best pygptreeo
  configuration on the held-out targets (`loop_decay_width`,
  `global_fit_loglike`) and up to 1.5 times on the fresh ones (`hartmann`,
  `shekel`).
* **Off the stream.** After a random walk on the held-out targets the error on
  uniform test points is that of `GPTree()`, and the coverage there is 0.61.
* **Noisy targets.** Sigma covers the observed values, so with 20% noise it
  covers the function in 87% of the cases. `noise_is_real=True` brings this to
  63%, but has to be set by hand.
* **Predictions** jump slightly where the set of neighbours changes.
* **Missing features.** One output only, no memory limit, no batches, and no
  function that saves it to a file.

### How the numbers came about

The first version was committed before any run on the held-out targets
(`778c070`). Those runs showed two faults far from the stored points: a sigma
that was far too small, and predictions far outside the range of the targets.
The growth of sigma and the limit on extrapolation were added after that, chosen
on the development targets, and all runs were repeated.

The leaves and the softer weights came later. The fresh targets were committed
first (`a78a09c`), then the learner with leaves (`f714551`), and only then was
it run on them.

    python bench.py test tree,stream_gp --seed 11      # runs, stored in results/runs/
    python report.py test --seed 11                    # tables
    python -m unittest test_stream_gp

### Related work

Predictions from nearest neighbours in a learned metric are those of the
[scaled Vecchia approximation](https://arxiv.org/pdf/2005.00386), and kernels
have been trained on minibatches of nearest-neighbour conditionals
[before](https://www.jmlr.org/papers/volume23/20-1365/20-1365.pdf), also for
[Bayesian optimisation](https://arxiv.org/pdf/2203.01459).
[Deep Vecchia ensembles](https://par.nsf.gov/servlets/purl/10627586) combine such
GPs on the layers of a network. The step of the network resembles the
[SPRING optimiser](https://arxiv.org/abs/2401.10190). What is put together here is
the online version: the prediction of each new point trains the kernels,
decides between them and calibrates sigma, and the network and the kernels
change while the stream runs.
