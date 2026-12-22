# StreamGP

A prototype of an online regressor that does without the tree. It keeps one
memory of all points and conditions every prediction on the stored points
nearest to the query. The `pygptreeo` package does not use it.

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
can change with every point and all predictions use the latest version. In the
tree, a changed kernel or global mean means refitting leaves.

**The kernels learn from the predictions of new points.** Each new point is
predicted before it is stored. The gradient of the log density of that
prediction, a Student t since the amplitude is integrated out, trains the kernel. This is
the quantity the learner is judged on, and it costs little more than the
prediction itself. All points train the same kernel, so a full
metric `L` in `|(x - x') L|` can be learned from few points, where a leaf of the tree has
only its own. The step is `L <- L (1 + S)`, with `S` in the coordinates of
the kernel, so it does not depend on the units or on a rotation of the inputs.

**Three kernels compete at every query.** Two model the target (Matern 3/2 and
5/2) and one the residual of the network (Matern 5/2). Their weights come from
how well each describes the neighbours when these are left out in turn, and
from how well it predicted those neighbours when they arrived. The second part
protects against the network, which has been trained on the neighbours and
makes their residuals look too small.

**The network is small and trained with second-order steps.** It has three
layers of 48 units. For every six points it takes one damped Gauss-Newton step
on 192 stored points, with momentum. The damping is the squared error of the newest points before they are
trained on, so that it falls as the network improves and stays at the noise
level for noisy targets.

**Sigma is calibrated locally.** The sigma of each kernel is scaled so that it
covers 68% of the errors the kernel made at the query's neighbours when they
arrived. Beyond the neighbours it grows with the distance from their centre, by a slope
learned from the last predictions made there.

**Extrapolation is limited.** A prediction leaves the range of the targets seen
so far by at most the width of that range.

`stream_gp.py` has the kernels and the learner, `network.py` the network and
`nearest.py` the search for neighbours.

## Results

Every point is predicted before the learner gets it. The targets are those of
`examples/target_functions.py` and `examples/target_functions_physics.py`, on
streams that are uniform, follow a random walk or sweep through one input. The
method was developed on nine targets (`DEV` in `bench.py`) and is measured here
on 14 others, with 5000 points unless stated.

"Late" is the last quarter of the stream, and CRPS a score of the prediction and
its sigma together. Errors and CRPS are relative to `GPTree()` with its
defaults, as geometric means over 42 runs (one seed, all kinds of streams);
lower is better.

| | late error | CRPS | error, points 100-1000 | error on uniform test points | coverage | coverage on test points | beyond 5 sigma |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GPTree()` | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 | 0.69 | 1.7% |
| oblique leaves (1) | 0.72 | 0.65 | 0.80 | 0.87 | 0.71 | 0.68 | 1.5% |
| network, `steps_per_update=1` (1) | 0.66 | 0.63 | 1.12 | 1.02 | 0.70 | 0.54 | 2.4% |
| network, trained at once (1) | 0.56 | 0.60 | 1.05 | 0.84 | 0.71 | 0.54 | 2.6% |
| **StreamGP** | **0.35** | **0.22** | **0.70** | **0.59** | 0.73 | 0.66 | **0.8%** |
| StreamGP without the network | 0.48 | 0.33 | 0.70 | 0.82 | 0.73 | 0.67 | 0.8% |
| StreamGP, one Matern 3/2 kernel only | 0.60 | 0.45 | 0.79 | 0.95 | 0.72 | 0.68 | 0.8% |

(1) With `predict_from='neighbours'`; the network is `global_mean='net'`.

* The means contain a few very large gains. The median late error is 0.54 of
  that of `GPTree()`, and 0.81 of that of the best of the four pygptreeo
  configurations in each run, which StreamGP beats in 34 of the 42 runs.
* Over three seeds (126 runs) the late error is 0.33 and the CRPS 0.22 of those
  of `GPTree()`, with a lower late error in 94% of the runs.
* With 20% noise (13 runs) the late error is 0.71, the same as that of the
  network trained at once, at about a ninth of its cost.

### Long streams

Late error in % of the range of the target after 40000 points (network with
`steps_per_update=1`):

| target | `GPTree()` | with the network | StreamGP |
|---|---:|---:|---:|
| eft_signal_strength, uniform | 0.129 | 0.015 | **0.001** |
| eft_signal_strength, walker | 0.201 | 0.027 | **0.004** |
| dilepton_spectrum, uniform | 1.071 | 0.637 | **0.104** |
| dilepton_spectrum, walker | 1.627 | 0.801 | **0.121** |
| active_peaks, 10 inputs, uniform | 2.230 | 0.239 | **0.057** |
| active_peaks, 10 inputs, walker | 2.781 | 0.028 | **0.005** |
| ackley, 6 inputs, uniform | 4.960 | 4.219 | **0.522** |
| ackley, 6 inputs, walker | 0.820 | 0.133 | **0.054** |

### Number of inputs

Late error in % of the range for `GPTree()` / network trained at once /
StreamGP, on uniform streams. `step_ridge` with 6 inputs was a development
target.

| target | 5 inputs | 10 inputs | 20 inputs | 40 inputs |
|---|---:|---:|---:|---:|
| active_peaks | 1.14 / 0.03 / **0.01** | 4.51 / 0.24 / **0.09** | 12.95 / 0.84 / **0.06** | 12.97 / **1.17** / 1.98 |
| levy | 9.80 / **6.93** / 7.44 | 13.09 / **9.73** / 11.53 | 15.34 / **11.32** / 13.67 | 15.37 / **11.55** / 14.19 |
| ackley | 6.31 / 5.40 / **3.91** | 8.92 / **6.18** / 6.57 | 13.86 / **6.69** / 8.85 | 15.76 / **8.09** / 15.16 |
| step_ridge | 3.72 / **1.38** / 1.51 | 7.00 / 1.73 / **1.17** | 11.91 / **1.93** / 3.95 | 15.20 / **4.58** / 13.88 |

### Cost

Milliseconds per point for an update + a prediction, one thread on an idle
machine. The first row is for 5000 points, the others for 1500.

| inputs | `GPTree()` | network, `steps_per_update=1` | StreamGP | without the network |
|---:|---:|---:|---:|---:|
| 6 | 1.11 + 0.20 | 8.2 + 1.1 (3000 points) | 0.70 + 0.78 | 0.25 + 0.46 |
| 10 | 1.80 + 0.18 | 10.7 + 1.2 | 1.15 + 0.70 | 0.52 + 0.40 |
| 20 | 5.85 + 0.17 | 11.9 + 1.3 | 1.23 + 0.77 | 0.56 + 0.43 |
| 40 | 11.9 + 0.19 | 20.8 + 1.4 | 1.16 + 0.76 | 0.54 + 0.47 |

An update costs about three times as much during the first 1000 points, which
are used for training again. With 6 inputs a saved learner takes 0.3 kB per
point, against 2 kB for `GPTree()`.

### Where it is worse

* **Many inputs.** With 20 and 40 inputs it beats `GPTree()` on all four
  targets, but the network of pygptreeo is more accurate in seven of the eight
  runs, by up to a factor of 3.
* **Few points.** At 100-1000 points it is level with the best pygptreeo
  configuration of each run, not ahead.
* **Rare large errors.** On two targets that are flat or smooth nearly
  everywhere (`global_fit_loglike` from a walker, `jet_spectrum`) the late error
  is up to 3.6 times that of the best pygptreeo configuration. One to five
  points of 1250 make the difference.
* **Off the stream.** After a random walk the error on uniform test points is
  that of `GPTree()`, and the coverage there is 0.63.
* **Noisy targets.** Sigma covers the observed values, so with 20% noise it
  covers the function in 90% of the cases. `noise_is_real=True` brings this to
  78%, but has to be set by hand.
* **Predictions** cost about four times those of `GPTree()`, and they jump
  slightly where the set of neighbours changes.
* **Missing features.** One output only, no memory limit, no batches, and no
  function that saves it to a file.

### How the numbers came about

The first version was committed before any run on the held-out targets
(`778c070`). Those runs showed two faults far from the stored points: a sigma
that was far too small, and predictions far outside the range of the targets.
The growth of sigma and the limit on extrapolation were added after that, chosen
on the development targets, and all runs were repeated. The late error in the
table is 0.35 with and without them.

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
