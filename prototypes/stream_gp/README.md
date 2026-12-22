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
arrived.

`stream_gp.py` has the kernels and the learner, `network.py` the network and
`nearest.py` the search for neighbours.

### Related work

Predictions from nearest neighbours in a learned metric are those of the
[scaled Vecchia approximation](https://arxiv.org/pdf/2005.00386), and kernels
have been trained on minibatches of nearest-neighbour conditionals
[before](https://www.jmlr.org/papers/volume23/20-1365/20-1365.pdf), also for
[Bayesian optimisation](https://arxiv.org/pdf/2203.01459).
[Deep Vecchia ensembles](https://par.nsf.gov/servlets/purl/10627586) combine such
GPs on the layers of a network. The step of the network resembles the SPRING
optimiser (Goldshlager, Abrahamsen and Lin, 2024). What is put together here is
the online version: the prediction of each new point trains the kernels,
decides between them and calibrates sigma, and the network and the kernels
change while the stream runs.
