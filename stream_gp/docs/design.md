# Design notes for StreamGP

`StreamGP` (`streamgp/stream_gp.py`) learns a function from a stream of data
points. It stores the points, but builds no tree and keeps no fitted GP. The
measurements are in [`benchmarks.md`](benchmarks.md). "The tree" is `GPTree`
of pygptreeo, in the same repository.

![What StreamGP does with each point of the stream](figures/stream_gp_algorithm.png)

* **Why.** In the tree each leaf fits a kernel to its own `Nbar` points and
  stores the fitted GP. A kernel is then learned from few points, and a
  change of a kernel or of the global model means fitting leaves again.
  `StreamGP` shares a few kernels between all points and fits a small GP
  afresh for every prediction, so nothing has to be refitted when a kernel
  changes.
* **A prediction** uses the 64 stored points nearest to the input point. Each
  kernel gives a GP prediction from them, with a constant mean and an
  amplitude fitted to these 64 points, and the predictions are mixed.
* **The kernels.** By default two kernels model the target function (Matern
  3/2 and 5/2) and a third (Matern 5/2) models what the network leaves over.
  Each has a matrix `L` that sets the distance `|(x - x') L|`, a noise term
  and a scale for the noise given by the user. A kernel is given as a
  function of the squared distance that returns the correlation and its
  derivative. The learner finds the length scales, so this is all a kernel
  has to provide. Two kernels of the same kind would stay copies of each
  other, since they start equal and get the same updates.
* **Mixing.** The weight of a kernel in a prediction grows with how well it
  predicts each of the 64 neighbours from the other 63. The weights are kept
  soft, so that usually more than one kernel contributes.
* **Training the kernels.** Each new point is predicted before it is stored.
  The training signal is the log density that a kernel's prediction gave to
  the true value. Its gradient by `L`, the noise term and the noise scale is
  averaged over 8 points and followed by an Adam-like step. The matrix is
  updated as `L <- L (1 + S)`, so that a step does not depend on the units or
  on a rotation of the inputs. Of the kernels for the target function, the
  one that describes a point and its neighbours better gets most of that
  point's gradient, which lets them specialise. Each gets at least 5% of it:
  a kernel that got nothing would stop learning, and could not come back. The
  last kernel always gets the full gradient: the network has been trained on
  the neighbours, so this kernel looks better on them than it is on new
  points.
* **The first points.** Up to 1000 points the kernels also train on stored
  points, each predicted without itself: three per new point up to 200
  points, then one. At 15, 40, 100 and 190 points a few overall length scales
  and noise levels are tried on 128 points, because gradient steps are slow
  to change them by orders of magnitude. At 200 points all kernels take the
  matrix `L` of the most used one, and develop separately from there.
* **The network** has three layers of 48 SiLU units and learns the
  large-scale shape of the target function. For every six new points it
  takes one damped Gauss-Newton step with momentum, on these points and about
  186 stored ones. The damping follows the network's recent error on new
  points. Predictions use a running average of the weights.
* **The neighbours** are the nearest points in the average of the kernels'
  metrics. The points are sorted into cells of 64 to 128 points, and a search
  looks through the 16 cells nearest to the input point and through the
  points added since the cells were made. The cells are made again when the
  metric has changed enough, or when half of the points, or 2500 of them, are
  new. This keeps the search time level in long runs.
* **The uncertainty.** The sigma of a kernel is first scaled to cover 68% of
  the errors this kernel made at the 64 neighbours when they arrived. The
  sigma of the mixture is then scaled to the last 200 errors, so that one
  sigma covers at least 68% of them and two sigma at least 95%. The errors
  have heavier tails than a normal distribution, so the second condition
  usually decides, and one sigma covers more than 68%. For an input point
  outside its neighbours, sigma grows with the distance from them, at a rate
  learned from the recent predictions at such points. With
  `noise_is_real=True` the given noise is subtracted from the recent errors
  before sigma is scaled to them.
* **Old neighbours.** Sigma also grows with the age of the neighbours: the
  share of all updates that came after the fourth newest of them. Since
  these points arrived, the kernels and the network have changed, and sigma
  is scaled to the last errors, which may come from another region. The rate
  is learned from stored points. For every 8 updates one of them is
  predicted from the others, picked evenly over the range of the inputs, and
  its error counts if its neighbours are older than 0.2. In a test where the
  stream came back to a region it had left, this lowered the share of
  accepted predictions that were wrong by more than the tolerance from 0.7%
  to 0.3%.
* **Extrapolation.** A prediction is kept within the range of the target
  values seen so far, extended by its width on either side.
* **Several outputs** share the kernels, so one matrix factorisation per
  kernel serves all outputs. Each output has its own amplitude, mixing
  weights and scaling of sigma, and up to 32 outputs have a network each.
* **Curves as outputs.** The outputs can be a function on a grid
  (`benchmarks.md`, section 8).
  * The time of an update grows slowly with the number of grid points, since
    the kernels are shared.
  * Curves that change smoothly with the inputs are fitted best by the
    squared exponential kernel: with `kernels=('matern32', 'matern52', 'rbf')`
    the error on thirteen families was 1.9 times lower. Each grid point has
    its own mixing weights, so the Matern kernels still serve a sharp
    feature.
  * With more than 32 outputs, 8 networks learn the components of the curves
    along their leading principal directions, and the last kernel models
    what the networks leave of the whole curve. The directions are computed
    again from up to 1024 stored curves whenever the networks rescale their
    targets, and turned to stay close to the old ones, so that a network
    keeps what it has learned. With 10 and 20 inputs the networks lowered the
    error 11 to 25 times; with 3 or 4 inputs they make no difference. The
    components suit outputs that vary together. Outputs that are unrelated
    functions lose accuracy with them.
  * A feature that moves along the grid with the inputs is not followed.
* **The grid coordinate as an input** is the alternative for a curve with
  such a feature. A learner with one output gets the parameters and the grid
  coordinate as inputs, and each grid point of a curve as a data point. A
  grid point is then predicted from points of nearby curves at nearby grid
  positions, wherever the feature lies on them, and one network learns the
  whole function. On `zprime_spectrum` the error was 10 times lower than with
  the curve as the outputs and 3 times lower than with the tree's alignment.
  On the oscillating families it was 6 to 110 times higher. A curve takes
  about 50 times as long, and every grid point is stored as a point
  (`benchmarks.md`, section 8). Two things are needed:
  * The points of a curve are added with `batch_update(..., together=True)`.
    Otherwise a point is predicted with its neighbours on the same curve
    already stored. Sigma is then too small for a new curve, and the kernels
    learn little about the parameters.
  * The first curves are added with their points in random order (ten curves
    in our tests). After a single curve, the second one makes the length
    scales of the parameters so short that no curve helps to predict
    another, and the learner does not recover.
* **Points that arrive together.** With `together=True`, `batch_update`
  predicts every point of the batch from the points stored before it, and
  the kernels and sigma learn from these predictions. This is also how a
  batch is predicted in a scan that evaluates points in parallel. More than
  128 points are added in parts of 128: many steps of the kernels on
  predictions made before the batch take the length scales too far.
* **Periodic inputs.** An input with a known period, such as an angle or a
  phase, can be given as the two coordinates of a point on a circle whose
  circumference is the period. Points one period apart are then neighbours,
  and the kernels and the network are periodic in that input. This pays
  where the target goes through several periods within the range of the
  input (`benchmarks.md`, section 7).
* **The memory limit.** When the learner's arrays reach the limit, a tenth of
  the points are dropped. Half of these are the points that were predicted
  most accurately when they arrived, which carry the least information. The
  other half are random. Without the random half, a scan that has converged
  would only lose points in the region it is in, where every new point is
  predicted well.
* **Use as an emulator.** If the evaluation of points with a small sigma is
  skipped, the learner gets no feedback where it is used most. A small random
  share of these points should still be evaluated (2% in our tests,
  `benchmarks.md`, section 3). If the prediction of such a point was within
  the tolerance, the point can be added with `update(..., train=False)`: it
  is stored and sigma is scaled to its error, but the kernels and the
  network do not learn from it. While a scan stays in a region that the
  learner predicts well, they then stay as they are, and the predicted
  values elsewhere hardly change.
* **Limitations.** A prediction takes about five times as long as with the
  default tree. Predictions can change abruptly, by a small amount, where the
  set of neighbours changes. With 20 or more inputs a tree with the `'net'`
  global model is more accurate on most of our test functions. A stream
  that starts with a single value of some inputs can leave the kernels with
  length scales from which they do not recover. Predictions in a region that
  the stream has left keep changing while the kernels and the network learn
  from new points elsewhere. In a test with a stream that moved into a small
  region, the error at places that had been accurate rose from 0.2% to about
  0.5% and stayed there, mostly at the edge of the stored points, and about
  as many inaccurate places became accurate.
* **Alternatives** to the parts described here are compared in
  `benchmarks.md`, section 7.

## Tried and dropped

* **Alignment of curves**, as in the leaves of the tree's `'aligned'` output
  model. A warp has to be fitted to a neighbourhood: one warp for all points changed
  nothing, since where a feature lies and how fast it moves depend on the
  inputs. With a warp fitted to the 64 neighbours of every 16th point, as in
  the leaves, the error on `kinematic_edge` with 128 grid points was 30
  times lower, which is the error of the tree. On `zprime_spectrum` it was
  1.4 times lower and still 2.3 times that of the tree. An update took at
  least as long as with the tree, and the grid coordinate as an input does
  better on `zprime_spectrum`.
* **Keeping predictions fixed in regions the stream has left**, while every
  point trains the kernels and the network. Tried: training again on stored
  points, also on points spread evenly over the inputs; kernel parameters
  stored per point, or in versions by time; undoing or steering a step that
  makes stored points elsewhere worse; limits on the length scales; and
  training on a point only as far as its error exceeds its noise. None kept
  the predictions fixed without a higher error at new points.
