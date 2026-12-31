# Design notes for StreamGP

`StreamGP` (`streamgp/stream_gp.py`) learns a function from a stream of data
points. It stores the points, but builds no tree and keeps no fitted GP. The
measurements are in [`benchmarks.md`](benchmarks.md). "The tree" is `GPTree`
of pygptreeo, in the same repository.

![What StreamGP does with each point of the stream](figures/stream_gp_algorithm.png)

## How it works

* **Why.** In the tree each leaf fits a kernel to its own `Nbar` points and
  stores the fitted GP. A kernel is then learned from few points, and a
  change of a kernel or of the global model means fitting leaves again.
  `StreamGP` shares a few kernels between all points and fits a small GP
  afresh for every prediction, so nothing has to be refitted when a kernel
  changes.
* **A prediction** uses the 64 stored points nearest to the input point. Each
  kernel gives a GP prediction from them, with a constant mean and an
  amplitude fitted to these 64 points, and the predictions are mixed.
* **Neighbours that fade out.** The outermost 8 of the 64 neighbours count
  the less the further away they are: in full at the distance of the 56th
  neighbour, and not at all at the distance of the nearest stored point that
  is not a neighbour. A point thus enters and leaves the set of neighbours
  without weight, and neither the prediction nor its sigma steps where the
  set changes (`benchmarks.md`, section 11). The fit of a kernel is built up
  from the neighbours in the order of their distance, and what a neighbour
  adds to the nearer ones is weighted by what is left of it. For a GP with a
  known mean this is the prediction from the neighbours within a reach,
  averaged over the reaches from the 56th neighbour to the first point
  beyond the 64th. In sigma a fading neighbour counts by what is left of it
  as well. The kernels are trained on a second fit, with all 64 neighbours
  in full, which is made when a point is learned.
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
  averaged over 8 points. A step follows the running mean of these
  gradients, divided by the root of their running mean square, as in the
  Adam optimiser. The matrix is updated as `L <- L (1 + S)`, so that a step
  does not depend on the units or on a rotation of the inputs. No row of `L`
  changes by more than 30% in a step: without this limit the matrices
  diverged on long streams with 20 inputs. The noise term stays between
  1e-10 and 0.5. Of the kernels for the target function, the one that
  describes a point and its neighbours better gets most of that point's
  gradient, which lets them specialise. Each gets at least 5% of it: a
  kernel that got nothing would stop learning, and could not come back.
  The last kernel always gets the full gradient: the network has been
  trained on the neighbours, so this kernel looks better on them than it is
  on new points.
* **The first points.** Up to 1000 points the kernels also train on stored
  points, each predicted without itself: three per new point up to 200
  points, then one. At 15, 40, 100 and 190 points the matrix `L` of each
  kernel for the target function is tried with a factor of 0.25, 0.5, 2 and
  4, on 128 points, because gradient steps are slow to change the length
  scales by orders of magnitude. A factor is taken only if it is clearly
  better than the current matrix. At 200 points all kernels take the matrix
  `L` of the most used one, and develop separately from there.
* **An input whose spread jumps.** The first length scales come from the
  spread of the first ten points. Each time the number of points has grown
  by half, the spread of every input is looked at again. If it has grown
  more than 300 times since the last look, as after a start with hardly
  any change in that input, the length scales of the input grow with it. A
  smaller growth the kernels follow by learning (`benchmarks.md`,
  section 7).
* **The network** has three layers of 48 SiLU units and learns the
  large-scale shape of the target function. It takes a training step after
  six new points at most, on these points and about 186 stored ones. An
  accurate network trains sooner: after 30 times its error on new points, as
  a share of the spread of the targets, so at every point once that error is
  below 3%. More steps make an accurate network more accurate still, and a
  poor one worse (`benchmarks.md`, section 7). A step solves for the change
  of the weights that would remove the errors on these points, to first
  order (a Gauss-Newton step). It is damped, more so while the network's
  error on new points is large, and has momentum. Predictions use a running
  average of the weights.
* **The scale of the network.** The network standardises its inputs and
  targets by the mean and spread of the stored points, again each time
  their number has grown by half, and changes its weights so that it gives
  the same values as before. Along an input whose spread has grown by more
  than half since the last time, it keeps its weights instead, and its
  function stretches with the spread. Keeping the values takes larger
  weights each time. The training does not undo them, and they cost
  accuracy from then on, as on a random walk (`benchmarks.md`, section 7).
* **The neighbours** are the nearest points in the mean of the kernels'
  metrics. Up to 1500 points every stored point is compared. Beyond that the
  points are sorted into cells of 64 to 128 points, and a search looks
  through the 16 cells nearest to the input point and through the points
  added since the cells were made. Further cells that can hold one of the
  nearest points are searched as well, up to 64 cells in all: the neighbours
  are then the nearest points exactly, unless more cells than that lie
  within their reach. The cells are made again, in the current metric, when
  5% of the points, or 2500 of them, are in no cell. This keeps the search
  time level in long runs.
* **The uncertainty.** The sigma of a kernel is first scaled to cover 68% of
  the errors this kernel made at the 64 neighbours when they arrived. The
  sigma of the mixture is then scaled so that two sigma cover 95% of the
  last 200 errors. The errors have heavier tails than a normal distribution,
  so one sigma then covers more than 68% of them. With `noise_is_real=True`
  the given noise is subtracted from the recent errors before sigma is
  scaled to them. Sigma grows in two cases, by the same rule:
  * For an input point outside its neighbours, with its distance beyond
    where the outside begins, at a rate learned from the last 200 new
    points that arrived outside. The measure is the distance of a point
    from the centre of its neighbours, in units of their spread (the root
    mean square distance of the neighbours from their centre). A point is
    outside if this is more than it was for nine in ten of the last 200 new
    points. One new point in ten is thus outside, whatever the number of
    inputs and the kind of stream. These points lie at the edge of the
    stored points, where the errors are larger than sigma, scaled to all
    points, says (`benchmarks.md`, section 12).
  * For old neighbours, with their age: the share of all updates that came
    after the fourth newest of them. Since these points arrived, the kernels
    and the network have changed, and sigma is scaled to the last errors,
    which may come from another region. The rate is learned from stored
    points. For every 8 updates one of them is predicted from the others,
    picked evenly over the range of the inputs, and its error counts if its
    neighbours are older than 0.2.
* **Extrapolation.** A prediction is kept within the range of the target
  values seen so far, extended by its width on either side.
* **Several outputs** share the kernels, so one matrix factorisation per
  kernel serves all outputs. Each output has its own amplitude, mixing
  weights and scaling of sigma, and up to 32 outputs have a network each.
* **The memory limit.** When the learner's arrays reach the limit, a tenth of
  the points are dropped. Half of these are the points that were predicted
  most accurately when they arrived, which carry the least information. The
  other half are random. Without the random half, a scan that has converged
  would only lose points in the region it is in, where every new point is
  predicted well.

## How to use it

* **As an emulator.** If the evaluation of points with a small sigma is
  skipped, the learner gets no feedback where it is used most. A small random
  share of these points should still be evaluated (`benchmarks.md`, section
  3). If the prediction of such a point was within the tolerance, the point
  can be added with `update(..., train=False)`: it is stored and sigma is
  scaled to its error, but the kernels and the network do not learn from it.
  While a scan stays in a region that the learner predicts well, they then
  stay as they are, and the predicted values elsewhere hardly change
  (`benchmarks.md`, section 9).
* **Points that arrive together.** With `together=True`, `batch_update`
  predicts every point of the batch from the points stored before it, and
  the kernels and sigma learn from these predictions. This is also how a
  batch is predicted in a scan that evaluates points in parallel. More than
  128 points are added in parts of 128: many steps of the kernels on
  predictions made before the batch take the length scales too far.
* **Curves as outputs.** The outputs can be a function on a grid
  (`benchmarks.md`, section 8). The time of an update grows slowly with the
  number of grid points, since the kernels are shared.
  * Curves that change smoothly with the inputs are fitted best with a
    squared exponential kernel added:
    `kernels=('matern32', 'matern52', 'rbf')`. Each grid point has its own
    mixing weights, so the Matern kernels still serve a sharp feature.
  * With more than 32 outputs, 8 networks learn the components of the curves
    along their leading principal directions, and the last kernel models
    what the networks leave of the whole curve. The directions are computed
    again from up to 1024 stored curves whenever the networks rescale their
    targets, and turned to stay close to the old ones, so that a network
    keeps what it has learned. The networks matter with many inputs. The
    components suit outputs that vary together: outputs that are unrelated
    functions lose accuracy with them.
  * A feature that moves along the grid with the inputs is not followed.
* **The grid coordinate as an input** is the alternative for a curve with
  such a feature. A learner with one output gets the parameters and the grid
  coordinate as inputs, and each grid point of a curve as a data point. This
  is much slower, and worse for curves that oscillate along the grid. The
  points of a curve are added with `batch_update(..., together=True)`, and
  the first curves (ten in our tests) with their points in random order.
  Otherwise the learner does not learn how a curve depends on the
  parameters.
* **Periodic inputs.** An input with a known period, such as an angle or a
  phase, can be given as the two coordinates of a point on a circle whose
  circumference is the period. Points one period apart are then neighbours,
  and the kernels and the network are periodic in that input. This pays
  where the target goes through several periods within the range of the
  input (`benchmarks.md`, section 7).
* **A problem-specific prior** is given as two functions of the input points
  ([`problem_specific_priors.md`](problem_specific_priors.md), and
  `benchmarks.md`, section 10).
  * `coordinates` returns the coordinates in which the learner works. The
    kernels measure distances in them, the neighbours of a point are found in
    them, and the network takes them as its inputs. The kernels gain most
    from them early in a stream and the network later. A periodic input as
    a point on a circle is one case.
  * `baseline` returns an approximation of the target, which the learner
    subtracts from the targets and adds to its predictions.
  * The coordinates should contain the inputs. Coordinates that do not suit
    the target then cost little, since the learner finds the weight of each
    direction. Coordinates that replace the inputs can lose what the target
    depends on.

## Limits

* A prediction takes five to six times as long as with the default tree.
* A prediction changes continuously with the input point, but its slope
  does not: the slope changes abruptly, by a small amount, where the order
  of the fading neighbours changes. With many inputs that all matter, more
  than 64 cells can lie within reach of the neighbours. The search is then
  not exact, and a prediction can still step by a small amount
  (`benchmarks.md`, section 11).
* With 20 or more inputs a tree with the `'net'` global model is more
  accurate on most of our test functions.
* An input with a single value over the first ten points gets the largest
  width of the other inputs. If it then varies far less than that, the
  kernels hardly see it, and the error stays several times as high
  (`benchmarks.md`, section 7).
* After the network has kept its weights along an input whose spread grew,
  its predictions are less accurate for a while. On the sweeping streams of
  the benchmarks this happens in the last quarter, and the late error is
  10% higher for it.
* Predictions in a region that the stream has left keep changing while the
  kernels and the network learn from new points elsewhere. The change is
  limited, and about as many predictions get better as get worse
  (`benchmarks.md`, section 9).
* Away from the stored points sigma can still be too small. That is so
  where the network carries the prediction and its error grows faster
  beyond the points than at their edge, where the growth of sigma is
  learned, and where the target changes its character beyond the points
  (`benchmarks.md`, section 12).
* Beyond the stored points the learner does not continue a pattern of the
  target, such as a ripple. A prediction there is that of the part that
  fitted best among the points. On a smooth target this is the network,
  which continues some of our physics targets well and others not. On a
  rippled target with two inputs it is a kernel, and the error reaches the
  size of the range of the target a tenth of the range of an input beyond
  the points. A pattern that is known can be given as coordinates
  (`benchmarks.md`, section 13).

Alternatives to the parts described here are compared in `benchmarks.md`,
section 7.

## Tried and dropped

* **Alignment of curves**, as in the leaves of the tree's `'aligned'` output
  model: a warp along the grid, fitted to the neighbours of a point. An
  update then took as long as with the tree, and the grid coordinate as an
  input does better on a peak that moves (`benchmarks.md`, section 8).
* **Keeping predictions fixed in regions the stream has left**, while every
  point trains the kernels and the network: training again on stored points,
  kernel parameters stored per point or in versions, undoing or steering a
  step that makes stored points elsewhere worse, and limits on the length
  scales. None kept the predictions fixed without a higher error at new
  points.
* **Noise that grows for the neighbours that fade out**, as in the tree's
  predictions from neighbours. The growth needs a unit of the size of the
  variance of a prediction, which differs by orders of magnitude between the
  regions of a scan. With one unit for all regions the neighbours still
  dropped out abruptly in the sparse ones. Weights on what a neighbour adds
  to the nearer ones need no unit (`benchmarks.md`, section 11).
* **Training the kernels on the fit with the fading neighbours**, with the
  weights put into the formulas of the gradient. The kernels then learned
  shorter length scales and larger noise terms than they do from the fit
  with all neighbours in full (`benchmarks.md`, section 11).
* **A kernel with coordinates of its own**, mixed with the default kernels
  on the inputs, in place of one set of coordinates for all kernels and the
  network. It was meant as a safeguard against poor coordinates, but it was
  neither more accurate nor safer than coordinates that contain the inputs
  (`benchmarks.md`, section 10).
* **Basis functions given by the user**, with a coefficient for each that is
  fitted to the neighbours at every prediction. They lowered the error
  less than the same functions given as coordinates, and nothing on top of
  them.
* **Length scales to start from**, given per input, for inputs that are
  known to matter little. The learner finds these within the first
  thousand points, and the late error did not change.
* **Other rules for sigma away from the points** (`benchmarks.md`,
  section 12). A fixed distance from the centre of the neighbours as the
  start of the outside suits either streams that stay in a region or
  streams that move, and with ten inputs the typical new point lies as far
  out as the edge does with two. Sigma scaled to the points inside their
  neighbours only is a few percent smaller at ordinary points, and a scan
  that returned to a region it had left then accepted twice as many wrong
  predictions. The network's own uncertainty, from its last layer as a
  linear model of its features, was tens to hundreds of times smaller than
  the errors beyond the points. A growth in units of the largest difference
  between the prediction of a kernel and that of the mixture covered more
  of the errors far from the points, but made sigma less sharp at the
  stream's own points. A factor for each range of the distance, in place of
  one rate, did worse than the rate, since a stream has few points far
  outside their neighbours.
* **Ways to continue a pattern beyond the stored points** (`benchmarks.md`,
  section 13). What these gained, they gained on rippled test functions.
  Few points of a scan lie outside their neighbours, so such a part can
  save few evaluations there.
  * Periods found by the learner itself, from a periodogram of the stored
    targets. They were used as coordinates of a second learner that takes
    over, in a mixture of three learners, and as two more inputs of the
    network that are kept if they pass a trial on new points. A proposed
    period needs such a trial: without one, spurious periods made single
    streams much worse.
  * Periodic units in the network. The training steps do not find the
    periods.
  * Features of a second network, trained on evaluations of the learner
    where it is accurate, as new inputs of the network. They changed
    nothing beyond the points. A feature is a function of the inputs, and
    how it continues there is set by its units, not by what it was trained
    on.
  * The learner's values at regular steps along a line, continued by a
    linear rule fitted to them. This continued two rippled test functions
    far beyond the points and was worse than the learner on most other
    targets, with no usable sign of which case it was in.

## Open ideas

* **Fewer checks in long runs, and a helper for the emulator loop.** With
  2% of the accepted points evaluated as a check, most evaluations of a scan
  that has converged are checks: about 2000 of 2500 per stream in six of
  our streams of 100 000 points. With 0.5% the share of wrong predictions
  was the same there, and a little higher on short streams that still move
  (`benchmarks.md`, section 3). The share could be an argument of a small
  helper that runs the loop of "As an emulator" above: it evaluates the
  first points, then every point whose sigma is above the tolerance and a
  random share of the others, and adds a check that passes with
  `train=False`. The benchmark scripts each have their own copy of this
  loop. Rules that change the share along the stream were not clearly
  better than a fixed one.
* **A test of extrapolation inside the stored points.** The stream shows
  how the errors grow at the edge of its points, but not far beyond them.
  A second learner on the half of the points on one side of a plane, tested
  on the other half, does show it: the factor that sigma lacked there was
  within a factor of three of the factor it lacked beyond the whole region
  for four in five of our cases (`benchmarks.md`, section 12). The learner
  could make such a test itself with a second network that never learns the
  points beyond the plane, and predict some of those points from the points
  on the allowed side. That network would add about half of the network's
  training, 5 to 15% of the time of an update. Without it the test does not
  work for targets with more than two inputs: we tried the learner's own
  network, the kernels alone, and the network with its last layer fitted
  again to the points on the allowed side. The same test would show which
  of several kernels, coordinates or baselines extrapolates best.
* **Structure read off the learner's own evaluations.** Where the learner
  is accurate it can be evaluated at any point, which allows a test that
  the scattered points of a stream do not: whether the target stays the
  same, or changes at a constant rate, along a field of directions
  `A x + b`. That condition on the gradient of the target is linear in `A`
  and `b`, so one singular value decomposition of the gradients at a few
  thousand points finds every such field. They stand for ratios, products
  and powers of inputs, sums and differences, inputs without effect, and a
  curved valley. A point beyond the stored points can then be moved along
  the fields to a place among them. With the true gradients this finds the
  common scale of the couplings of `branching_ratio` and the mass scale of
  `relic_density`, and nothing in rippled test functions. From the
  learner's evaluations it finds a field where the learner is off by 0.2%
  of the range or less, and not where it is off by 0.5% or more. Moving
  the points improved the predictions far beyond the edge for one target,
  at a cost near the edge (`benchmarks.md`, section 13). It would need more accurate
  gradients, and a trial on new points before a field is used.
* **A learner from an earlier scan, for a target that has changed a
  little**, such as a new version of the computation. With its prediction as
  a coordinate beside the inputs, the error over the first 300 points of the
  new stream was a sixth to an eighth of that of `StreamGP()`, and the late
  error the same on average. As the `baseline` it left the late error 1.5
  times as high (`benchmarks.md`, section 10). This needs no change in the
  learner: a paragraph in `problem_specific_priors.md` and an example would
  do. An argument that takes the earlier learner would also let the new one
  be saved without a function of the user's.
