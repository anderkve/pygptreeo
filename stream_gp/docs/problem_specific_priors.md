# Problem-specific priors for StreamGP

`StreamGP()` assumes little about the target function: that it is smooth in
the inputs as they are given, on length scales that the learner finds. Often
more is known, for example that the target is a cross-section with a
threshold, or that it depends on a ratio of two masses. This note describes
how such knowledge is given to the learner. It is written so that it can be
handed to an AI agent together with a description of the target function,
its source code or papers about it. The measurements are in
[`benchmarks.md`](benchmarks.md), section 10.

## What the learner takes

Two functions of the input points, both optional:

```python
import numpy as np
from streamgp import StreamGP

def coordinates(X):
    """The inputs, and the variables in which the target is simple."""
    M, m, g = X.T
    beta = np.sqrt(np.clip(1 - 4 * m ** 2 / M ** 2, 0, None))
    return np.column_stack((X, np.log(M), np.log(m / M), beta))

def baseline(X):
    """What is known of the target for certain."""
    M, m, g = X.T
    return 2 * np.log10(g)

sgp = StreamGP(coordinates=coordinates, baseline=baseline)
```

* **`coordinates(X)`** takes the input points, shape `(N, n_features)`, and
  returns the coordinates in which the learner works, shape
  `(N, n_coordinates)`. The kernels measure distances in them, so a kernel
  becomes `k(|(c(x) - c(x')) L|)` with the coordinates `c` and the matrix `L`
  that the learner finds. The neighbours of a point are its neighbours in
  these coordinates, and the network takes them as its inputs.
* **`baseline(X)`** returns an approximation of the target, shape `(N,)` or
  `(N, n_outputs)`. It is the mean of the prior: the learner learns the
  target minus the baseline.

Both are called with one point for each update and with all points of a call
to `predict`, so they should work on arrays and be cheap. For `save`, define
them at the top level of a module. Calls of `predict` and `update` do not
change: they take the inputs, not the coordinates.

## Coordinates

Good coordinates are variables in which the target changes at a similar rate
everywhere, and in which points with similar target values lie close
together.

| what is known | coordinates to add |
|---|---|
| an input matters through its order of magnitude (a mass or coupling scanned over decades) | its logarithm |
| the target depends on a combination of inputs: a ratio, a product, a mass difference, a phase such as `dm2 * L / E` | the combination. A dimensionless target depends on dimensionless combinations |
| a channel opens at a threshold `M = 2 m` | the velocity `sqrt(max(0, 1 - 4 m^2 / M^2))`, and `log(M / (2 m))` for the side below it |
| a resonance at `M = 2 m` of width `Gamma` | the distance from the pole in units of the width, compressed: `arcsinh((M^2 - 4 m^2) / (M Gamma))` |
| periodic in an angle | its cosine and sine |
| symmetric under a sign change or an exchange of inputs | the absolute value; the sum and the absolute difference |
| unchanged when several inputs are scaled together (a branching ratio and its couplings) | ratios of these inputs |
| an input enters through a known function, such as `sin^2(2 theta)` | that function |
| a rough formula for the target, or for a part of it | its value |

* **Keep the inputs.** Return the inputs together with the new coordinates,
  as in the example. A coordinate that turns out to be useless then costs
  little, while coordinates that replace the inputs can lose what the
  target depends on (`benchmarks.md`, section 10). Leave an input out only if
  it is certain that it enters through the other coordinates alone, in the
  whole computation and not only in the part that was studied.
* **Finite everywhere.** Clip the arguments of logarithms and roots. Check
  the function on random points of the whole input range and on its faces
  and corners: a scan puts points exactly on the limits. The learner raises
  an error for a value that is not finite.
* **Varying everywhere.** Prefer a coordinate that keeps changing over the
  whole range, such as a logarithm or an `arcsinh`, to one that saturates,
  such as a `tanh`, an exponential far from its transition, or a clip at a
  tiny floor. Where a coordinate is all but constant, the learner cannot
  find its length scale.
* **Continuous, unless the target jumps.** The learner treats points on the
  two sides of a jump in a coordinate as far apart.
* **A handful.** Each coordinate is one more direction in which the learner
  has to find a length scale. Three to eight beside the inputs is typical.
* **Any scale.** The learner scales each coordinate by its spread and finds
  the weights itself, so units and constant factors do not matter. A
  coordinate cannot be made more important by multiplying it.
* **Not the expensive computation.** Coordinates are for structure that can
  be written down beforehand. They must cost far less than the target.

## Baseline

Use the baseline for what is known with confidence: an exact power of a
coupling, a prefactor that carries most of the orders of magnitude, a
leading-order formula.

* The learner cannot give a wrong baseline less weight, as it can a wrong
  coordinate: in our tests the baseline of another target raised the error
  up to 3.5 times. What is only suspected is better given as a coordinate.
* A good baseline leaves a target that is flatter and smoother than the
  original one. It does not have to be accurate.
* Away from the points seen so far, the baseline still carries its part of
  the prediction.

## What else can be set

* **Smoothness.** `kernels=('matern32', 'matern52', 'rbf')` adds a smoother
  kernel, for a target without kinks.
* **The scale of the target.** A quantity that varies over orders of
  magnitude is best learned as its logarithm. This is done outside the
  learner, on the values given to `update`.
* **Noise.** `sigma` in `update`. With `noise_is_real=True` the predicted
  sigma is that of the noise-free function; check on the pilot points that
  it still covers the errors.

## Finding the knowledge

From the user:

* What the quantity is, and in which model or computation it arises.
* The inputs, their units and ranges, and whether a range covers decades.
* Where the target is expected to change fast: thresholds, resonances,
  cancellations, edges of the allowed region.
* Symmetries, and combinations of inputs that the target is known or
  expected to depend on.
* Approximate formulas, limits and scalings.
* Whether the values are noisy, and how accurate the emulator has to be.

From the source code of the computation: the combinations of inputs that are
formed first and used throughout; `sqrt`, `clip`, `max`, `abs`, `where` and
`if`, which mark thresholds and changes of regime; prefactors that multiply
the result; powers of single inputs; angles inside trigonometric functions.

From the literature: leading-order formulas and known scalings of the
quantity, and the variables in which it is usually plotted.

## Checking the prior

A prior is a guess until it has been tested. Compare the learner with the
prior against a default one on pilot points, each point predicted before it
is learned. A thousand points are enough to see a clear difference, and the
first points of the scan itself can serve. Look at the default learner
first: where it already reaches the accuracy that is needed, a prior has
nothing to add, and more coordinates only give the learner more to find.

```python
def errors(learner, X, y, sigma):
    """The error of each point's prediction, made before the point is learned, and its sigma."""
    error, std = np.empty(len(X)), np.empty(len(X))
    for i, x in enumerate(X):
        mean, sd = learner.predict(x)
        error[i], std[i] = mean[0, 0] - y[i], sd[0, 0]
        learner.update(x, y[i], sigma[i])
    return error, std

late = slice(len(X) // 2, None)
for name, learner in (('default', StreamGP()), ('prior', StreamGP(coordinates=coordinates, baseline=baseline))):
    error, std = errors(learner, X, y, sigma)
    print(name, np.sqrt(np.mean(error[late] ** 2)), np.mean(np.abs(error[late]) <= 2 * std[late]))
```

Use the prior if its error is clearly lower and about 95% of its errors are
within two sigma. If it is not better, try the coordinates without the
baseline, or fewer coordinates. If the error is higher, drop it.
`examples/example_problem_specific_prior.py` runs such a comparison.

## What to tell the user

Which knowledge went into each coordinate and into the baseline, which parts
are certain and which are guesses, and the result of the check.
