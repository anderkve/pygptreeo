# StreamGP

`StreamGP` learns a function from a stream of data points and predicts it with an uncertainty. It stores the data points, but builds no tree and keeps no fitted GPs. A prediction is made from the 64 data points nearest to the input point, with three kernels that all data points share. The kernels are trained continuously, on how well each new data point was predicted before it was added, and a small neural network learns the large-scale shape of the target function.

![StreamGP learning a 2D target function online from a stream of input points](docs/figures/stream_gp_local_learning.gif)

*From the left: the target function with the incoming points, the prediction, its relative uncertainty and its relative error. The cyan contour encloses the region where the relative uncertainty is below 1% (`python examples/make_readme_gif.py`).*

This folder is separate from the `pygptreeo` package in the same repository. `StreamGP` needs only NumPy and SciPy.

## Installation

From the root of the repository:

```bash
pip install -e stream_gp
```

## Usage example

```python
from streamgp import StreamGP

sgp = StreamGP()
for x, y, sigma in data_stream:
    y_pred, y_std = sgp.predict(x)
    sgp.update(x, y, sigma)
```

`sigma` is the standard deviation of the noise of `y`. `predict` takes an array of shape `(N, n_features)` and returns two arrays of shape `(N, n_outputs)`. The other options:

- `batch_update(X, y, sigma)` adds many data points at once. With `together=True` the points are predicted before any of them is added, as for points that were evaluated in parallel.
- `save(path)` writes the learner to a file, and `StreamGP.load(path)` reads it.
- `n_outputs=p` gives a learner for `p` outputs, which share the kernels. For a curve on a grid as the outputs, add a smoother kernel: `kernels=('matern32', 'matern52', 'rbf')`. A peak or an edge that moves along the grid is not followed; [`docs/design.md`](docs/design.md) describes an alternative.
- `max_memory_mb` sets a memory limit. At the limit the learner drops a tenth of its data points: half of them those it predicted most accurately when they arrived, and half at random.
- `network=False` leaves out the neural network, which roughly halves the run time at a higher prediction error.
- `kernels=('matern32', 'matern52')` sets the kernels for the target function, and `residual_kernel='matern52'` the kernel for what the neural network leaves over. A kernel is `'matern32'`, `'matern52'`, `'rbf'`, or your own function of the squared distance, which returns the correlation and its derivative:

  ```python
  def cauchy(r2):
      k = 1 / (1 + r2)
      return k, -k**2

  sgp = StreamGP(kernels=('matern52', cauchy))
  ```

  The learner finds the length scales, so a kernel has none of its own. Use kernels of different kinds: two of the same kind stay copies of each other.
- `noise_is_real=True` is for targets that really have the noise given by `sigma`. The predicted uncertainty is then that of the noise-free function.
- `coordinates=f` and `baseline=g` give the learner a problem-specific prior. `f` maps the input points to the coordinates in which the kernels measure distances, such as a mass ratio or the distance from a threshold, and `g` is an approximation of the target function. [`docs/problem_specific_priors.md`](docs/problem_specific_priors.md) describes how to choose them, and is written so that it can be given to an AI agent together with a description of the target function.

## Examples and documentation

- `examples/example_stream_gp.py` runs the learner on a stream whose region moves through the input space.
- `examples/example_problem_specific_prior.py` compares a learner with a problem-specific prior with the default one.
- [`docs/design.md`](docs/design.md) describes how the learner works.
- [`docs/benchmarks.md`](docs/benchmarks.md) compares it with the tree of pygptreeo. The scripts are in `research/`.
- The tests are run from this folder with `python -m unittest discover -s tests`.

In our tests the prediction error was several times lower than that of the tree, most clearly for the input points of a parameter scan, at a similar total time per data point. A prediction takes about five times as long as with the default tree (1 ms against 0.2 ms), and with 20 or more input dimensions a tree with the `'net'` global model was more accurate on most of the test functions.
