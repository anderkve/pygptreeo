"""The learners of the benchmark besides those of pygptreeo."""
from stream_gp import KERNELS, StreamGP

VARIANTS = {
    'stream_gp': {},
    'stream_gp_100': dict(n_neighbours=100),
    'real_noise': dict(noise_is_real=True),
    'no_leaves': dict(leaf_size=None),
    'no_network': dict(kernels=KERNELS[:2]),
    'one_kernel': dict(kernels=KERNELS[:1]),
}


def make(method, d, seed):
    return StreamGP(d, seed=seed, **VARIANTS[method])
