"""streamgp: learns a function from a stream of data points with a Gaussian process, without a tree.

    from streamgp import StreamGP

    gp = StreamGP()
    for x, y, sigma in data_stream:
        y_pred, y_std = gp.predict(x)
        gp.update(x, y, sigma)
"""

from streamgp.stream_gp import StreamGP
