"""Unit tests for the ``--save-theta`` dump helper.

Checks:

1. ``dump_theta`` writes the weight-logit vector under ``theta_itNNNNN`` with
   the ``it{step:05d}`` key format and float32 dtype;
2. when the algorithm carries group-scale coordinates (``num_scale > 0``) the
   same dump also writes the log-space scales under ``scale_theta_itNNNNN``,
   matching ``algo.theta_scale`` (not ``exp`` of it);
3. a weights-only algorithm (``num_scale == 0``) writes no scale key.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bes.algs.es import BES
from experiments._common import dump_theta


def main():
    d, p, d_s = 8, 4, 4
    init_s = np.log(np.linspace(0.05, 0.2, d_s)).astype(np.float32)

    es = BES(d, p, table_rows=16, seed=0, num_scale=d_s,
             scale_init=init_s, scale_sigma=0.25)
    dumps = {}
    dump_theta(dumps, 1, es)

    assert set(dumps) == {"theta_it00001", "scale_theta_it00001"}, set(dumps)
    np.testing.assert_array_equal(dumps["theta_it00001"], es.theta.numpy())
    np.testing.assert_array_equal(
        dumps["scale_theta_it00001"], es.theta_scale.numpy())
    np.testing.assert_array_equal(dumps["scale_theta_it00001"], init_s)
    assert dumps["theta_it00001"].dtype == np.float32
    assert dumps["scale_theta_it00001"].dtype == np.float32
    assert dumps["theta_it00001"].shape == (d,)
    assert dumps["scale_theta_it00001"].shape == (d_s,)

    # the key format zero-pads to five digits, e.g. it02000
    dumps = {}
    dump_theta(dumps, 2000, es)
    assert set(dumps) == {"theta_it02000", "scale_theta_it02000"}, set(dumps)

    # weights-only: no scale coordinates, so no scale key
    plain = BES(d, p, table_rows=16, seed=0)
    dumps = {}
    dump_theta(dumps, 1, plain)
    assert set(dumps) == {"theta_it00001"}, set(dumps)

    print("save-theta scales OK")


if __name__ == "__main__":
    main()
