import numpy as np

from overtone.dsp import fade_gaps


def test_fade_gaps():
    fs, n = 100.0, 1000
    x = np.ones(n)
    ok = np.ones(n, bool)
    ok[400:500] = False
    y, w = fade_gaps(x, ok, fs, 0.5)
    assert np.all(y[~ok] == 0) and np.all(w[~ok] == 0)
    assert np.all(w[:351] == 1) and np.all(w[549:] == 1)            # 0.5 s = 50 samples: ramp of 49 each side
    assert np.all(np.diff(w[351:400]) < 0) and np.all(np.diff(w[500:550]) > 0)
    x2 = x.copy()
    x2[~ok] = 1e9                                                     # gap content never reaches the output
    assert np.array_equal(fade_gaps(x2, ok, fs, 0.5)[0], y)
    y, w = fade_gaps(x, np.ones(n, bool), fs, 0.5)
    assert np.array_equal(y, x) and np.all(w == 1)
