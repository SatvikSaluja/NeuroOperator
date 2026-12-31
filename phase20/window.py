"""Fixed-count probability-window decoder for the 2 kHz, 128-bin model."""

import numpy as np


def window_decode(n, mass):
    # DP for a fixed number of disjoint tolerance windows. Drop prestep mass.
    if not n:
        return np.empty(0, int)
    n = min(13, n)
    scores = np.convolve(np.r_[np.zeros(16), mass[16:]], np.ones(9), "same")[16:]
    dp = np.full((n + 1, len(scores) + 1), -np.inf)
    dp[0] = 0
    for k in range(1, n + 1):
        for j, val in enumerate(scores, 1):
            dp[k, j] = max(dp[k, j - 1], dp[k - 1, max(0, j - 9)] + val)
    ans = []
    j = len(scores)
    while n:
        assert j > 0
        if dp[n, j] == dp[n, j - 1]:
            j -= 1
        else:
            ans.append(j + 15)
            j = max(0, j - 9)
            n -= 1
    return np.array(ans[::-1])
