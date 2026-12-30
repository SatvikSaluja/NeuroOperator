"""Phase 16 intervals. Give one value per independent profile or donor."""
import numpy as np
def ci(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1:raise ValueError("aggregate by profile before resampling")
    x=x[np.isfinite(x)]
    if not len(x):return [np.nan]*3
    rng=np.random.default_rng(161)
    boot=np.concatenate([rng.choice(x,(250,len(x))).mean(1) for _ in range(20)])
    return [x.mean(),*np.quantile(boot,[.025,.975])]
