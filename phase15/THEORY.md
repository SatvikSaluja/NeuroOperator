# What a verified acquisition can guarantee

These are elementary sufficient conditions for the finite, local design problem. They establish no global identifiability or priority claim.

## One obstruction

On [0,1] put $f_n(x)=f(x)+\sin(n^2x)/n$. The uniform error is bounded by $1/n$, while the derivative error at zero equals $n$. Even an exact match on a finite training grid need not control derivatives between samples. Fixed-step finite differences temper this effect. If two maps differ by at most $e$ on both stencil endpoints, the discrepancy of their central differences is at most $e/h$. Relative to an exact derivative one must also include truncation error, at most $Mh^2/6$ when the third derivative is bounded by $M$ on the segment. No such uniform smoothness is assumed across spike transitions.

## Projected information perturbation

Fix a prior center, an orthonormal weak basis $V$ with $k$ columns computed from the **numerical** initial experiment, and positive definite precision $B$ including the prior. For a candidate with additive Gaussian noise of known parameter-independent covariance $S\succ0$, set $A=S^{-1/2}JV$ and $H=V^TBV$. Its projected score is

$$g=\log\det(H+A^TA)-\log\det H.$$

It is twice a local Gaussian information gain with strong coordinates held fixed. Marginalizing nuisance parameters would require a Schur complement. If the observation mask is fixed, first restrict $J,S$ to the retained rows and principal submatrix. For $\widehat A=A+D$, $\|D\|_2\le d$, submultiplicativity in the expansion $A^TD+D^TA+D^TD$ gives spectral perturbation at most $(2\|A\|_2+d)d$. The same inequality holds with $\widehat A$ on the right by reversing roles. One may take $d=\|S^{-1/2}\|_2\|\widehat J-J\|_2$. In a fixed unit direction with $\|Av\|=s>0$ the relative directional information error is bounded by $2d/s+(d/s)^2$. At $s=0$ even a small absolute error can create apparent information.

Integrate the log determinant differential along the line segment between the two positive definite information matrices. Every inverse on this path has norm at most $1/\lambda_{\min}(H)$. Bounding the trace by $k$ times the product of norms gives

$$|\widehat g-g|\le r=k(2\|\widehat A\|_2+d)d/\lambda_{\min}(H).$$

This calculation requires a common basis. If the cutoff intersects a repeated eigenvalue, individual directions are ambiguous. Replacing the initial numerical subspace by a learned one would require a separate subspace perturbation analysis.

## Regret after verification

Suppose simultaneously $|g_i-m_i|\le r_i$ for all $M$ available actions. Selecting the largest mean has regret at most $2\max_i r_i$ by inserting both corresponding means. Instead sort $U_i=m_i+r_i$ descending and verify in order, with a budget of $b\ge1$. At step $t\le b$ let $L_t$ be the best numerical score so far. Returning this incumbent gives

$$0\le R_t\le[U_{(t+1)}-L_t]_+\le[U_{(t+1)}-\max_{j\le t}(m_{(j)}-r_{(j)})]_+.$$

Use minus infinity for the missing upper bound after full enumeration. Every unverified score is bounded above by the next upper bound. Verified scores are at most the incumbent. This proves the result and a safe early stop at zero. The first bound is nonincreasing along the ordering. There is no strictly positive improvement guaranteed per check. Without assumptions on gaps the worst remaining candidate could still be best. Known additive acquisition costs may be subtracted from scores and bounds alike.

Our calibrated implementation uses a different sufficient event. For each independent calibration profile take the maximum across actions of absolute score error divided by ensemble sample SD plus $10^{-6}$ in the denominator. With 16 profiles, the 90% split-conformal order statistic is the maximum (rank 16). Multiply that statistic by each new denominator. Under exchangeability with the calibration profiles and a fixed fitting pipeline, the rank of the new maximum gives simultaneous marginal coverage at least $16/17$. Thus the regret certificate holds with at least this probability over calibration and one new profile. Adaptive stopping within this profile preserves this implication. There is no simultaneous guarantee over repeated profiles, systems or shifts. The raw one-SD heuristic has no such guarantee.

The offline benchmark treats the numerical stencil score as truth for the certificate. Noise, offset, missing measurements and nonlinearity in subsequent recovery can change parameter error even at zero design regret. Calibration bounds a score discrepancy, without certifying actual parameter recovery.
