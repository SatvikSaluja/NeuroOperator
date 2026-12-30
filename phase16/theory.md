# What the numerical ceiling and the certificate measure

All claims below are local. Let B be positive definite prior plus initial information, V and N orthonormal bases for weak and complementary coordinates, F the added whitened Gram matrix. The conditional criterion subtracts log det of VᵀBV from log det of Vᵀ(B+F)V. The joint-estimation criterion instead differences

    L(M) = log det M − log det(NᵀMN).

Block Gaussian elimination in [V,N] shows this is log determinant of the weak Schur complement. Its inverse is the weak block of the full covariance. If B is diagonal in this basis, the new cross block subtracts positive semidefinite information. Thus conditional scoring can overstate marginal precision, even with perfect slopes.

## Projected error

Write H=VᵀBV, X=Σ^(−1/2)JV H^(−1/2). Utility is the sum of log(1+s²) over singular values of X. The derivative 2s/(1+s²) is bounded by one on the nonnegative axis. Cauchy–Schwarz and the singular-value perturbation inequality therefore bound the absolute utility error by

    sqrt(k) ||Σ^(−1/2)(Jhat−J)V H^(−1/2)||_F.

This ignores perturbations orthogonal to the weak subspace. It can be smaller than the global phase 15 bound but requires an actual upper bound on projected error. For marginal utility apply the bound twice with full and nuisance spaces and add the radii.

## Subspace uncertainty

Align Vhat with V by an orthogonal Procrustes rotation. Write e for the resulting spectral norm distance, bounded by sqrt(2) times the sine of the largest principal angle by the principal-angle formula. Expand Vhatᵀ M Vhat − Vᵀ M V into two terms each containing one basis difference. Its norm is at most 2e ||M||. Both restrictions exceed λmin(M)I. Integrating the log determinant differential along their convex combination bounds the absolute log determinant difference by 2ke κ(M). Add these terms at B and B+F. This is conditional on common B,F. A tiny eigenvalue gap allows large rotations. A tied cutoff may have no unique weak space.

## When utility improves recovery

In a correctly specified linear Gaussian model with fixed actions or actions based only on observed history, posterior mean has conditional squared weak loss tr(Cw). If the weak posterior covariance is spherical, information gain g yields loss k c0 exp(−g/k) where c0 is the geometric mean initial variance. Regret r thus multiplies expected squared loss by exp(r/k) for one fixed history. More generally if condition number is at most K, each eigenvalue is at most K times its geometric mean, giving a ratio bound K exp(r/k). This does not order MAE, biased local estimates or individual realized errors. For example covariance diag(.01,1) has smaller determinant but larger trace than diag(.2,.2).

## Value of adaptation

For a finite action set, expected max minus max expected utility is nonnegative. Equality holds exactly if a common maximizing action exists almost surely, since the gap to a best fixed action is nonnegative and has zero mean only when zero almost surely. Under partial information H replace each score by its conditional expectation given H. Conditional Jensen bounds its ceiling by the fully informed ceiling. This is the relevant difference between a supplied center and an unknown true profile. With exact utilities, the in-sample average of the maxima is unbiased for its expectation. Maximizing the protocol sample averages is upward biased. Subtraction therefore biases the development gap downward in expectation. The independent evaluation compares to a frozen fitted fixed action, so it can overstate the benefit versus the population-best fixed design.

Any policy with expected loss to the numerical ceiling below the fixed gap beats that fixed action on utility. It need not beat it after costs. Under simultaneous utility errors bounded by r_i, sorting by upper endpoints and verifying b actions leaves regret at most positive part of largest remaining upper endpoint minus best verified score. This statement follows by partitioning candidates into checked and unchecked sets. Calibration applies to one exchangeable profile and one specified candidate library. Adaptive histories outside that calibration regime require new guarantees.

## Large projected errors

For nonnegative s and h, the increase log(1+(s+h)²) − log(1+s²) is maximized at s(s+h)=1. Differentiation gives this unique maximum, which equals 2 asinh(h/2). Interchange the endpoints to bound the absolute difference. Now let e bound the Frobenius error of the whitened projected Jacobian X defined above. Summing the scalar inequalities over k singular values, applying concavity of asinh on the positive axis and bounding the sum of singular-value differences by √k e yields

    |Δutility| ≤ 2 k asinh(e / (2 √k)) ≤ √k e.

This is deterministic when the error bound is deterministic. When e is a split-conformal quantile of the maximum over protocols, the guarantee is marginal over an exchangeable test profile, conditional on frozen predictor training. It is not a simultaneous guarantee over test profiles. A global radius changes certificate size but cannot change which protocol ranks first. The numerical checks below test usefulness of the bound, not originality of the inequality.

## An architectural lower bound on repeated stimuli

Let a trace consist of B blocks of length L, the drive and clock being identical across blocks. Parameters are broadcast. A cyclic shift by L samples leaves the input unchanged. A pointwise linear layer, pointwise nonlinearity and a Fourier multiplier all commute with this shift. Their composition must therefore have identical output blocks. This uses the absence of positional inputs beyond the repeated clock, block-dependent padding, and hidden states that carry across blocks.

For target blocks y_b and any repeated output v, the squared error equals

    Σ_b ||y_b − mean(y)||² + B ||v − mean(y)||².

The cross term vanishes by centering across blocks. The first term divided by the number of samples and square-rooted is the smallest possible RMSE under exact repetition. This is a diagnostic using reference traces. It is unavailable at inference. A time cue that distinguishes blocks removes the symmetry. It does not reconstruct hidden membrane state. A separate effect comes from using the same spectral indices at different durations. With indices 0 through 11 and total duration H ms, the highest retained frequency is 11/H cycles per ms. At H = 1024 the nonzero fundamental of the repeated drive is index 16. The spectral branch omits it, while the pointwise bypass can still transmit the drive. Changing the bandwidth alone preserves shift equivariance.
