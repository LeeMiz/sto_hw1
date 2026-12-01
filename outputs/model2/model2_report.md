# Revised Model 2 with integer shares, loans and short sales

This is the full assignment MILP. The prior long-only approximation is archived
under `outputs/preliminary_model2/`. Model 1 uses its original formulation and results.

## Formulation in LaTeX

Here (B) is $1,000,000, (p_i) is the January opening purchase price, and
(x_i^+,x_i^-) are nonnegative integer long and short shares. The binary
flags (y_i^+,y_i^-) select direction. Cash (C) and loan (L) are continuous.

```latex
w_i=p_i(x_i^+-x_i^-)/B,\qquad \lambda=L/B
\max Z=B(\mu^\top w-0.05\lambda)
\sum_i p_i x_i^+ + C=B+L+\sum_i p_i x_i^-
C\ge100000,\qquad 0\le L\le500000
0.12By_i^\pm\le p_ix_i^\pm\le0.50By_i^\pm
y_i^++y_i^-\le1,\qquad 4\le\sum_i(y_i^++y_i^-)\le8
\mu_p=\mu^\top w-0.05\lambda,\qquad \sigma_p^2=w^\top\Sigma w
S_p=\mu_p/\sigma_p\le1
```

Short proceeds are available for reinvestment or cash. Position bounds apply to
absolute dollar positions relative to initial capital. Cash and loan interest are
deterministic. There are no additional collateral, gross-exposure, or fee rules.
Gross expected profit includes returns on the signed positions before loan interest.
Gross exposure sums absolute positions. Net exposure sums signed positions.
Weight bounds are implemented with equivalent integer share bounds using cents.

## Tangents and Big-M

```latex
g_k=\frac{\Sigma r_k}{\sqrt{r_k^\top\Sigma r_k}},\qquad
\widehat{\sigma}_p=\max_k g_k^\top w\le\sigma_p
\sum_k z_k=1,\quad z_k\in\{0,1\},\qquad
(\mu-g_k)^\top w-0.05\lambda\le M_k(1-z_k)
a_k=\mu-g_k
M_k=\min_{t\in\{0,0.05\}}\left[
0.5\sum_{j=1}^{8}|a_k-t\mathbf 1|_{(j)}+
0.5\max(0,t-0.05)+0.9t\right]
```

The sorted magnitudes `|v|_(j)` are in descending order. To bound the inactive
row, subtract (t) from each stock coefficient and add back
((t-0.05)\lambda+t(\sum_i w_i-\lambda)).
The first term of Big-M covers at most eight signed positions with absolute
weight at most 0.5. The other terms use the loan limit and
(\sum_i w_i-\lambda\le0.9), which follows from the cash minimum and budget.

Cauchy–Schwarz gives the tangent lower bound for any signed weights. One selected
tangent must cover net expected return. Every portfolio satisfying this approximate
constraint therefore satisfies the exact Sharpe bound in exact arithmetic.
The exact covariance may accept portfolios that the finite set excludes.

The initial set includes Model 1, the preliminary optimum, both directions for
each stock, and six pairs of high-return longs and low-return shorts. Three
pairs maximize estimated spreads within the nine candidates. The other three
prefer higher covariance-based pair volatility. Refinement retains every existing
tangent and adds the incumbent and nearby blends with the baseline and a spread
direction, omitting duplicate directions.

## Results

Expected annual gross profit is $634,808.44.
Annual loan interest is $24,998.65, leaving expected
annual net profit of $609,809.80. Cash is
$100,000.00 and loan principal is $499,972.93.
Gross and net stock exposures are $3,598,786.45
and $1,399,972.93.

Exact annual variance is 0.3755993235, exact standard
deviation is 61.28615859%, and Sharpe is
0.9950204266. Exact Sharpe compliance is
**satisfied** at an absolute ratio tolerance
of 1e-08. Approximate standard deviation is
61.12202746%. Relative approximation
error is 0.26781109%.

Net expected profit changed by $265,480.48
(+77.100747%) from Model 1. The two models
have different feasible sets because the full model adds funding and shorting
options while also requiring integer shares and the Sharpe bound.

Reached the cap of 2 refinement rounds. Local approximation error measures accuracy at the chosen portfolio.
MILP optimality and any reported bound refer to the finite tangent set. They
provide no global optimality certificate for the exact nonlinear problem.

## Refinement results

| Stage | Directions | Net profit USD | Exact Sharpe | Exact volatility | Approx. volatility | Relative error | Solve time s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | 48 | 595,216.86 | 0.92862629 | 64.096491% | 59.522206% | 7.136559% | 5.032 |
| refined_1 | 52 | 605,269.78 | 0.97537143 | 62.055312% | 60.527424% | 2.462139% | 2.339 |
| refined_2 | 56 | 609,809.80 | 0.99502043 | 61.286159% | 61.122027% | 0.267811% | 1.381 |
