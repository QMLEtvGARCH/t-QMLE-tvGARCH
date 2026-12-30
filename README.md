# Time-Varying GARCH Models with Student-t Errors

MATLAB code for local quasi-maximum likelihood estimation of tvGARCH(p,1)
models: a Monte Carlo study for tvGARCH(1,1) and tvGARCH(2,1), and an
application to the S&P 500 index.

## Model

    X_t = sqrt(h_t) * xi_t
    h_t = omega(t/n) + sum_{j=1..p} alpha_j(t/n) X_{t-j}^2 + beta(t/n) h_{t-1}

The errors `xi_t` are Student-t, standardized to unit variance.

## Repository structure

| File | Purpose |
|---|---|
| `tvGARCH_local_estimation.m` | Monte Carlo study, tvGARCH(1,1) |
| `tvGARCH21_local_estimation.m` | Monte Carlo study, tvGARCH(2,1) |
| `sp500/mainscript_SP500.m` | S&P 500 application: estimation, plots, AIC |
| `sp500/estimate_tvgarch_t.m` | Local Student-t QMLE of tvGARCH(1,1) |
| `sp500/garch_t_log_likelihood.m` | Weighted Student-t likelihood |
| `sp500/sp500.txt` | Daily S&P 500 data, 2020-04-03 to 2023-03-31 |

## Requirements

- Monte Carlo study: MATLAB with the Statistics and Machine Learning Toolbox
  (for `randg`).
- S&P 500 application: MATLAB R2020b or later.

## Monte Carlo study

```matlab
r1 = tvGARCH_local_estimation();
r2 = tvGARCH21_local_estimation();
```

Settings can be changed through a structure:

```matlab
r2 = tvGARCH21_local_estimation(struct('Nrep',500));
```

| Setting | (1,1) | (2,1) |
|---|---|---|
| Sample sizes `Ns` | 1000, 2000, 5000 | 1000, 2000, 5000 |
| Replications `Nrep` | 5 | 10 |
| Degrees of freedom `nu` | 5 | 5 |
| Bandwidth `h` (Gaussian kernel) | 0.08 | 0.08 |

### True parameter functions

| Parameter | (1,1) | (2,1) |
|---|---|---|
| omega(u) | 1 + 0.5 sin(5u) | 1 + 0.5 sin(5u) |
| alpha1(u) | 0.1 + 0.4 cos^2(4u) | 0.1 + 0.15 cos^2(4u) |
| alpha2(u) | - | 0.05 + 0.05 u^2 |
| beta(u) | 0.01 + 0.4u | 0.1 + 0.04u |

Each script compares Student-t and Gaussian local QMLE (SRMISE), and compares
the time-varying Student-t model with a constant-parameter Student-t GARCH
(AIC). Results are written to `results_SRMISE_p*.csv`, `results_AIC_p*.csv`
and `Figure_*.png` in the current folder.

## S&P 500 application

In MATLAB, set the current folder to `sp500`, then run:

```matlab
mainscript_SP500
```

The script computes log returns (in percent), estimates `nu` from the full
sample, and fits tvGARCH(1,1) with Epanechnikov, uniform and Gaussian kernels
(bandwidth 0.09). It produces parameter, diagnostic and volatility plots, and
an AIC comparison with a constant-parameter GARCH-t.

## Notes

- With `nu = 5`, the (2,1) design satisfies the fourth-moment condition on a
  grid over [0,1]. The (1,1) design does not.
- With a small number of replications, the results vary noticeably and should
  be treated as preliminary.
