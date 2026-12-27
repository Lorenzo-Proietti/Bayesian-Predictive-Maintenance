# Bayesian Predictive Maintenance

**Hierarchical Bayesian degradation modelling, stochastic inference and uncertainty-aware maintenance risk estimation.**

An MSc Data Science project completed at the University of Bath in April 2026 (module grade: **93/100**). The project investigates Bayesian inference from first principles and applies probabilistic modelling to an engineering predictive-maintenance problem: estimating the degradation of components from irregular, sparse measurements and quantifying the probability of crossing a critical integrity threshold.

## Project highlights

- Implemented a random-walk Metropolis sampler from scratch and compared posterior-based predictors using Hamiltonian Monte Carlo (HMC/NUTS).
- Built two hierarchical Bayesian exponential degradation models in NumPyro, using partial pooling to share information between densely and sparsely observed components.
- Extended the baseline model with five component-level characteristics and hierarchical shrinkage.
- Used posterior predictive checks, convergence diagnostics and Pareto-smoothed importance sampling leave-one-out cross-validation (PSIS-LOO) to compare model behaviour.
- Developed a vectorised inference prototype for already fitted components, using stored posterior samples to generate forecasts without retraining.

## 1. Bayesian regression and stochastic approximation

The first part investigates nonlinear regression using Gaussian radial basis functions. A synthetic dataset of 30 noisy observations and 1,000 noiseless test points was used to explore hyperparameter uncertainty, posterior sampling and Bayesian model averaging.

The analysis includes:

- Evaluation and visualisation of hyperparameter posterior densities.
- Gaussian random-walk Metropolis sampling, acceptance-rate diagnostics and proposal-scale experiments.
- Joint posterior inference over basis-function, noise and regression parameters.
- Probabilistic programming with NumPyro and the No-U-Turn Sampler (NUTS).
- Comparison of plug-in prediction against full posterior predictive averaging.

| Predictor | Synthetic test RMS error |
|---|---:|
| Plug-in posterior mean predictor | 0.1705 |
| Fully Bayesian posterior averaging | **0.1271** |

Posterior averaging reduced test RMS error by **25.5%** on this synthetic experiment.

## 2. Hierarchical component degradation modelling

The second part models integrity as a declining function of time and estimates the probability that latent integrity falls below a 30% maintenance threshold at day 30.

The original assessed dataset contained **879 irregular measurements across 75 components**, with five component-level characteristics. Fifty components had more extensive observations; 25 had only early measurements. The modelling approach shares information across components while retaining component-specific degradation trajectories.

### Baseline model

For component $i$ at time $t$, the latent integrity is

$$
f_i(t) = u_i \exp\left(-\frac{v_i t}{100}\right)
$$

where $u_i$ represents initial integrity and $v_i$ represents its positive decay rate. Gaussian measurement error is modelled separately. Both parameters are estimated using hierarchical population distributions, with non-centred parameterisations to improve sampling geometry.

### Enhanced model

The enhanced model incorporates standardised component characteristics into the effective decay rate:

$$
f_i(t)=u_i\exp\left[-\frac{t}{100}\left(v_i+\sum_{j=1}^{5}w_jx_{ij}\right)\right]
$$

Global covariate coefficients have a shared shrinkage prior. This allows the model to explain systematic differences in degradation while retaining residual component-level heterogeneity.

Both models were fitted using four NUTS chains with 2,000 warm-up iterations and 2,000 retained draws per chain (**8,000 posterior draws per model**).

### Model comparison

| Diagnostic | Baseline | Enhanced |
|---|---:|---:|
| PSIS-LOO expected log predictive density (elpd) | -2733.51 | **-2718.46** |
| Effective number of parameters (p_loo) | 90.42 | **72.20** |
| Residual log-decay standard deviation | 0.386 | **0.083** |
| Minimum bulk effective sample size (monitored top-level parameters) | 913 | **3,972** |
| Divergent transitions | 0 | 0 |
| Observations with Pareto k > 0.70 | 8 | **0** |

The enhanced model improved elpd by **15.05** (difference SE 4.56) and reduced residual log-decay variability by **78.5%**. The third characteristic had the strongest positive posterior association with degradation rate. These are predictive associations, not demonstrated causal effects.

### Probabilistic risk triage

The probability of latent integrity crossing the maintenance threshold was estimated from the proportion of posterior draws below the threshold at day 30.

| Model-estimated risk group | Components |
|---|---:|
| High risk (probability ≥ 90%) | 12 |
| Uncertain (10% to <90%) | 4 |
| Low risk (<10%) | 9 |
| Total | 25 |

The results demonstrate how probabilistic modelling can support prioritisation of inspections and further data collection rather than relying on point estimates alone. Actual late-life observations for these 25 components were not available, so the forecast probabilities and risk categories were not independently validated against observed failures.

## Technologies

- **Python** — scientific computing and modelling
- **JAX / NumPyro** — probabilistic programming and HMC/NUTS
- **NumPy / SciPy** — numerical methods and posterior inference
- **ArviZ** — MCMC diagnostics and PSIS-LOO model comparison
- **pandas** — data preparation and analysis
- **Matplotlib / seaborn / Graphviz** — statistical visualisation and model diagrams
- **Jupyter Notebook** — exploratory analysis and experimentation

## Reproducibility and data availability

The figures above are from the completed April 2026 coursework, using the original assessment data and saved notebook outputs. The assessment dataset, lecturer-provided notebooks/support code, submitted assessment answers and client-style prediction exports are not included in this public portfolio version unless redistribution is authorised. Any independently developed portfolio demonstration should use a clearly labelled synthetic or appropriately licensed dataset and report its own results separately.

This repository is intended to document the modelling approach and original project achievements. The original four-chain fits have not been rerun as part of preparing this README. A future reproducible demonstration will require its own dataset generation, dependency specification and execution instructions.

## Limitations and future work

- PSIS-LOO is observation-level and is not a complete held-out-component or forward-in-time validation.
- The original sparse components' later outcomes were unavailable, so risk-prediction accuracy and calibration remain unverified.
- The inferred risk refers to underlying latent integrity rather than a noisy individual future measurement.
- The inference prototype supports existing fitted components, not unseen components or production deployment.
- Further work would include time-based and component-level validation, constrained physically plausible decay models, prior sensitivity analysis, and a portable inference interface.

## Author

Lorenzo Proietti — MSc Data Science, University of Bath (2025–2026).

Individual academic project; not an operational maintenance system or an official University of Bath repository.
onian Monte Carlo (HMC/NUTS).
- Built two hierarchical Bayesian exponential degradation models in NumPyro, using partial pooling to share information between densely and sparsely observed components.
- Extended the baseline model with five component-level characteristics and hierarchical shrinkage.
- Used posterior predictive checks, convergence diagnostics and Pareto-smoothed importance sampling leave-one-out cross-validation (PSIS-LOO) to compare model behaviour.
- Developed a vectorised inference prototype for already fitted components, using stored posterior samples to generate forecasts without retraining.
1. Bayesian regression and stochastic approximation
The first part investigates nonlinear regression using Gaussian radial basis functions. A synthetic dataset of 30 noisy observations and 1,000 noiseless test points was used to explore hyperparameter uncertainty, posterior sampling and Bayesian model averaging.

The analysis includes:
- Evaluation and visualisation of hyperparameter posterior densities.
- Gaussian random-walk Metropolis sampling, acceptance-rate diagnostics and proposal-scale experiments.
- Joint posterior inference over basis-function, noise and regression parameters.
- Probabilistic programming with NumPyro and the No-U-Turn Sampler (NUTS).
- Comparison of plug-in prediction against full posterior predictive averaging.
Predictor	Synthetic test RMS error
Plug-in posterior mean predictor	0.1705
Fully Bayesian posterior averaging	0.1271
Posterior averaging reduced test RMS error by 25.5% on this synthetic experiment.
2. Hierarchical component degradation modelling
The second part models integrity as a declining function of time and estimates the probability that latent integrity falls below a 30% maintenance threshold at day 30.

The original assessed dataset contained 879 irregular measurements across 75 components, with five component-level characteristics. Fifty components had more extensive observations; 25 had only early measurements. The modelling approach shares information across components while retaining component-specific degradation trajectories.
Baseline model
For component $i$ at time $t$, the latent integrity is
\[
f_i(t) = u_i \exp\left(-\frac{v_i t}{100}\right)
\]
where $u_i$ represents initial integrity and $v_i$ represents its positive decay rate. Gaussian measurement error is modelled separately. Both parameters are estimated using hierarchical population distributions, with non-centred parameterisations to improve sampling geometry.
Enhanced model
The enhanced model incorporates standardised component characteristics into the effective decay rate:
\[
f_i(t)=u_i\exp\left[-\frac{t}{100}\left(v_i+\sum_{j=1}^{5}w_jx_{ij}\right)\right]
\]
Global covariate coefficients have a shared shrinkage prior. This allows the model to explain systematic differences in degradation while retaining residual component-level heterogeneity.

Both models were fitted using four NUTS chains with 2,000 warm-up iterations and 2,000 retained draws per chain (8,000 posterior draws per model).
Model comparison
Diagnostic	Baseline	Enhanced
PSIS-LOO expected log predictive density (elpd)	-2733.51	-2718.46
Effective number of parameters (p_loo)	90.42	72.20
Residual log-decay standard deviation	0.386	0.083
Minimum bulk effective sample size (monitored top-level parameters)	913	3,972
Divergent transitions	0	0
Observations with Pareto k > 0.70	8	0
The enhanced model improved elpd by 15.05 (difference SE 4.56) and reduced residual log-decay variability by 78.5%. The third characteristic had the strongest positive posterior association with degradation rate. These are predictive associations, not demonstrated causal effects.
Probabilistic risk triage
The probability of latent integrity crossing the maintenance threshold was estimated from the proportion of posterior draws below the threshold at day 30.
Model-estimated risk group	Components
High risk (probability ≥ 90%)	12
Uncertain (10% to <90%)	4
Low risk (<10%)	9
Total	25
The results demonstrate how probabilistic modelling can support prioritisation of inspections and further data collection rather than relying on point estimates alone. Actual late-life observations for these 25 components were not available, so the forecast probabilities and risk categories were not independently validated against observed failures.
Technologies
- Python — scientific computing and modelling
- JAX / NumPyro — probabilistic programming and HMC/NUTS
- NumPy / SciPy — numerical methods and posterior inference
- ArviZ — MCMC diagnostics and PSIS-LOO model comparison
- pandas — data preparation and analysis
- Matplotlib / seaborn / Graphviz — statistical visualisation and model diagrams
- Jupyter Notebook — exploratory analysis and experimentation
Reproducibility and data availability
The figures above are from the completed April 2026 coursework, using the original assessment data and saved notebook outputs. The assessment dataset, lecturer-provided notebooks/support code, submitted assessment answers and client-style prediction exports are not included in this public portfolio version unless redistribution is authorised. Any independently developed portfolio demonstration should use a clearly labelled synthetic or appropriately licensed dataset and report its own results separately.

This repository is intended to document the modelling approach and original project achievements. The original four-chain fits have not been rerun as part of preparing this README. A future reproducible demonstration will require its own dataset generation, dependency specification and execution instructions.
Limitations and future work
- PSIS-LOO is observation-level and is not a complete held-out-component or forward-in-time validation.
- The original sparse components' later outcomes were unavailable, so risk-prediction accuracy and calibration remain unverified.
- The inferred risk refers to underlying latent integrity rather than a noisy individual future measurement.
- The inference prototype supports existing fitted components, not unseen components or production deployment.
- Further work would include time-based and component-level validation, constrained physically plausible decay models, prior sensitivity analysis, and a portable inference interface.
Author
Lorenzo Proietti — MSc Data Science, University of Bath (2025–2026).

Individual academic project; not an operational maintenance system or an official University of Bath repository.
