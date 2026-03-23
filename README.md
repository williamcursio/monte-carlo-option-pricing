# Monte Carlo Option Pricing

A clean starter repository for European option pricing under Black-Scholes dynamics, with Monte Carlo estimation, confidence intervals, and variance reduction.

## What this repository shows

This project is built to signal three things clearly:

1. you know the Black-Scholes benchmark;
2. you can implement a Monte Carlo pricer correctly;
3. you understand statistical error and variance reduction.

The current scope covers:

- Black-Scholes closed-form pricing for European calls and puts
- Black-Scholes Delta and Vega
- exact simulation of terminal prices under geometric Brownian motion
- Monte Carlo pricing with 95% confidence intervals
- antithetic variates
- control variate using the discounted terminal underlying
- convergence study script
- unit tests

## Repository structure

```text
monte-carlo-option-pricing/
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/
│   └── monte_carlo_option_pricing/
│       ├── __init__.py
│       ├── black_scholes.py
│       └── monte_carlo.py
├── scripts/
│   ├── run_baseline.py
│   └── convergence_study.py
├── notebooks/
│   └── 01_pricing_baseline.ipynb
├── tests/
│   ├── test_black_scholes.py
│   └── test_monte_carlo.py
└── figures/
```

## Mathematical setup

Under the risk-neutral measure, the underlying follows:

\[
dS_t = r S_t \, dt + \sigma S_t \, dW_t
\]

which implies:

\[
S_T = S_0 \exp\left(\left(r - \tfrac{1}{2}\sigma^2\right)T + \sigma \sqrt{T} Z\right),
\quad Z \sim \mathcal{N}(0,1)
\]

For a European call, the discounted payoff estimator is:

\[
\hat{V}_N = e^{-rT} \frac{1}{N} \sum_{i=1}^{N} \max(S_T^{(i)} - K, 0)
\]

The Monte Carlo standard error is estimated from the sample standard deviation:

\[
\text{SE}(\hat{V}_N) = \frac{s}{\sqrt{N}}
\]

and the 95% confidence interval is:

\[
\hat{V}_N \pm 1.96 \, \text{SE}(\hat{V}_N)
\]

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Baseline run

```bash
python scripts/run_baseline.py
```

You should see:

- Black-Scholes benchmark
- plain Monte Carlo estimate
- Monte Carlo estimate with antithetic variates and control variate
- standard errors and confidence intervals

## Convergence study

```bash
python scripts/convergence_study.py
```

This saves:

- `figures/convergence.png`

The plot compares absolute pricing error against the Black-Scholes value as the number of simulated paths increases.

## Example usage

```python
from monte_carlo_option_pricing import black_scholes_price, mc_european_option_price

bs = black_scholes_price(
    S0=100.0,
    K=100.0,
    r=0.03,
    sigma=0.2,
    T=1.0,
    option_type="call",
)

mc = mc_european_option_price(
    S0=100.0,
    K=100.0,
    r=0.03,
    sigma=0.2,
    T=1.0,
    n_paths=200_000,
    option_type="call",
    seed=7,
    antithetic=True,
    control_variate=True,
)

print(bs)
print(mc)
```

## What to add next

The natural next extensions are:

1. bump-and-revalue Greeks in Monte Carlo;
2. path-dependent payoffs: Asian, barrier, digital;
3. quasi-Monte Carlo;
4. Longstaff-Schwartz for American-style exercise;
5. Heston or local volatility dynamics.

## Why this repo is strong for a quant profile

This is not a tutorial dump. It already shows:

- analytical benchmark awareness
- numerical implementation
- statistical error quantification
- reproducibility with tests
- structure clean enough to extend into a full research repo
