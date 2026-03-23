from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    antithetic: bool
    control_variate: bool


def _validate_option_type(option_type: str) -> None:
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")


def _validate_inputs(S0: float, K: float, r: float, sigma: float, T: float, n_paths: int) -> None:
    if S0 <= 0.0:
        raise ValueError("S0 must be positive")
    if K <= 0.0:
        raise ValueError("K must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if T <= 0.0:
        raise ValueError("T must be positive")
    if n_paths < 2:
        raise ValueError("n_paths must be at least 2")


def _payoff(ST: np.ndarray, K: float, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(ST - K, 0.0)
    return np.maximum(K - ST, 0.0)


def simulate_terminal_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    seed: int | None = None,
    antithetic: bool = False,
) -> np.ndarray:
    _validate_inputs(S0, S0, r, sigma, T, n_paths)
    rng = np.random.default_rng(seed)

    if antithetic:
        if n_paths % 2 != 0:
            raise ValueError("n_paths must be even when antithetic=True")
        half = n_paths // 2
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])
    else:
        z = rng.standard_normal(n_paths)

    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * math.sqrt(T) * z
    return S0 * np.exp(drift + diffusion)


def simulate_gbm_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    antithetic: bool = False,
) -> np.ndarray:
    _validate_inputs(S0, S0, r, sigma, T, n_paths)
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol = sigma * math.sqrt(dt)

    if antithetic:
        half = n_paths // 2
        z = rng.standard_normal((half, n_steps))
        z = np.vstack([z, -z])
    else:
        z = rng.standard_normal((n_paths, n_steps))

    log_returns = drift + vol * z
    log_paths = np.cumsum(log_returns, axis=1)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(log_paths)
    return paths


def mc_european_option_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    option_type: str = "call",
    seed: int | None = None,
    antithetic: bool = False,
    control_variate: bool = False,
) -> MCResult:
    _validate_inputs(S0, K, r, sigma, T, n_paths)
    _validate_option_type(option_type)

    ST = simulate_terminal_gbm(
        S0=S0,
        r=r,
        sigma=sigma,
        T=T,
        n_paths=n_paths,
        seed=seed,
        antithetic=antithetic,
    )

    discounted_payoff = math.exp(-r * T) * _payoff(ST, K, option_type)

    if control_variate:
        discounted_ST = math.exp(-r * T) * ST
        expected_discounted_ST = S0
        variance = np.var(discounted_ST, ddof=1)
        if variance <= 0.0:
            raise ValueError("control variate variance must be positive")
        covariance = np.cov(discounted_payoff, discounted_ST, ddof=1)[0, 1]
        beta = covariance / variance
        samples = discounted_payoff - beta * (discounted_ST - expected_discounted_ST)
    else:
        samples = discounted_payoff

    price = float(np.mean(samples))
    std_error = float(np.std(samples, ddof=1) / math.sqrt(samples.size))
    half_width = 1.96 * std_error

    return MCResult(
        price=price,
        std_error=std_error,
        ci_low=price - half_width,
        ci_high=price + half_width,
        n_paths=int(samples.size),
        antithetic=antithetic,
        control_variate=control_variate,
    )
