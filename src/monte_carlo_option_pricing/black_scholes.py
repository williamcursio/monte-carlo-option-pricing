from __future__ import annotations

import math

from scipy.stats import norm


def _validate_option_type(option_type: str) -> None:
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")


def _d1_d2(S0: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    if S0 <= 0.0:
        raise ValueError("S0 must be positive")
    if K <= 0.0:
        raise ValueError("K must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if T <= 0.0:
        raise ValueError("T must be positive")

    variance_root = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / variance_root
    d2 = d1 - variance_root
    return d1, d2


def black_scholes_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option_type: str = "call",
) -> float:
    _validate_option_type(option_type)
    d1, d2 = _d1_d2(S0, K, r, sigma, T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

    return K * math.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def black_scholes_delta(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option_type: str = "call",
) -> float:
    _validate_option_type(option_type)
    d1, _ = _d1_d2(S0, K, r, sigma, T)

    if option_type == "call":
        return float(norm.cdf(d1))

    return float(norm.cdf(d1) - 1.0)


def black_scholes_vega(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
) -> float:
    d1, _ = _d1_d2(S0, K, r, sigma, T)
    return float(S0 * norm.pdf(d1) * math.sqrt(T))
