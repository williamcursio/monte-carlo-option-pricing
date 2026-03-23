from monte_carlo_option_pricing import (
    black_scholes_delta,
    black_scholes_price,
    black_scholes_vega,
)


def test_black_scholes_call_reference_value() -> None:
    price = black_scholes_price(
        S0=100.0,
        K=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        option_type="call",
    )
    assert abs(price - 10.450583572185565) < 1e-10


def test_black_scholes_put_call_parity() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    call = black_scholes_price(S0=S0, K=K, r=r, sigma=sigma, T=T, option_type="call")
    put = black_scholes_price(S0=S0, K=K, r=r, sigma=sigma, T=T, option_type="put")
    parity_gap = call - put - (S0 - K * (2.718281828459045 ** (-r * T)))
    assert abs(parity_gap) < 1e-10


def test_black_scholes_greeks_are_positive_for_call_case() -> None:
    delta = black_scholes_delta(
        S0=100.0,
        K=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
        option_type="call",
    )
    vega = black_scholes_vega(
        S0=100.0,
        K=100.0,
        r=0.05,
        sigma=0.2,
        T=1.0,
    )
    assert 0.0 < delta < 1.0
    assert vega > 0.0
