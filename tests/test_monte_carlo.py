from monte_carlo_option_pricing import black_scholes_price, mc_european_option_price


def test_mc_price_is_close_to_black_scholes() -> None:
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
        n_paths=300_000,
        option_type="call",
        seed=123,
    )
    assert abs(mc.price - bs) < 0.08


def test_variance_reduction_reduces_standard_error() -> None:
    plain = mc_european_option_price(
        S0=100.0,
        K=100.0,
        r=0.03,
        sigma=0.2,
        T=1.0,
        n_paths=50_000,
        option_type="call",
        seed=123,
    )
    reduced = mc_european_option_price(
        S0=100.0,
        K=100.0,
        r=0.03,
        sigma=0.2,
        T=1.0,
        n_paths=50_000,
        option_type="call",
        seed=123,
        antithetic=True,
        control_variate=True,
    )
    assert reduced.std_error < plain.std_error
