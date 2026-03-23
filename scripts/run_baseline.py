from monte_carlo_option_pricing import black_scholes_price, mc_european_option_price


def main() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.03
    sigma = 0.2
    T = 1.0
    n_paths = 200_000

    bs = black_scholes_price(S0=S0, K=K, r=r, sigma=sigma, T=T, option_type="call")
    mc_plain = mc_european_option_price(
        S0=S0,
        K=K,
        r=r,
        sigma=sigma,
        T=T,
        n_paths=n_paths,
        option_type="call",
        seed=7,
    )
    mc_antithetic_cv = mc_european_option_price(
        S0=S0,
        K=K,
        r=r,
        sigma=sigma,
        T=T,
        n_paths=n_paths,
        option_type="call",
        seed=7,
        antithetic=True,
        control_variate=True,
    )

    print(f"Black-Scholes price: {bs:.6f}")
    print()
    print("Plain Monte Carlo")
    print(f"  price      = {mc_plain.price:.6f}")
    print(f"  std_error  = {mc_plain.std_error:.6f}")
    print(f"  95% CI     = [{mc_plain.ci_low:.6f}, {mc_plain.ci_high:.6f}]")
    print()
    print("Monte Carlo with antithetic variates + control variate")
    print(f"  price      = {mc_antithetic_cv.price:.6f}")
    print(f"  std_error  = {mc_antithetic_cv.std_error:.6f}")
    print(f"  95% CI     = [{mc_antithetic_cv.ci_low:.6f}, {mc_antithetic_cv.ci_high:.6f}]")


if __name__ == "__main__":
    main()
