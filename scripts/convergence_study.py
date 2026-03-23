from pathlib import Path

import matplotlib.pyplot as plt

from monte_carlo_option_pricing import black_scholes_price, mc_european_option_price


def main() -> None:
    S0 = 100.0
    K = 100.0
    r = 0.03
    sigma = 0.2
    T = 1.0
    option_type = "call"

    path_counts = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
    bs = black_scholes_price(S0=S0, K=K, r=r, sigma=sigma, T=T, option_type=option_type)

    plain_errors = []
    vr_errors = []

    for n_paths in path_counts:
        plain = mc_european_option_price(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_paths=n_paths,
            option_type=option_type,
            seed=42,
        )
        vr = mc_european_option_price(
            S0=S0,
            K=K,
            r=r,
            sigma=sigma,
            T=T,
            n_paths=n_paths,
            option_type=option_type,
            seed=42,
            antithetic=True if n_paths % 2 == 0 else False,
            control_variate=True,
        )
        plain_errors.append(abs(plain.price - bs))
        vr_errors.append(abs(vr.price - bs))

    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.loglog(path_counts, plain_errors, marker="o", label="Plain MC")
    plt.loglog(path_counts, vr_errors, marker="o", label="Antithetic + control variate")
    plt.xlabel("Number of paths")
    plt.ylabel("Absolute pricing error")
    plt.title("Monte Carlo convergence against Black-Scholes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "convergence.png", dpi=200)


if __name__ == "__main__":
    main()
