import numpy as np


def monte_carlo_option_pricing(
    S,
    K,
    T,
    r,
    sigma,
    simulations=10000
):

    Z = np.random.standard_normal(
        simulations
    )

    ST = (
        S
        * np.exp(
            (
                r
                - 0.5 * sigma**2
            ) * T
            + sigma
            * np.sqrt(T)
            * Z
        )
    )

    payoff = np.maximum(
        ST - K,
        0
    )

    option_price = (
        np.exp(-r * T)
        * np.mean(payoff)
    )

    return option_price, ST