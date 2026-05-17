from scipy.optimize import brentq

from black_scholes import (
    black_scholes_call
)


def calculate_implied_volatility(
    market_price,
    S,
    K,
    T,
    r
):

    objective_function = (
        lambda sigma:
        black_scholes_call(
            S,
            K,
            T,
            r,
            sigma
        )
        - market_price
    )

    implied_vol = brentq(
        objective_function,
        0.001,
        5
    )

    return implied_vol