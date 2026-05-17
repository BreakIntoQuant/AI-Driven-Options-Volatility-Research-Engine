from black_scholes import (
    black_scholes_call
)


def adaptive_option_pricing(
    S,
    K,
    T,
    r,
    predicted_volatility
):

    option_price = (
        black_scholes_call(
            S,
            K,
            T,
            r,
            predicted_volatility
        )
    )

    return option_price