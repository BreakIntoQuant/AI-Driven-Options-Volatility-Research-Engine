import numpy as np
from scipy.stats import norm


def black_scholes_call(
    S,
    K,
    T,
    r,
    sigma
):

    S = float(S)
    K = float(K)
    T = float(T)
    r = float(r)
    sigma = float(sigma)

    d1 = (
        np.log(S / K)
        + (
            r
            + 0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )

    d2 = (
        d1
        - sigma * np.sqrt(T)
    )

    call_price = (
        S * norm.cdf(d1)
        - K
        * np.exp(-r * T)
        * norm.cdf(d2)
    )

    return float(call_price)


def black_scholes_put(
    S,
    K,
    T,
    r,
    sigma
):

    S = float(S)
    K = float(K)
    T = float(T)
    r = float(r)
    sigma = float(sigma)

    d1 = (
        np.log(S / K)
        + (
            r
            + 0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )

    d2 = (
        d1
        - sigma * np.sqrt(T)
    )

    put_price = (
        K
        * np.exp(-r * T)
        * norm.cdf(-d2)
        - S * norm.cdf(-d1)
    )

    return float(put_price)