import numpy as np
from scipy.stats import norm


def calculate_delta(
    S,
    K,
    T,
    r,
    sigma
):

    d1 = (
        np.log(S / K)
        + (
            r
            + 0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )

    return norm.cdf(d1)


def calculate_gamma(
    S,
    K,
    T,
    r,
    sigma
):

    d1 = (
        np.log(S / K)
        + (
            r
            + 0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )

    gamma = (
        norm.pdf(d1)
        / (
            S
            * sigma
            * np.sqrt(T)
        )
    )

    return gamma


def calculate_vega(
    S,
    K,
    T,
    r,
    sigma
):

    d1 = (
        np.log(S / K)
        + (
            r
            + 0.5 * sigma**2
        ) * T
    ) / (
        sigma * np.sqrt(T)
    )

    vega = (
        S
        * norm.pdf(d1)
        * np.sqrt(T)
    ) / 100

    return vega