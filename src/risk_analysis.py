import numpy as np


def analyze_vega_exposure(
    vegas
):

    return np.sum(vegas)


def volatility_shock_scenario(
    S,
    shock_percent
):

    shocked_price = (
        S
        * (
            1 + shock_percent
        )
    )

    return shocked_price