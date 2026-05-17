import pandas as pd


def classify_volatility_regime(
    volatility_series
):

    median_vol = (
        volatility_series.median()
    )

    regimes = pd.Series(
        index=volatility_series.index,
        dtype=str
    )

    regimes[
        volatility_series
        > median_vol
    ] = "HIGH VOL"

    regimes[
        volatility_series
        <= median_vol
    ] = "LOW VOL"

    return regimes