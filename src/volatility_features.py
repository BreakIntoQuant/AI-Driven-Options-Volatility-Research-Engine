import pandas as pd
import numpy as np


def build_volatility_features(
    data
):

    features = pd.DataFrame()

    returns = (
        data['Close']
        .pct_change()
    )

    features['Returns'] = returns

    features['Volatility_20D'] = (
        returns
        .rolling(20)
        .std()
    )

    features['Momentum_20D'] = (
        data['Close']
        / data['Close']
        .rolling(20)
        .mean()
    )

    features['Momentum_50D'] = (
        data['Close']
        / data['Close']
        .rolling(50)
        .mean()
    )

    features['Drawdown'] = (
        data['Close']
        / data['Close']
        .cummax()
        - 1
    )

    return features.dropna()