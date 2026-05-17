from sklearn.ensemble import (
    RandomForestRegressor
)

from sklearn.metrics import (
    mean_squared_error
)


def train_volatility_model(
    features,
    target
):

    split = int(
        len(features) * 0.8
    )

    X_train = features.iloc[:split]
    X_test = features.iloc[split:]

    y_train = target.iloc[:split]
    y_test = target.iloc[split:]

    model = (
        RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            random_state=42
        )
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    return (
        model,
        predictions,
        y_test,
        mse
    )