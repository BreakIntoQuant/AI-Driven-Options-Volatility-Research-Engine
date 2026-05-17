from data_loader import (
    download_market_data
)

from black_scholes import (
    black_scholes_call,
    black_scholes_put
)

from greeks import (
    calculate_delta,
    calculate_gamma,
    calculate_vega
)

from monte_carlo import (
    monte_carlo_option_pricing
)

from implied_volatility import (
    calculate_implied_volatility
)

from volatility_features import (
    build_volatility_features
)

from ai_volatility_model import (
    train_volatility_model
)

from regime_detection import (
    classify_volatility_regime
)

from pricing_engine import (
    adaptive_option_pricing
)

from visualization import (
    plot_prediction_vs_actual,
    plot_distribution
)


def main():

    ticker = "SPY"

    print(
        "\nDownloading market data..."
    )

    data = download_market_data(
        ticker,
        "2020-01-01",
        "2025-01-01"
    )

    S = float(data['Close'].values[-1])

    K = float(S * 1.05)

    T = float(1)

    r = float(0.04)

    sigma = float(0.20)

    print(
        "\nRunning Black-Scholes pricing..."
    )

    call_price = (
        black_scholes_call(
            S,
            K,
            T,
            r,
            sigma
        )
    )

    put_price = (
        black_scholes_put(
            S,
            K,
            T,
            r,
            sigma
        )
    )

    print(
        f"\nCall Price: {call_price:.2f}"
    )

    print(
        f"Put Price: {put_price:.2f}"
    )

    print(
        "\nCalculating Greeks..."
    )

    delta = calculate_delta(
        S,
        K,
        T,
        r,
        sigma
    )

    gamma = calculate_gamma(
        S,
        K,
        T,
        r,
        sigma
    )

    vega = calculate_vega(
        S,
        K,
        T,
        r,
        sigma
    )

    print(
        f"\nDelta: {delta:.4f}"
    )

    print(
        f"Gamma: {gamma:.6f}"
    )

    print(
        f"Vega: {vega:.4f}"
    )

    print(
        "\nRunning Monte Carlo pricing..."
    )

    monte_price, simulations = (
        monte_carlo_option_pricing(
            S,
            K,
            T,
            r,
            sigma
        )
    )

    print(
        f"\nMonte Carlo Price: {monte_price:.2f}"
    )

    market_price = monte_price

    implied_vol = (
        calculate_implied_volatility(
            market_price,
            S,
            K,
            T,
            r
        )
    )

    print(
        f"\nImplied Volatility: {implied_vol:.4f}"
    )

    print(
        "\nEngineering volatility features..."
    )

    features = (
        build_volatility_features(
            data
        )
    )

    target = (
        features[
            'Volatility_20D'
        ]
        .shift(-5)
        .dropna()
    )

    aligned_features = (
        features.iloc[:-5]
    )

    print(
        "Training AI volatility model..."
    )

    (
        model,
        predictions,
        y_test,
        mse
    ) = train_volatility_model(
        aligned_features,
        target
    )

    print(
        f"\nVolatility Model MSE: {mse:.6f}"
    )

    regimes = (
        classify_volatility_regime(
            features[
                'Volatility_20D'
            ]
        )
    )

    print(
        "\nLatest Volatility Regime:"
    )

    print(
        regimes.iloc[-1]
    )

    adaptive_price = (
        adaptive_option_pricing(
            S,
            K,
            T,
            r,
            predictions[-1]
        )
    )

    print(
        f"\nAI Adaptive Option Price: {adaptive_price:.2f}"
    )

    print(
        "\nGenerating visualizations..."
    )

    plot_prediction_vs_actual(
        predictions,
        y_test
    )

    plot_distribution(
        simulations
    )

    print(
        "\nAI Derivatives Research Complete."
    )


if __name__ == "__main__":
    main()