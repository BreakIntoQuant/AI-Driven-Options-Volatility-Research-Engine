import matplotlib.pyplot as plt
import seaborn as sns


def plot_prediction_vs_actual(
    predictions,
    actual
):

    plt.figure(figsize=(12, 6))

    plt.plot(
        actual.values,
        label='Actual Volatility'
    )

    plt.plot(
        predictions,
        label='Predicted Volatility'
    )

    plt.legend()

    plt.title(
        'AI Volatility Forecast'
    )

    plt.savefig(
        'charts/ai_volatility_forecast.png'
    )

    print(
        "AI volatility forecast saved."
    )


def plot_distribution(
    simulated_prices
):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        simulated_prices,
        bins=50,
        kde=True
    )

    plt.title(
        'Monte Carlo Price Distribution'
    )

    plt.savefig(
        'charts/monte_carlo_option_paths.png'
    )

    print(
        "Monte Carlo distribution saved."
    )