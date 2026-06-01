import logging
from pathlib import Path

from sklearn.metrics import mean_squared_error
from src.core import (
    apply_kernel_smoothing,
    create_lag_features,
    load_temperature_data,
    plot_kernel_smoothing,
    plot_knn_predictions,
    plot_time_series,
    split_time_series,
    train_knn_regressor,
)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def main() -> None:
    configure_logging()
    output_dir = Path(".")
    data = load_temperature_data()
    plot_time_series(data, "Temp", output_dir / "raw_temperatures.png", plot=True)
    data = create_lag_features(data)
    train, test = split_time_series(data, "1989")
    X_train = train.drop("Temp", axis=1)
    y_train = train["Temp"]
    X_test = test.drop("Temp", axis=1)
    y_test = test["Temp"]
    knn = train_knn_regressor(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    mse_knn = mean_squared_error(y_test, y_pred_knn)
    logging.info(f"k-NN Mean Squared Error: {mse_knn:.2f}")
    plot_knn_predictions(
        y_test, y_pred_knn, output_dir / "knn_predictions.png", plot=True
    )
    y_pred_kernel = apply_kernel_smoothing(data)
    plot_kernel_smoothing(
        data, y_pred_kernel, "Temp", output_dir / "kernel_smoothing.png", plot=True
    )


if __name__ == "__main__":
    main()
