import numpy as np


def extract_features(history, sensor_columns):

    history = np.asarray(history, dtype=float)

    if history.ndim != 2:
        raise ValueError("Expected two-dimensional input.")

    if history.shape[0] < 2:
        raise ValueError("Insufficient history.")

    if history.shape[1] != len(sensor_columns):
        raise ValueError("Invalid feature dimensions.")

    if not np.isfinite(history).all():
        raise ValueError("Invalid sensor measurements.")

    row = dict(zip(sensor_columns, history[-1]))

    for i, col in enumerate(sensor_columns):

        signal = history[:, i]

        row[f"{col}_mean"] = signal.mean()
        row[f"{col}_std"] = signal.std(ddof=1)

        row[f"{col}_change"] = (
            signal[-1] - signal[-2]
        )

        row[f"{col}_rms"] = np.sqrt(
            np.mean(signal ** 2)
        )

        row[f"{col}_range"] = (
            signal.max() - signal.min()
        )

    return row
