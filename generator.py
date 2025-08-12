


# generator.py
import time, os, threading, random, pickle, json
from typing import Callable, Optional, Tuple
from datetime import datetime, timezone
from collections import deque
import numpy as np
import pandas as pd

# Optional: used only with the fallback model
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


DATA_MEAN = {"temp_lag1": 22.5, "humidity": 60.5, "light": 0}  # default means for synthetic data


def _load_existing_model(
    model_path=r"assets/model.pkl",
    meta_path: str = r"assets/model_meta.json",
    scaler_path: str = r"assets/scaler.pkl"  # kept for backward-compat; usually not used
) -> Tuple[Callable[[np.ndarray], np.ndarray], Optional[StandardScaler]]:
    """ Load a fitted model (and optional scaler) from disk.
        Returns
            predict_fn : callable
                Expects a 2D numpy array with cols ordered like in meta['features']
                Returns a 1D numpy array of predictions.
            scaler : Optional[StandardScaler]
                Remains for compatibility; not used when model already handles scaling.
    """
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    features = ["temp_lag1", "humidity", "light"]  # default ordering
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if isinstance(meta, dict) and "features" in meta:
            features = meta["features"]
    # capture "features" in the closure to document expected order
    def predict_fn(X):
        #? NOTE: X must already be shaped (n_samples, len(features)) with that exact order
        # Ensure named columns in the expected order
        X_df = pd.DataFrame(X, columns=features)
        X_in = scaler.transform(X_df) if scaler is not None else X_df
        return np.asarray(model.predict(X_in)).ravel()
    return predict_fn, scaler


def _generate_synthetic_data(n: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """ fallback method to generate synthetic data for (humidity, light) -> temperature """
    rng = np.random.default_rng(42)
    # center initial guess around realistic means with DATA_MEAN
    temp_lag1 = rng.normal(loc=DATA_MEAN['temp_lag1'], scale=2.0, size=n)
    humidity = rng.normal(loc=DATA_MEAN['humidity'], scale=8.0, size=n).clip(20, 95)
    light = rng.choice([0, 1], size=n, p=[0.25, 0.75])
    # nonlinear relationship: temp depends on humidity, log(light), and an interaction
    temp_base = (
        0.80 * temp_lag1
        + 0.03 * (humidity - DATA_MEAN['humidity'])
        + 0.002 * (humidity - DATA_MEAN['humidity']) ** 2
        + 0.6 * light
    )
    # add small noise term so the model learns a smooth mapping
    temp = temp_base + rng.normal(0, 0.5, size=n)
    X = np.c_[temp_lag1, humidity, light]
    y = temp
    # simple polynomial pipeline as the nonlinear (quadratic polynomial) fallback model
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])
    pipe.fit(X, y)
    # Keep scaler=None since the pipeline handles it internally
    return lambda X_in: np.asarray(pipe.predict(X_in)).ravel()


def _load_or_build_model() -> Tuple[Callable, Optional[StandardScaler]]:
    """ Try to load fitted model & scaler from disk.
        Fallback: fit a small synthetic nonlinear model to mimic MQTTset-style relationships.
        Returns a tuple: (predict_fn, feature_scaler or None)
            - predict_fn: callable(X) -> y_hat
            - feature_scaler: a sklearn-like transformer or None
    """
    model_path = r"assets/model.pkl"
    if os.path.exists(model_path):
        print(f"Loading existing model from '{model_path}'...")
        return _load_existing_model(model_path)
    # ----- Fallback synthetic model -----
    return _generate_synthetic_data(), None # no scaler used for synthetic data



# TODO: might make this a class (oriented around managing the thread) for more flexibility later

def start_data_generator(
    sensor_data: deque,
    interval_s: float = 0.5,
    ar_phi: float = 0.3,
    ar_sigma: float = 0.05,
    seed: int = 7
) -> threading.Thread:
    """ Launch a background thread that appends readings into `sensor_data` (a deque) at a fixed interval.
        Readings emulate an IoT sensor stream and AR(1) process noise.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed + 123)
    predict_fn, _ = _load_or_build_model()
    # initialize slowly changing signals with only small perturbations
    temp_prev = DATA_MEAN['temp_lag1'] + np_rng.normal(loc=0, scale=0.25)  # temp_lag1 seed
    humidity = max(10, min(95, DATA_MEAN['humidity'] + np_rng.normal(loc=0, scale=0.4)))
    light = DATA_MEAN['light']  # light is binary, so just set to the dataset mode
    # AR(1) process noise state for temperature
    ar_state = 0.0
    # Light persistence: high value -> infrequent flips (reduces flicker)
    light_persistence = 0.975


    def _step(prev_temp, prev_h, prev_l, prev_ar):
        """ Generate a new reading based on previous state and the model (as auto-regressive process). """
        # Drift + jitter for features in reasonable ranges
        h = max(10, min(95, prev_h + rng.uniform(-0.25, 0.25)))
        # toggle light with low probability to avoid high-frequency flicker
        l = 1 - prev_l if rng.random() > light_persistence else prev_l
        # Nonlinear model prediction (ORDER: [temp_lag1, humidity, light])
        X = np.array([[prev_temp, h, l]], dtype=float)
        temp_hat = float(predict_fn(X)[0])
        # AR(1) noise for temperature
        ar = ar_phi * prev_ar + np_rng.normal(loc=0, scale=ar_sigma)
        # small relaxation to avoid abrupt changes
        temp = prev_temp + 0.4 * (temp_hat - prev_temp) + ar
        # Timestamp ISO8601
        reading = {
            "ts": datetime.now(tz=timezone.utc).isoformat(timespec="seconds") + "Z",
            "temperature": round(temp, 3),
            "humidity": round(h, 2),
            "light": bool(l),  # store as boolean
        }
        return reading, temp, h, l, ar

    # run the generator in a background thread
    def _run():
        nonlocal temp_prev, humidity, light, ar_state
        # Warmup: pre-fill deque so /data has something to return
        for _ in range(min(sensor_data.maxlen, 1000)):
            reading, temp_prev, humidity, light, ar_state = _step(temp_prev, humidity, light, ar_state)
            sensor_data.append(reading)
        while True:
            reading, temp_prev, humidity, light, ar_state = _step(temp_prev, humidity, light, ar_state)
            sensor_data.append(reading)
            time.sleep(interval_s)

    # Start the background thread and return a reference to it
    thread = threading.Thread(target=_run, daemon=True, name="DataGenerator")
    thread.start()
    return thread
