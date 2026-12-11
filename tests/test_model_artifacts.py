"""The trained artifacts must load and agree with each other under the pinned versions.

This is the guard for requirements.txt: a TensorFlow/Keras/scikit-learn bump that
can no longer read the saved model or scaler fails here, not in production.
"""
import warnings

import joblib
import numpy as np
import pytest
import tensorflow as tf
from sklearn.exceptions import InconsistentVersionWarning

import config


@pytest.fixture(scope="module")
def artifacts():
    model = tf.keras.models.load_model(config.MODEL_PATH)
    with warnings.catch_warnings():
        # Unpickling with a different scikit-learn than the one that saved the
        # scaler can silently change results, so that warning fails the test.
        warnings.simplefilter("error", InconsistentVersionWarning)
        scaler = joblib.load(config.SCALER_PATH)
    return model, scaler


def test_model_input_matches_scaler_and_config(artifacts):
    model, scaler = artifacts
    _, seq_len, n_features = model.input_shape

    assert n_features == scaler.n_features_in_
    assert seq_len in (None, config.SEQUENCE_LENGTH)


def test_model_produces_a_finite_scaled_prediction(artifacts):
    model, scaler = artifacts
    rng = np.random.default_rng(0)
    window = rng.uniform(0, 1, size=(1, config.SEQUENCE_LENGTH, scaler.n_features_in_))

    out = model.predict(window, verbose=0)

    assert out.shape[0] == 1
    assert np.isfinite(out).all()
