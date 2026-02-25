import pandas as pd
import numpy as np
import glob
import tensorflow as tf


DATA_PATH = "../data/*.csv"

def load_data():
    files = glob.glob(DATA_PATH)
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def build_model() -> tf.keras.Model:
    normalizer = tf.keras.layers.Normalization()

    model = tf.keras.Sequential([
        normalizer,
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.0005),
        loss="binary_crossentropy"
    )

    return model


def compute_class_weights(y: np.ndarray) -> dict:
    num_pos = np.sum(y == 1)
    num_neg = np.sum(y == 0)
    total = len(y)

    weight_0 = total / (2.0 * num_neg)
    weight_1 = total / (2.0 * num_pos)

    return {0: weight_0, 1: weight_1}


def train_model(end_year: int, epochs: int = 200, batch_size: int = 16) -> tf.keras.Model:

    full_df = load_data()

    train_df = full_df[full_df["SEASON"] <= end_year].copy()

    X_train = train_df.drop(columns=["TEAM_ID", "TEAM_NAME", "CHAMP"], errors="ignore").astype("float32").values

    y_train = train_df["CHAMP"].astype("float32").values

    model = build_model()

    normalizer_layer = model.layers[0]
    normalizer_layer.adapt(X_train)

    class_weights = compute_class_weights(y_train)

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        class_weight=class_weights,
        verbose=1,
        callbacks=[early_stop]
    )

    return model


year = 2024 # the year up to which data will be used to train the model

model = train_model(year)

model.save(f"../models/champ_predict_model_{year}.keras")
print(f"{year} model saved.")