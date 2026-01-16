# -------------------------
# Imports
# -------------------------

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam


# -------------------------
# LSTM
# -------------------------

def reshape_X_for_LSTM(X):
    # (N, T) -> (N, T, 1)
    X_lstm = X.reshape((X.shape[0], X.shape[1], 1))
    return X_lstm

def create_LSTM(X):

    model = Sequential()
    model.add(
        LSTM(
            16,
            input_shape=(X.shape[1], 1)
        )
    )#Cetait 64 en speed 16

    model.add(Dense(32, activation="relu"))

    # 3 classes → 0,1,2
    model.add(Dense(3, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# -------------------------
# Autres modèles
# -------------------------
