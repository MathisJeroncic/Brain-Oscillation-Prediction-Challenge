# -------------------------
# Imports
# -------------------------

import numpy as np


# -------------------------
# Gestion modèles
# -------------------------

def train_model(model,X,y):
    history = model.fit(
        X,
        y,
        epochs=3,
        batch_size=32,
        validation_split=0.2,
        shuffle=True
    )#epochs c'était 20 en speed 3 et en max 5
    return model, history

def predict_model(model,X):
    # Probabilités (N, 3)
    proba = model.predict(X)
    # Classes finales (0,1,2)
    y = np.argmax(proba, axis=1)
    return y


def evaluate_model(model,X,y):
    loss, accuracy = model.evaluate(X, y, verbose=0)
    return loss, accuracy