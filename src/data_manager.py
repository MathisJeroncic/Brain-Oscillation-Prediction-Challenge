# -------------------------
# Imports
# -------------------------

import h5py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# -------------------------
# Lecture datasets
# -------------------------

def load_h5(path,folder):
    with h5py.File(path, "r") as f:
        file = f[folder][:]
    return file

def load_csv(path):
    file=pd.read_csv(path,index_col=0)
    return file


# -------------------------
# Séparation features
# -------------------------

def get_until_11th_col(dataset_in):
    '''
    col_names_11 = [
    "n_prev_slow_osc",
    "mean_amp_prev_slow_osc",
    "mean_dur_prev_slow_osc",
    "amp_curr_slow_osc",
    "dur_curr_slow_osc",
    "curr_sleep_stage",
    "time_since_asleep",
    "time_deep_sleep",
    "time_light_sleep",
    "time_rem_sleep",
    "time_wake_sleep"
    ]
    col_names_rest = [f"feature_{i}" for i in range(11, X_train_dataset.shape[1])]
    '''
    dataset_out=dataset_in[:,:11]
    return dataset_out

def get_after_11th_col(dataset_in):
    dataset_out=dataset_in[:,11:]
    return dataset_out


# -------------------------
# Gestion des données
# -------------------------

def split_train_test(X,y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y  # très important pour garder les proportions 0/1/2
    )
    return X_train, X_test, y_train, y_test

def down_sample(dataset_in,points):
    if points!=0:
        dataset_out=dataset_in[:,::points]
    else:
        dataset_out=dataset_in
    return dataset_out

def normalise(dataset_in):
    # normalisation simple
    dataset_out = dataset_in.astype(np.float32)
    dataset_out = (dataset_out - dataset_out.mean(axis=1, keepdims=True)) / (dataset_out.std(axis=1, keepdims=True) + 1e-8)
    return dataset_out