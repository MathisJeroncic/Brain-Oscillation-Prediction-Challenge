# -------------------------
# Imports
# -------------------------

from config import X_DATASET_PATH,X_DATASET_FOLDER,Y_DATASET_PATH,Y_DATASET_LABEL
from src.data_manager import load_h5,load_csv,get_until_11th_col,get_after_11th_col,down_sample,split_train_test,normalise
from src.models import reshape_X_for_LSTM, create_LSTM
from src.model_manager import train_model,evaluate_model
import argparse

# -------------------------
# Récupération arguments
# -------------------------

parser = argparse.ArgumentParser(description="DeepSleep")

parser.add_argument("--downsample", type=int, default=0)
parser.add_argument(
    "--model",
    type=str,
    default="lstm",
    choices=["lstm", "cnn"],
    help="Model architecture to use"
)

args = parser.parse_args()

# -------------------------
# Chargement données
# -------------------------

X_dataset=load_h5(X_DATASET_PATH,X_DATASET_FOLDER)
X_meta_features_dataset=get_until_11th_col(X_dataset)
X_temporal_features_dataset=get_after_11th_col(X_dataset)
X_temporal_features_dataset_norm=normalise(X_temporal_features_dataset)
X=down_sample(X_temporal_features_dataset_norm,args.downsample)

y_dataset=load_csv(Y_DATASET_PATH)
y=y_dataset[Y_DATASET_LABEL].values

X_train, X_test, y_train, y_test=split_train_test(X,y)


# -------------------------
# Création modèles
# -------------------------
if args.model=="lstm":
    X_train=reshape_X_for_LSTM(X_train)
    model=create_LSTM(X_train)


# -------------------------
# Entrainement modèles
# -------------------------

model,history=train_model(model,X_train,y_train)

# -------------------------
# Evaluation modèles
# -------------------------
if args.model=="lstm":
    X_test=reshape_X_for_LSTM(X_test)
loss,accuracy=evaluate_model(model,X_test,y_test)

print(f"Test accuracy : {accuracy:.3f}")