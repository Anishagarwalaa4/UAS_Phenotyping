import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.environ.get("AGVISION_DATA_DIR", os.path.join(REPO_DIR, "data", "Agriculture-Vision-2021"))
CLAY_CKPT_PATH = os.environ.get("CLAY_CKPT_PATH", os.path.join(REPO_DIR, "claymodel", "checkpoints", "clay-v1.5.ckpt"))

PROJECT_DATA_DIR = os.path.join(REPO_DIR, "data")
SPLITS_DIR = os.path.join(PROJECT_DATA_DIR, "validation")
ACCURACIES_DIR = os.path.join(PROJECT_DATA_DIR, "logs", "accuracies_csvs")
FIGURES_DIR = os.path.join(PROJECT_DATA_DIR, "figures")
TRAIN_SPLIT_PATH = os.path.join(SPLITS_DIR, "train_split_labels.csv")
VAL_SPLIT_PATH = os.path.join(SPLITS_DIR, "val_split_labels.csv")

MODEL_DIR = os.path.join(REPO_DIR, "models")
