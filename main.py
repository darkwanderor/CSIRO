import os
import pandas as pd
import numpy as np
import torch

from data_and_config import seed_everything
from feature_extractor import extract_features, DINOFeatureWrapper
from train_and_predict import train_and_predict

import torch.hub

SEED = 42
DATA_ROOT = "./data/csiro-biomass"
WEIGHTS_PATH = "./weights/dinov3_vitl16.pth"
OUTPUT_DIR = "./outputs"

IMG_SIZE = 512
BATCH_SIZE = 16
NUM_WORKERS = 4
N_FOLDS = 5
WA_THRESHOLD = 0.8

os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load data
    train_df = pd.read_csv(os.path.join(DATA_ROOT, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_ROOT, "test.csv"))

    train_pivot = train_df.pivot_table(
        index=["image_path", "Sampling_Date", "State"],
        columns="target_name",
        values="target"
    ).reset_index().fillna(0.0)

    total = train_pivot["Dry_Total_g"] + 1e-6
    train_pivot["Ratio_Dead"] = train_pivot["Dry_Dead_g"] / total
    train_pivot["Ratio_Green"] = train_pivot["Dry_Green_g"] / total
    train_pivot["Ratio_Clover"] = train_pivot["Dry_Clover_g"] / total
    train_pivot["Is_WA"] = (train_pivot["State"] == "WA").astype(int)

    train_pivot["abs_path"] = train_pivot["image_path"].apply(
        lambda x: os.path.join(DATA_ROOT, x)
    )

    test_unique = test_df[["image_path"]].drop_duplicates().reset_index(drop=True)
    test_unique["abs_path"] = test_unique["image_path"].apply(
        lambda x: os.path.join(DATA_ROOT, x)
    )

    
    model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitl16", pretrained=False)
    state = torch.load(WEIGHTS_PATH, map_location="cpu")
    state = state.get("model", state)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)

    model = DINOFeatureWrapper(model).to(device)

    X_train = extract_features(
        train_pivot,
        model,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=device
    )
    X_test = extract_features(
        test_unique,
        model,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=device
    )

    total_pred, ratio_preds, wa_probs = train_and_predict(
        X_train,
        train_pivot,
        X_test,
        n_folds=N_FOLDS
    )

    final = pd.DataFrame(index=test_unique.index)
    final["Dry_Total_g"] = np.maximum(total_pred, 0)

    sum_ratios = (
        ratio_preds["Ratio_Dead"]
        + ratio_preds["Ratio_Green"]
        + ratio_preds["Ratio_Clover"]
    )
    sum_ratios = np.maximum(sum_ratios, 1e-6)

    final["Dry_Dead_g"] = final["Dry_Total_g"] * (ratio_preds["Ratio_Dead"] / sum_ratios)
    final["Dry_Green_g"] = final["Dry_Total_g"] * (ratio_preds["Ratio_Green"] / sum_ratios)
    final["Dry_Clover_g"] = final["Dry_Total_g"] * (ratio_preds["Ratio_Clover"] / sum_ratios)
    final["GDM_g"] = final["Dry_Green_g"] + final["Dry_Clover_g"]

    final.loc[wa_probs > WA_THRESHOLD, "Dry_Dead_g"] = 0.0

    
    out = pd.concat([test_unique, final], axis=1)
    targets = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
    pred_map = out.set_index("image_path")[targets].to_dict("index")

    def lookup(row):
        return pred_map[row["image_path"]][row["target_name"]]

    test_df["target"] = test_df.apply(lookup, axis=1)
    test_df[["sample_id", "target"]].to_csv(
        os.path.join(OUTPUT_DIR, "submission.csv"), index=False
    )

    print("Submission saved to outputs/submission.csv")


if __name__ == "__main__":
    main()
