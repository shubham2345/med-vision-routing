import itertools
import os
import random
import warnings

import pandas as pd
from datasets import load_dataset

random.seed(42)

os.makedirs("med_routing_data/images", exist_ok=True)

rows = []


def save_image(img, path):
    try:
        img.convert("RGB").save(path)
        return True
    except Exception as e:
        warnings.warn(f"Failed to save {path}: {e}")
        return False


# --- Pathology (PathVQA) ---
print("Loading PathVQA...")
ds_path = load_dataset("flaviagiammarino/path-vqa", split="train")
indices = random.sample(range(len(ds_path)), 2500)
saved = 0
for i, idx in enumerate(indices):
    try:
        item = ds_path[idx]
        img_path = f"med_routing_data/images/pathology_{i:04d}.jpg"
        if save_image(item["image"], img_path):
            rows.append({
                "image_path": img_path,
                "specialty": "pathology",
                "dataset_source": "PathVQA",
            })
            saved += 1
    except Exception as e:
        warnings.warn(f"Skipping pathology index {idx}: {e}")
print(f"  Pathology: {saved} images saved")


# --- Radiology (VQA-RAD) ---
print("Loading VQA-RAD...")
ds_rad = load_dataset("flaviagiammarino/vqa-rad", split="train")
indices = random.sample(range(len(ds_rad)), min(2500, len(ds_rad)))
saved = 0
for i, idx in enumerate(indices):
    try:
        item = ds_rad[idx]
        img_path = f"med_routing_data/images/radiology_{i:04d}.jpg"
        if save_image(item["image"], img_path):
            rows.append({
                "image_path": img_path,
                "specialty": "radiology",
                "dataset_source": "VQA-RAD",
            })
            saved += 1
    except Exception as e:
        warnings.warn(f"Skipping radiology index {idx}: {e}")
print(f"  Radiology: {saved} images saved")


# --- Dermatology (SeyedAli/Skin-Lesion-Dataset — public) ---
# Dataset has "image" and "label" fields
print("Loading Skin-Lesion-Dataset...")
ds_derm_raw = load_dataset("SeyedAli/Skin-Lesion-Dataset")
if "train" in ds_derm_raw:
    ds_derm = ds_derm_raw["train"]
else:
    split_name = list(ds_derm_raw.keys())[0]
    ds_derm = ds_derm_raw[split_name]
    print(f"  skin_disease_dataset: using split '{split_name}'")

indices = random.sample(range(len(ds_derm)), min(2500, len(ds_derm)))
saved = 0
for i, idx in enumerate(indices):
    try:
        item = ds_derm[idx]
        img_path = f"med_routing_data/images/dermatology_{i:04d}.jpg"
        if save_image(item["image"], img_path):
            rows.append({
                "image_path": img_path,
                "specialty": "dermatology",
                "dataset_source": "Skin-Lesion-Dataset",
            })
            saved += 1
    except Exception as e:
        warnings.warn(f"Skipping dermatology index {idx}: {e}")
print(f"  Dermatology: {saved} images saved")


# --- General (VQAv2 — COCO everyday images) ---
print("Loading VQAv2 (streaming)...")
ds_gen = load_dataset("lmms-lab/VQAv2", split="test", streaming=True)
saved = 0
seen_image_ids = set()
i = 0
for item in ds_gen:
    if saved >= 2500:
        break
    image_id = item.get("image_id")
    if image_id in seen_image_ids:
        continue
    seen_image_ids.add(image_id)
    try:
        img_path = f"med_routing_data/images/general_{i:04d}.jpg"
        # answers is a list of dicts with key "answer", or a list of strings
        if save_image(item["image"], img_path):
            rows.append({
                "image_path": img_path,
                "specialty": "general",
                "dataset_source": "lmms-lab/VQAv2",
            })
            saved += 1
        i += 1
    except Exception as e:
        warnings.warn(f"Skipping general item {i}: {e}")
        i += 1
print(f"  General: {saved} images saved")


# --- Build DataFrame and assign 80/20 stratified split ---
df = pd.DataFrame(rows)
df["split"] = ""

for specialty in df["specialty"].unique():
    mask = df["specialty"] == specialty
    idxs = df[mask].index.tolist()
    random.shuffle(idxs)
    split_point = int(len(idxs) * 0.8)
    for idx in idxs[:split_point]:
        df.at[idx, "split"] = "train"
    for idx in idxs[split_point:]:
        df.at[idx, "split"] = "test"

df.to_csv("med_routing_data/routing_dataset.csv", index=False)

print(f"\nDataset saved: {len(df)} total rows")
print(df.groupby(["specialty", "split"]).size().to_string())
