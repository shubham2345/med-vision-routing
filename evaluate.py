import json

import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch32"
CSV_PATH = "med_routing_data/routing_dataset.csv"
CENTROIDS_PATH = "med_routing_data/specialty_centroids.pt"
RESULTS_PATH = "med_routing_data/eval_results.json"
CONFIG_PATH = "med_routing_data/specialty_routing_config.yaml"
LABELS = ["pathology", "radiology", "dermatology", "general"]

print(f"Loading CLIP model: {CLIP_MODEL}")
model = CLIPModel.from_pretrained(CLIP_MODEL)
processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"Using device: {device}")

centroids = torch.load(CENTROIDS_PATH, map_location=device)
print(f"Loaded centroids: {list(centroids.keys())}")

df = pd.read_csv(CSV_PATH)
test_df = df[df["split"] == "test"].reset_index(drop=True)
train_df = df[df["split"] == "train"]
print(f"Test samples: {len(test_df)}, Train samples: {len(train_df)}\n")

predictions = []
truths = []
skipped = 0

for _, row in test_df.iterrows():
    try:
        img = Image.open(row["image_path"]).convert("RGB")
        inputs = processor(images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            img_embed = model.get_image_features(**inputs)
            img_embed = img_embed / img_embed.norm(dim=-1, keepdim=True)

        scores = {
            specialty: torch.cosine_similarity(img_embed, centroid.unsqueeze(0)).item()
            for specialty, centroid in centroids.items()
        }
        predicted = max(scores, key=scores.get)
        predictions.append(predicted)
        truths.append(row["specialty"])
    except Exception as e:
        print(f"  Warning: skipping {row['image_path']}: {e}")
        skipped += 1

overall_acc = sum(p == t for p, t in zip(predictions, truths)) / len(truths)

print("=" * 50)
print("ROUTING ACCURACY")
print("=" * 50)
print(f"Overall accuracy: {overall_acc * 100:.1f}%  ({sum(p == t for p, t in zip(predictions, truths))}/{len(truths)})")
if skipped:
    print(f"Skipped (load errors): {skipped}")
print()

report_str = classification_report(truths, predictions, labels=LABELS, digits=3)
print(report_str)

cm = confusion_matrix(truths, predictions, labels=LABELS)
print("Confusion Matrix (rows=true, cols=predicted):")
header = f"{'':>15}" + "".join(f"{l:>14}" for l in LABELS)
print(header)
for i, label in enumerate(LABELS):
    row_str = f"{label:>15}" + "".join(f"{cm[i][j]:>14}" for j in range(len(LABELS)))
    print(row_str)

# --- Save eval_results.json ---
report_dict = classification_report(truths, predictions, labels=LABELS, output_dict=True)
results = {
    "overall_accuracy": overall_acc,
    "num_test_samples": len(truths),
    "num_train_samples": len(train_df),
    "skipped_images": skipped,
    "clip_model": CLIP_MODEL,
    "routing_method": "cosine similarity to specialty centroids",
    "per_class": report_dict,
    "confusion_matrix": {
        "labels": LABELS,
        "matrix": cm.tolist(),
    },
}
with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {RESULTS_PATH}")

# --- Save specialty_routing_config.yaml ---
train_counts = train_df.groupby("specialty").size().to_dict()
test_counts = test_df.groupby("specialty").size().to_dict()

config = {
    "routing": {
        "method": "CLIP cosine similarity to specialty centroids",
        "clip_model": CLIP_MODEL,
        "centroid_file": "specialty_centroids.pt",
        "overall_accuracy": round(overall_acc, 4),
    },
    "specialties": {
        "pathology": {
            "vision_model": "MedGemma-4B / LLaVA-Med",
            "text_model": "MedAlpaca-7B",
            "training_dataset": "PathVQA (flaviagiammarino/path-vqa)",
            "train_samples": int(train_counts.get("pathology", 0)),
            "test_samples": int(test_counts.get("pathology", 0)),
            "f1": round(report_dict.get("pathology", {}).get("f1-score", 0), 3),
        },
        "radiology": {
            "vision_model": "MedGemma-4B / LLaVA-Med",
            "text_model": "MedAlpaca-7B",
            "training_dataset": "VQA-RAD (flaviagiammarino/vqa-rad)",
            "train_samples": int(train_counts.get("radiology", 0)),
            "test_samples": int(test_counts.get("radiology", 0)),
            "f1": round(report_dict.get("radiology", {}).get("f1-score", 0), 3),
        },
        "dermatology": {
            "vision_model": "MedGemma-4B",
            "text_model": "Med42",
            "training_dataset": "SkinCAP (joshuachou/SkinCAP)",
            "train_samples": int(train_counts.get("dermatology", 0)),
            "test_samples": int(test_counts.get("dermatology", 0)),
            "f1": round(report_dict.get("dermatology", {}).get("f1-score", 0), 3),
        },
        "general": {
            "vision_model": None,
            "text_model": "MedAlpaca-7B",
            "training_dataset": "VQAv2 (HuggingFaceM4/VQAv2)",
            "train_samples": int(train_counts.get("general", 0)),
            "test_samples": int(test_counts.get("general", 0)),
            "f1": round(report_dict.get("general", {}).get("f1-score", 0), 3),
            "note": "Non-medical images. Routes to general-purpose model.",
        },
    },
}
with open(CONFIG_PATH, "w") as f:
    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
print(f"Config saved to {CONFIG_PATH}")
