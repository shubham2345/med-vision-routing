import torch
import pandas as pd
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_MODEL = "openai/clip-vit-base-patch32"
CSV_PATH = "med_routing_data/routing_dataset.csv"
OUT_PATH = "med_routing_data/specialty_centroids.pt"
SPECIALTIES = ["pathology", "radiology", "dermatology", "general"]

print(f"Loading CLIP model: {CLIP_MODEL}")
model = CLIPModel.from_pretrained(CLIP_MODEL)
processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"Using device: {device}")

df = pd.read_csv(CSV_PATH)
train_df = df[df["split"] == "train"]
print(f"Train samples: {len(train_df)}")

centroids = {}
for specialty in SPECIALTIES:
    subset = train_df[train_df["specialty"] == specialty]
    embeddings = []
    skipped = 0

    for _, row in subset.iterrows():
        try:
            img = Image.open(row["image_path"]).convert("RGB")
            inputs = processor(images=img, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                embed = model.get_image_features(**inputs)
                embed = embed / embed.norm(dim=-1, keepdim=True)
            embeddings.append(embed.cpu())
        except Exception as e:
            skipped += 1
            print(f"  Warning: skipping {row['image_path']}: {e}")

    if not embeddings:
        raise RuntimeError(f"No embeddings computed for specialty '{specialty}'")

    stacked = torch.cat(embeddings, dim=0)  # (N, 512)
    centroid = stacked.mean(dim=0)
    centroid = centroid / centroid.norm()
    centroids[specialty] = centroid

    print(f"  {specialty}: centroid from {len(embeddings)} images (skipped {skipped}), dim={centroid.shape[0]}")

torch.save(centroids, OUT_PATH)
print(f"\nCentroids saved to {OUT_PATH}")
print(f"Keys: {list(centroids.keys())}")
