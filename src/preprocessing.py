import os
import pandas as pd
from PIL import Image

# Paths
CSV_PATH = "data/raw/train.csv"
IMG_DIR = "data/raw/gaussian_filtered_images"
OUT_DIR = "data/processed"

# Make output folders
for i in range(5):
    os.makedirs(os.path.join(OUT_DIR, str(i)), exist_ok=True)

# Load labels
df = pd.read_csv(CSV_PATH)

print("Total images in CSV:", len(df))

for idx, row in df.iterrows():
    img_id = row['id_code']
    label = str(row['diagnosis'])  # 0–4
    in_path = os.path.join(IMG_DIR, img_id + ".png")
    out_path = os.path.join(OUT_DIR, label, img_id + ".jpg")

    try:
        img = Image.open(in_path).convert("RGB")
        img = img.resize((224, 224))
        img.save(out_path, "JPEG")
    except Exception as e:
        print(f"❌ Error with {img_id}: {e}")

print("✅ Preprocessing done. Check data/processed/")
