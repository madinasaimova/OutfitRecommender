import os
import pandas as pd
from transformers import pipeline

IMAGE_DIR = "./Images"
OUTPUT_CSV = "my_dataset.csv"

# Модель классификации
classifier = pipeline("image-classification", model="google/vit-base-patch16-224")

def classify_image(img_path):
    result = classifier(img_path)[0]
    label = result['label'].lower()
    
    if "trouser" in label or "pants" in label or "jean" in label:
        return "pants"
    elif "shirt" in label or "t-shirt" in label or "blouse" in label or "top" in label:
        return "top"
    elif "shoe" in label or "sneaker" in label or "boot" in label or "sandal" in label:
        return "shoes"
    else:
        return "top"  # дефолт

# Создаём CSV
data = []
for img_name in os.listdir(IMAGE_DIR):
    if img_name.lower().endswith((".jpg", ".png")):
        img_path = os.path.join(IMAGE_DIR, img_name)
        category = classify_image(img_path)
        data.append({"image": img_path, "category": category})

df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)
print("Датасет создан! Всего изображений:", len(data))
