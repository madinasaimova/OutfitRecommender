import os
import pandas as pd
from PIL import Image
import torch
import clip

# -------------------------
# Настройка
# -------------------------
IMAGE_DIR = "./Images"   # папка с твоими фото
OUTPUT_CSV = "my_dataset.csv"

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# -------------------------
# Классы одежды
# -------------------------
classes = [
    "tee", "tshirt", "shirt", "blouse", "hoodie", "sweater", "cardigan", "jacket", "coat",
    "jeans", "pants", "trousers", "shorts", "joggers", "leggings", "skirt",
    "dress", "jumpsuit", "romper",
    "shoes", "boots", "sneakers", "heels",
    "bag", "hat", "scarf", "belt", "accessory"
]

# -------------------------
# Функция классификации
# -------------------------
def classify_image(img_path):
    img = Image.open(img_path).convert("RGB")
    image_input = preprocess(img).unsqueeze(0).to(device)
    text_input = clip.tokenize(classes).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)
        logits_per_image = image_features @ text_features.T
        probs = logits_per_image.softmax(dim=-1)
        predicted_class = classes[probs.argmax()]
    
    return predicted_class

# -------------------------
# Создание датасета
# -------------------------
data = []

for img_name in os.listdir(IMAGE_DIR):
    if img_name.lower().endswith((".jpg", ".png", ".jpeg", ".webp")):
        img_path = os.path.join(IMAGE_DIR, img_name)
        category = classify_image(img_path)
        data.append({"image": img_path, "category": category})

# Сохраняем CSV
df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)
print("Датасет создан! Всего изображений:", len(data))
