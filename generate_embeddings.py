import torch
from PIL import Image
import os
import clip
import random

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

BASE_FOLDER = "/Users/madinasaimova/Downloads/img_highres"
EMBED_PATH = "deepfashion_embeddings.pt"

# Сколько фото берем с каждой папки
MAX_PER_FOLDER = 1000

embeddings_data = []

for folder_name in os.listdir(BASE_FOLDER):
    folder_path = os.path.join(BASE_FOLDER, folder_name)
    if os.path.isdir(folder_path):
        all_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        sampled_files = random.sample(all_files, min(MAX_PER_FOLDER, len(all_files)))
        for img_name in sampled_files:
            path = os.path.join(folder_path, img_name)
            try:
                image = Image.open(path).convert("RGB")
                with torch.no_grad():
                    emb = model.encode_image(preprocess(image).unsqueeze(0).to(device))
                    embeddings_data.append((path, emb.cpu()))
            except:
                continue

torch.save(embeddings_data, EMBED_PATH)
print(f"Сохранено {len(embeddings_data)} эмбеддингов в {EMBED_PATH}")
