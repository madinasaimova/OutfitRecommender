import os
import shutil
import random

# Путь к исходным изображениям
SRC_FOLDER = "/Users/madinasaimova/Downloads/img_highres"

# Папка для подготовки train/val
DST_FOLDER = "data"
CLASSES = {
    "top": ["tee", "tshirt", "shirt", "blouse", "hoodie", "jacket", "sweater", "cardigan", "coat"],
    "bottom": ["jeans", "pants", "trousers", "shorts", "joggers", "leggings", "skirt"],
    "dress": ["dress", "jumpsuit", "romper"]
}

# Создаём папки
for split in ["train", "val"]:
    for cls in CLASSES.keys():
        os.makedirs(os.path.join(DST_FOLDER, split, cls), exist_ok=True)

# Собираем файлы по классам
class_files = {cls: [] for cls in CLASSES.keys()}

for root, dirs, files in os.walk(SRC_FOLDER):
    for d in dirs:
        folder_lower = d.lower()
        # Определяем класс по ключевым словам
        assigned = False
        for cls, keywords in CLASSES.items():
            if any(k in folder_lower for k in keywords):
                folder_path = os.path.join(root, d)
                for f in os.listdir(folder_path):
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                        class_files[cls].append(os.path.join(folder_path, f))
                assigned = True
                break

# Ограничиваем 2000 фото на класс (если меньше, берём все)
for cls in CLASSES.keys():
    if len(class_files[cls]) > 2000:
        class_files[cls] = random.sample(class_files[cls], 2000)

# Разбиваем на train/val и копируем
for cls, files in class_files.items():
    random.shuffle(files)
    split_idx = int(0.8 * len(files))
    train_files = files[:split_idx]
    val_files = files[split_idx:]

    for f in train_files:
        dst_path = os.path.join(DST_FOLDER, "train", cls, os.path.basename(f))
        shutil.copy(f, dst_path)
    for f in val_files:
        dst_path = os.path.join(DST_FOLDER, "val", cls, os.path.basename(f))
        shutil.copy(f, dst_path)

print("Dataset подготовлен!")
for cls in CLASSES.keys():
    print(f"{cls}: {len(class_files[cls])} изображений")
