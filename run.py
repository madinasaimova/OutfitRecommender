import streamlit as st
import pandas as pd
import os
from PIL import Image

# -------------------------
# Настройка страницы
# -------------------------
st.set_page_config(layout="wide")
st.title("Outfit Recommender 👗")

# -------------------------
# Загрузка датасета
# -------------------------
DATA_CSV = "my_dataset.csv"
if not os.path.exists(DATA_CSV):
    st.error(f"CSV {DATA_CSV} не найден! Сначала создайте датасет через create_dataset.py")
    st.stop()

df = pd.read_csv(DATA_CSV)

# -------------------------
# Категории одежды
# -------------------------
all_categories = {
    "top": ["tee", "tshirt", "shirt", "blouse", "hoodie", "sweater", "cardigan", "jacket", "coat", "dress", "jumpsuit", "romper"],
    "bottom": ["jeans", "pants", "trousers", "shorts", "joggers", "leggings", "skirt"],
    "shoes": ["shoes", "boots", "sneakers", "heels"]
}

# -------------------------
# Предпочтительные категории по событию
# -------------------------
event_styles = {
    "Кино": {
        "top": ["tee", "tshirt", "sweater", "shirt"],  # комфорт
        "bottom": ["jeans", "pants", "joggers", "leggings"],
        "shoes": ["sneakers", "boots", "shoes"]
    },
    "Вечеринка": {
        "top": ["blouse", "shirt", "bag", "dress", "jumpsuit"],  # только элегантное
        "bottom": ["skirt", "trousers", "leggings"],         
        "shoes": ["heels", "shoes"]                       
    },
    "Прогулка": {
        "top": ["tee", "tshirt", "sweater", "hoodie", "shirt"],
        "bottom": ["jeans", "pants", "shorts", "joggers"],
        "shoes": ["sneakers", "boots", "shoes"]
    },
    "Работа": {
        "top": ["shirt", "blouse", "cardigan", "jacket"],
        "bottom": ["pants", "trousers", "skirt"],
        "shoes": ["heels", "shoes"]
    },
    "Учёба": {
        "top": ["tee", "shirt", "sweater", "hoodie"],
        "bottom": ["jeans", "pants", "leggings"],
        "shoes": ["sneakers", "shoes"]
    },
    "Спортзал": {
        "top": ["tee", "tshirt", "hoodie"],
        "bottom": ["leggings", "shorts", "joggers"],
        "shoes": ["sneakers"]
    },
    "Праздник": {
        "top": ["blouse", "bag", "shirt", "dress", "jumpsuit"],
        "bottom": ["skirt", "pants", "trousers"],
        "shoes": ["heels", "shoes"]
    },
    "Другое": {
        "top": all_categories["top"],
        "bottom": all_categories["bottom"],
        "shoes": all_categories["shoes"]
    }
}

# -------------------------
# Выбор события
# -------------------------
occasion = st.selectbox("Куда вы собираетесь?", list(event_styles.keys()))
st.subheader(f"Рекомендованный аутфит для: {occasion}")

# -------------------------
# Подбор аутфита из датасета по событию
# -------------------------
cols = st.columns(3)  # верх, низ, обувь

for i, part in enumerate(["top", "bottom", "shoes"]):
    preferred_categories = event_styles[occasion][part]
    
    # Фильтруем датасет по нужным категориям
    candidates = df[df['category'].isin(preferred_categories)]
    
    if not candidates.empty:
        # Выбираем случайно из подходящих категорий
        item = candidates.sample(1).iloc[0]
        img_path = item['image']
        with cols[i]:
            st.image(Image.open(img_path), caption=part, width=200)
    else:
        with cols[i]:
            st.write(f"{part} не найдено в датасете")
