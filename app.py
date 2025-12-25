import streamlit as st
from PIL import Image
import torch
import clip
import os
import random

# -------------------------
# Page setup
# -------------------------
st.set_page_config(layout="wide")
st.title("Outfit Recommender 👗")

# -------------------------
# Load CLIP model
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# -------------------------
# Clothing classes
# -------------------------
classes = [
    "tee", "tshirt", "shirt", "blouse", "hoodie", "sweater", "cardigan", "jacket", "coat",
    "jeans", "pants", "trousers", "shorts", "joggers", "leggings", "skirt",
    "dress", "jumpsuit", "romper",
    "shoes", "boots", "sneakers", "heels",
    "bag", "hat", "scarf", "belt", "accessory"
]

# -------------------------
# Load DeepFashion dataset (reduced for speed)
# -------------------------
OUTFIT_FOLDER = "/Users/madinasaimova/Downloads/img_highres"
MAX_PER_FOLDER = 500  # limit images to speed up

outfit_data = {}
for folder_name in os.listdir(OUTFIT_FOLDER):
    folder_path = os.path.join(OUTFIT_FOLDER, folder_name)
    if os.path.isdir(folder_path):
        all_files = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        sampled_files = random.sample(all_files, min(MAX_PER_FOLDER, len(all_files)))
        outfit_data[folder_name] = [os.path.join(folder_path, f) for f in sampled_files]

# -------------------------
# Upload clothing image
# -------------------------
uploaded = st.file_uploader("Upload a clothing image", type=["jpg","png","jpeg","webp"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Your item", width=300)

    # -------------------------
    # Form to select properties
    # -------------------------
    with st.form("item_info"):
        item_color = st.selectbox("Clothing color", ["any", "black", "white", "red", "blue", "green", "other"])
        item_season = st.selectbox("Season", ["winter", "spring", "summer", "autumn", "any"])
        item_place = st.selectbox("Where are you going?", ["sports", "work", "walk", "party", "home"])
        submitted = st.form_submit_button("Generate outfit")

    if submitted:
        # -------------------------
        # Classify uploaded image with CLIP
        # -------------------------
        image_input = preprocess(img).unsqueeze(0).to(device)
        text_input = clip.tokenize(classes).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_input)
            logits_per_image = image_features @ text_features.T
            probs = logits_per_image.softmax(dim=-1)
            predicted_class = classes[probs.argmax()]

        st.subheader(f"Predicted item type: {predicted_class}")

        # -------------------------
        # Filter classes by season and place
        # -------------------------
        def filter_classes(season, place):
            filtered = []
            if place == "sports":
                filtered = ["tee", "tshirt", "hoodie", "joggers", "sneakers"]
            elif place == "work":
                filtered = ["shirt", "blouse", "trousers", "skirt", "jacket", "heels"]
            elif place == "walk":
                filtered = ["tee", "jeans", "hoodie", "sneakers", "coat"]
            elif place == "party":
                filtered = ["dress", "jumpsuit", "heels", "bag"]
            elif place == "home":
                filtered = ["sweater", "leggings", "slippers", "tee"]

            # season filter
            if season == "winter":
                filtered += ["coat", "sweater", "boots", "scarf"]
            elif season == "summer":
                filtered += ["tee", "shorts", "dress", "sandals"]
            elif season in ["spring", "autumn"]:
                filtered += ["jacket", "cardigan", "jeans"]

            return list(set(filtered))

        allowed_classes = filter_classes(item_season, item_place)
        if predicted_class not in allowed_classes:
            allowed_classes.append(predicted_class)

        # -------------------------
        # Pick items considering color
        # -------------------------
        def pick_item(cls):
            folder_matches = [f for f in outfit_data.keys() if cls.lower() in f.lower()]
            items_pool = []
            for folder in folder_matches:
                items_pool += outfit_data[folder]

            # filter by color
            if item_color != "any":
                color_filtered = [i for i in items_pool if item_color.lower() in i.lower()]
                if color_filtered:
                    items_pool = color_filtered

            if items_pool:
                return random.choice(items_pool)
            else:
                all_items = sum(outfit_data.values(), [])
                return random.choice(all_items) if all_items else None

        # -------------------------
        # Display recommended outfit
        # -------------------------
        st.subheader("Recommended outfit")
        cols = st.columns(4)

        # uploaded item
        cols[0].image(img, caption=predicted_class, width=200)

        # pick 3 more items
        other_classes = [c for c in allowed_classes if c != predicted_class]
        sampled_classes = random.sample(other_classes, min(3, len(other_classes)))

        for i, cls in enumerate(sampled_classes, start=1):
            item_path = pick_item(cls)
            if item_path:
                cols[i].image(Image.open(item_path), caption=cls, width=200)
            else:
                cols[i].write(f"{cls}: no data")
