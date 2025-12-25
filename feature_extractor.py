import torch
import clip
from PIL import Image

class FeatureExtractor:
    def __init__(self, model_name="ViT-B/32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load(model_name, device=self.device)

    def extract(self, image_path):
        img = Image.open(image_path).convert("RGB")
        img = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.model.encode_image(img)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy()[0]
