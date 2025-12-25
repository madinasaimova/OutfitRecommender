import pickle
import random

class OutfitRecommender:
    def __init__(self):
        with open("fashion_dataset.pkl", "rb") as f:
            self.data = pickle.load(f)

    def filter_by_type(self, t):
        return [x for x in self.data if x["type"] == t]

    def build_outfit(self, input_type):
        outfit = {}

        types = ["top", "bottom", "dress"]
        types.remove(input_type)

        for t in types:
            items = self.filter_by_type(t)
            if items:
                outfit[t] = random.choice(items)

        return outfit
