import math
import re


def image_tokens(height, width, tile, patch):
    return math.ceil(height / tile) * math.ceil(width / tile) * (tile // patch) ** 2


def normalise_answer(text):
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return " ".join(NUMBERS.get(w, w) for w in words if w not in ARTICLES)
