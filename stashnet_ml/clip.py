"""SigLIP (open_clip export): picture and text to the same 768-d space."""

import json
import string

import numpy as np
from PIL import Image

from .faces import normalize

PUNCTUATION = str.maketrans("", "", string.punctuation)


class Visual:
    def __init__(self, preprocess_cfg_path):
        cfg = json.loads(preprocess_cfg_path.read_text(encoding="utf-8"))
        size = cfg["size"]
        self.size = size[0] if isinstance(size, list) else size
        self.resample = Image.Resampling[cfg["interpolation"].upper()]
        self.mode = cfg.get("resize_mode", "shortest")
        self.mean = np.array(cfg["mean"], dtype=np.float32)
        self.std = np.array(cfg["std"], dtype=np.float32)

    def resize(self, image):
        if self.mode == "squash":
            return image.resize((self.size, self.size), resample=self.resample)
        if self.mode != "shortest":
            raise ValueError(f"unsupported resize_mode {self.mode!r}")
        if image.width < image.height:
            image = image.resize((self.size, int(image.height / image.width * self.size)), resample=self.resample)
        else:
            image = image.resize((int(image.width / image.height * self.size), self.size), resample=self.resample)
        left, top = int(image.width / 2 - self.size / 2), int(image.height / 2 - self.size / 2)
        return image.crop((left, top, left + self.size, top + self.size))

    def blob(self, image):
        pixels = np.asarray(self.resize(image), dtype=np.float32) / 255.0
        return normalize(pixels, self.mean, self.std).transpose(2, 0, 1)[None]


class Textual:
    def __init__(self, model_cfg_path, tokenizer_path, tokenizer_cfg_path):
        from tokenizers import Padding, Tokenizer, Truncation

        text_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))["text_cfg"]
        pad_token = json.loads(tokenizer_cfg_path.read_text(encoding="utf-8"))["pad_token"]
        length = text_cfg.get("context_length", 77)
        self.canonicalize = (text_cfg.get("tokenizer_kwargs") or {}).get("clean") == "canonicalize"
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        pad_id = tokenizer.compile().token_to_id(pad_token)
        if pad_id is None:
            raise ValueError(f"pad token {pad_token!r} isn't in the vocabulary")
        tokenizer.padding = Padding(length=length, pad_token=pad_token, pad_id=pad_id)
        tokenizer.truncation = Truncation(max_length=length)
        self.tokenizer = tokenizer.compile()

    def clean(self, text):
        text = " ".join(text.split())
        return text.translate(PUNCTUATION).lower() if self.canonicalize else text

    def tokens(self, text):
        return np.array([self.tokenizer.encode(self.clean(text)).ids], dtype=np.int32)
