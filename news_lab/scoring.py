"""Aligned three-way sentiment scoring on identical, unfiltered inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from vader_custom_lexicon import custom_words
from .data import CLASSES

# FinBERT models reading tone translate to this *proxy* for community direction.
TONE = ("neutral", "negative", "positive")
BASELINES = ("vader", "custom_vader", "finbert")
P_COLS = [f"p_{x}" for x in CLASSES]
PHRASES = {key for key in custom_words if "_" in key}
SEPARATOR = r"[\s\-‐‑–—]+"
PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(
        SEPARATOR.join(map(re.escape, key.split("_")))
        for key in sorted(PHRASES, key=lambda v: (-len(v), v))
    ) + r")(?!\w)", re.IGNORECASE
)


def join_phrases(text):
    def replace(match):
        return re.sub(SEPARATOR, "_", match.group()).lower()
    return PATTERN.sub(replace, text)


def lexicons(cache):
    # Use the exact NLTK VADER implementation from both original pipelines.
    # A local zip avoids a download or dependency on user-specific nltk_data at runtime.
    uri = (cache / "vader_lexicon.zip").resolve().as_uri() + "/vader_lexicon/vader_lexicon.txt"
    plain = SentimentIntensityAnalyzer(uri)
    custom = SentimentIntensityAnalyzer(uri)
    custom.lexicon.update(custom_words)
    return plain, custom


def lexicon_scores(texts, analyzers):
    plain, custom = analyzers
    rows = []
    for text in texts:
        vader = plain.polarity_scores(text)["compound"]
        original = custom.polarity_scores(text)["compound"]
        enhanced = join_phrases(text)
        changed = enhanced != text
        phrase = custom.polarity_scores(enhanced)["compound"] if changed else original
        rows.append((vader, original, phrase, changed))
    return pd.DataFrame(rows, columns=["vader", "custom_vader", "phrase_vader", "phrase_hit"])


def classify(scores, low=-0.05, high=0.05):
    if not -1 <= low < high <= 1:
        raise ValueError("Invalid score cutoffs")
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Missing or infinite sentiment score")
    return np.select([scores <= low, scores >= high], [1, 2], default=0).astype(int)


def standard_predictions(scores):
    predictions = {name: classify(scores[name]) for name in ("vader", "custom_vader", "phrase_vader")}
    prob = scores[P_COLS].to_numpy()
    if not np.isfinite(prob).all() or (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1):
        raise ValueError("Invalid probability vector")
    predictions["finbert"] = prob.argmax(axis=1)
    return predictions


def resolve_device(device):
    import torch
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def class_order(id2label):
    mapping = {name.lower(): int(index) for index, name in id2label.items()}
    if set(mapping) != set(TONE) or sorted(mapping.values()) != [0, 1, 2]:
        raise ValueError(f"Unexpected FinBERT label mapping {id2label}")
    return [mapping[name] for name in TONE]


class FinBert:
    def __init__(self, cache, device="auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = resolve_device(device)
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        path = cache / "finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval().to(self.device)
        self.order = class_order(self.model.config.id2label)

    def predict(self, texts, batch_size=64, max_length=64):
        """Bucket by length, round padding to limit backend recompilation, restore row order."""
        import torch
        if not texts or batch_size <= 0 or not 8 <= max_length <= 512:
            raise ValueError("Check input, batch size and max length")
        ids = self.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        lengths = np.asarray(list(map(len, ids)))
        output = np.empty((len(texts), 3), dtype=np.float32)
        order = np.argsort(lengths, kind="stable")
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                ix = order[start:start + batch_size]
                width = min(max_length, int(np.ceil(lengths[ix[-1]] / 16)) * 16)
                batch = self.tokenizer(
                    [texts[i] for i in ix], padding="max_length", max_length=width,
                    truncation=True, return_tensors="pt",
                ).to(self.device)
                probs = self.model(**batch).logits.softmax(dim=-1)
                output[ix] = probs.cpu().numpy()[:, self.order]
        result = pd.DataFrame(output, columns=P_COLS)
        result["tokens"] = lengths
        result["truncated"] = lengths > max_length
        result["finbert"] = result.p_bullish - result.p_bearish
        return result


def batch_key(texts, source, view, device, max_length):
    """Change cache keys on model, dictionary, preprocessing or input changes."""
    from .resources import MODEL_REV, ASSETS
    digest = hashlib.sha256()
    for value in [MODEL_REV, ASSETS["vader_lexicon.zip"].sha256, str(sorted(custom_words.items())),
                  Path(__file__).read_text(encoding="utf-8"), source, view, device, str(max_length), *texts]:
        raw = value.encode("utf-8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()
