import time
import logging
import re
import torch
from transformers import MarianMTModel, MarianTokenizer

logger = logging.getLogger(__name__)

MODEL_NAME = "Helsinki-NLP/opus-mt-en-hi"

_model = None
_tokenizer = None
_device = None

_PUNCTUATION_ONLY = re.compile(r"^[\s\W]+$")


def load_model():
    global _model, _tokenizer, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading MarianMT model '{MODEL_NAME}' on {_device}...")
    t0 = time.time()
    _tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    _model = MarianMTModel.from_pretrained(MODEL_NAME).to(_device)
    _model.eval()
    elapsed = time.time() - t0
    logger.info(f"MarianMT model loaded in {elapsed:.2f}s")
    return _model, _tokenizer


def get_model():
    global _model, _tokenizer
    if _model is None:
        load_model()
    return _model, _tokenizer


def translate(text: str) -> str:
    """
    Translate English text to Hindi.
    Returns empty string for empty / punctuation-only input.
    """
    if not text or not text.strip():
        return ""
    if _PUNCTUATION_ONLY.match(text):
        return ""

    model, tokenizer = get_model()

    t0 = time.time()
    try:
        inputs = tokenizer(
            [text.strip()],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(_device)

        with torch.no_grad():
            translated_ids = model.generate(
                **inputs,
                num_beams=4,
                early_stopping=True,
                max_length=512,
            )

        hindi = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
    except Exception as e:
        logger.error(f"Translation error: {e}")
        return ""

    elapsed = (time.time() - t0) * 1000
    logger.debug(f"Translated in {elapsed:.1f}ms: '{text[:50]}' → '{hindi[:50]}'")

    return hindi
