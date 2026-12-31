"""Resolve the same checkpoint for the manifest, tokenizer and references."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("KOTOWARI_MODEL_DIR", "~/models/coder393/BF16")).expanduser().resolve()
TOKENIZER = str(MODEL / "tokenizer.json")
