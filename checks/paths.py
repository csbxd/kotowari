"""Use the same model directory as the Rust host for offline checks."""

import os
from pathlib import Path

MODEL = Path(os.environ.get("KOTOWARI_MODEL_DIR", "~/models/coder393/BF16")).expanduser().resolve()
TOKENIZER = str(MODEL / "tokenizer.json")
