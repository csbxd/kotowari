"""Muse Glimmer still images: Lanczos RGB, raster patches, two identical frames."""

import base64
import hashlib
import io
import itertools
import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


@dataclass
class ImageInput:
    digest: bytes
    data: bytes
    h: int
    w: int
    start: int = 0

    @property
    def count(self):
        return self.h * self.w // 4

    def patches(self):
        with Image.open(io.BytesIO(self.data)) as im:
            rgb = (
                ImageOps.exif_transpose(im)
                .convert("RGB")
                .resize((self.w * 14, self.h * 14), Image.Resampling.LANCZOS)
            )
        x = np.asarray(rgb, dtype=np.float32) / 127.5 - 1
        a = x.reshape(self.h, 14, self.w, 14, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 588)
        u = a.view(np.uint32)
        rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
        return np.tile(rounded, (1, 2)).tobytes()


def smart_resize(h, w):
    a, b = h / 28, w / 28
    if a * b > 4096:
        a = math.sqrt(4096 / (w / h))
        b = a * (w / h)
    choices = set(itertools.product((math.floor(a), math.ceil(a)), (math.floor(b), math.ceil(b))))
    candidates = [(u, v) for u, v in choices if min(u, v) >= 1 and u * v <= 4096]
    if not candidates:
        candidates = [(max(1, round(a)), max(1, round(b)))]
    u, v = min(candidates, key=lambda pair: abs(pair[0] / pair[1] - h / w))
    if u * v > 4096:
        raise ValueError("unsupported image aspect ratio")
    return 2 * u, 2 * v


def image_input(url):
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not re.match(
        r"^data:image/(?:png|jpeg|jpg|webp);base64,", url, re.IGNORECASE
    ):
        raise ValueError("expected an inline PNG, JPEG or WEBP data URL")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as im:
            w, h = im.size
            if w * h > 40_000_000:
                raise ValueError()
            if im.getexif().get(274) in (5, 6, 7, 8):
                w, h = h, w
    except Exception as exc:
        raise ValueError("invalid or oversized image") from exc
    return ImageInput(hashlib.sha256(data).digest(), data, *smart_resize(h, w))
