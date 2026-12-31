"""Synthetic OCR and VQA fixtures without user data."""

import base64
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from kotowari.protocol import Renderer
from kotowari.slot import MODELS


def make():
    folder = Path("tests")
    folder.mkdir(exist_ok=True)
    font = ImageFont.truetype("DejaVuSansMono-Bold.ttf", 38)
    im = Image.new("RGB", (504, 168), "#1e2634")
    d = ImageDraw.Draw(im)
    d.text((20, 27), "def answer():", fill="#94d4ff", font=font)
    d.text((20, 88), "    return 7429", fill="#fbd794", font=font)
    im.save(folder / "code.png")
    im = Image.new("RGB", (280, 280), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((20, 20, 260, 260), fill="red")
    im.save(folder / "circle.jpg", quality=95)
    im = Image.new("RGB", (392, 140), "white")
    d = ImageDraw.Draw(im)
    d.text(
        (42, 29),
        "LIME-5631",
        fill="#17171d",
        font=ImageFont.truetype("DejaVuSansMono-Bold.ttf", 55),
    )
    im.save(folder / "label.webp", lossless=True)
    Image.new("RGB", (1792, 1792), "#ac3716").save(folder / "max.png")
    req = visual()
    prompt, _, _ = Renderer().prepare(req, True, 1.0, "dflash")
    prompt.ids.tofile(folder / "visual.bin")
    assert prompt.images[0].count == 108
    (folder / "patches.bin").write_bytes(prompt.images[0].patches())


def visual(name="code.png", model=MODELS[0], question=None):
    question = (
        question
        or {
            "code.png": "What integer does this function return? Reply only with the integer.",
            "circle.jpg": "What color and shape is shown? Reply with two words.",
            "label.webp": "Transcribe the code exactly. Reply with the code only.",
        }[name]
    )
    data = base64.b64encode((Path("tests") / name).read_bytes()).decode()
    mime = name.split(".")[1].replace("jpg", "jpeg")
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 192,
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}},
                    {"type": "text", "text": question},
                ],
            }
        ],
    }


if __name__ == "__main__":
    make()
