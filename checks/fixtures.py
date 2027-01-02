"""Synthetic OCR and VQA fixtures without user data."""

import base64
import json
import struct
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .model_ids import BASE
from .native_vision import process_image


def large_screenshot(path):
    """An unaligned 110 x 90 patch grid with a real OCR target."""
    bg, fg, muted = "#101826", "#f3f7ff", "#7e96b7"
    keyword, numeric, accent = "#ff91d0", "#ffd27a", "#61edcf"
    im = Image.new("RGB", (1540, 1260), bg)
    draw = ImageDraw.Draw(im)
    header, numbers, code = [ImageFont.truetype("DejaVuSansMono-Bold.ttf", n) for n in (44, 46, 82)]
    draw.rectangle((0, 0, 1539, 131), fill="#1c2b43")
    draw.rectangle((0, 127, 490, 131), fill=accent)
    draw.text((66, 62), "shipping.py", anchor="lm", font=header, fill=fg)
    draw.line((141, 174, 141, 1202), width=2, fill="#2c415b")
    lines = [
        [("def ", keyword), ("parcel_code", accent), ("():", fg)],
        [("    total = (", fg)],
        [("        24 * 16", numeric)],
        [("        + 12 * 9", numeric)],
        [("        + 35", numeric)],
        [("    )", fg)],
        [("    assert ", keyword), ("total == ", fg), ("527", numeric)],
        [("    return ", keyword), ("6813", "#fff5ac")],
    ]
    for i, parts in enumerate(lines, 1):
        y = 227 + (i - 1) * 129
        if i == len(lines):
            draw.rectangle((143, y - 59, 1490, y + 59), fill="#19374a")
            draw.rectangle((143, y - 59, 150, y + 59), fill=accent)
        draw.text((91, y), str(i), anchor="rm", font=numbers, fill=muted)
        x = 198
        for text, color in parts:
            draw.text((x, y), text, anchor="lm", font=code, fill=color)
            x += draw.textlength(text, font=code)
        if x >= im.width - 50:
            raise ValueError("clipped text")
    im.save(path)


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
    large_screenshot(folder / "code9900.png")
    binary = Path("target/release/kotowari")
    request = json.dumps(visual()).encode()
    prompt = json.loads(subprocess.check_output([binary, "render", "--date", "2026-12-31"], input=request))["ids"]
    (folder / "visual.bin").write_bytes(struct.pack(f"<{len(prompt)}I", *prompt))
    h, w, patches = process_image(folder / "code.png", binary)
    assert prompt.count(200092) == h * w // 4 == 108
    (folder / "patches.bin").write_bytes(patches)


def visual(name="code.png", model=BASE, question=None):
    question = (
        question
        or {
            "code9900.png": "Read the return value of parcel_code. Reply with the integer only.",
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
