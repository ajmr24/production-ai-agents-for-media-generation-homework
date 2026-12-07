"""Put the feeling's name under each generated image, as on classroom feelings cards.

Runs on the CPU after the GPU run: the words are typeset with Pillow (image models misspell
text), and the original images stay untouched. Writes cards/ and a 2 x 5 grid for the post.

    uv run python my-homework/label_cards.py runs/hw1/<run>
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# The course repo clone: this file's parent folder, or set COURSE_REPO to point at it.
REPO = Path(os.environ.get("COURSE_REPO") or Path(__file__).resolve().parents[1])
FONT = REPO / "01-consistent-media-generation-on-serverless-gpus" / "assets" / "fonts" / "Inter-Bold.ttf"
BAND, PAD, TRIM, CREAM, INK = 110, 24, 3, (255, 251, 240), (60, 45, 40)


def feeling_of(prompt: str) -> str:
    """'...red knitted scarf feeling happy, smiling...' -> 'Happy'."""
    return prompt.split(" feeling ", 1)[1].split(",", 1)[0].strip().capitalize()


def card(image: Path, word: str, out: Path) -> Image.Image:
    art = Image.open(image).convert("RGB")
    art = art.crop((TRIM, TRIM, art.width - TRIM, art.height - TRIM))  # Sana's 1-px edge lines
    w, h = art.size
    sheet = Image.new("RGB", (w + 2 * PAD, h + BAND + 2 * PAD), CREAM)
    sheet.paste(art, (PAD, PAD))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(FONT), 64)
    draw.text((sheet.width / 2, PAD + h + BAND / 2), word, font=font, fill=INK, anchor="mm")
    draw.rounded_rectangle((4, 4, sheet.width - 5, sheet.height - 5), radius=28,
                           outline=(230, 120, 60), width=6)
    sheet.save(out)
    return sheet


def main(run: Path) -> None:
    prompts = json.loads((run / "metrics.json").read_text())["config"]["prompts"]
    out = run / "cards"
    out.mkdir(exist_ok=True)
    cards = []
    for i, prompt in enumerate(prompts):
        word = feeling_of(prompt)
        cards.append(card(run / f"asset-{i:03d}.png", word, out / f"{i:02d}-{word.lower()}.png"))
    cw, ch = cards[0].size
    gap, cols = 20, 5
    rows = -(-len(cards) // cols)
    grid = Image.new("RGB", (cols * cw + (cols + 1) * gap, rows * ch + (rows + 1) * gap), "white")
    for i, c in enumerate(cards):
        grid.paste(c, (gap + (i % cols) * (cw + gap), gap + (i // cols) * (ch + gap)))
    grid.save(out / "feelings-cards-grid.jpg", quality=90)
    print(f"Saved {len(cards)} cards and feelings-cards-grid.jpg to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
