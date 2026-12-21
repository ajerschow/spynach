"""The link-preview card ``assets/social-card.png`` (1200 x 630): the spiral frame with the name and a tagline.

    python scripts/social_card.py

Uses the fonts of macOS (Helvetica Neue, Menlo); edit ``TAGLINE`` and ``TAGS`` when the scope of the site changes.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIZE = (1200, 630)
TAGLINE = ["Spin dynamics in Python: Spinach,", "EasySpin and SpinDynamica,", "verified against the originals"]
TAGS = "NMR · EPR · pathways · spin chemistry"
SANS, MONO = "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Menlo.ttc"


def main() -> None:
    frame = Image.open(ASSETS / "spin-vortex-frame.png").convert("RGB")
    background = frame.getpixel((4, 4))
    card = Image.new("RGB", SIZE, background)
    scale = 0.70
    art = frame.resize((round(frame.width * scale), round(frame.height * scale)), Image.LANCZOS)
    left, top = 499, 26
    fade = Image.new("L", art.size, 255)  # the art fades into the background towards the text
    ramp = ImageDraw.Draw(fade)
    for x in range(340):
        ramp.line([(x, 0), (x, art.height)], fill=round(255 * (x / 340) ** 2))
    card.paste(art, (left, top), fade)
    draw = ImageDraw.Draw(card)
    draw.text((67, 204), "Spynach", font=ImageFont.truetype(SANS, 130, index=1), fill=(255, 255, 255))
    body = ImageFont.truetype(SANS, 31, index=0)
    for k, line in enumerate(TAGLINE):
        draw.text((72, 374 + 44 * k), line, font=body, fill=(226, 228, 233))
    draw.text((72, 546), TAGS, font=ImageFont.truetype(MONO, 25), fill=(94, 207, 178))
    card.save(ASSETS / "social-card.png", optimize=True)
    print("wrote", ASSETS / "social-card.png")


if __name__ == "__main__":
    main()
