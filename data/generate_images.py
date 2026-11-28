"""Generate synthetic pictogram PNGs for the PX-200 multimodal SAV demo."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

from shared.config import IMAGES_DIR


def generate_pictograms(output_dir: Path = IMAGES_DIR) -> tuple[Path, Path]:
    """Create two distinct 256x256 pictogram PNGs (paper jam vs ink drop)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) img_px200_01.png: Orange warning triangle + crumpled paper sheet + blinking LED
    img1_path = output_dir / "img_px200_01.png"
    img1 = Image.new("RGB", (256, 256), color=(248, 249, 250))
    d1 = ImageDraw.Draw(img1)
    # Printer panel frame
    d1.rounded_rectangle([16, 16, 240, 240], radius=20, outline=(60, 60, 60), width=4)
    # Blinking orange LED circle at top-right
    d1.ellipse([188, 32, 220, 64], fill=(255, 140, 0), outline=(180, 80, 0), width=3)
    d1.line([180, 48, 170, 48], fill=(255, 140, 0), width=3)
    d1.line([204, 22, 204, 12], fill=(255, 140, 0), width=3)
    # Orange warning triangle
    d1.polygon([(128, 42), (48, 180), (208, 180)], fill=(255, 165, 0), outline=(180, 80, 0), width=5)
    # White paper sheet jammed inside/across rollers
    d1.polygon([(98, 95), (158, 95), (168, 130), (145, 165), (90, 165), (105, 130)], fill=(255, 255, 255), outline=(40, 40, 40), width=3)
    # Crease / fold lines on paper
    d1.line([105, 130, 168, 130], fill=(120, 120, 120), width=2)
    d1.line([115, 110, 150, 150], fill=(120, 120, 120), width=2)
    # Exclamation mark beside paper
    d1.rectangle([123, 192, 133, 214], fill=(200, 60, 0))
    d1.ellipse([123, 220, 133, 230], fill=(200, 60, 0))
    img1.save(img1_path)

    # 2) img_px200_02.png: Blue ink drop pictogram + blinking blue LED
    img2_path = output_dir / "img_px200_02.png"
    img2 = Image.new("RGB", (256, 256), color=(248, 249, 250))
    d2 = ImageDraw.Draw(img2)
    d2.rounded_rectangle([16, 16, 240, 240], radius=20, outline=(60, 60, 60), width=4)
    # Blinking blue LED circle at top-right
    d2.ellipse([188, 32, 220, 64], fill=(30, 120, 255), outline=(10, 60, 160), width=3)
    # Blue ink droplet shape
    d2.polygon([(128, 48), (78, 145), (178, 145)], fill=(30, 136, 229))
    d2.ellipse([78, 110, 178, 210], fill=(30, 136, 229))
    # Highlight inside droplet
    d2.ellipse([102, 140, 122, 172], fill=(180, 225, 255))
    img2.save(img2_path)

    return img1_path, img2_path


if __name__ == "__main__":
    p1, p2 = generate_pictograms()
    print(f"Generated: {p1} and {p2}")
