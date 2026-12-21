"""Create deterministic public-image variants for paired review."""
import argparse
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        page = source.convert("RGB")
    args.out.mkdir(parents=True, exist_ok=False)
    page.save(args.out / "original.png")
    ImageOps.invert(page).save(args.out / "dark.png")
    ImageEnhance.Color(page).enhance(0.15).save(args.out / "low_sat.png")
    ImageOps.grayscale(page).save(args.out / "gray.png")
    h, s, v = page.convert("HSV").split()
    h = h.point([(i + 85) % 256 for i in range(256)])
    Image.merge("HSV", (h, s, v)).convert("RGB").save(args.out / "hue120.png")
    page.save(args.out / "jpeg80.jpg", quality=80)
    size = tuple(max(1, round(n * 0.75)) for n in page.size)
    page.resize(size, Image.Resampling.BICUBIC).save(args.out / "scale075.png")


if __name__ == "__main__":
    main()

