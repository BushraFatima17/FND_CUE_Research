import argparse
import io
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

FEATURE_DESCRIPTIONS = {
    "width": "Image width in pixels",
    "height": "Image height in pixels",
    "aspect_ratio": "Width divided by height",
    "megapixels": "Image size in megapixels",
    "file_size_kb": "File size in kilobytes",
    "bytes_per_pixel": "File size per pixel (compression density)",
    "brightness_mean": "Average brightness (0 dark to 255 bright)",
    "contrast_std": "Contrast: spread of brightness values",
    "saturation_mean": "Average colour saturation (0 grey to 1 vivid)",
    "colorfulness": "Colourfulness score (Hasler-Susstrunk; higher is more colourful)",
    "is_grayscale": "Whether the image is essentially black and white",
    "sharpness": "Sharpness (variance of the Laplacian; higher is sharper)",
    "edge_density": "Share of pixels that lie on a strong edge",
    "entropy": "Information content of the brightness histogram (bits)",
    "noise_level": "Fine-grain noise (std of difference from a blurred copy)",
    "ela_mean": "Error-level analysis: average difference after JPEG re-save at quality 90",
    "ela_p99": "Error-level analysis: 99th-percentile difference after JPEG re-save",
    "ela_std": "Error-level analysis: variation of the difference across the image",
}

ANALYSIS_MAX_SIDE = 512     # statistics are computed on a copy resized to this, so they are comparable across sizes
ELA_QUALITY = 90
MAX_ELA_SIDE = 1600         # cap very large images before ELA, for speed


def _resize(img, max_side):
    w, h = img.size
    s = max(w, h)
    if s <= max_side:
        return img
    r = max_side / s
    return img.resize((max(1, round(w * r)), max(1, round(h * r))), Image.BILINEAR)


def _box_blur3(g):
    p = np.pad(g, 1, mode="edge")
    out = np.zeros_like(g)
    for dy in range(3):
        for dx in range(3):
            out += p[dy:dy + g.shape[0], dx:dx + g.shape[1]]
    return out / 9.0


def extract(path):
    nan_row = {k: np.nan for k in FEATURE_DESCRIPTIONS}
    nan_row["image_ok"] = 0
    try:
        size_bytes = os.path.getsize(path)
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            rgb = im.convert("RGB")
    except Exception:
        return nan_row

    f = {"image_ok": 1, "width": w, "height": h, "aspect_ratio": w / max(h, 1),
         "megapixels": w * h / 1e6, "file_size_kb": size_bytes / 1024,
         "bytes_per_pixel": size_bytes / max(w * h, 1)}

    small = _resize(rgb, ANALYSIS_MAX_SIDE)
    arr = np.asarray(small, dtype=np.float32)
    gray = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    f["brightness_mean"] = float(gray.mean())
    f["contrast_std"] = float(gray.std())
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    f["saturation_mean"] = float(hsv[..., 1].mean() / 255.0)
    f["is_grayscale"] = int(f["saturation_mean"] < 0.03)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    rg, yb = R - G, 0.5 * (R + G) - B
    f["colorfulness"] = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))

    if min(gray.shape) >= 3:
        lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
        f["sharpness"] = float(lap.var())
        gx = gray[:-1, 1:] - gray[:-1, :-1]
        gy = gray[1:, :-1] - gray[:-1, :-1]
        f["edge_density"] = float((np.hypot(gx, gy) > 30).mean())
        f["noise_level"] = float((gray - _box_blur3(gray)).std())
    else:
        f["sharpness"] = f["edge_density"] = f["noise_level"] = 0.0

    hist, _ = np.histogram(gray, bins=256, range=(0, 255))
    p = hist[hist > 0] / hist.sum()
    f["entropy"] = float(-(p * np.log2(p)).sum())

    # error-level analysis: re-save as JPEG and measure how much each pixel changes.
    # Regions edited or pasted after the last save often respond differently.
    try:
        ela_src = _resize(rgb, MAX_ELA_SIDE)
        buf = io.BytesIO()
        ela_src.save(buf, "JPEG", quality=ELA_QUALITY)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")
        diff = np.abs(np.asarray(ela_src, dtype=np.float32) - np.asarray(resaved, dtype=np.float32)).mean(axis=2)
        f["ela_mean"] = float(diff.mean())
        f["ela_p99"] = float(np.percentile(diff, 99))
        f["ela_std"] = float(diff.std())
    except Exception:
        f["ela_mean"] = f["ela_p99"] = f["ela_std"] = np.nan
    return f


def _work(args):
    pid, path = args
    row = extract(path)
    row["id"] = pid
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--images-dir", default="images_subset")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cols = ["id", "image_ok"] + list(FEATURE_DESCRIPTIONS)
    with Pool(a.workers) as pool:
        for split in ["train", "val", "test"]:
            ids = pd.read_csv(f"{a.splits_dir}/{split}.csv", usecols=["id"])["id"].astype(str).tolist()
            jobs = [(i, os.path.join(a.images_dir, f"{i}.jpg")) for i in ids]
            rows = []
            for k, r in enumerate(pool.imap(_work, jobs, chunksize=32), 1):
                rows.append(r)
                if k % 1000 == 0:
                    print(f"  {split}: {k}/{len(jobs)}", flush=True)
            df = pd.DataFrame(rows)[cols]
            df.to_csv(out / f"image_{split}.csv", index=False)
            print(f"{split}: {df.shape}, unreadable or missing: {(df.image_ok == 0).sum()} -> {out / f'image_{split}.csv'}")

    (out / "image_feature_descriptions.json").write_text(json.dumps(FEATURE_DESCRIPTIONS, indent=1))


if __name__ == "__main__":
    main()