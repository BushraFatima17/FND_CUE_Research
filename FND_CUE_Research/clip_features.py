"""
  clip_sim            image-headline similarity (cosine, CLIP)
  clip_sim_vs_others  clip_sim minus the average similarity of this image to random OTHER
                      headlines from the same split. Positive means the image fits its own
                      headline better than a random one; near zero or negative means a mismatch.
  p_photo, p_screenshot, p_meme, p_illustration, p_edited
                      zero-shot probability that the image is a natural photo, a screenshot,
                      a meme or text-overlay image, an illustration or cartoon, or a
                      digitally edited image.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
N_RANDOM_OTHERS = 20

FEATURE_DESCRIPTIONS = {
    "clip_sim": "How well the image matches the headline (CLIP similarity)",
    "clip_sim_vs_others": "How much better the image fits its own headline than random other headlines",
    "p_photo": "Likelihood the image is a natural photograph",
    "p_screenshot": "Likelihood the image is a screenshot",
    "p_meme": "Likelihood the image is a meme or has text overlaid",
    "p_illustration": "Likelihood the image is an illustration or cartoon",
    "p_edited": "Likelihood the image is digitally edited or manipulated",
}

TYPE_PROMPTS = {
    "p_photo": "a natural photograph",
    "p_screenshot": "a screenshot of a website or app",
    "p_meme": "a meme with text overlaid on an image",
    "p_illustration": "an illustration or cartoon",
    "p_edited": "a digitally edited or manipulated image",
}


def _as_embedding(out, model, projection):
    """Return a plain (batch, projection_dim) tensor whatever the transformers version returns.

    Older versions return the tensor directly. Newer ones return an output object whose
    pooled vector may or may not already be projected into the shared CLIP space.
    """
    if isinstance(out, torch.Tensor):
        emb = out
    else:
        emb = None
        for attr in ("text_embeds", "image_embeds", "pooler_output"):
            v = getattr(out, attr, None)
            if isinstance(v, torch.Tensor):
                emb = v
                break
        if emb is None:
            raise RuntimeError(f"Cannot find an embedding tensor in {type(out).__name__}")
    if emb.shape[-1] != model.config.projection_dim:
        emb = projection(emb)
    return torch.nn.functional.normalize(emb, dim=-1)


def text_embed(model, tok):
    return _as_embedding(model.get_text_features(**tok), model, model.text_projection)


def image_embed(model, px):
    return _as_embedding(model.get_image_features(**px), model, model.visual_projection)


@torch.no_grad()
def run_split(split, splits_dir, images_dir, model, proc, device, batch_size, rng):
    df = pd.read_csv(f"{splits_dir}/{split}.csv")
    text_col = "title" if "title" in df.columns else "clean_title"
    ids = df["id"].astype(str).tolist()
    titles = df[text_col].fillna("").astype(str).tolist()

    # text embeddings (CLIP truncates at 77 tokens)
    t_emb = []
    for i in range(0, len(titles), 256):
        tok = proc(text=titles[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
        t_emb.append(text_embed(model, tok).cpu())
    t_emb = torch.cat(t_emb)

    tok = proc(text=list(TYPE_PROMPTS.values()), return_tensors="pt", padding=True).to(device)
    type_emb = text_embed(model, tok).cpu()
    scale = model.logit_scale.exp().item()

    # image embeddings
    i_emb = torch.zeros(len(ids), t_emb.shape[1])
    ok = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), batch_size):
        imgs, idx = [], []
        for j in range(start, min(start + batch_size, len(ids))):
            try:
                with Image.open(os.path.join(images_dir, f"{ids[j]}.jpg")) as im:
                    imgs.append(im.convert("RGB"))
                idx.append(j)
            except Exception:
                pass
        if imgs:
            px = proc(images=imgs, return_tensors="pt").to(device)
            emb = image_embed(model, px).cpu()
            i_emb[idx] = emb
            ok[idx] = True
        if (start // batch_size) % 10 == 0:
            print(f"  {split}: {min(start + batch_size, len(ids))}/{len(ids)}", flush=True)

    sim = (i_emb * t_emb).sum(-1).numpy()
    n = len(ids)
    others = np.zeros(n)
    for j in range(n):
        pick = rng.choice(n - 1, size=min(N_RANDOM_OTHERS, n - 1), replace=False)
        pick = pick + (pick >= j)           # skip itself
        others[j] = (i_emb[j] @ t_emb[pick].T).mean().item()
    probs = torch.softmax(scale * (i_emb @ type_emb.T), dim=-1).numpy()

    out = pd.DataFrame({"id": ids, "clip_ok": ok.astype(int), "clip_sim": sim, "clip_sim_vs_others": sim - others})
    for k, name in enumerate(TYPE_PROMPTS):
        out[name] = probs[:, k]
    out.loc[~ok, list(FEATURE_DESCRIPTIONS)] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--images-dir", default="images_subset")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_NAME)
    rng = np.random.default_rng(a.seed)

    for split in ["train", "val", "test"]:
        df = run_split(split, a.splits_dir, a.images_dir, model, proc, device, a.batch_size, rng)
        df.to_csv(out / f"clip_{split}.csv", index=False)
        print(f"{split}: {df.shape}, unreadable or missing: {(df.clip_ok == 0).sum()} -> {out / f'clip_{split}.csv'}")

    (out / "clip_feature_descriptions.json").write_text(json.dumps(FEATURE_DESCRIPTIONS, indent=1))


if __name__ == "__main__":
    main()