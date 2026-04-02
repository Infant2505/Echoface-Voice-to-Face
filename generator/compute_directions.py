"""
compute_directions.py — Pre-compute W-space attribute directions.

Run once (offline):
    conda activate stylehuman
    python generator/compute_directions.py

Saves: checkpoints/directions.npz
  Keys: one per attribute name (e.g. "glasses"), value shape [18, 512] float32.

Algorithm:
    Top-K vs Bottom-K contrast direction (InterfaceGAN-style):
    - Sample N random faces; score each with CLIP for each attribute.
    - Direction = mean_W(top 20%) - mean_W(bottom 20%)   (in W-space)
    - Normalize so that strength=1.0 in the UI produces a visible change.

Runtime: ~5-10 min on CPU, ~60s with working CUDA ops.
"""

import sys
import os
import contextlib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "StyleGAN-Human"))

import torch
import numpy as np
import clip

import dnnlib
import legacy

PKL_PATH   = os.path.join(PROJECT_ROOT, "checkpoints", "ffhq", "ffhq.pkl")
OUT_PATH   = os.path.join(PROJECT_ROOT, "checkpoints", "directions.npz")

# ── Sampling parameters ────────────────────────────────────────────────────────
N_SAMPLES  = 2000   # more samples → stronger/cleaner directions
BATCH_SIZE = 8      # adjust down if you hit OOM
SYNTH_SIZE = 128    # CLIP scores better at 128 than 64
K_FRAC     = 0.20   # top/bottom 20% used for direction
# Normalize each saved direction to this Frobenius norm so that
# strength=1.0 in the UI slider produces a clearly visible change.
DIRECTION_NORM = 10.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ATTRIBUTES = {
    # Generic glasses
    "glasses":          "a photo of a person wearing glasses",
    # Glasses shapes
    "square glasses":   "a photo of a person wearing square glasses with equal-width boxy frames",
    "round glasses":    "a photo of a person wearing round circular glasses frames",
    "rectangle glasses":"a photo of a person wearing rectangular glasses with wide horizontal frames",
    "cat-eye glasses":  "a photo of a person wearing cat-eye glasses with upswept outer corners",
    # Face attributes
    "beard":            "a photo of a man with a beard",
    "older":            "a photo of an elderly person",
    "younger":          "a photo of a young person",
    "smile":            "a photo of a person smiling widely",
    "blonde hair":      "a photo of a person with blonde hair",
    "dark hair":        "a photo of a person with dark hair",
    "curly hair":       "a photo of a person with curly hair",
    "straight hair":    "a photo of a person with straight hair",
    "more masculine":   "a photo of a masculine man",
}

_CLIP_MEAN = (0.48145466, 0.4578275,  0.40821073)
_CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)


@contextlib.contextmanager
def _quiet():
    with open(os.devnull, "w") as devnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


def _clip_encode_images(clip_model, imgs_01: torch.Tensor) -> torch.Tensor:
    imgs_224 = torch.nn.functional.interpolate(
        imgs_01, size=(224, 224), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(_CLIP_MEAN, device=imgs_224.device).view(1, 3, 1, 1)
    std  = torch.tensor(_CLIP_STD,  device=imgs_224.device).view(1, 3, 1, 1)
    imgs_norm = ((imgs_224 - mean) / std).float()
    with torch.no_grad():
        feat = clip_model.encode_image(imgs_norm)
    return (feat / feat.norm(dim=-1, keepdim=True)).float()


def main():
    print(f"[compute_directions] Device: {DEVICE}")
    print(f"[compute_directions] N_SAMPLES={N_SAMPLES}, K={int(N_SAMPLES * K_FRAC)}, SYNTH_SIZE={SYNTH_SIZE}")

    print(f"[compute_directions] Loading StyleGAN from {PKL_PATH} ...")
    with _quiet(), dnnlib.util.open_url(PKL_PATH) as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(DEVICE)
    G.eval()
    for p in G.parameters():
        p.requires_grad_(False)

    num_ws = G.mapping.num_ws
    w_avg  = G.mapping.w_avg.to(DEVICE)
    print(f"[compute_directions] num_ws={num_ws}")

    print("[compute_directions] Loading CLIP ViT-B/32 ...")
    clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
    clip_model = clip_model.float().eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)

    # ── Encode attribute text prompts ────────────────────────────────────────
    print("[compute_directions] Encoding attribute text prompts ...")
    text_feats = {}
    for attr_name, prompt in ATTRIBUTES.items():
        tokens = clip.tokenize([prompt], truncate=True).to(DEVICE)
        with torch.no_grad():
            feat = clip_model.encode_text(tokens)
        text_feats[attr_name] = (feat / feat.norm(dim=-1, keepdim=True)).float()
        print(f"  '{attr_name}'  -> '{prompt}'")

    # ── Sample N random W+ latents and synthesise faces ──────────────────────
    print(f"\n[compute_directions] Sampling {N_SAMPLES} random W+ latents ...")
    all_ws   = []
    all_imgs = []

    n_batches = (N_SAMPLES + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_idx in range(n_batches):
        n_this = min(BATCH_SIZE, N_SAMPLES - batch_idx * BATCH_SIZE)
        z = torch.randn(n_this, G.z_dim, device=DEVICE)

        with torch.no_grad():
            ws = G.mapping(z, None)          # [B, 18, 512]

        with torch.no_grad():
            with _quiet():
                imgs_raw = G.synthesis(ws, noise_mode="const", force_fp32=True)
            imgs_01 = (imgs_raw + 1.0) * 0.5
            if SYNTH_SIZE != 1024:
                imgs_01 = torch.nn.functional.interpolate(
                    imgs_01, size=(SYNTH_SIZE, SYNTH_SIZE),
                    mode="bilinear", align_corners=False
                )
            img_feats = _clip_encode_images(clip_model, imgs_01)   # [B, 512]

        all_ws.append(ws.cpu())
        all_imgs.append(img_feats.cpu())

        done = min((batch_idx + 1) * BATCH_SIZE, N_SAMPLES)
        if done % 100 == 0 or done == N_SAMPLES:
            print(f"  {done}/{N_SAMPLES} samples ...")

    all_ws   = torch.cat(all_ws,   dim=0)   # [N, 18, 512]
    all_imgs = torch.cat(all_imgs, dim=0)   # [N, 512]

    w_avg_cpu  = w_avg.cpu()

    # ── Compute directions: Top-K vs Bottom-K contrast ───────────────────────
    # This is the InterfaceGAN approach:
    #   direction = mean_W(top-K most-attribute-like faces)
    #             - mean_W(bottom-K least-attribute-like faces)
    # Much stronger and cleaner than a weighted mean, especially for
    # rare attributes (glasses, beard) where only ~20% of random faces
    # have the attribute at all.
    print("\n[compute_directions] Computing attribute directions (Top-K vs Bottom-K) ...")
    K = max(10, int(N_SAMPLES * K_FRAC))
    directions = {}

    for attr_name, text_feat in text_feats.items():
        text_feat_cpu = text_feat.cpu()
        sims = (all_imgs * text_feat_cpu).sum(dim=-1)   # [N] cosine sims

        topk_idx = sims.topk(K).indices                  # K highest-sim indices
        botk_idx = sims.topk(K, largest=False).indices   # K lowest-sim indices

        topk_w_mean = all_ws[topk_idx].mean(dim=0)       # [18, 512]
        botk_w_mean = all_ws[botk_idx].mean(dim=0)       # [18, 512]

        direction = topk_w_mean - botk_w_mean             # raw contrast direction

        # Normalize to a fixed Frobenius norm so strength=1 in the UI slider
        # produces a clearly visible (but not extreme) change for all attributes.
        frob = direction.norm()
        direction = direction / (frob + 1e-8) * DIRECTION_NORM

        directions[attr_name] = direction.numpy().astype(np.float32)
        delta_sim = sims[topk_idx].mean() - sims[botk_idx].mean()
        print(
            f"  '{attr_name}': "
            f"top_sim={sims[topk_idx].mean():.4f}  "
            f"bot_sim={sims[botk_idx].mean():.4f}  "
            f"delta={delta_sim:.4f}  "
            f"saved_norm={direction.norm():.2f}"
        )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez(OUT_PATH, **directions)
    print(f"\n[compute_directions] Saved {len(directions)} directions -> {OUT_PATH}")
    print("[compute_directions] Keys:", list(directions.keys()))
    print(
        "\nDone. Restart ui/app.py and use the Instant Directions panel.\n"
        "Recommended strength: 1.0-3.0 (add)  /  -1.0 to -3.0 (remove)"
    )


if __name__ == "__main__":
    main()
