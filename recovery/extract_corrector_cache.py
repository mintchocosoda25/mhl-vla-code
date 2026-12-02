#!/usr/bin/env python
"""Extract a VLA-Corrector latent cache (siglip_frame_cache_v2) from a LeRobot v3 dataset.

Replaces vla-corrector's siglip_dynamics/extract.py for our setup because that script
(1) encodes at most 2 cameras (we have 3) and (2) normalizes actions with q01/q99 while
SmolVLA's runtime "raw actions" are MEAN_STD-normalized. Here both follow the policy:
  z_t  = concat over ALL cameras in policy.config.image_features order of embed_image()
         (same computation as SmolVLAModifiedPolicy.encode_siglip_only)
  a_t  = (action - mean) / (std + 1e-8)   (policy normalization)

Run in the `lerobot_recovery` env:
  python recovery/extract_corrector_cache.py --dataset-root ... --repo-id ... \
      --policy-path .../compat_lerobot051 --out outputs/corrector/cache_xxx
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla_modified.modeling_smolvla_modified import SmolVLAModifiedPolicy


def quantize(z):  # [B,L,D] float32 -> int8 [B,L,D], float16 [B,L]   (same as upstream _quantize_per_token)
    absmax = np.max(np.abs(z), axis=-1)
    scale = np.maximum(absmax / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(z / scale[..., None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float16)


@torch.no_grad()
def encode_batch(pol, batch):
    images, _ = pol.prepare_images(batch)
    return torch.cat([pol.model.vlm_with_expert.embed_image(im) for im in images], dim=1).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--policy-path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: only the first N frames")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    pol = SmolVLAModifiedPolicy.from_pretrained(a.policy_path).to("cuda").eval()
    cams = list(pol.config.image_features)
    ds = LeRobotDataset(a.repo_id, root=a.dataset_root, video_backend="pyav")
    n = len(ds) if not a.max_frames else min(a.max_frames, len(ds))
    st = ds.meta.stats["action"]
    mean = np.asarray(st["mean"], np.float32); std = np.asarray(st["std"], np.float32)

    # equivalence check against the runtime encoder on frame 0
    it = ds[0]
    b1 = {k: it[k][None].cuda() for k in cams}
    z_ref = pol.encode_siglip_only({**b1, "observation.state": it["observation.state"][None].cuda()})
    pol.reset()
    z_new = encode_batch(pol, b1)[0].cpu().numpy()
    diff = float(np.abs(z_ref - z_new).max())
    L, D = z_new.shape; A = int(it["action"].shape[-1])
    print(f"cameras={cams} L={L} D={D} A={A} frames={n} | max|z_runtime - z_batch|={diff:.2e} | est {n*L*D/1e9:.1f} GB")
    assert diff < 1e-3, "batched encoder does not match runtime encode_siglip_only"

    z_q = np.lib.format.open_memmap(out / "z_q.npy", mode="w+", dtype=np.int8, shape=(n, L, D))
    z_s = np.lib.format.open_memmap(out / "z_scale.npy", mode="w+", dtype=np.float16, shape=(n, L))
    acts = np.lib.format.open_memmap(out / "actions.npy", mode="w+", dtype=np.float16, shape=(n, A))
    eps = np.lib.format.open_memmap(out / "episode_index.npy", mode="w+", dtype=np.int32, shape=(n,))

    sub = torch.utils.data.Subset(ds, range(n))
    dl = torch.utils.data.DataLoader(sub, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    i = 0; t0 = time.time()
    for batch in dl:
        z = encode_batch(pol, {k: batch[k].cuda(non_blocking=True) for k in cams}).cpu().numpy()
        bs = z.shape[0]
        q, s = quantize(z)
        z_q[i:i+bs] = q; z_s[i:i+bs] = s
        acts[i:i+bs] = ((batch["action"].numpy().astype(np.float32) - mean) / (std + 1e-8)).astype(np.float16)
        eps[i:i+bs] = batch["episode_index"].numpy().astype(np.int32)
        i += bs
        if (i // bs) % 200 == 0:
            el = time.time() - t0
            print(f"{i}/{n} ({100*i/n:.1f}%) {i/el:.0f} frames/s, eta {(n-i)/(i/el)/60:.1f} min", flush=True)
    for m in (z_q, z_s, acts, eps): m.flush()
    json.dump({
        "format": "siglip_frame_cache_v2", "dataset_format": "lerobot_v3", "dataset_path": a.dataset_root,
        "dataset_kwargs": {"repo_id": a.repo_id, "root": a.dataset_root}, "encoder_backend": "smolvla",
        "encoder_info": {"policy_path": a.policy_path, "cameras": cams, "source": "prepare_images+embed_image (all cameras)"},
        "num_frames": n, "l_tokens": L, "d_dim": D, "action_dim": A,
        "dtype_z_q": "int8", "dtype_z_scale": "float16", "dtype_actions": "float16",
        "image_key": cams[0], "wrist_image_key": ",".join(cams[1:]), "action_key": "action",
        "action_representation": "normalized_action", "action_delta_definition": "",
        "action_normalization": {"mode": "MEAN_STD (policy)", "mean": mean.tolist(), "std": std.tolist()},
        "use_wrist_image": True, "fps": ds.fps,
    }, open(out / "metadata.json", "w"), indent=2)
    print(f"done: {out}  {i} frames in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
