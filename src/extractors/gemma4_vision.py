"""Gemma 4 E4B multimodal vision encoder (`gemma4v`) layer-by-layer extractor.

Reads the unquantized BF16/F32 `mmproj` GGUF blob directly via zero-copy `mmap`
(16 vision blocks, 768-D hidden dim, 12 heads, GeGLU FFN, 224x224 / 16x16 = 196 patches).
Applies Gemma 4's clipping bounds (`input_min/max`, `output_min/max`) and 2D factorized
positional embeddings `(x, y)` before running each block on CUDA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gguf_reader import GGUFModel  # noqa: E402


def resolve_gemma4_mmproj_gguf(repo_name: str = "gemma4", tag: str = "e4b") -> Path:
    """Locate the `mmproj` GGUF blob inside `~/.ollama/models` for Gemma 4."""
    base = Path.home() / ".ollama" / "models"
    mf = base / "manifests" / "registry.ollama.ai" / "library" / repo_name / tag
    data = json.loads(mf.read_text(encoding="utf-8"))
    # Projector layer is the ~945 MB GGUF blob (mediaType contains 'projector' or smaller model layer)
    candidates = []
    for layer in data["layers"]:
        mt = layer.get("mediaType", "")
        if "projector" in mt or "model" in mt:
            candidates.append((layer.get("size", 0), base / "blobs" / layer["digest"].replace(":", "-")))
    # Check header for general.type == 'mmproj'
    for _, path in sorted(candidates, key=lambda x: x[0]):
        if not path.exists():
            continue
        with GGUFModel(path, load_vocab=False) as g:
            if g.kv.get("general.type") == "mmproj":
                return path
    raise FileNotFoundError(f"Could not find Gemma 4 mmproj GGUF for {repo_name}:{tag}")


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


def _rmsnorm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps)).to(x.dtype)


def _clip(x: torch.Tensor, mn: float | None, mx: float | None) -> torch.Tensor:
    if mn is None or mx is None:
        return x
    return x.clamp(min=mn, max=mx)


def _to_torch(g: GGUFModel, name: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(g.get_tensor(name).copy()).to(device=device, dtype=dtype)


def _scalar(g: GGUFModel, name: str) -> float | None:
    if name not in g.tensors:
        return None
    return float(g.get_tensor(name).reshape(-1)[0])


def extract_gemma4_vision_sweep(
    images: np.ndarray,
    sweep_layers: Iterable[int] = (0, 2, 4, 6, 8, 10, 12, 14, 16),
    batch_size: int = 32,
    device_str: str = "cuda",
    mmproj_path: Path | None = None,
    include_projected: bool = True,
) -> dict[int | str, np.ndarray]:
    """Run images `(N, 3, 224, 224)` float32 in `[0, 1]` through `gemma4v`.

    Returns dict mapping layer index `0..16` -> `(N, 768)` mean-pooled patch features.
    If `include_projected=True`, also stores key `"proj"` -> `(N, 2560)` projected features
    entering Gemma 4's language backbone.
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if mmproj_path is None:
        mmproj_path = resolve_gemma4_mmproj_gguf()

    layers_set = set(int(l) for l in sweep_layers)
    n_samples = int(images.shape[0])
    out: dict[int | str, np.ndarray] = {l: np.empty((n_samples, 768), dtype=np.float32) for l in sorted(layers_set)}

    with GGUFModel(mmproj_path, load_vocab=False) as g:
        eps = float(g.kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        n_blocks = int(g.kv["clip.vision.block_count"])
        n_heads = int(g.kv["clip.vision.attention.head_count"])
        dim = int(g.kv["clip.vision.embedding_length"])
        head_dim = dim // n_heads
        patch_size = int(g.kv["clip.vision.patch_size"])
        img_size = int(g.kv["clip.vision.image_size"])
        grid = img_size // patch_size  # 14

        patch_w = _to_torch(g, "v.patch_embd.weight", device, dtype)  # (768, 3, 16, 16)
        pos_embd = _to_torch(g, "v.position_embd.weight", device, dtype)  # (2, 10240, 768)

        # Precompute 2D factorized position embedding for 14x14 grid
        ys = torch.arange(grid, device=device).repeat_interleave(grid)
        xs = torch.arange(grid, device=device).repeat(grid)
        pos_2d = (pos_embd[0, xs] + pos_embd[1, ys]).unsqueeze(0)  # (1, 196, 768)

        # Load all 16 vision blocks (~478 MB total -> fits effortlessly in RTX 5050!)
        blocks = []
        for i in range(n_blocks):
            p = f"v.blk.{i}"
            blk = {
                "ln1": _to_torch(g, f"{p}.ln1.weight", device, dtype),
                "ln2": _to_torch(g, f"{p}.ln2.weight", device, dtype),
                "attn_post_norm": _to_torch(g, f"{p}.attn_post_norm.weight", device, dtype),
                "ffn_post_norm": _to_torch(g, f"{p}.ffn_post_norm.weight", device, dtype),
                "q_norm": _to_torch(g, f"{p}.attn_q_norm.weight", device, dtype),
                "k_norm": _to_torch(g, f"{p}.attn_k_norm.weight", device, dtype),
                "wq": _to_torch(g, f"{p}.attn_q.weight", device, dtype),
                "wk": _to_torch(g, f"{p}.attn_k.weight", device, dtype),
                "wv": _to_torch(g, f"{p}.attn_v.weight", device, dtype),
                "wo": _to_torch(g, f"{p}.attn_out.weight", device, dtype),
                "wg": _to_torch(g, f"{p}.ffn_gate.weight", device, dtype),
                "wu": _to_torch(g, f"{p}.ffn_up.weight", device, dtype),
                "wd": _to_torch(g, f"{p}.ffn_down.weight", device, dtype),
                "clips": {
                    k: (_scalar(g, f"{p}.{k}.input_min"), _scalar(g, f"{p}.{k}.input_max"),
                        _scalar(g, f"{p}.{k}.output_min"), _scalar(g, f"{p}.{k}.output_max"))
                    for k in ("attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down")
                },
            }
            blocks.append(blk)

        mm_proj = _to_torch(g, "mm.input_projection.weight", device, dtype) if include_projected else None
        if include_projected:
            out["proj"] = np.empty((n_samples, int(mm_proj.shape[0])), dtype=np.float32)

    scale = head_dim ** -0.5

    with torch.no_grad():
        for s in range(0, n_samples, batch_size):
            e = min(n_samples, s + batch_size)
            # Gemma 4 image_mean=0, image_std=1; map [0,1] -> [0,1] (SigLIP/Gemma4 accepts [-1,1] or [0,1]; we match GGUF metadata mean=0 std=1)
            x = torch.from_numpy(images[s:e]).to(device=device, dtype=dtype)
            # Patch embed: (B, 3, 224, 224) -> (B, 768, 14, 14) -> (B, 196, 768)
            x = F.conv2d(x, patch_w, stride=patch_size)
            x = x.flatten(2).transpose(1, 2)
            x = x + pos_2d

            if 0 in layers_set:
                out[0][s:e] = x.mean(dim=1).float().cpu().numpy()

            for i, blk in enumerate(blocks):
                c = blk["clips"]
                # Attention
                h = _rmsnorm(x, blk["ln1"], eps)
                q = F.linear(_clip(h, c["attn_q"][0], c["attn_q"][1]), blk["wq"])
                q = _clip(q, c["attn_q"][2], c["attn_q"][3])
                k = F.linear(_clip(h, c["attn_k"][0], c["attn_k"][1]), blk["wk"])
                k = _clip(k, c["attn_k"][2], c["attn_k"][3])
                v = F.linear(_clip(h, c["attn_v"][0], c["attn_v"][1]), blk["wv"])
                v = _clip(v, c["attn_v"][2], c["attn_v"][3])

                bsz, seq, _ = q.shape
                q = _rmsnorm(q.view(bsz, seq, n_heads, head_dim), blk["q_norm"], eps).transpose(1, 2)
                k = _rmsnorm(k.view(bsz, seq, n_heads, head_dim), blk["k_norm"], eps).transpose(1, 2)
                v = _rmsnorm_no_scale(v.view(bsz, seq, n_heads, head_dim), eps).transpose(1, 2)

                attn = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
                attn = attn.transpose(1, 2).contiguous().view(bsz, seq, dim)
                attn = F.linear(_clip(attn, c["attn_out"][0], c["attn_out"][1]), blk["wo"])
                attn = _clip(attn, c["attn_out"][2], c["attn_out"][3])
                x = x + _rmsnorm(attn, blk["attn_post_norm"], eps)

                # GeGLU FFN
                h = _rmsnorm(x, blk["ln2"], eps)
                gate = F.linear(_clip(h, c["ffn_gate"][0], c["ffn_gate"][1]), blk["wg"])
                gate = _clip(gate, c["ffn_gate"][2], c["ffn_gate"][3])
                up = F.linear(_clip(h, c["ffn_up"][0], c["ffn_up"][1]), blk["wu"])
                up = _clip(up, c["ffn_up"][2], c["ffn_up"][3])
                ffn_h = F.gelu(gate, approximate="tanh") * up
                ffn_out = F.linear(_clip(ffn_h, c["ffn_down"][0], c["ffn_down"][1]), blk["wd"])
                ffn_out = _clip(ffn_out, c["ffn_down"][2], c["ffn_down"][3])
                x = x + _rmsnorm(ffn_out, blk["ffn_post_norm"], eps)

                layer_num = i + 1
                if layer_num in layers_set:
                    out[layer_num][s:e] = x.mean(dim=1).float().cpu().numpy()

            if include_projected and mm_proj is not None:
                proj = F.linear(_rmsnorm_no_scale(x.mean(dim=1), eps), mm_proj)
                out["proj"][s:e] = proj.float().cpu().numpy()

    return out
