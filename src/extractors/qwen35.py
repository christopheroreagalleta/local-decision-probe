"""Extractor de estados residuales en capas [0, 4, 8, 12, 16, 20, 24, 28, 32] desde Qwen 3.5 9B (.gguf).

Usa `mmap` + des-cuantización desde `gguf_reader.py` y ejecuta las multiplicaciones
matriciales y atención/SSM en **GPU (PyTorch CUDA en RTX 5050)** cuando está disponible,
con fallback automático a NumPy CPU si no hay GPU.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gguf_reader import GGUFModel, resolve_ollama_gguf

SWEEP_LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]


def greedy_gguf_tokenize(text: str, tok2id: dict[str, int]) -> list[int]:
    gpt2_str = text.replace(" ", "Ġ").replace("\n", "Ċ")
    ids: list[int] = []
    pos = 0
    length = len(gpt2_str)
    while pos < length:
        matched = False
        for end in range(min(length, pos + 18), pos, -1):
            token_id = tok2id.get(gpt2_str[pos:end])
            if token_id is not None:
                ids.append(token_id)
                pos = end
                matched = True
                break
        if not matched:
            ids.append(tok2id.get(gpt2_str[pos], 0))
            pos += 1
    return ids or [0]


def _extract_sweep_states_cuda(
    model: GGUFModel,
    texts: list[str],
    layer_to_slot: dict[int, int],
    t_start: float,
    max_layer: int = 32,
) -> tuple[np.ndarray, float, dict]:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using GPU backend: {gpu_name} (CUDA {torch.version.cuda})", flush=True)

    def t_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

    def t_rope_neox(x: torch.Tensor, rope_dim: int = 64, base: float = 10_000_000.0) -> torch.Tensor:
        seq_len = x.shape[0]
        half = rope_dim // 2
        freqs = 1.0 / (base ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
        angles = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None] * freqs[None, :]
        cos_v = torch.cos(angles)[:, None, :]
        sin_v = torch.sin(angles)[:, None, :]
        out = x.clone()
        x1, x2 = x[:, :, :half], x[:, :, half:rope_dim]
        out[:, :, :half] = x1 * cos_v - x2 * sin_v
        out[:, :, half:rope_dim] = x2 * cos_v + x1 * sin_v
        return out

    tok2id = {tok: idx for idx, tok in enumerate(model.vocab)}
    tokenized = [greedy_gguf_tokenize(text, tok2id) for text in texts]
    n_texts = len(texts)
    lengths = [len(t) for t in tokenized]
    offsets = np.cumsum([0] + lengths)

    # Initial token embeddings -> GPU
    seqs_gpu = [torch.from_numpy(model.get_rows("token_embd.weight", tids)).to(device) for tids in tokenized]
    stacked_in = torch.cat(seqs_gpu, dim=0)  # (total_tokens, 4096)

    states = np.zeros((len(SWEEP_LAYERS), n_texts, 4096), dtype=np.float32)
    if 0 in layer_to_slot:
        slot0 = layer_to_slot[0]
        last_indices = torch.tensor(offsets[1:] - 1, device=device, dtype=torch.long)
        states[slot0] = stacked_in[last_indices].cpu().numpy()

    def to_gpu(name: str) -> torch.Tensor:
        return torch.from_numpy(model.get_tensor(name)).to(device, non_blocking=True)

    torch.cuda.synchronize()
    compute_ms_total = 0.0
    layer_compute_ms: list[float] = []

    with torch.no_grad():
        for layer_idx in range(min(32, max_layer)):
            w_attn_norm = to_gpu(f"blk.{layer_idx}.attn_norm.weight")
            is_ssm = f"blk.{layer_idx}.ssm_out.weight" in model.tensors

            if is_ssm:
                w_qkv = to_gpu(f"blk.{layer_idx}.attn_qkv.weight")
                w_conv = to_gpu(f"blk.{layer_idx}.ssm_conv1d.weight")
                w_alpha = to_gpu(f"blk.{layer_idx}.ssm_alpha.weight")
                w_beta = to_gpu(f"blk.{layer_idx}.ssm_beta.weight")
                w_decay_a = to_gpu(f"blk.{layer_idx}.ssm_a")
                w_dt_bias = to_gpu(f"blk.{layer_idx}.ssm_dt.bias")
                w_attn_gate = to_gpu(f"blk.{layer_idx}.attn_gate.weight")
                w_ssm_norm = to_gpu(f"blk.{layer_idx}.ssm_norm.weight")
                w_ssm_out = to_gpu(f"blk.{layer_idx}.ssm_out.weight")
            else:
                w_query = to_gpu(f"blk.{layer_idx}.attn_q.weight")
                w_key = to_gpu(f"blk.{layer_idx}.attn_k.weight")
                w_value = to_gpu(f"blk.{layer_idx}.attn_v.weight")
                w_q_norm = to_gpu(f"blk.{layer_idx}.attn_q_norm.weight")
                w_k_norm = to_gpu(f"blk.{layer_idx}.attn_k_norm.weight")
                w_attn_out = to_gpu(f"blk.{layer_idx}.attn_output.weight")

            w_post_attn_norm = to_gpu(f"blk.{layer_idx}.post_attention_norm.weight")
            w_up = to_gpu(f"blk.{layer_idx}.ffn_up.weight")
            w_gate = to_gpu(f"blk.{layer_idx}.ffn_gate.weight")
            w_down = to_gpu(f"blk.{layer_idx}.ffn_down.weight")

            torch.cuda.synchronize()
            t_comp = time.perf_counter()

            stacked_norm = t_rms_norm(stacked_in, w_attn_norm)

            if is_ssm:
                all_qkv = stacked_norm @ w_qkv.T
                all_alpha = stacked_norm @ w_alpha.T
                all_beta = torch.sigmoid(stacked_norm @ w_beta.T)
                all_attn_gate = F.silu(stacked_norm @ w_attn_gate.T)

                attn_deltas = torch.empty_like(stacked_in)
                for text_idx in range(n_texts):
                    s0, s1 = int(offsets[text_idx]), int(offsets[text_idx + 1])
                    seq_len = s1 - s0
                    qkv = all_qkv[s0:s1]
                    padded = torch.cat([torch.zeros((3, 8192), device=device, dtype=torch.float32), qkv], dim=0)
                    conv_out = (
                        padded[0:seq_len] * w_conv[:, 0]
                        + padded[1 : seq_len + 1] * w_conv[:, 1]
                        + padded[2 : seq_len + 2] * w_conv[:, 2]
                        + padded[3 : seq_len + 3] * w_conv[:, 3]
                    )
                    conv_out = F.silu(conv_out)
                    q = conv_out[:, :2048].reshape(seq_len, 16, 128)
                    k = conv_out[:, 2048:4096].reshape(seq_len, 16, 128)
                    v = conv_out[:, 4096:].reshape(seq_len, 32, 128)
                    q = (q / (q.norm(dim=-1, keepdim=True) + 1e-6) * (128**-0.5)).repeat(1, 2, 1)
                    k = (k / (k.norm(dim=-1, keepdim=True) + 1e-6)).repeat(1, 2, 1)
                    decay_gate = torch.exp(w_decay_a[None, :] * F.softplus(all_alpha[s0:s1] + w_dt_bias[None, :]))
                    beta = all_beta[s0:s1]

                    ssm_state = torch.zeros((32, 128, 128), device=device, dtype=torch.float32)
                    ssm_out = torch.empty((seq_len, 32, 128), device=device, dtype=torch.float32)
                    for t in range(seq_len):
                        ssm_state = decay_gate[t, :, None, None] * ssm_state
                        kv_mem = torch.einsum("hd,hde->he", k[t], ssm_state)
                        delta = beta[t, :, None] * (v[t] - kv_mem)
                        ssm_state = ssm_state + torch.einsum("hd,he->hde", k[t], delta)
                        ssm_out[t] = torch.einsum("hd,hde->he", q[t], ssm_state)
                    gated = t_rms_norm(ssm_out, w_ssm_norm) * all_attn_gate[s0:s1].reshape(seq_len, 32, 128)
                    attn_deltas[s0:s1] = gated.reshape(seq_len, 4096) @ w_ssm_out.T
            else:
                all_qg = stacked_norm @ w_query.T
                all_k = stacked_norm @ w_key.T
                all_v = stacked_norm @ w_value.T
                all_ao = torch.empty((stacked_in.shape[0], 4096), device=device, dtype=torch.float32)
                for text_idx in range(n_texts):
                    s0, s1 = int(offsets[text_idx]), int(offsets[text_idx + 1])
                    seq_len = s1 - s0
                    qg = all_qg[s0:s1].reshape(seq_len, 16, 512)
                    q, gate = qg[:, :, :256], qg[:, :, 256:]
                    k = all_k[s0:s1].reshape(seq_len, 4, 256)
                    v = all_v[s0:s1].reshape(seq_len, 4, 256)
                    q = t_rope_neox(t_rms_norm(q, w_q_norm))
                    k = t_rope_neox(t_rms_norm(k, w_k_norm))
                    k = k.repeat_interleave(4, dim=1)
                    v = v.repeat_interleave(4, dim=1)
                    scores = torch.einsum("thd,shd->hts", q, k) * (256**-0.5)
                    mask = torch.triu(torch.full((seq_len, seq_len), -1e9, device=device, dtype=torch.float32), diagonal=1)
                    probs = torch.softmax(scores + mask[None], dim=-1)
                    attn_out = torch.einsum("hts,shd->thd", probs, v) * torch.sigmoid(gate)
                    all_ao[s0:s1] = attn_out.reshape(seq_len, 4096)
                attn_deltas = all_ao @ w_attn_out.T

            stacked_after_attn = stacked_in + attn_deltas
            stacked_mlp_norm = t_rms_norm(stacked_after_attn, w_post_attn_norm)
            stacked_mlp_act = F.silu(stacked_mlp_norm @ w_gate.T) * (stacked_mlp_norm @ w_up.T)
            stacked_in = stacked_after_attn + stacked_mlp_act @ w_down.T

            torch.cuda.synchronize()
            comp_ms = (time.perf_counter() - t_comp) * 1000.0
            compute_ms_total += comp_ms
            layer_compute_ms.append(comp_ms)

            layer_number = layer_idx + 1
            if layer_number in layer_to_slot:
                last_indices = torch.tensor(offsets[1:] - 1, device=device, dtype=torch.long)
                states[layer_to_slot[layer_number]] = stacked_in[last_indices].cpu().numpy()

            # Free layer weights to stay tiny inside 8 GB VRAM
            if is_ssm:
                del w_qkv, w_conv, w_alpha, w_beta, w_decay_a, w_dt_bias, w_attn_gate, w_ssm_norm, w_ssm_out
            else:
                del w_query, w_key, w_value, w_q_norm, w_k_norm, w_attn_out
            del w_attn_norm, w_post_attn_norm, w_up, w_gate, w_down

            print(
                f"GPU layer {layer_number:2d}/32 | compute={comp_ms:6.1f} ms | total={time.perf_counter() - t_start:5.1f}s",
                flush=True,
            )

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    elapsed = time.perf_counter() - t_start
    meta = {
        "backend": f"PyTorch CUDA ({gpu_name})",
        "cuda_version": str(torch.version.cuda),
        "gpu_compute_total_ms": round(compute_ms_total, 1),
        "gpu_compute_ms_per_text_l24": round(sum(layer_compute_ms[:24]) / max(n_texts, 1), 2),
        "gpu_compute_ms_per_text_l32": round(sum(layer_compute_ms) / max(n_texts, 1), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return states, elapsed, meta


def extract_sweep_states(
    texts: list[str],
    cache_path: Path | None = None,
    repo_name: str = "qwen3.5",
    tag: str = "9b",
    max_layer: int = 32,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, float, dict]:
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], float(cached["elapsed_seconds"]), meta

    t_start = time.perf_counter()
    gguf_path = resolve_ollama_gguf(repo_name, tag)
    layer_to_slot = {layer: slot for slot, layer in enumerate(SWEEP_LAYERS)}

    use_cuda = False
    try:
        import torch
        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    if not use_cuda:
        raise RuntimeError("PyTorch CUDA no está disponible; verifica la instalación de torch cu128.")

    with GGUFModel(gguf_path, load_vocab=True) as model:
        if chunk_size and len(texts) > chunk_size:
            chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
            all_states = []
            peak_vram = 0.0
            compute_ms_total = 0.0
            last_meta: dict = {}
            for ci, chunk in enumerate(chunks, start=1):
                print(f"Chunk {ci}/{len(chunks)} ({len(chunk)} texts, max_layer={max_layer})...", flush=True)
                cs, _, cmeta = _extract_sweep_states_cuda(
                    model, chunk, layer_to_slot, t_start, max_layer=max_layer
                )
                all_states.append(cs)
                peak_vram = max(peak_vram, float(cmeta.get("peak_vram_mb", 0.0)))
                compute_ms_total += float(cmeta.get("gpu_compute_total_ms", 0.0))
                last_meta = cmeta
            states = np.concatenate(all_states, axis=1)
            elapsed = time.perf_counter() - t_start
            meta = {
                **last_meta,
                "gpu_compute_total_ms": round(compute_ms_total, 1),
                "peak_vram_mb": round(peak_vram, 1),
                "chunks": len(chunks),
                "chunk_size": chunk_size,
                "max_layer": max_layer,
            }
        else:
            states, elapsed, meta = _extract_sweep_states_cuda(
                model, texts, layer_to_slot, t_start, max_layer=max_layer
            )
            meta["max_layer"] = max_layer

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            layers=np.array(SWEEP_LAYERS),
            states=states,
            elapsed_seconds=elapsed,
            meta=np.array(meta, dtype=object),
        )
    return states, elapsed, meta
