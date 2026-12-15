"""Extractor de estados residuales en capas [0, 4, 8, 12, 16, 20, 24, 28, 32] desde Llama 3 / 3.1 8B (.gguf).

Arquitectura Transformer densa clásica:
- 32 bloques idénticos (GQA 32:8, head_dim=128, RMSNorm, RoPE NeoX, SwiGLU MLP).
- Lee pesos directo vía `mmap` (`gguf_reader.py`) y corre en PyTorch CUDA (RTX 5050).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gguf_reader import GGUFModel, resolve_ollama_gguf

SWEEP_LAYERS_LLAMA3 = [0, 4, 8, 12, 16, 20, 24, 28, 32]


def greedy_bpe_tokenize(text: str, tok2id: dict[str, int], bos_id: int | None = 128000) -> list[int]:
    """Tokenizador greedy GPT-2/BPE (`Ġ` espacio, `Ċ` salto de línea) sobre vocabulario GGUF."""
    gpt2_str = text.replace(" ", "Ġ").replace("\n", "Ċ")
    ids: list[int] = [bos_id] if bos_id is not None and bos_id < len(tok2id) else []
    pos = 0
    length = len(gpt2_str)
    while pos < length:
        matched = False
        for end in range(min(length, pos + 20), pos, -1):
            token_id = tok2id.get(gpt2_str[pos:end])
            if token_id is not None:
                ids.append(token_id)
                pos = end
                matched = True
                break
        if not matched:
            ids.append(tok2id.get(gpt2_str[pos], 0))
            pos += 1
    return ids or ([bos_id] if bos_id is not None else [0])


def _extract_llama3_cuda(
    model: GGUFModel,
    texts: list[str],
    layer_to_slot: dict[int, int],
    t_start: float,
    max_layer: int,
) -> tuple[np.ndarray, float, dict]:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Llama3] GPU backend: {gpu_name} (CUDA {torch.version.cuda})", flush=True)

    num_layers = int(model.kv.get("llama.block_count", 32))
    hidden_dim = int(model.kv.get("llama.embedding_length", 4096))
    n_heads = int(model.kv.get("llama.attention.head_count", 32))
    n_kv_heads = int(model.kv.get("llama.attention.head_count_kv", 8))
    head_dim = hidden_dim // n_heads
    gqa_groups = n_heads // n_kv_heads
    rms_eps = float(model.kv.get("llama.attention.layer_norm_rms_epsilon", 1e-5))
    rope_base = float(model.kv.get("llama.rope.freq_base", 500_000.0))
    bos_id = int(model.kv.get("tokenizer.ggml.bos_token_id", 128000))
    add_bos = bool(model.kv.get("tokenizer.ggml.add_bos_token", True))

    def t_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * w

    def t_rope(x: torch.Tensor) -> torch.Tensor:
        # x: (seq_len, n_heads, head_dim)
        seq_len = x.shape[0]
        half = head_dim // 2
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        angles = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        cos_v = torch.cos(angles)[:, None, :]
        sin_v = torch.sin(angles)[:, None, :]
        x1, x2 = x[:, :, :half], x[:, :, half:]
        return torch.cat([x1 * cos_v - x2 * sin_v, x2 * cos_v + x1 * sin_v], dim=-1)

    def to_gpu(name: str) -> torch.Tensor:
        return torch.from_numpy(model.get_tensor(name)).to(device, non_blocking=True)

    tok2id = {tok: idx for idx, tok in enumerate(model.vocab)}
    tokenized = [greedy_bpe_tokenize(text, tok2id, bos_id=bos_id if add_bos else None) for text in texts]
    n_texts = len(texts)
    lengths = [len(t) for t in tokenized]
    offsets = np.cumsum([0] + lengths)
    flat_ids = [tid for seq in tokenized for tid in seq]

    stacked_in = torch.from_numpy(model.get_rows("token_embd.weight", flat_ids)).to(device, dtype=torch.float32)
    last_indices = torch.tensor(offsets[1:] - 1, device=device, dtype=torch.long)

    states = np.zeros((len(SWEEP_LAYERS_LLAMA3), n_texts, hidden_dim), dtype=np.float32)
    if 0 in layer_to_slot:
        states[layer_to_slot[0]] = stacked_in[last_indices].cpu().numpy()

    torch.cuda.synchronize()
    compute_ms_total = 0.0

    with torch.no_grad():
        for layer_idx in range(min(num_layers, max_layer)):
            w_attn_norm = to_gpu(f"blk.{layer_idx}.attn_norm.weight")
            w_q = to_gpu(f"blk.{layer_idx}.attn_q.weight")
            w_k = to_gpu(f"blk.{layer_idx}.attn_k.weight")
            w_v = to_gpu(f"blk.{layer_idx}.attn_v.weight")
            w_o = to_gpu(f"blk.{layer_idx}.attn_output.weight")

            w_ffn_norm = to_gpu(f"blk.{layer_idx}.ffn_norm.weight")
            w_gate = to_gpu(f"blk.{layer_idx}.ffn_gate.weight")
            w_up = to_gpu(f"blk.{layer_idx}.ffn_up.weight")
            w_down = to_gpu(f"blk.{layer_idx}.ffn_down.weight")

            torch.cuda.synchronize()
            t_comp = time.perf_counter()

            x_norm = t_rms_norm(stacked_in, w_attn_norm)
            all_q = x_norm @ w_q.T
            all_k = x_norm @ w_k.T
            all_v = x_norm @ w_v.T

            all_ao = torch.empty((stacked_in.shape[0], hidden_dim), device=device, dtype=torch.float32)
            for text_idx in range(n_texts):
                s0, s1 = int(offsets[text_idx]), int(offsets[text_idx + 1])
                seq_len = s1 - s0
                q = t_rope(all_q[s0:s1].reshape(seq_len, n_heads, head_dim))
                k = t_rope(all_k[s0:s1].reshape(seq_len, n_kv_heads, head_dim))
                v = all_v[s0:s1].reshape(seq_len, n_kv_heads, head_dim)
                if gqa_groups > 1:
                    k = k.repeat_interleave(gqa_groups, dim=1)
                    v = v.repeat_interleave(gqa_groups, dim=1)
                scores = torch.einsum("thd,shd->hts", q, k) * (head_dim ** -0.5)
                mask = torch.triu(torch.full((seq_len, seq_len), -1e9, device=device, dtype=torch.float32), diagonal=1)
                probs = torch.softmax(scores + mask[None], dim=-1)
                attn_out = torch.einsum("hts,shd->thd", probs, v)
                all_ao[s0:s1] = attn_out.reshape(seq_len, hidden_dim)

            stacked_after_attn = stacked_in + all_ao @ w_o.T
            mlp_norm = t_rms_norm(stacked_after_attn, w_ffn_norm)
            mlp_act = F.silu(mlp_norm @ w_gate.T) * (mlp_norm @ w_up.T)
            stacked_in = stacked_after_attn + mlp_act @ w_down.T

            torch.cuda.synchronize()
            comp_ms = (time.perf_counter() - t_comp) * 1000.0
            compute_ms_total += comp_ms

            layer_number = layer_idx + 1
            if layer_number in layer_to_slot:
                states[layer_to_slot[layer_number]] = stacked_in[last_indices].cpu().numpy()

            del w_attn_norm, w_q, w_k, w_v, w_o, w_ffn_norm, w_gate, w_up, w_down
            if layer_number % 4 == 0 or layer_number == 1:
                print(
                    f"[Llama3] layer {layer_number:2d}/{num_layers} | compute={comp_ms:6.1f} ms | total={time.perf_counter() - t_start:5.1f}s",
                    flush=True,
                )

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    elapsed = time.perf_counter() - t_start
    meta = {
        "model": "llama3.1:8b",
        "backend": f"PyTorch CUDA ({gpu_name})",
        "cuda_version": str(torch.version.cuda),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "max_layer": max_layer,
        "gpu_compute_total_ms": round(compute_ms_total, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return states, elapsed, meta


def extract_llama3_sweep_states(
    texts: list[str],
    cache_path: Path | None = None,
    repo_name: str = "llama3.1",
    tag: str = "8b",
    max_layer: int = 32,
    chunk_size: int | None = 160,
) -> tuple[np.ndarray, float, dict]:
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], float(cached["elapsed_seconds"]), meta

    t_start = time.perf_counter()
    gguf_path = resolve_ollama_gguf(repo_name, tag)
    layer_to_slot = {layer: slot for slot, layer in enumerate(SWEEP_LAYERS_LLAMA3)}

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA no está disponible; verifica la instalación de torch cu128.")

    with GGUFModel(gguf_path, load_vocab=True) as model:
        if chunk_size and len(texts) > chunk_size:
            chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
            all_states = []
            peak_vram = 0.0
            compute_ms_total = 0.0
            last_meta: dict = {}
            for ci, chunk in enumerate(chunks, start=1):
                print(f"[Llama3] Chunk {ci}/{len(chunks)} ({len(chunk)} texts, max_layer={max_layer})...", flush=True)
                cs, _, cmeta = _extract_llama3_cuda(model, chunk, layer_to_slot, t_start, max_layer=max_layer)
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
            }
        else:
            states, elapsed, meta = _extract_llama3_cuda(model, texts, layer_to_slot, t_start, max_layer=max_layer)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            layers=np.array(SWEEP_LAYERS_LLAMA3),
            states=states,
            elapsed_seconds=elapsed,
            meta=np.array(meta, dtype=object),
        )
    return states, elapsed, meta
