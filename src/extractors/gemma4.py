"""Extractor de estados residuales en capas [0, 6, 12, 18, 24, 30, 36, 42] desde Gemma 4 E4B (.gguf).

Usa `mmap` + des-cuantización desde `gguf_reader.py` y ejecuta atención híbrida
(SWA + global con proportional RoPE), GeGLU MLP y Per-Layer Embeddings (PLE) en GPU
(PyTorch CUDA en RTX 5050). Mantiene todo separado de `extractor.py` (Qwen 3.5).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gguf_reader import GGUFModel, resolve_ollama_gguf

SWEEP_LAYERS_GEMMA4 = [0, 6, 12, 18, 24, 30, 36, 42]
HIDDEN_DIM = 2560
PLE_DIM = 256
NUM_LAYERS = 42
HEAD_COUNT = 8
HEAD_COUNT_KV = 2
GQA_GROUPS = HEAD_COUNT // HEAD_COUNT_KV  # 4


def greedy_gemma4_tokenize(text: str, tok2id: dict[str, int], add_bos: bool = True) -> list[int]:
    """Tokenizador greedy SentencePiece-style (`▁` para espacios) sobre el vocabulario GGUF de Gemma 4."""
    sp_str = text.replace(" ", "▁").replace("\n", "<0x0A>")
    ids: list[int] = [2] if add_bos else []  # <bos> = 2
    pos = 0
    length = len(sp_str)
    while pos < length:
        matched = False
        for end in range(min(length, pos + 20), pos, -1):
            token_id = tok2id.get(sp_str[pos:end])
            if token_id is not None:
                ids.append(token_id)
                pos = end
                matched = True
                break
        if not matched:
            b = sp_str[pos].encode("utf-8", errors="ignore")
            for byte in b:
                ids.append(tok2id.get(f"<0x{byte:02X}>", 3))  # <unk> = 3
            pos += 1
    return ids or [2]


def _extract_gemma4_cuda(
    model: GGUFModel,
    texts: list[str],
    layer_to_slot: dict[int, int],
    t_start: float,
    max_layer: int = NUM_LAYERS,
) -> tuple[np.ndarray, float, dict]:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Gemma4] GPU backend: {gpu_name} (CUDA {torch.version.cuda})", flush=True)

    swa_pattern: list[bool] = list(model.kv["gemma4.attention.sliding_window_pattern"])
    rms_eps = float(model.kv.get("gemma4.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base_swa = float(model.kv.get("gemma4.rope.freq_base_swa", 10_000.0))
    rope_base_global = float(model.kv.get("gemma4.rope.freq_base", 1_000_000.0))
    sliding_window = int(model.kv.get("gemma4.attention.sliding_window", 512))

    # Proportional RoPE factors for global layers (1e30 -> 0 rotation on tail freqs)
    rope_freqs_global = None
    if "rope_freqs.weight" in model.tensors:
        rope_freqs_global = torch.from_numpy(model.get_tensor("rope_freqs.weight")).to(device, dtype=torch.float32)

    def t_rms_norm(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = rms_eps) -> torch.Tensor:
        out = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return out * w if w is not None else out

    def t_rope_neox(
        x: torch.Tensor,
        base: float,
        freq_factors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (seq_len, n_heads, head_dim)
        seq_len, _, head_dim = x.shape
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        if freq_factors is not None and freq_factors.shape[0] == half:
            inv_freq = inv_freq / freq_factors.clamp(min=1e-12)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        cos_v = torch.cos(angles)[:, None, :]
        sin_v = torch.sin(angles)[:, None, :]
        x1, x2 = x[:, :, :half], x[:, :, half:]
        return torch.cat([x1 * cos_v - x2 * sin_v, x2 * cos_v + x1 * sin_v], dim=-1)

    def to_gpu(name: str) -> torch.Tensor:
        return torch.from_numpy(model.get_tensor(name)).to(device, non_blocking=True)

    tok2id = {tok: idx for idx, tok in enumerate(model.vocab)}
    tokenized = [greedy_gemma4_tokenize(text, tok2id, add_bos=True) for text in texts]
    n_texts = len(texts)
    lengths = [len(t) for t in tokenized]
    offsets = np.cumsum([0] + lengths)
    flat_ids = [tid for seq in tokenized for tid in seq]

    # Token embeddings * sqrt(hidden_dim)
    stacked_in = torch.from_numpy(model.get_rows("token_embd.weight", flat_ids)).to(device, dtype=torch.float32)
    stacked_in = stacked_in * (HIDDEN_DIM ** 0.5)

    # Per-Layer Input Embeddings (PLE): shape (total_tokens, 42, 256)
    has_ple = "per_layer_token_embd.weight" in model.tensors
    ple_inputs_cpu = None
    if has_ple:
        tok_ple = torch.from_numpy(model.get_rows("per_layer_token_embd.weight", flat_ids)).to(device, dtype=torch.float32)
        tok_ple = tok_ple.reshape(-1, NUM_LAYERS, PLE_DIM) * (PLE_DIM ** 0.5)
        w_ple_proj = to_gpu("per_layer_model_proj.weight")  # (10752, 2560)
        w_ple_norm = to_gpu("per_layer_proj_norm.weight")   # (256,)
        proj_ple = (stacked_in @ w_ple_proj.T) * (HIDDEN_DIM ** -0.5)
        proj_ple = proj_ple.reshape(-1, NUM_LAYERS, PLE_DIM)
        proj_ple = t_rms_norm(proj_ple, w_ple_norm)
        ple_all = (tok_ple + proj_ple) * (2.0 ** -0.5)
        # Keep PLE on CPU to stay tiny inside 8 GB VRAM; slice one layer at a time to GPU
        ple_inputs_cpu = ple_all.cpu()
        del tok_ple, w_ple_proj, w_ple_norm, proj_ple, ple_all
        torch.cuda.empty_cache()

    states = np.zeros((len(SWEEP_LAYERS_GEMMA4), n_texts, HIDDEN_DIM), dtype=np.float32)
    last_indices = torch.tensor(offsets[1:] - 1, device=device, dtype=torch.long)
    if 0 in layer_to_slot:
        states[layer_to_slot[0]] = stacked_in[last_indices].cpu().numpy()

    torch.cuda.synchronize()
    compute_ms_total = 0.0
    layer_compute_ms: list[float] = []

    with torch.no_grad():
        for layer_idx in range(min(NUM_LAYERS, max_layer)):
            is_swa = bool(swa_pattern[layer_idx])
            head_dim = 256 if is_swa else 512
            rope_base = rope_base_swa if is_swa else rope_base_global
            freq_factors = None if is_swa else rope_freqs_global

            w_attn_norm = to_gpu(f"blk.{layer_idx}.attn_norm.weight")
            w_q = to_gpu(f"blk.{layer_idx}.attn_q.weight")
            w_k = to_gpu(f"blk.{layer_idx}.attn_k.weight")
            w_v = to_gpu(f"blk.{layer_idx}.attn_v.weight")
            w_q_norm = to_gpu(f"blk.{layer_idx}.attn_q_norm.weight")
            w_k_norm = to_gpu(f"blk.{layer_idx}.attn_k_norm.weight")
            w_o = to_gpu(f"blk.{layer_idx}.attn_output.weight")
            w_post_attn = to_gpu(f"blk.{layer_idx}.post_attention_norm.weight")

            w_ffn_norm = to_gpu(f"blk.{layer_idx}.ffn_norm.weight")
            w_gate = to_gpu(f"blk.{layer_idx}.ffn_gate.weight")
            w_up = to_gpu(f"blk.{layer_idx}.ffn_up.weight")
            w_down = to_gpu(f"blk.{layer_idx}.ffn_down.weight")
            w_post_ffw = to_gpu(f"blk.{layer_idx}.post_ffw_norm.weight")

            has_layer_ple = has_ple and (f"blk.{layer_idx}.inp_gate.weight" in model.tensors)
            if has_layer_ple:
                w_inp_gate = to_gpu(f"blk.{layer_idx}.inp_gate.weight")
                w_ple_proj_l = to_gpu(f"blk.{layer_idx}.proj.weight")
                w_ple_post_norm = to_gpu(f"blk.{layer_idx}.post_norm.weight")
            w_out_scale = to_gpu(f"blk.{layer_idx}.layer_output_scale.weight") if f"blk.{layer_idx}.layer_output_scale.weight" in model.tensors else None

            torch.cuda.synchronize()
            t_comp = time.perf_counter()

            # 1. Self-Attention (GQA 8:2, Q/K/V RMSNorm, proportional RoPE, optional SWA)
            x_norm = t_rms_norm(stacked_in, w_attn_norm)
            all_q = x_norm @ w_q.T
            all_k = x_norm @ w_k.T
            all_v = x_norm @ w_v.T

            all_ao = torch.empty((stacked_in.shape[0], HEAD_COUNT * head_dim), device=device, dtype=torch.float32)
            for text_idx in range(n_texts):
                s0, s1 = int(offsets[text_idx]), int(offsets[text_idx + 1])
                seq_len = s1 - s0
                q = all_q[s0:s1].reshape(seq_len, HEAD_COUNT, head_dim)
                k = all_k[s0:s1].reshape(seq_len, HEAD_COUNT_KV, head_dim)
                v = all_v[s0:s1].reshape(seq_len, HEAD_COUNT_KV, head_dim)

                q = t_rope_neox(t_rms_norm(q, w_q_norm), base=rope_base, freq_factors=freq_factors)
                k = t_rope_neox(t_rms_norm(k, w_k_norm), base=rope_base, freq_factors=freq_factors)
                v = t_rms_norm(v, None)

                k = k.repeat_interleave(GQA_GROUPS, dim=1)
                v = v.repeat_interleave(GQA_GROUPS, dim=1)

                scores = torch.einsum("thd,shd->hts", q, k)
                mask = torch.triu(torch.full((seq_len, seq_len), -1e9, device=device, dtype=torch.float32), diagonal=1)
                if is_swa and seq_len > sliding_window:
                    mask = mask + torch.tril(
                        torch.full((seq_len, seq_len), -1e9, device=device, dtype=torch.float32),
                        diagonal=-sliding_window,
                    )
                probs = torch.softmax(scores + mask[None], dim=-1)
                attn_out = torch.einsum("hts,shd->thd", probs, v)
                all_ao[s0:s1] = attn_out.reshape(seq_len, HEAD_COUNT * head_dim)

            attn_deltas = all_ao @ w_o.T
            stacked_in = stacked_in + t_rms_norm(attn_deltas, w_post_attn)

            # 2. GeGLU MLP
            mlp_norm = t_rms_norm(stacked_in, w_ffn_norm)
            mlp_act = F.gelu(mlp_norm @ w_gate.T, approximate="tanh") * (mlp_norm @ w_up.T)
            mlp_deltas = mlp_act @ w_down.T
            stacked_in = stacked_in + t_rms_norm(mlp_deltas, w_post_ffw)

            # 3. Per-Layer Embedding (PLE) residual
            if has_layer_ple and ple_inputs_cpu is not None:
                ple_l = ple_inputs_cpu[:, layer_idx, :].to(device, non_blocking=True)
                ple_gated = F.gelu(stacked_in @ w_inp_gate.T, approximate="tanh") * ple_l
                ple_out = ple_gated @ w_ple_proj_l.T
                stacked_in = stacked_in + t_rms_norm(ple_out, w_ple_post_norm)
                del ple_l, ple_gated, ple_out

            if w_out_scale is not None:
                stacked_in = stacked_in * w_out_scale

            torch.cuda.synchronize()
            comp_ms = (time.perf_counter() - t_comp) * 1000.0
            compute_ms_total += comp_ms
            layer_compute_ms.append(comp_ms)

            layer_number = layer_idx + 1
            if layer_number in layer_to_slot:
                states[layer_to_slot[layer_number]] = stacked_in[last_indices].cpu().numpy()

            # Free layer weights
            del w_attn_norm, w_q, w_k, w_v, w_q_norm, w_k_norm, w_o, w_post_attn
            del w_ffn_norm, w_gate, w_up, w_down, w_post_ffw
            if has_layer_ple:
                del w_inp_gate, w_ple_proj_l, w_ple_post_norm
            if w_out_scale is not None:
                del w_out_scale

            if layer_number % 6 == 0 or layer_number == 1 or layer_number == min(NUM_LAYERS, max_layer):
                print(
                    f"[Gemma4] layer {layer_number:2d}/{NUM_LAYERS} ({'SWA' if is_swa else 'GLB'}) "
                    f"| compute={comp_ms:6.1f} ms | total={time.perf_counter() - t_start:5.1f}s",
                    flush=True,
                )

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    elapsed = time.perf_counter() - t_start
    meta = {
        "model": "gemma4:e4b",
        "backend": f"PyTorch CUDA ({gpu_name})",
        "cuda_version": str(torch.version.cuda),
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "max_layer": max_layer,
        "gpu_compute_total_ms": round(compute_ms_total, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return states, elapsed, meta


def extract_gemma4_sweep_states(
    texts: list[str],
    cache_path: Path | None = None,
    repo_name: str = "gemma4",
    tag: str = "e4b",
    max_layer: int = NUM_LAYERS,
    chunk_size: int | None = 200,
) -> tuple[np.ndarray, float, dict]:
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], float(cached["elapsed_seconds"]), meta

    t_start = time.perf_counter()
    gguf_path = resolve_ollama_gguf(repo_name, tag)
    layer_to_slot = {layer: slot for slot, layer in enumerate(SWEEP_LAYERS_GEMMA4)}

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
                print(f"[Gemma4] Chunk {ci}/{len(chunks)} ({len(chunk)} texts, max_layer={max_layer})...", flush=True)
                cs, _, cmeta = _extract_gemma4_cuda(model, chunk, layer_to_slot, t_start, max_layer=max_layer)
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
            states, elapsed, meta = _extract_gemma4_cuda(model, texts, layer_to_slot, t_start, max_layer=max_layer)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            layers=np.array(SWEEP_LAYERS_GEMMA4),
            states=states,
            elapsed_seconds=elapsed,
            meta=np.array(meta, dtype=object),
        )
    return states, elapsed, meta
