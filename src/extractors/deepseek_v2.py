"""Extractor de estados residuales en capas [0, 4, 8, 12, 16, 20, 24, 27] desde DeepSeek V2 Lite 16B (.gguf).

Arquitectura REAL Mixture-of-Experts (MoE) + Multi-head Latent Attention (MLA):
- 27 bloques (dim=2048): blk.0 denso, blk.1..26 con 64 expertos ruteados + 2 compartidos (top-6 activos/token).
- MLA: kv_lora_rank=512, 16 cabezas, k_nope=128 + k_rope=64 = 192, v_head_dim=128.
- Corre en PyTorch CUDA (RTX 5050) leyendo los tensores `Q4_0`/`Q6_K`/`F32` vía `mmap`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from gguf_reader import GGUFModel, resolve_ollama_gguf

SWEEP_LAYERS_DEEPSEEK = [0, 4, 8, 12, 16, 20, 24, 27]


def greedy_bpe_tokenize(text: str, tok2id: dict[str, int], bos_id: int | None = 100000) -> list[int]:
    gpt2_str = text.replace(" ", "Ġ").replace("\n", "Ċ")
    ids: list[int] = [bos_id] if bos_id is not None else []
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


def _extract_deepseek_cuda(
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
    print(f"[DeepSeekV2-MoE] GPU backend: {gpu_name} (CUDA {torch.version.cuda})", flush=True)

    num_layers = int(model.kv.get("deepseek2.block_count", 27))
    hidden_dim = int(model.kv.get("deepseek2.embedding_length", 2048))
    n_heads = int(model.kv.get("deepseek2.attention.head_count", 16))
    kv_lora_rank = int(model.kv.get("deepseek2.attention.kv_lora_rank", 512))
    k_head_dim = int(model.kv.get("deepseek2.attention.key_length", 192))
    v_head_dim = int(model.kv.get("deepseek2.attention.value_length", 128))
    rope_dim = int(model.kv.get("deepseek2.rope.dimension_count", 64))
    nope_dim = k_head_dim - rope_dim  # 128
    rms_eps = float(model.kv.get("deepseek2.attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(model.kv.get("deepseek2.rope.freq_base", 10_000.0))
    n_used = int(model.kv.get("deepseek2.expert_used_count", 6))
    leading_dense = int(model.kv.get("deepseek2.leading_dense_block_count", 1))
    bos_id = int(model.kv.get("tokenizer.ggml.bos_token_id", 100000))
    add_bos = bool(model.kv.get("tokenizer.ggml.add_bos_token", True))

    # DeepSeek V2 YaRN mscale attention scaling factor
    scaling_factor = float(model.kv.get("deepseek2.rope.scaling.factor", 1.0))
    mscale_coeff = float(model.kv.get("deepseek2.rope.scaling.yarn_log_multiplier", 0.0707))
    mscale = 1.0 + mscale_coeff * math.log(scaling_factor) if scaling_factor > 1.0 else 1.0
    attn_scale = (k_head_dim ** -0.5) * (mscale * mscale)

    def t_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * w

    def t_rope_interleaved(x: torch.Tensor) -> torch.Tensor:
        # DeepSeek V2 uses interleaved/half RoPE over rope_dim (64)
        seq_len = x.shape[0]
        half = rope_dim // 2
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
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

    states = np.zeros((len(SWEEP_LAYERS_DEEPSEEK), n_texts, hidden_dim), dtype=np.float32)
    if 0 in layer_to_slot:
        states[layer_to_slot[0]] = stacked_in[last_indices].cpu().numpy()

    torch.cuda.synchronize()
    compute_ms_total = 0.0

    with torch.no_grad():
        for layer_idx in range(min(num_layers, max_layer)):
            w_attn_norm = to_gpu(f"blk.{layer_idx}.attn_norm.weight")
            w_q = to_gpu(f"blk.{layer_idx}.attn_q.weight")               # (3072, 2048) -> (16, 192)
            w_kv_a = to_gpu(f"blk.{layer_idx}.attn_kv_a_mqa.weight")     # (576, 2048) -> (512 latent, 64 k_rope)
            w_kv_a_norm = to_gpu(f"blk.{layer_idx}.attn_kv_a_norm.weight")
            w_kv_b = to_gpu(f"blk.{layer_idx}.attn_kv_b.weight")         # (4096, 512) -> (16, 128+128)
            w_o = to_gpu(f"blk.{layer_idx}.attn_output.weight")          # (2048, 2048)
            w_ffn_norm = to_gpu(f"blk.{layer_idx}.ffn_norm.weight")

            torch.cuda.synchronize()
            t_comp = time.perf_counter()

            # 1. Multi-head Latent Attention (MLA)
            x_norm = t_rms_norm(stacked_in, w_attn_norm)
            all_q = (x_norm @ w_q.T).reshape(-1, n_heads, k_head_dim)
            kv_a = x_norm @ w_kv_a.T
            c_kv = t_rms_norm(kv_a[:, :kv_lora_rank], w_kv_a_norm)
            k_rope_shared = kv_a[:, kv_lora_rank:]  # (T, 64)
            kv_b = (c_kv @ w_kv_b.T).reshape(-1, n_heads, nope_dim + v_head_dim)
            k_nope = kv_b[:, :, :nope_dim]
            v_all = kv_b[:, :, nope_dim:]

            all_ao = torch.empty((stacked_in.shape[0], n_heads * v_head_dim), device=device, dtype=torch.float32)
            for text_idx in range(n_texts):
                s0, s1 = int(offsets[text_idx]), int(offsets[text_idx + 1])
                seq_len = s1 - s0
                q = all_q[s0:s1]
                q_nope, q_rope = q[:, :, :nope_dim], t_rope_interleaved(q[:, :, nope_dim:])
                q_full = torch.cat([q_nope, q_rope], dim=-1)
                kr = t_rope_interleaved(k_rope_shared[s0:s1, None, :]).expand(seq_len, n_heads, rope_dim)
                k_full = torch.cat([k_nope[s0:s1], kr], dim=-1)
                v = v_all[s0:s1]

                scores = torch.einsum("thd,shd->hts", q_full, k_full) * attn_scale
                mask = torch.triu(torch.full((seq_len, seq_len), -1e9, device=device, dtype=torch.float32), diagonal=1)
                probs = torch.softmax(scores + mask[None], dim=-1)
                attn_out = torch.einsum("hts,shd->thd", probs, v)
                all_ao[s0:s1] = attn_out.reshape(seq_len, n_heads * v_head_dim)

            stacked_after_attn = stacked_in + all_ao @ w_o.T
            del w_attn_norm, w_q, w_kv_a, w_kv_a_norm, w_kv_b, w_o

            # 2. Dense FFN (blk.0) OR Sparse MoE (64 routed top-6 + 2 shared)
            ffn_in = t_rms_norm(stacked_after_attn, w_ffn_norm)
            if layer_idx < leading_dense:
                w_gate = to_gpu(f"blk.{layer_idx}.ffn_gate.weight")
                w_up = to_gpu(f"blk.{layer_idx}.ffn_up.weight")
                w_down = to_gpu(f"blk.{layer_idx}.ffn_down.weight")
                ffn_out = (F.silu(ffn_in @ w_gate.T) * (ffn_in @ w_up.T)) @ w_down.T
                del w_gate, w_up, w_down
            else:
                # Shared experts (always active)
                ws_gate = to_gpu(f"blk.{layer_idx}.ffn_gate_shexp.weight")
                ws_up = to_gpu(f"blk.{layer_idx}.ffn_up_shexp.weight")
                ws_down = to_gpu(f"blk.{layer_idx}.ffn_down_shexp.weight")
                shared_out = (F.silu(ffn_in @ ws_gate.T) * (ffn_in @ ws_up.T)) @ ws_down.T
                del ws_gate, ws_up, ws_down

                # Router: softmax over 64 experts -> top-6
                w_router = to_gpu(f"blk.{layer_idx}.ffn_gate_inp.weight")  # (64, 2048)
                router_probs = torch.softmax(ffn_in @ w_router.T, dim=-1)
                top_w, top_idx = torch.topk(router_probs, k=n_used, dim=-1)
                del w_router, router_probs

                # Stream routed expert weights (dequantized once per layer)
                we_gate = to_gpu(f"blk.{layer_idx}.ffn_gate_exps.weight")  # (64, 1408, 2048)
                we_up = to_gpu(f"blk.{layer_idx}.ffn_up_exps.weight")      # (64, 1408, 2048)
                we_down = to_gpu(f"blk.{layer_idx}.ffn_down_exps.weight")  # (64, 2048, 1408)

                routed_out = torch.zeros_like(ffn_in)
                active_exps = torch.unique(top_idx).tolist()
                for e_id in active_exps:
                    tok_mask, slot_idx = torch.where(top_idx == e_id)
                    x_e = ffn_in[tok_mask]
                    h_e = F.silu(x_e @ we_gate[e_id].T) * (x_e @ we_up[e_id].T)
                    y_e = h_e @ we_down[e_id].T
                    routed_out.index_add_(0, tok_mask, y_e * top_w[tok_mask, slot_idx, None])
                del we_gate, we_up, we_down, top_w, top_idx
                ffn_out = shared_out + routed_out
                del shared_out, routed_out

            stacked_in = stacked_after_attn + ffn_out
            del w_ffn_norm, ffn_in, ffn_out, stacked_after_attn

            torch.cuda.synchronize()
            comp_ms = (time.perf_counter() - t_comp) * 1000.0
            compute_ms_total += comp_ms

            layer_number = layer_idx + 1
            if layer_number in layer_to_slot:
                states[layer_to_slot[layer_number]] = stacked_in[last_indices].cpu().numpy()

            if layer_number % 4 == 0 or layer_number == 1 or layer_number == min(num_layers, max_layer):
                kind = "DENSE" if layer_idx < leading_dense else "MoE64"
                print(
                    f"[DeepSeekV2-{kind}] layer {layer_number:2d}/{num_layers} | compute={comp_ms:6.1f} ms | total={time.perf_counter() - t_start:5.1f}s",
                    flush=True,
                )

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    elapsed = time.perf_counter() - t_start
    meta = {
        "model": "deepseek-v2:16b",
        "backend": f"PyTorch CUDA ({gpu_name})",
        "cuda_version": str(torch.version.cuda),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "max_layer": max_layer,
        "gpu_compute_total_ms": round(compute_ms_total, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return states, elapsed, meta


def extract_deepseek_sweep_states(
    texts: list[str],
    cache_path: Path | None = None,
    repo_name: str = "deepseek-v2",
    tag: str = "16b",
    max_layer: int = 27,
    chunk_size: int | None = 160,
) -> tuple[np.ndarray, float, dict]:
    if cache_path and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        meta = dict(cached["meta"].item()) if "meta" in cached else {"backend": "cached"}
        return cached["states"], float(cached["elapsed_seconds"]), meta

    t_start = time.perf_counter()
    gguf_path = resolve_ollama_gguf(repo_name, tag)
    layer_to_slot = {layer: slot for slot, layer in enumerate(SWEEP_LAYERS_DEEPSEEK)}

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
                print(f"[DeepSeekV2-MoE] Chunk {ci}/{len(chunks)} ({len(chunk)} texts, max_layer={max_layer})...", flush=True)
                cs, _, cmeta = _extract_deepseek_cuda(model, chunk, layer_to_slot, t_start, max_layer=max_layer)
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
            states, elapsed, meta = _extract_deepseek_cuda(model, texts, layer_to_slot, t_start, max_layer=max_layer)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            layers=np.array(SWEEP_LAYERS_DEEPSEEK),
            states=states,
            elapsed_seconds=elapsed,
            meta=np.array(meta, dtype=object),
        )
    return states, elapsed, meta
