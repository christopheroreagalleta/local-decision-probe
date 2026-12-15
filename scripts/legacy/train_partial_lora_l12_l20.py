"""Entrenamiento QLoRA parcial SOLO en capas intermedias `12..20` para `Aletheia` (estilo mini-Jev).

Objetivo:
- En vez de adaptar las 28–32 capas completas del modelo, aplica LoRA (`r=16, alpha=32`)
  únicamente a los bloques `12..20` donde nuestros barridos demostraron máxima separación
  semántica y calibración OOD (`L16` + `L20`).
- Conecta una cabeza conjunta ligera sobre el residual de `L20`:
  1. Proyección latente `16D` con pérdida de margen hacia el radio áureo `phi = 1.618`.
  2. Cabeza auxiliar `(riesgo, complejidad, impacto)` (MSE).
  3. Cabeza binaria `válida vs. corrupta` (Cross-Entropy).

Uso:
  # Validar configuración y arquitectura sin descargar el modelo de 18 GB:
  uv run python experiments/train_partial_lora_l12_l20.py --dry-run

  # Entrenar en GPU >= 12 GB VRAM (ej. Colab T4/A100) o con QLoRA 4-bit:
  pip install transformers peft bitsandbytes accelerate
  python experiments/train_partial_lora_l12_l20.py --train --model-id Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHI = 1.61803398875
TARGET_LAYERS = list(range(12, 21))  # Capas intermedias 12..20 (nuestro punto dulce)


def print_plan(model_id: str, target_layers: list[int]) -> None:
    dataset_path = ROOT / "data" / "aletheia" / "dataset_aletheia_FINAL.jsonl"
    n_rows = sum(1 for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()) if dataset_path.exists() else 0
    print("=== Partial LoRA Plan (Aletheia Joint Heads on L12..L20) ===")
    print(f"  Backbone:      {model_id}")
    print(f"  Target layers: {target_layers[0]}..{target_layers[-1]} ({len(target_layers)} bloques)")
    print(f"  Target proj:   q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj")
    print(f"  LoRA config:   r=16, lora_alpha=32, lora_dropout=0.05")
    print(f"  Joint heads:   16D latent (phi={PHI:.3f}) + 3D [riesgo, complejidad, impacto] + 2D [valida, corrupta]")
    print(f"  Dataset rows:  {n_rows} ({dataset_path.name})")
    print("  Nota VRAM:     En 8 GB VRAM (RTX 5050) usar QLoRA 4-bit (NF4) + grad_accum=8 + max_len=96;")
    print("                 las capas 0..11 y 21..N quedan congeladas sin gradientes.")


def run_training(model_id: str, epochs: int, lr: float, out_dir: Path) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    dataset_path = ROOT / "data" / "aletheia" / "dataset_aletheia_FINAL.jsonl"
    rows = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    class TripleDataset(Dataset):
        def __init__(self, items: list[dict], tok) -> None:
            self.items = items
            self.tok = tok
            self.heads = sorted({r["head_concepto"] for r in items})

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            import random
            r = self.items[idx]
            corrupt = random.random() < 0.5
            head = r["head_concepto"]
            if corrupt:
                while head == r["head_concepto"]:
                    head = random.choice(self.heads)
            text = f"{head} {r['relacion_accion']} {r['tail_concepto']}".replace("_", " ")
            enc = self.tok(text, truncation=True, max_length=96, padding="max_length", return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "is_valid": torch.tensor(0 if corrupt else 1, dtype=torch.long),
                "targets_3": torch.tensor(r["numeric_targets"], dtype=torch.float32),
            }

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModel.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        layers_to_transform=TARGET_LAYERS,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    backbone = get_peft_model(base, lora_cfg)
    backbone.print_trainable_parameters()

    hidden_size = base.config.hidden_size
    head_16d = nn.Linear(hidden_size, 16).cuda()
    head_3 = nn.Linear(hidden_size, 3).cuda()
    head_bin = nn.Linear(hidden_size, 2).cuda()

    params = list(filter(lambda p: p.requires_grad, backbone.parameters())) + list(head_16d.parameters()) + list(head_3.parameters()) + list(head_bin.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    loader = DataLoader(TripleDataset(rows, tokenizer), batch_size=2, shuffle=True)

    backbone.train()
    for ep in range(epochs):
        total_loss = 0.0
        for batch in loader:
            ids = batch["input_ids"].cuda()
            mask = batch["attention_mask"].cuda()
            y_val = batch["is_valid"].cuda()
            y_3 = batch["targets_3"].cuda()

            out = backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            h_l20 = out.hidden_states[20]
            last_pos = mask.sum(dim=1) - 1
            vec = h_l20[torch.arange(ids.size(0), device=ids.device), last_pos].float()

            z16 = head_16d(vec)
            norms = z16.norm(dim=-1)
            # Valid triples stay inside radius phi; corrupted triples push outside phi
            loss_phi = torch.where(y_val == 1, torch.relu(norms - PHI), torch.relu(PHI + 0.3 - norms)).mean()
            loss_bin = nn.functional.cross_entropy(head_bin(vec), y_val)
            valid_mask = y_val == 1
            loss_reg = nn.functional.mse_loss(torch.sigmoid(head_3(vec[valid_mask])), y_3[valid_mask]) if valid_mask.any() else 0.0
            loss = loss_bin + 0.5 * loss_phi + loss_reg

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        print(f"Epoch {ep+1}/{epochs} | loss={total_loss / len(loader):.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(str(out_dir / "lora_l12_l20"))
    torch.save({"head_16d": head_16d.state_dict(), "head_3": head_3.state_dict(), "head_bin": head_bin.state_dict()}, out_dir / "joint_heads.pt")
    print(f"Saved partial LoRA + joint heads -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Muestra y valida el plan sin entrenar.")
    parser.add_argument("--train", action="store_true", help="Ejecuta el entrenamiento QLoRA en GPU.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "partial_lora_out")
    args = parser.parse_args()

    print_plan(args.model_id, TARGET_LAYERS)
    if args.train:
        run_training(args.model_id, args.epochs, args.lr, args.out_dir)


if __name__ == "__main__":
    main()
