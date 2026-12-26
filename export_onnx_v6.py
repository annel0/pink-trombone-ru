"""Export v6 Pure-Physics ArticulatoryConformerV6 to browser-ready dynamic ONNX.

Exports:
  - encoder.onnx: phoneme_ids (1, S) -> h (1, S, D), durations (1, S), sigmas (1, S), prior_logits (1, S, 20)
  - decoder.onnx: h_frame (1, T, D)  -> ctrl_delta (1, T, 20)
  - meta.json: tract_cfg, model_cfg, param_names, learned harmonic_phase_offset, r_glottis, r_lips!

Uses explicit dynamic-shape Conformer attention (zero baked sequence dims) so ANY
text length works cleanly in onnxruntime-web on iPhone 15 Safari & desktop browsers.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model_v6 import ArticulatoryConformerV6, ConformerBlock
from src.pink_trombone_v6 import PARAM_NAMES_V6, TractConfigV6
from src.russian_g2p import PHONEMES, text_to_ids


class DynamicConformerBlock(nn.Module):
    """Exact weight-compatible ConformerBlock with dynamic ONNX attention."""

    def __init__(self, src: ConformerBlock) -> None:
        super().__init__()
        self.d_model = src.attn.embed_dim
        self.n_heads = src.attn.num_heads
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ffn1_norm = src.ffn1_norm
        self.ffn1 = src.ffn1
        self.attn_norm = src.attn_norm
        self.out_proj = src.attn.out_proj
        self.conv = src.conv
        self.ffn2_norm = src.ffn2_norm
        self.ffn2 = src.ffn2
        self.final_norm = src.final_norm

        w_qkv = src.attn.in_proj_weight.detach()
        b_qkv = src.attn.in_proj_bias.detach()
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        with torch.no_grad():
            self.q_proj.weight.copy_(w_qkv[: self.d_model])
            self.k_proj.weight.copy_(w_qkv[self.d_model : 2 * self.d_model])
            self.v_proj.weight.copy_(w_qkv[2 * self.d_model :])
            self.q_proj.bias.copy_(b_qkv[: self.d_model])
            self.k_proj.bias.copy_(b_qkv[self.d_model : 2 * self.d_model])
            self.v_proj.bias.copy_(b_qkv[2 * self.d_model :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        h = self.attn_norm(x)
        B, L, D = h.shape
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.out_proj(out)
        x = self.conv(x)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class EncoderV6Export(nn.Module):
    def __init__(self, m: ArticulatoryConformerV6) -> None:
        super().__init__()
        self.emb = m.emb
        self.pos_enc = m.pos_enc
        self.encoder = nn.ModuleList([DynamicConformerBlock(b) for b in m.encoder])
        self.dur_head = m.dur_head
        self.register_buffer("prior_durations", m.prior_durations)
        self.register_buffer("prior_sigmas", m.prior_sigmas)
        self.register_buffer("prior_logits", m.prior_logits)

    def forward(self, phoneme_ids: torch.Tensor):
        h = self.pos_enc(self.emb(phoneme_ids))
        for blk in self.encoder:
            h = blk(h)
        dur_out = self.dur_head(h)
        durations = (self.prior_durations[phoneme_ids] * torch.exp(dur_out[..., 0].clamp(-1.8, 1.8))).clamp(min=1.0, max=80.0)
        sigmas = (self.prior_sigmas[phoneme_ids] * torch.exp(dur_out[..., 1].clamp(-1.0, 1.0))).clamp(min=0.08, max=0.75)
        p_logits = self.prior_logits[phoneme_ids]
        return h, durations, sigmas, p_logits


class DecoderV6Export(nn.Module):
    def __init__(self, m: ArticulatoryConformerV6) -> None:
        super().__init__()
        self.coarticulation = nn.ModuleList([DynamicConformerBlock(b) for b in m.coarticulation])
        self.ctrl_head = m.ctrl_head

    def forward(self, h_frame: torch.Tensor):
        z = h_frame
        for blk in self.coarticulation:
            z = blk(z)
        return self.ctrl_head(z)


def main() -> None:
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/run_natasha_v6/ckpt_best.pt"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "web_v6/model"
    os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tract_cfg = TractConfigV6(**ckpt["tract_cfg"])
    model_cfg = ckpt["model_cfg"]
    model = ArticulatoryConformerV6(tract_cfg=tract_cfg, **model_cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    enc = EncoderV6Export(model).eval()
    dec = DecoderV6Export(model).eval()

    sample_ids = torch.tensor([text_to_ids("Прив+ет, м+ир!")], dtype=torch.long)
    with torch.no_grad():
        h, d, s, pl = enc(sample_ids)
        ref_ctrl, ref_d, ref_s, ref_attn = model.predict_controls(sample_ids)
        T = ref_ctrl.shape[1]
        hf = torch.bmm(ref_attn, h)
        delta = dec(hf)
        got = torch.sigmoid(delta + torch.bmm(ref_attn, pl))
        diff = float((got - ref_ctrl).abs().max().item())
        print(f"PyTorch v6 split parity max_diff={diff:.2e} (S={sample_ids.shape[1]}, T={T})")
        assert diff < 1e-5

    enc_path = os.path.join(out_dir, "encoder.onnx")
    dec_path = os.path.join(out_dir, "decoder.onnx")
    torch.onnx.export(
        enc, (sample_ids,), enc_path,
        input_names=["phoneme_ids"],
        output_names=["h", "durations", "sigmas", "prior_logits"],
        dynamic_axes={"phoneme_ids": {1: "S"}, "h": {1: "S"}, "durations": {1: "S"}, "sigmas": {1: "S"}, "prior_logits": {1: "S"}},
        opset_version=17, dynamo=False,
    )
    torch.onnx.export(
        dec, (torch.zeros((1, T, model_cfg["d_model"])),), dec_path,
        input_names=["h_frame"],
        output_names=["ctrl_delta"],
        dynamic_axes={"h_frame": {1: "T"}, "ctrl_delta": {1: "T"}},
        opset_version=17, dynamo=False,
    )

    # Export learned physical vocal-tract parameters right into meta.json!
    r_g = float((0.55 + 0.40 * torch.sigmoid(model.tract.r_glottis_logit)).item())
    r_l = float((-(0.65 + 0.30 * torch.sigmoid(model.tract.r_lips_logit))).item())
    phases = [round(float(x), 6) for x in model.tract.harmonic_phase_offset.detach().tolist()]

    meta = {
        "version": "v6",
        "checkpoint_step": int(ckpt.get("step", 0)),
        "val_cer_j": float(ckpt.get("val_cer_j", -1.0)),
        "val_cer_g": float(ckpt.get("val_cer_g", -1.0)),
        "val_cer_avg": float(ckpt.get("val_cer_avg", -1.0)),
        "val_spec": float(ckpt.get("val_spec", -1.0)),
        "param_names": list(PARAM_NAMES_V6),
        "num_params": len(PARAM_NAMES_V6),
        "phonemes": list(PHONEMES),
        "tract_cfg": ckpt["tract_cfg"],
        "model_cfg": model_cfg,
        "learned_physics": {
            "r_glottis": round(r_g, 6),
            "r_lips": round(r_l, 6),
            "harmonic_phase_offset": phases,
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Verify ONNXRuntime dynamic shapes across 3 different lengths!
    import onnxruntime as ort
    se = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])
    for text in [
        "Д+а",
        "Ма+ма мы+ла ра+му и улыб+алась!",
        "Съ+ешь же ещ+ё +этих м+ягких франц+узских б+улок, да в+ыпей ч+аю!",
    ]:
        t_ids = torch.tensor([text_to_ids(text)], dtype=torch.long)
        with torch.no_grad():
            th, td, ts, tpl = enc(t_ids)
            _, _, _, ta = model.predict_controls(t_ids)
            thf = torch.bmm(ta, th)
            tdel = dec(thf)
        oh, od, osig, opl = se.run(None, {"phoneme_ids": t_ids.numpy()})
        odel = sd.run(None, {"h_frame": thf.numpy()})[0]
        hd = float(np.abs(oh - th.numpy()).max())
        dd = float(np.abs(od - td.numpy()).max())
        dcd = float(np.abs(odel - tdel.numpy()).max())
        print(f"ORT v6 OK S={t_ids.shape[1]:2d} T={thf.shape[1]:3d} | h={hd:.2e} dur={dd:.2e} dec={dcd:.2e}")
        assert hd < 1e-4 and dd < 1e-4 and dcd < 1e-4

    # Try dynamic uint8 quantization to see tiny mobile size option too
    for p in (enc_path, dec_path, os.path.join(out_dir, "meta.json")):
        print(f"Wrote {p}: {os.path.getsize(p)/1e6:.2f} MB")
    print(f"Learned physics: r_glottis={r_g:.4f}, r_lips={r_l:.4f}, phases={len(phases)}")


if __name__ == "__main__":
    main()
