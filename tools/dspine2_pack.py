#!/usr/bin/env python3
"""Pack tencent/Qwen4-35B-A3B-DSpine2-b8 (safetensors + config.json) into the engine's DSP2 runtime pack.

    python3 tools/dspine2_pack.py model.safetensors config.json out.pack

Format (little endian):
  "DSP2" (4B), u32 version (1), u32 index_len, a text index padded with spaces so the data
  starts on a 4096-byte multiple, then 256-byte-aligned tensor payloads.
  Index lines:
    cfg <key> <value>
    t <name> <dtype> <rows> <cols> <offset> <bytes>
    end
  dtypes:
    q8_0 : GGUF Q8_0 blocks (34B / 32 vals), [rows, cols] with cols % 512 == 0 and rows % 16 == 0
    bf16 : raw uint16 BF16 [rows, cols] (small-K linear projections where cols < 512)
    f32  : float32 vectors / small tables
    i32  : int32 tables
    u8   : uint8 boolean masks
"""
import json
import struct
import sys

import numpy as np


class SafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(
            self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,)
        )

    def get_f32(self, name):
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"{name}: unsupported float dtype {dtype}")

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError(f"{name}: expected BF16, found {dtype}")
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()

    def get_i32(self, name):
        dtype, shape, data = self.raw(name)
        if dtype == "I32":
            return np.frombuffer(data, dtype=np.int32).reshape(shape).copy()
        if dtype == "I64":
            return np.frombuffer(data, dtype=np.int64).reshape(shape).astype(np.int32).copy()
        raise ValueError(f"{name}: unsupported int dtype {dtype}")

    def get_u8(self, name):
        dtype, shape, data = self.raw(name)
        if dtype in ("BOOL", "U8"):
            return np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
        raise ValueError(f"{name}: unsupported bool/u8 dtype {dtype}")


def f32_to_bf16_bits(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def quant_q8_0(w):
    w = np.ascontiguousarray(w, dtype=np.float32)
    assert w.ndim == 2
    rows, cols = w.shape
    assert cols % 512 == 0, f"q8_0 cols={cols} not multiple of 512"
    assert rows % 16 == 0, f"q8_0 rows={rows} not multiple of 16"
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0.0, 1.0 / np.where(d == 0.0, 1.0, d), 0.0)
    q = np.clip(np.rint(b * inv[..., None]), -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """GGUF Q4_0 blocks (18B / 32 vals): fp16 scale d + 16B packed nibbles (lo = 0..15, hi = 16..31), q = round(w/d) + 8 in [0..15]."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    assert w.ndim == 2
    rows, cols = w.shape
    assert cols % 512 == 0, f"q4_0 cols={cols} not multiple of 512"
    assert rows % 16 == 0, f"q4_0 rows={rows} not multiple of 16"
    b = w.reshape(rows, cols // 32, 32)
    # Match ggml Q4_0: scale by signed max-abs element (d = amax / -8) so largest magnitude hits -8 cleanly
    idx = np.argmax(np.abs(b), axis=-1, keepdims=True)
    maxv = np.take_along_axis(b, idx, axis=-1)[..., 0]
    d = maxv / -8.0
    inv = np.where(d != 0.0, 1.0 / np.where(d == 0.0, 1.0, d), 0.0)
    q = np.clip(np.trunc(b * inv[..., None] + 8.5), 0, 15).astype(np.uint8)
    packed = q[..., :16] | (q[..., 16:] << 4)
    out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = packed
    return out.tobytes()


def _use_q4(name, quant_mode):
    """Decide whether a matrix tensor uses q4_0 under the requested quantization mode.
    Note: tensors fused into a single gemm({...}) call must share the same dtype."""
    if quant_mode == "q8_0":
        return False
    if quant_mode == "q4_all":
        return not name.startswith(("ctx.inject.", "si.up."))
    # Big bandwidth-bound body matrices (~470 MB in Q8_0 -> ~250 MB in Q4_0), keeping Tail (Infinity-Cache resident)
    # and small/sensitive projections (k_proj/v_proj/aconv/mconv/o_adapt/gdn_ab/qsp/aux/ctx_inject) in Q8_0.
    # Layer 0 fuses {q_proj, k_proj, v_proj}, so l.0.q_proj stays Q8_0 unless q4_body quantizes l.0.{k,v}_proj too.
    if quant_mode == "q4_mix":
        if name in ("ctx.proj", "si.down", "mtp.eh", "aux.down"):
            return True
        if name.startswith("l."):
            parts = name.split(".")
            li, suf = int(parts[1]), parts[2]
            if suf in ("mlp_gate", "mlp_up", "mlp_down", "o_proj", "gdn_q_proj", "gdn_z_proj", "gdn_kv_proj", "gdn_out_proj"):
                return True
            if suf == "q_proj" and li >= 1:
                return True
            if suf in ("q_proj", "k_proj", "v_proj") and li == 0:
                return True
        return False
    if quant_mode == "q4_mix2":
        if name in ("ctx.proj", "si.down", "mtp.eh", "aux.down", "tail.gate_proj", "tail.up_proj"):
            return True
        if name.startswith("ctx.inject."):
            return True
        if name.startswith("l."):
            parts = name.split(".")
            li, suf = int(parts[1]), parts[2]
            if suf in ("mlp_gate", "mlp_up", "mlp_down", "o_proj", "gdn_q_proj", "gdn_z_proj", "gdn_kv_proj", "gdn_out_proj"):
                return True
            if suf == "q_proj" and li >= 1:
                return True
            if suf in ("q_proj", "k_proj", "v_proj") and li == 0:
                return True
        return False
    if quant_mode == "q4_body":
        # Everything except tail.* and tiny gating/router/norm projections
        if name.startswith("tail."):
            return False
        if name.endswith((".gdn_ab_proj", ".cg_h_down", ".o_adapt_down", ".router", ".aconv_proj", ".mconv_proj")):
            return False
        if name.startswith(("ctx.inject.", "si.up.")):
            return False
        return True
    raise ValueError(f"unknown quant mode: {quant_mode}")


def pack(st_path, cfg_path, out_path, say=print, quant_mode="q8_0"):
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dspine2_config"]
    f = SafeTensors(st_path)

    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def add_q8(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if _use_q4(name, quant_mode):
            add(name, "q4_0", arr.shape, quant_q4_0(arr))
        else:
            add(name, "q8_0", arr.shape, quant_q8_0(arr))

    def add_bf16(name, arr_u16):
        arr_u16 = np.ascontiguousarray(arr_u16, dtype=np.uint16)
        add(name, "bf16", arr_u16.shape, arr_u16.tobytes())

    def add_f32(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        add(name, "f32", arr.shape, arr.tobytes())

    def add_i32(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.int32)
        add(name, "i32", arr.shape, arr.tobytes())

    def add_u8(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        add(name, "u8", arr.shape, arr.tobytes())

    L = int(cfg["num_hidden_layers"])
    assert L == 5, f"expected 5 layers, got {L}"
    H = int(cfg["hidden_size"])
    assert H == 2048

    # 1. Entry & 5-Layer Target Context Conditioning
    aux_norms = np.stack([f.get_f32(f"aux_fusion.norms.{i}.weight") for i in range(5)], axis=0)
    add_f32("aux.norms", aux_norms)                                  # [5, 2048]
    add_q8("aux.down", f.get_f32("aux_fusion.down.weight"))          # [512, 10240]
    add_q8("aux.up", f.get_f32("aux_fusion.up.weight"))              # [2048, 512]

    add_f32("mtp.enorm", f.get_f32("mtp_slot0.enorm.weight"))
    add_f32("mtp.hnorm", f.get_f32("mtp_slot0.hnorm.weight"))
    # Keep mtp.eh un-gated in Q8_0 (folding tiny ~0.01 gate causes 100% FP16 scale subnormals); apply mtp.gate in F32.
    add_q8("mtp.eh", f.get_f32("mtp_slot0.eh_proj.weight"))          # [2048, 4096]
    add_f32("mtp.gate", f.get_f32("mtp_slot0.gate"))                 # [2048]

    add_f32("si.enorm", f.get_f32("slot_init.enorm.weight"))
    add_f32("si.hnorm", f.get_f32("slot_init.hnorm.weight"))
    add_q8("si.down", f.get_f32("slot_init.down.weight"))            # [3072, 4096]
    si_up = f.get_f32("slot_init.up")                                # [6, 512, 2048]
    for s in range(6):
        add_q8(f"si.up.{s}", si_up[s].T)                             # [2048, 512]
    add_f32("si.slot_embed", f.get_f32("slot_init.slot_embed"))      # [6, 2048]

    add_q8("ctx.proj", f.get_f32("context_proj.weight"))             # [2048, 12288]
    add_f32("ctx.norm", f.get_f32("context_norm.weight"))            # [2048]
    lfw = f.get_f32("layer_fusion_weights")                          # [5, 6]
    lfw_e = np.exp(lfw - lfw.max(axis=-1, keepdims=True))
    probs_5x6 = lfw_e / lfw_e.sum(axis=-1, keepdims=True)
    add_f32("ctx.fusion_probs", probs_5x6)                           # [5, 6]
    ctx_gates = np.stack([f.get_f32(f"layers.{li}.ctx_inject_gate") for li in range(L)], axis=0)
    add_f32("ctx.gates", ctx_gates)                                  # [5, 2048]
    for li in range(L):
        # Keep ctx.inject un-gated in Q8_0 to avoid FP16 scale subnormals; apply ctx.gates[li] in F32.
        add_q8(f"ctx.inject.{li}", f.get_f32(f"layers.{li}.ctx_inject_proj.weight"))  # [2048, 2048]

    # 2. Five Decoder Layers
    gdn_modes = dc["gdn_modes"]
    for li in range(L):
        p = f"layers.{li}"
        q = f"l.{li}"
        add_f32(f"{q}.in_ln", f.get_f32(f"{p}.input_layernorm.weight"))
        add_f32(f"{q}.post_ln", f.get_f32(f"{p}.post_attention_layernorm.weight"))
        add_f32(f"{q}.aconv_base", f.get_f32(f"{p}.attn_conv.base_kernel").reshape(4, H))
        add_q8(f"{q}.aconv_proj", f.get_f32(f"{p}.attn_conv.kernel_projection.weight"))
        add_f32(f"{q}.mconv_base", f.get_f32(f"{p}.mlp_conv.base_kernel").reshape(4, H))
        add_q8(f"{q}.mconv_proj", f.get_f32(f"{p}.mlp_conv.kernel_projection.weight"))

        # QSA Reader
        add_q8(f"{q}.q_proj", f.get_f32(f"{p}.qsa_reader.q_proj.weight"))
        add_q8(f"{q}.k_proj", f.get_f32(f"{p}.qsa_reader.k_proj.weight"))
        add_q8(f"{q}.v_proj", f.get_f32(f"{p}.qsa_reader.v_proj.weight"))
        add_q8(f"{q}.o_proj", f.get_f32(f"{p}.qsa_reader.o_proj.weight"))
        add_f32(f"{q}.q_norm_1p", 1.0 + f.get_f32(f"{p}.qsa_reader.q_norm.weight"))
        add_f32(f"{q}.k_norm_1p", 1.0 + f.get_f32(f"{p}.qsa_reader.k_norm.weight"))
        add_f32(f"{q}.q_scale_1p", 1.0 + f.get_f32(f"{p}.qsa_reader.q_scale"))
        add_f32(f"{q}.sink_logits", f.get_f32(f"{p}.qsa_reader.sink_logits"))
        add_q8(f"{q}.o_adapt_down", f.get_f32(f"{p}.qsa_reader.o_adapt_down.weight"))
        add_bf16(f"{q}.o_adapt_up", f.get_bf16_bits(f"{p}.qsa_reader.o_adapt_up.weight"))

        # MLP
        add_q8(f"{q}.mlp_gate", f.get_f32(f"{p}.mlp.gate_proj.weight"))
        add_q8(f"{q}.mlp_up", f.get_f32(f"{p}.mlp.up_proj.weight"))
        add_q8(f"{q}.mlp_down", f.get_f32(f"{p}.mlp.down_proj.weight"))

        # CLSM GDN Reader
        gm = gdn_modes[li]
        if gm in ("readonly", "inblock_wy"):
            gp = f"{p}.gdn_reader"
            cp = f"{p}.clsm_gate"
            add_q8(f"{q}.gdn_q_proj", f.get_f32(f"{gp}.q_proj.weight"))
            add_q8(f"{q}.gdn_z_proj", f.get_f32(f"{gp}.in_proj_z.weight"))
            add_q8(f"{q}.gdn_out_proj", f.get_f32(f"{gp}.out_proj.weight"))
            add_f32(f"{q}.gdn_norm", f.get_f32(f"{gp}.norm.weight"))
            if gm == "readonly":
                add_f32(f"{q}.gdn_conv", f.get_f32(f"{gp}.conv_q_weight"))   # [2048, 4]
            else:
                add_q8(f"{q}.gdn_kv_proj", f.get_f32(f"{gp}.kv_proj.weight"))  # [6144, 2048]
                w_ab = np.concatenate([f.get_f32(f"{gp}.in_proj_a.weight"),
                                       f.get_f32(f"{gp}.in_proj_b.weight")], axis=0)
                add_q8(f"{q}.gdn_ab_proj", w_ab)                               # [64, 2048]
                conv_qkv = np.concatenate([f.get_f32(f"{gp}.conv_q_weight"),
                                           f.get_f32(f"{gp}.conv_kv_weight")], axis=0)
                add_f32(f"{q}.gdn_conv", conv_qkv)                             # [8192, 4]
                add_f32(f"{q}.gdn_a_log", f.get_f32(f"{gp}.A_log"))
                add_f32(f"{q}.gdn_dt_bias", f.get_f32(f"{gp}.dt_bias"))
            add_f32(f"{q}.cg_base_scale", f.get_f32(f"{cp}.base_scale"))
            add_q8(f"{q}.cg_h_down", f.get_f32(f"{cp}.h_down.weight"))         # [128, 2048]
            add_f32(f"{q}.cg_s_down_w", f.get_f32(f"{cp}.s_down.weight"))      # [128, 32]
            add_f32(f"{q}.cg_s_down_b", f.get_f32(f"{cp}.s_down.bias"))        # [128]
            add_bf16(f"{q}.cg_gate_up", f.get_bf16_bits(f"{cp}.gate_up.weight"))  # [2048, 128]

    # 3. QSP-Bridge (4 hops)
    add_i32("qsp.core_ids", f.get_i32("bridge.core_ids"))                      # [8192]
    add_i32("qsp.cluster_token_ids", f.get_i32("bridge.cluster_token_ids"))    # [1024, 256]
    add_u8("qsp.cluster_is_novel", f.get_u8("bridge.cluster_is_novel"))        # [1024, 256]

    w_en_shared = np.concatenate([
        f.get_f32("bridge.pfx_k.weight"),
        f.get_f32("bridge.pfx_v.weight"),
        f.get_f32("bridge.adj_v.weight"),
        f.get_f32("bridge.gate_e.weight"),
    ], axis=0)
    add_q8("qsp.w_en_shared", w_en_shared)                                     # [2048, 2048]
    w_hn_shared = np.concatenate([
        f.get_f32("bridge.pfx_q.weight"),
        f.get_f32("bridge.gate_q.weight"),
    ], axis=0)
    add_q8("qsp.w_hn_shared", w_hn_shared)                                     # [1024, 2048]

    raw_inv_temp = f.get_f32("bridge.raw_inv_temp")
    betas = 0.5 + 11.5 / (1.0 + np.exp(-raw_inv_temp))
    write_scales = f.get_f32("bridge.write_scales")
    steer_scales = f.get_f32("bridge.steer_scales")
    read_res_scales = f.get_f32("bridge.read_res_scales")
    say(f"  qsp betas={np.round(betas, 4)} write_scales={np.round(write_scales, 4)} "
        f"steer_scales={np.round(steer_scales, 4)} read_res_scales={np.round(read_res_scales, 4)}")
    add_f32("qsp.betas", betas)
    add_f32("qsp.write_scales", write_scales)
    add_f32("qsp.steer_scales", steer_scales)
    gate_biases = f.get_f32("bridge.gate_biases")                              # [4, 512]
    rec_biases = f.get_f32("bridge.rec_gate_biases")                           # [3, 512]
    add_f32("qsp.gate_biases", gate_biases)
    add_f32("qsp.rec_biases", rec_biases)

    for hop in range(L - 1):
        qh = f"qsp.{hop}"
        add_f32(f"{qh}.read_norm", f.get_f32(f"bridge.read_norms.{hop}.weight"))
        add_f32(f"{qh}.emb_norm", f.get_f32(f"bridge.emb_norms.{hop}.weight"))
        add_f32(f"{qh}.state_norm", f.get_f32(f"bridge.state_norms.{hop}.weight"))
        w_rgd = np.concatenate([f.get_f32(f"bridge.read_gate.{hop}.weight"),
                                f.get_f32(f"bridge.read_down.{hop}.weight")], axis=0)
        add_q8(f"{qh}.read_gd", w_rgd)                                         # [768, 2048]
        # Pre-scale read_up in BF16 (exact match with qwen4_dspine2.py:789-793)
        read_up_scaled = f.get_f32(f"bridge.read_up.{hop}.weight") * float(read_res_scales[hop])
        add_bf16(f"{qh}.read_up", f32_to_bf16_bits(read_up_scaled))            # [2048, 384]
        add_q8(f"{qh}.router", f.get_f32(f"bridge.cluster_routers.{hop}.weight"))
        add_q8(f"{qh}.steer_e", f.get_f32(f"bridge.steer_e_projs.{hop}.weight"))
        add_q8(f"{qh}.ctx_mod", f.get_f32(f"bridge.ctx_mods.{hop}.weight"))
        add_q8(f"{qh}.write_proj", f.get_f32(f"bridge.write_projs.{hop}.weight"))
        add_q8(f"{qh}.steer_out", f.get_f32(f"bridge.steer_out_projs.{hop}.weight"))

    # 4. Final Norm & Causal Tail Corrector
    add_f32("norm.weight", f.get_f32("norm.weight"))
    add_f32("tail.innov_norm", f.get_f32("bridge.innov_norm.weight"))
    add_f32("tail.spine_norm", f.get_f32("bridge.spine_norm.weight"))
    add_q8("tail.innov_down", f.get_f32("bridge.innov_down.weight"))           # [384, 2560]
    add_bf16("tail.innov_up", f.get_bf16_bits("bridge.innov_up.weight"))       # [2048, 384]

    add_f32("tail.h_norm", f.get_f32("tail_corrector.h_norm.weight"))
    add_f32("tail.embed_norm", f.get_f32("tail_corrector.embed_norm.weight"))
    add_f32("tail.lm_norm", f.get_f32("tail_corrector.lm_norm.weight"))
    add_f32("tail.pfx_norm", f.get_f32("tail_corrector.pfx_norm.weight"))
    add_q8("tail.gate_proj", f.get_f32("tail_corrector.gate_proj.weight"))     # [2048, 6144]
    add_q8("tail.up_proj", f.get_f32("tail_corrector.up_proj.weight"))         # [2048, 6144]
    add_q8("tail.down_proj", f.get_f32("tail_corrector.down_proj.weight"))     # [2048, 2048]
    add_q8("tail.pfx_q", f.get_f32("tail_corrector.pfx_q.weight"))             # [2048, 2048]
    add_q8("tail.pfx_k", f.get_f32("tail_corrector.pfx_k.weight"))             # [2048, 2048]
    add_q8("tail.pfx_v", f.get_f32("tail_corrector.pfx_v.weight"))             # [2048, 2048]
    add_q8("tail.pfx_o", f.get_f32("tail_corrector.pfx_o.weight"))             # [2048, 2048]

    meta = {
        "hidden": H,
        "layers": L,
        "heads": int(dc["qsa_num_heads"]),
        "kv_heads": int(dc["qsa_num_kv_heads"]),
        "head_dim": int(dc["qsa_head_dim"]),
        "rotary_dim": int(dc["qsa_rotary_dim"]),
        "inter": int(cfg["intermediate_size"]),
        "rope_theta": float(cfg["rope_theta"]),
        "eps": float(cfg["rms_norm_eps"]),
        "block": int(dc["block_size"]),
        "proposals": int(dc["num_proposals"]),
        "conv_group": int(dc["conv_group_size"]),
        "taps": ",".join(str(x) for x in dc["target_layer_ids"]),
        "qsa_layers": ",".join(str(x) for x in dc["qsa_target_layers"]),
        "gdn_layers": ",".join(str(-1 if x is None else x) for x in dc["gdn_layer_map"]),
        "gdn_modes": ",".join(str(x) for x in dc["gdn_modes"]),
        "qsp_core_k": int(dc["qsp_core_k"]),
        "qsp_clusters": int(dc["qsp_num_clusters"]),
        "qsp_cluster_cap": int(dc["qsp_cluster_cap"]),
        "qsp_top_clusters": int(dc["qsp_top_clusters"]),
        "qsp_rank": int(dc["qsp_translator_rank"]),
        "qsp_spine_dim": int(dc["qsp_spine_dim"]),
        "qsp_heads": int(dc["qsp_num_heads"]),
        "tail_inter": int(dc["tail_intermediate_size"]),
        "tail_heads": int(dc["tail_num_heads"]),
        "k_sel": int(dc["k_sel"]),
        "w_loc": int(dc["w_loc"]),
        "pass1_topk": int(dc["pass1_topk_cand"]),
        "vocab": int(cfg["vocab_size"]),
        "source": "tencent/Qwen4-35B-A3B-DSpine2-b8",
    }

    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]

    lines = [f"cfg {k} {str(v).replace(' ', '_')}" for k, v in meta.items()]
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        rows = int(np.prod(sh[:-1]))
        cols = int(sh[-1])
        lines.append(f"t {t['name']} {t['dtype']} {rows} {cols} {t['offset']} {t['bytes']}")
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode("utf-8")
    js += b" " * ((-(len(js) + 12)) % 4096)

    with open(out_path, "wb") as o:
        o.write(b"DSP2" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)

    by_dtype = {}
    for t in tensors:
        by_dtype[t["dtype"]] = by_dtype.get(t["dtype"], 0) + t["bytes"]
    summary = ", ".join(f"{k}={v/1048576:.1f} MiB" for k, v in sorted(by_dtype.items()))
    say(f"wrote {out_path}: {len(tensors)} tensors, {(base + off)/1048576:.1f} MiB ({summary})")
    return base + off


def main():
    args = sys.argv[1:]
    quant_mode = "q8_0"
    if "--quant" in args:
        i = args.index("--quant")
        quant_mode = args[i + 1]
        del args[i : i + 2]
    if len(args) < 3:
        sys.exit(__doc__)
    pack(args[0], args[1], args[2], quant_mode=quant_mode)


if __name__ == "__main__":
    main()
