#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
from thop import profile, clever_format

from model.GuideDepth import GuideDepth


# =========================================================
# 1. 配置
# =========================================================
CKPT_PATH = r"./KITTI_Half_GuideDepth.pth"

# GuideDepth 在 KITTI 上常见输入尺寸
INPUT_H = 192
INPUT_W = 640

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# 2. 参数统计
# =========================================================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# =========================================================
# 3. 权重加载
# =========================================================
def load_checkpoint(model, ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    new_state_dict = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        new_state_dict[nk] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    print("Checkpoint loaded.")
    print(f"Missing keys   : {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")

    if len(missing) > 0:
        print("First missing keys:")
        for k in missing[:20]:
            print("  ", k)
        if len(missing) > 20:
            print("  ...")

    if len(unexpected) > 0:
        print("First unexpected keys:")
        for k in unexpected[:20]:
            print("  ", k)
        if len(unexpected) > 20:
            print("  ...")
    print()


# =========================================================
# 4. 计算 FLOPs + Params
# =========================================================
def compute_flops_and_params():
    print("==================================================")
    print("Compute GuideDepth FLOPs + Params")
    print("==================================================")
    print(f"Device     : {DEVICE}")
    print(f"Input size : 1 x 3 x {INPUT_H} x {INPUT_W}")
    print()

    # 1) 建模
    model = GuideDepth().to(DEVICE)
    model.eval()

    # 2) 加载权重（其实算 FLOPs 不一定必须加载，但建议保持和实际模型一致）
    if os.path.exists(CKPT_PATH):
        load_checkpoint(model, CKPT_PATH, DEVICE)
    else:
        print(f"[Warning] 权重不存在，将仅基于模型结构计算: {CKPT_PATH}\n")

    # 3) 精确参数量
    total_params, trainable_params = count_parameters(model)

    # 4) 构造 dummy input
    dummy_input = torch.randn(1, 3, INPUT_H, INPUT_W).to(DEVICE)

    # 5) 计算 FLOPs
    with torch.no_grad():
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)

    flops_str, params_str = clever_format([flops, params], "%.3f")

    print("================ Results ================")
    print(f"Params (THOP)        : {params_str}")
    print(f"FLOPs                : {flops_str}")
    print(f"Total Params (exact) : {total_params:,}")
    print(f"Trainable Params     : {trainable_params:,}")
    print("=========================================")
    print()
    print("[Note]")
    print("1. FLOPs 与输入分辨率强相关，当前结果只对应 192x640。")
    print("2. 更换输入尺寸后，FLOPs 会变化。")
    print("3. FLOPs 是理论计算量，与 GPU 型号无关；FPS 才与 GPU 强相关。")


# =========================================================
# 5. 主程序
# =========================================================
if __name__ == "__main__":
    compute_flops_and_params()