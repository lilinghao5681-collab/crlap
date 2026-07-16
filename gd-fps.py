#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import torch

from model.GuideDepth import GuideDepth


# ==========================================================
# 1. 配置
# ==========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CKPT_PATH = r"./KITTI_Half_GuideDepth.pth"

# 一定和论文里保持一致
INPUT_SIZE = (192, 640)   # (H, W)

# 速度测试配置
BATCH_SIZE = 1
WARMUP_ITERS = 50
TEST_ITERS = 300

# 是否使用半精度测速（仅 CUDA 下有效）
USE_FP16 = False

# 是否启用 cudnn benchmark
USE_CUDNN_BENCHMARK = True


# ==========================================================
# 2. 参数统计
# ==========================================================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# ==========================================================
# 3. 权重加载
# ==========================================================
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


# ==========================================================
# 4. 加载模型
# ==========================================================
def load_model():
    model = GuideDepth()

    if os.path.exists(CKPT_PATH):
        try:
            load_checkpoint(model, CKPT_PATH, DEVICE)
            print("✔ Loaded weights")
        except Exception as e:
            print(f"⚠ 权重加载失败: {e}")
            print("⚠ 将仅基于模型结构测速（通常仍可运行）")
    else:
        print(f"⚠ 权重不存在: {CKPT_PATH}")
        print("⚠ 将仅基于模型结构测速（通常仍可运行）")

    model = model.to(DEVICE)
    model.eval()
    return model


# ==========================================================
# 5. 单次前向
# ==========================================================
@torch.no_grad()
def forward_once(model, x):
    """
    只做模型前向，不做后处理
    """
    pred = model(x)
    return pred


# ==========================================================
# 6. FPS / Latency 测试
# ==========================================================
@torch.no_grad()
def benchmark_model(model):
    H, W = INPUT_SIZE

    # dummy input
    x = torch.randn(BATCH_SIZE, 3, H, W, device=DEVICE)

    if USE_FP16 and DEVICE == "cuda":
        x = x.half()
        model = model.half()

    # -------------------------
    # Warmup
    # -------------------------
    print(f"Warmup iterations: {WARMUP_ITERS}")
    for _ in range(WARMUP_ITERS):
        _ = forward_once(model, x)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    # -------------------------
    # 正式计时
    # -------------------------
    print(f"Test iterations  : {TEST_ITERS}")

    start = time.perf_counter()

    for _ in range(TEST_ITERS):
        _ = forward_once(model, x)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()

    total_time = end - start
    avg_time_per_iter = total_time / TEST_ITERS
    latency_ms = avg_time_per_iter * 1000.0
    fps = BATCH_SIZE / avg_time_per_iter
    throughput = (BATCH_SIZE * TEST_ITERS) / total_time

    return {
        "total_time_s": total_time,
        "avg_time_s": avg_time_per_iter,
        "latency_ms": latency_ms,
        "fps": fps,
        "throughput": throughput,
    }


# ==========================================================
# 7. 主程序
# ==========================================================
def main():
    print("==================================================")
    print("GuideDepth FPS / Latency Benchmark")
    print("==================================================")
    print(f"DEVICE              : {DEVICE}")
    print(f"CKPT_PATH           : {CKPT_PATH}")
    print(f"INPUT_SIZE          : {INPUT_SIZE}")
    print(f"BATCH_SIZE          : {BATCH_SIZE}")
    print(f"WARMUP_ITERS        : {WARMUP_ITERS}")
    print(f"TEST_ITERS          : {TEST_ITERS}")
    print(f"USE_FP16            : {USE_FP16}")
    print(f"USE_CUDNN_BENCHMARK : {USE_CUDNN_BENCHMARK}")

    if DEVICE == "cuda" and USE_CUDNN_BENCHMARK:
        torch.backends.cudnn.benchmark = True

    print("\nLoading model...")
    model = load_model()

    total_params, trainable_params = count_parameters(model)
    print(f"Total Params        : {total_params:,}")
    print(f"Trainable Params    : {trainable_params:,}")

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    results = benchmark_model(model)

    peak_mem_mb = None
    if DEVICE == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    print("\n================ Results ================")
    print(f"Total time (s)      : {results['total_time_s']:.6f}")
    print(f"Avg time / iter (s) : {results['avg_time_s']:.6f}")
    print(f"Latency (ms/img)    : {results['latency_ms']:.3f}")
    print(f"FPS                 : {results['fps']:.3f}")
    print(f"Throughput (img/s)  : {results['throughput']:.3f}")
    if peak_mem_mb is not None:
        print(f"Peak GPU Memory (MB): {peak_mem_mb:.2f}")
    print("=========================================\n")

    print("[Note]")
    print("1. 该结果仅统计模型前向，不包含读图、resize、保存和可视化时间。")
    print("2. Latency 与 FPS 强依赖硬件平台、CUDA、cuDNN 和 batch size。")
    print("3. 如果用于论文，请注明 GPU 型号、输入尺寸、batch size 和是否使用 FP16。")
    print("4. 若想进一步加速，可尝试将 USE_FP16 改为 True。")


# ==========================================================
# 8. 入口
# ==========================================================
if __name__ == "__main__":
    main()