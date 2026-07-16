from __future__ import absolute_import, division, print_function

import os
import time
import torch

import networks


# ==========================================================
# 1. 配置：和 GuideDepth 逻辑保持一致
# ==========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOAD_WEIGHTS_FOLDER = r"./HR_Depth_CS_K_MS_640x192"

INPUT_SIZE = (192, 640)   # (H, W)，强制和 GuideDepth 一致

USE_HR_DEPTH = True       # True: HR-Depth(ResNet18), False: Lite-HR-Depth(MobileNet)

BATCH_SIZE = 1
WARMUP_ITERS = 50
TEST_ITERS = 300

USE_FP16 = False
USE_CUDNN_BENCHMARK = True


# ==========================================================
# 2. 参数统计
# ==========================================================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# ==========================================================
# 3. 完整模型封装
# ==========================================================
class HRDepthFullModel(torch.nn.Module):
    def __init__(self, encoder, depth_decoder):
        super().__init__()
        self.encoder = encoder
        self.depth_decoder = depth_decoder

    def forward(self, x):
        features = self.encoder(x)
        outputs = self.depth_decoder(features)

        if ("disparity", "Scale0") in outputs:
            return outputs[("disparity", "Scale0")]
        elif ("disp", 0) in outputs:
            return outputs[("disp", 0)]
        else:
            for v in outputs.values():
                if torch.is_tensor(v):
                    return v
            raise KeyError("No valid tensor output found.")


# ==========================================================
# 4. 加载模型
# ==========================================================
def load_model():
    encoder_path = os.path.join(LOAD_WEIGHTS_FOLDER, "encoder.pth")
    decoder_path = os.path.join(LOAD_WEIGHTS_FOLDER, "depth.pth")

    if not os.path.isfile(encoder_path):
        raise FileNotFoundError(f"encoder.pth not found: {encoder_path}")
    if not os.path.isfile(decoder_path):
        raise FileNotFoundError(f"depth.pth not found: {decoder_path}")

    print(f"Loading HR-Depth checkpoint from: {LOAD_WEIGHTS_FOLDER}")

    encoder_dict = torch.load(encoder_path, map_location="cpu")

    if USE_HR_DEPTH:
        encoder = networks.ResnetEncoder(18, False)
        depth_decoder = networks.HRDepthDecoder(
            encoder.num_ch_enc,
            mobile_encoder=False
        )
        model_name = "HR-Depth (ResNet18)"
    else:
        encoder = networks.MobileEncoder(pretrained=None)
        depth_decoder = networks.HRDepthDecoder(
            encoder.num_ch_enc,
            mobile_encoder=True
        )
        model_name = "Lite-HR-Depth (MobileNet)"

    # 加载 encoder
    model_dict = encoder.state_dict()
    encoder.load_state_dict(
        {k: v for k, v in encoder_dict.items() if k in model_dict},
        strict=False
    )

    # 加载 decoder
    decoder_state = torch.load(decoder_path, map_location="cpu")
    depth_decoder.load_state_dict(decoder_state, strict=False)

    model = HRDepthFullModel(encoder, depth_decoder)
    model = model.to(DEVICE).eval()

    return model, model_name


# ==========================================================
# 5. 单次前向
# ==========================================================
@torch.no_grad()
def forward_once(model, x):
    return model(x)


# ==========================================================
# 6. FPS / Latency 测试
# ==========================================================
@torch.no_grad()
def benchmark_model(model):
    H, W = INPUT_SIZE

    x = torch.randn(BATCH_SIZE, 3, H, W, device=DEVICE)

    if USE_FP16 and DEVICE.type == "cuda":
        x = x.half()
        model = model.half()

    # 检查输入输出尺寸
    with torch.no_grad():
        y = model(x)

    print(f"Input shape : {tuple(x.shape)}")
    if torch.is_tensor(y):
        print(f"Output shape: {tuple(y.shape)}")
    else:
        print(f"Output type : {type(y)}")

    # Warmup
    print(f"Warmup iterations: {WARMUP_ITERS}")
    for _ in range(WARMUP_ITERS):
        _ = forward_once(model, x)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    # Timing
    print(f"Test iterations  : {TEST_ITERS}")

    start = time.perf_counter()

    for _ in range(TEST_ITERS):
        _ = forward_once(model, x)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()

    total_time = end - start
    avg_time = total_time / TEST_ITERS
    latency_ms = avg_time * 1000.0
    fps = BATCH_SIZE / avg_time
    throughput = (BATCH_SIZE * TEST_ITERS) / total_time

    return {
        "total_time_s": total_time,
        "avg_time_s": avg_time,
        "latency_ms": latency_ms,
        "fps": fps,
        "throughput": throughput,
    }


# ==========================================================
# 7. 主程序
# ==========================================================
def main():
    print("==================================================")
    print("HR-Depth FPS / Latency Benchmark")
    print("==================================================")
    print(f"DEVICE              : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")
    print(f"LOAD_WEIGHTS_FOLDER : {LOAD_WEIGHTS_FOLDER}")
    print(f"INPUT_SIZE          : {INPUT_SIZE}")
    print(f"BATCH_SIZE          : {BATCH_SIZE}")
    print(f"WARMUP_ITERS        : {WARMUP_ITERS}")
    print(f"TEST_ITERS          : {TEST_ITERS}")
    print(f"USE_FP16            : {USE_FP16}")
    print(f"USE_CUDNN_BENCHMARK : {USE_CUDNN_BENCHMARK}")

    if DEVICE.type == "cuda" and USE_CUDNN_BENCHMARK:
        torch.backends.cudnn.benchmark = True

    print("\nLoading model...")
    model, model_name = load_model()

    total_params, trainable_params = count_parameters(model)

    print(f"\nModel               : {model_name}")
    print(f"Total Params        : {total_params:,}")
    print(f"Trainable Params    : {trainable_params:,}")

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    results = benchmark_model(model)

    peak_mem_mb = None
    if DEVICE.type == "cuda":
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
    print("2. 输入尺寸固定为 1×3×192×640，与 GuideDepth 测速逻辑一致。")
    print("3. Latency 与 FPS 强依赖硬件平台、CUDA、cuDNN 和 batch size。")
    print("4. 若用于论文，请注明 GPU 型号、输入尺寸、batch size 和是否使用 FP16。")


if __name__ == "__main__":
    main()