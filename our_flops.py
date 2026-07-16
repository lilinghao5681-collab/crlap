import torch
from thop import profile, clever_format

# ==========================================================
# 1. 导入你的模型（按你现在的路径）
# ==========================================================
from fastCDE_pro8_pro_kitti import FastCDENetV12_Large

# ==========================================================
# 2. 配置
# ==========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ⚠️ 一定要和论文一致（很重要）
INPUT_SIZE = (192, 640)   # (H, W)

# 权重（可选，不加载也能算 FLOPs）
CKPT_PATH = r"./best_kitti_depth.pth"


# ==========================================================
# 3. 加载模型
# ==========================================================
def load_model():
    model = FastCDENetV12_Large(pretrained=False)

    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        model.load_state_dict(ckpt, strict=True)
        print("✔ Loaded weights")
    except:
        print("⚠ 未加载权重（不影响 FLOPs 计算）")

    model = model.to(DEVICE)
    model.eval()
    return model


# ==========================================================
# 4. 参数统计（更准确）
# ==========================================================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


# ==========================================================
# 5. FLOPs 计算
# ==========================================================
def compute_flops_and_params():
    print("\n========== Model Complexity ==========")

    model = load_model()

    # 参数量（精确）
    total_params, trainable_params = count_parameters(model)

    # 构造输入
    H, W = INPUT_SIZE
    dummy_input = torch.randn(1, 3, H, W).to(DEVICE)

    # FLOPs
    with torch.no_grad():
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)

    flops_str, params_str = clever_format([flops, params], "%.3f")

    print(f"Input size           : 1 x 3 x {H} x {W}")
    print(f"Params (THOP)        : {params_str}")
    print(f"FLOPs                : {flops_str}")
    print(f"Total Params (exact) : {total_params:,}")
    print(f"Trainable Params     : {trainable_params:,}")

    print("\n[Important]")
    print("- FLOPs depends on input resolution!")
    print("- Change INPUT_SIZE → FLOPs 会变化")

    print("=====================================\n")


# ==========================================================
# 6. 主函数
# ==========================================================
if __name__ == "__main__":
    compute_flops_and_params()