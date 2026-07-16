from __future__ import absolute_import, division, print_function

import os
import torch
from thop import profile, clever_format

import networks


# =========================================================
# 1. 配置：按你的实际路径修改
# =========================================================
LOAD_WEIGHTS_FOLDER = r"./HR_Depth_CS_K_MS_640x192"

# True: HR-Depth(ResNet18)
# False: Lite-HR-Depth(MobileNet)
USE_HR_DEPTH = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 2. 参数统计
# =========================================================
def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================================================
# 3. 打包成完整模型（关键）
# =========================================================
class HRDepthFullModel(torch.nn.Module):
    def __init__(self, encoder, depth_decoder):
        super().__init__()
        self.encoder = encoder
        self.depth_decoder = depth_decoder

    def forward(self, x):
        features = self.encoder(x)
        outputs = self.depth_decoder(features)

        # 只返回一个 tensor，方便 thop 统计
        if ("disparity", "Scale0") in outputs:
            return outputs[("disparity", "Scale0")]
        elif ("disp", 0) in outputs:
            return outputs[("disp", 0)]
        else:
            # 如果键名不一样，取第一个 tensor
            for v in outputs.values():
                if torch.is_tensor(v):
                    return v
            raise KeyError("Depth decoder output 中未找到可用于 FLOPs 统计的 tensor。")


# =========================================================
# 4. 加载模型
# =========================================================
def build_model():
    if not os.path.isdir(LOAD_WEIGHTS_FOLDER):
        raise FileNotFoundError(f"Weight folder not found: {LOAD_WEIGHTS_FOLDER}")

    encoder_path = os.path.join(LOAD_WEIGHTS_FOLDER, "encoder.pth")
    decoder_path = os.path.join(LOAD_WEIGHTS_FOLDER, "depth.pth")

    if not os.path.isfile(encoder_path):
        raise FileNotFoundError(f"encoder.pth not found: {encoder_path}")
    if not os.path.isfile(decoder_path):
        raise FileNotFoundError(f"depth.pth not found: {decoder_path}")

    print(f"-> Loading weights from {LOAD_WEIGHTS_FOLDER}")

    encoder_dict = torch.load(encoder_path, map_location="cpu")
    input_height = int(encoder_dict["height"])
    input_width = int(encoder_dict["width"])

    # -----------------------------
    # 构建模型
    # -----------------------------
    if USE_HR_DEPTH:
        encoder = networks.ResnetEncoder(18, False)
        depth_decoder = networks.HRDepthDecoder(encoder.num_ch_enc, mobile_encoder=False)
        model_name = "HR-Depth (ResNet18)"
    else:
        encoder = networks.MobileEncoder(pretrained=None)
        depth_decoder = networks.HRDepthDecoder(encoder.num_ch_enc, mobile_encoder=True)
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

    encoder.to(DEVICE).eval()
    depth_decoder.to(DEVICE).eval()

    full_model = HRDepthFullModel(encoder, depth_decoder).to(DEVICE).eval()

    return full_model, model_name, input_height, input_width


# =========================================================
# 5. FLOPs + Params 统计
# =========================================================
def compute_flops_and_params():
    print("==================================================")
    print("Compute HR-Depth / Lite-HR-Depth FLOPs + Params")
    print("==================================================")
    print(f"Device: {DEVICE}")

    model, model_name, input_height, input_width = build_model()

    total_params = count_params(model)
    trainable_params = count_trainable_params(model)

    print(f"-> Model      : {model_name}")
    print(f"-> Input size : 1 x 3 x {input_height} x {input_width}")

    dummy_input = torch.randn(1, 3, input_height, input_width).to(DEVICE)

    with torch.no_grad():
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)

    flops_str, params_str = clever_format([flops, params], "%.3f")

    print("\n================ Results ================")
    print(f"Params (THOP)        : {params_str}")
    print(f"FLOPs                : {flops_str}")
    print(f"Total Params (exact) : {total_params:,}")
    print(f"Trainable Params     : {trainable_params:,}")
    print("=========================================\n")

    print("[Note]")
    print("1. 当前 FLOPs 结果只对应 checkpoint 中记录的输入尺寸。")
    print("2. 输入分辨率变化后，FLOPs 会变化。")
    print("3. FLOPs 是理论计算量，与 GPU 型号无关；FPS 才与 GPU 强相关。")


# =========================================================
# 6. 主程序
# =========================================================
if __name__ == "__main__":
    compute_flops_and_params()