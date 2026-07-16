#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import matplotlib.pyplot as plt


class KITTIDepthDataset(Dataset):
    """
    KITTI Depth Dataset（按你当前真实路径组织）

    目录结构：
        rgb_root/
          ├── 2011_09_26_drive_0001_sync/
          │     └── image_02/
          │           └── data/
          │                 ├── 0000000000.png
          │                 ├── 0000000001.png
          │                 └── ...
          └── 2011_09_26_drive_0017_sync/
                └── image_02/
                      └── data/
                            ├── 0000000000.png
                            └── ...

        depth_root/
          ├── 2011_09_26_drive_0001_sync/
          │     └── proj_depth/
          │           └── groundtruth/
          │                 └── image_02/
          │                       ├── 0000000005.png
          │                       └── ...
          └── 2011_09_26_drive_0017_sync/
                └── proj_depth/
                      └── groundtruth/
                            └── image_02/
                                  ├── 0000000005.png
                                  └── ...

    配对规则：
      - 按“同文件名”配对
      - 例如 depth/0000000005.png 对应 rgb/0000000005.png
      - 虽然 RGB 从 0000000000 开始，但只要找到同名文件即可
    """

    def __init__(self,
                 rgb_root,
                 depth_root,
                 drive_names=None,
                 image_size=(192, 640),
                 augment=False,
                 max_depth=80.0):
        super().__init__()

        assert isinstance(image_size, (tuple, list)) and len(image_size) == 2, \
            "image_size 必须是 (H, W)"

        self.rgb_root = rgb_root
        self.depth_root = depth_root
        self.image_size = image_size
        self.augment = augment
        self.max_depth = max_depth

        if drive_names is None:
            drive_names = [
                "2011_09_26_drive_0001_sync",
                "2011_09_26_drive_0017_sync",
            ]
        self.drive_names = drive_names

        self.samples = []
        self._build_pairs()

        assert len(self.samples) > 0, "❌ 没有找到任何 KITTI RGB-Depth 配对样本"

        # print(f"📦 Loaded KITTI Depth: {len(self.samples)} samples")
        # print(f"📐 Target size: {self.image_size[0]} × {self.image_size[1]}")
        # print(f"🛣 Drives: {', '.join(self.drive_names)}")

    def _build_pairs(self):
        for drive in self.drive_names:
            rgb_dir = os.path.join(
                self.rgb_root, drive, "image_02", "data"
            )
            depth_dir = os.path.join(
                self.depth_root, drive, "proj_depth", "groundtruth", "image_02"
            )

            if not os.path.isdir(rgb_dir):
                print(f"⚠ RGB目录不存在，跳过: {rgb_dir}")
                continue

            if not os.path.isdir(depth_dir):
                print(f"⚠ Depth目录不存在，跳过: {depth_dir}")
                continue

            rgb_files = set([
                f for f in os.listdir(rgb_dir)
                if f.lower().endswith(".png")
            ])
            depth_files = sorted([
                f for f in os.listdir(depth_dir)
                if f.lower().endswith(".png")
            ])

            pair_count = 0
            for depth_name in depth_files:
                if depth_name in rgb_files:
                    rgb_path = os.path.join(rgb_dir, depth_name)
                    depth_path = os.path.join(depth_dir, depth_name)

                    self.samples.append({
                        "drive": drive,
                        "rgb_path": rgb_path,
                        "depth_path": depth_path,
                        "name": depth_name
                    })
                    pair_count += 1

            # print(f"✅ {drive}: paired {pair_count} samples")

    def __len__(self):
        return len(self.samples)

    # ==========================================================
    # RGB 加载
    # ==========================================================
    def _load_image(self, path):
        img = Image.open(path).convert("RGB")

        H, W = self.image_size
        img = img.resize((W, H), Image.BILINEAR)

        img = np.asarray(img, dtype=np.float32) / 255.0
        img = img.transpose(2, 0, 1)  # HWC -> CHW

        return img

    # ==========================================================
    # Depth 加载（KITTI: uint16 PNG -> meter）
    # ==========================================================
    def _load_depth(self, path):
        d = Image.open(path)
        d = np.asarray(d, dtype=np.float32)

        # KITTI groundtruth: uint16 / 256.0 -> meter
        if d.max() > 255:
            d = d / 256.0
        else:
            d = d.astype(np.float32)

        d = np.clip(d, 0.0, self.max_depth)
        mask = d > 0.0

        H, W = self.image_size

        d_img = Image.fromarray(d)
        d_img = d_img.resize((W, H), Image.NEAREST)
        d = np.asarray(d_img, dtype=np.float32)

        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((W, H), Image.NEAREST)
        mask = np.asarray(mask_img, dtype=np.uint8) > 0

        d = np.expand_dims(d, axis=0)        # [1, H, W]
        mask = np.expand_dims(mask, axis=0)  # [1, H, W]

        return d, mask

    # ==========================================================
    # 数据增强
    # ==========================================================
    def _augment(self, img, depth, mask):
        if random.random() < 0.5:
            img = img[:, :, ::-1].copy()
            depth = depth[:, :, ::-1].copy()
            mask = mask[:, :, ::-1].copy()

        if random.random() < 0.5:
            scale = random.uniform(0.9, 1.1)
            img = np.clip(img * scale, 0.0, 1.0)

        return img, depth, mask

    # ==========================================================
    # 主接口
    # ==========================================================
    def __getitem__(self, idx):
        sample = self.samples[idx]

        img = self._load_image(sample["rgb_path"])
        depth, mask = self._load_depth(sample["depth_path"])

        if self.augment:
            img, depth, mask = self._augment(img, depth, mask)

        img = torch.from_numpy(img.copy()).float()
        depth = torch.from_numpy(depth.copy()).float()
        mask = torch.from_numpy(mask.copy()).bool()

        return img, depth, mask


# ==========================================================
# 样本检查
# ==========================================================
def check_sample(dataset, idx=0):
    img, depth, mask = dataset[idx]

    print("RGB shape   :", img.shape)
    print("DEPTH shape :", depth.shape)
    print("MASK shape  :", mask.shape)

    valid = depth[mask]
    if valid.numel() > 0:
        print("DEPTH valid min/max:", valid.min().item(), valid.max().item())
        print("VALID ratio:", mask.float().mean().item())
    else:
        print("⚠ 当前样本没有有效深度")

    return img, depth, mask


# ==========================================================
# 可视化
# ==========================================================
def visualize_sample(dataset, idx=0):
    img, depth, mask = dataset[idx]

    img_np = img.permute(1, 2, 0).numpy()
    depth_np = depth[0].numpy()
    mask_np = mask[0].numpy()

    depth_show = depth_np.copy()
    depth_show[~mask_np] = 0.0
    valid_depth = depth_np[mask_np]

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.title("RGB")
    plt.imshow(img_np)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Depth")
    plt.imshow(depth_show, cmap="plasma")
    plt.colorbar()
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Valid Mask")
    plt.imshow(mask_np, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Depth Histogram")
    if valid_depth.size > 0:
        plt.hist(valid_depth.flatten(), bins=60)
    plt.xlabel("Depth (m)")
    plt.ylabel("Count")

    plt.tight_layout()
    plt.show()

    return img, depth, mask


if __name__ == "__main__":
    dataset = KITTIDepthDataset(
        rgb_root=r"C:\Users\lilinghao\Desktop\littlePage\KITTI_rgb\train",
        depth_root=r"C:\Users\lilinghao\Desktop\littlePage\KITTI\train",
        drive_names=[
            "2011_09_26_drive_0001_sync",
            "2011_09_26_drive_0017_sync",
        ],
        image_size=(192, 640),
        augment=True,
        max_depth=80.0
    )

    check_sample(dataset, idx=0)
    visualize_sample(dataset, idx=0)