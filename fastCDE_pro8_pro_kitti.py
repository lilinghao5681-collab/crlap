#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import timm

from torch.utils.data import DataLoader, random_split, Subset
from dataset_kitti_640 import KITTIDepthDataset


# ==========================================================
# 随机种子
# ==========================================================
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ==========================================================
# 通道配置
# ==========================================================
CHANNEL_WIDENING = {
    'target_chs': [32, 48, 80, 160],
    'base_ch': 72
}
C1, C2, C3, C4 = CHANNEL_WIDENING['target_chs']
BASE = CHANNEL_WIDENING['base_ch']


# ==========================================================
# 基础工具
# ==========================================================
class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        x_perm = x.permute(0, 2, 3, 1)
        x_norm = self.ln(x_perm)
        return x_norm.permute(0, 3, 1, 2)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ==========================================================
# FA Module
# ==========================================================
class FAModule(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.ln = LayerNorm2d(channels)
        self.local_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.global_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        a = x
        a_ln = self.ln(a)
        local_feat = self.local_conv(a_ln)
        g = F.adaptive_avg_pool2d(a_ln, 1)
        global_feat = self.global_conv(g)
        global_feat = F.interpolate(global_feat, size=a.shape[-2:], mode="nearest")
        fused = local_feat * global_feat
        fused = self.dropout(fused)
        return a + fused


# ==========================================================
# Triple Cross Attention
# ==========================================================
class TripleCrossAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.mid_dim = int(dim * 1.5)

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, self.mid_dim * 3)
        self.proj = nn.Linear(self.mid_dim, dim)

        self.alpha_w = nn.Parameter(torch.ones(1) * 0.7)
        self.alpha_c = nn.Parameter(torch.ones(1) * 0.7)
        self.alpha_r = nn.Parameter(torch.ones(1) * 0.7)

        self.pos = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        x = x + self.pos(x)

        x_flat = x.flatten(2).transpose(1, 2)
        x_flat = self.norm(x_flat)

        q, k, v = self.qkv(x_flat).chunk(3, dim=-1)
        head_dim = self.mid_dim // self.heads

        q = q.reshape(B, -1, self.heads, head_dim).transpose(1, 2)
        k = k.reshape(B, -1, self.heads, head_dim).transpose(1, 2)
        v = v.reshape(B, -1, self.heads, head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)

        attn_w = attn.softmax(dim=-1)
        attn_c = (attn.mean(-1, keepdim=True)).softmax(dim=-2)
        attn_r = (attn.mean(-2, keepdim=True)).softmax(dim=-1)

        out_w = (attn_w @ v).transpose(1, 2).reshape(B, -1, self.mid_dim)
        out_c = (attn_c @ v.mean(-2, keepdim=True)).transpose(1, 2).reshape(B, -1, self.mid_dim)
        out_r = (attn_r @ v).transpose(1, 2).reshape(B, -1, self.mid_dim)

        out = self.alpha_w * out_w + self.alpha_c * out_c + self.alpha_r * out_r
        out = self.proj(out)

        out_2d = out.transpose(1, 2).reshape(B, C, H, W)
        out_2d = out_2d + self.ffn(out_2d)

        return x + out_2d


# ==========================================================
# SFR Module
# ==========================================================
class SFRModule(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        self.channels = channels
        self.groups = max(1, min(groups, channels // 8))

        self.gn = nn.GroupNorm(self.groups, channels)

        self.conv_ca = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.conv_h = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.proj_g = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.proj_theta = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.proj_phi = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.proj_out = nn.Conv2d(channels // 2, channels, 1, bias=False)

        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1, bias=False),
            nn.Sigmoid()
        )

        self.local = nn.Conv2d(channels, channels, kernel_size=3, padding=1,
                               groups=channels, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape

        y = self.gn(x)
        y_local = self.local(y)
        y = y + y_local

        se_w = self.se(y)
        y = y * se_w

        y_h = F.adaptive_avg_pool2d(y, (h, 1))
        y_w = F.adaptive_avg_pool2d(y, (1, w))
        y_w_perm = y_w.permute(0, 1, 3, 2)

        y_cat = self.conv_ca(torch.cat([y_h, y_w_perm], dim=2))
        y_h2, y_w2 = torch.split(y_cat, [h, w], dim=2)
        attn_h = self.sigmoid(self.conv_h(y_h2))
        attn_w = self.sigmoid(self.conv_w(y_w2.permute(0, 1, 3, 2)))

        out_ca = y * attn_h * attn_w

        g = self.proj_g(y)
        theta = self.proj_theta(y)
        phi = self.proj_phi(y)

        g_flat = g.view(b, -1, h * w)
        theta_flat = theta.view(b, -1, h * w).transpose(1, 2)
        phi_flat = phi.view(b, -1, h * w)

        attn = self.softmax(torch.bmm(theta_flat, phi_flat))
        out_nonlocal = torch.bmm(g_flat, attn.transpose(1, 2)).view(b, -1, h, w)
        out_nonlocal = self.proj_out(out_nonlocal)

        return x + out_ca + out_nonlocal


# ==========================================================
# DCM Block
# ==========================================================
class DCMBlock(nn.Module):
    def __init__(self, c_high, c_low, out_ch):
        super().__init__()
        self.align_high = nn.Conv2d(c_high, out_ch, 1)
        self.align_low = nn.Conv2d(c_low, out_ch, 1)

        self.gate = nn.Sequential(
            nn.Conv2d(out_ch, out_ch // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 4, out_ch, 1),
            nn.Sigmoid(),
        )

        self.context = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.local_refine = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch)

    def forward(self, fh, fl):
        fh = F.interpolate(fh, size=fl.shape[-2:], mode="bilinear", align_corners=False)
        fh = self.align_high(fh)
        fl = self.align_low(fl)

        gate = 1 + 0.5 * self.gate(fl)
        fusion = self.context(fh * gate + fl)
        fusion = fusion + self.local_refine(fusion)
        return fusion


# ==========================================================
# Learned Upsample
# ==========================================================
class LearnedUpsample(nn.Module):
    def __init__(self, feat_ch, base_ch):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(1 + feat_ch, base_ch, 3, padding=1, bias=True),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, base_ch // 2, 3, padding=1, bias=True),
            nn.GroupNorm(4, base_ch // 2),
            nn.GELU(),
            nn.Conv2d(base_ch // 2, 1, 3, padding=1, bias=True),
        )

    def forward(self, depth_up, feat):
        if feat.shape[-2:] != depth_up.shape[-2:]:
            feat = F.interpolate(feat, size=depth_up.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([depth_up, feat], dim=1)
        delta = self.refine(x)
        return depth_up + delta


# ==========================================================
# Encoder
# ==========================================================
class FCNet_V8_Large(nn.Module):
    def __init__(self, backbone_name="mobilenetv3_large_100", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained,
            features_only=True, out_indices=(1, 2, 3, 4)
        )
        self.target_chs = CHANNEL_WIDENING['target_chs']
        raw_chs = self.backbone.feature_info.channels()

        self.proj_convs = nn.ModuleList([
            nn.Conv2d(raw_chs[i], self.target_chs[i], kernel_size=1, bias=False)
            for i in range(4)
        ])
        self.fa = nn.ModuleList([FAModule(ch) for ch in self.target_chs])
        self.out_channels = self.target_chs

    def forward(self, x):
        feats_raw = self.backbone(x)
        feats = []
        for i in range(4):
            f = self.proj_convs[i](feats_raw[i])
            f = self.fa[i](f)
            feats.append(f)
        return feats


# ==========================================================
# Decoder
# ==========================================================
class GlobalGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 8, c, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class LapDCMNet_V8_Large(nn.Module):
    def __init__(self, enc_channels):
        super().__init__()
        c1, c2, c3, c4 = enc_channels
        base = BASE

        self.tca_bottleneck = TripleCrossAttention(c4)
        self.global_gate = GlobalGate(c4)
        self.conv_bottleneck = nn.Conv2d(c4, base * 4, 1)

        self.d5_conv = ConvBlock(base * 4, base * 4)
        self.d5_out = nn.Conv2d(base * 4, 1, 3, padding=1)

        self.sfr3 = SFRModule(c3)
        self.sfr2 = SFRModule(c2)
        self.sfr1 = SFRModule(c1)

        self.l4_dcm = DCMBlock(c_high=1, c_low=c3, out_ch=base * 2)
        self.l4_out = nn.Conv2d(base * 2, 1, 3, padding=1)

        self.l3_dcm = DCMBlock(c_high=1, c_low=c2, out_ch=base)
        self.l3_out = nn.Conv2d(base, 1, 3, padding=1)

        self.l2_dcm = DCMBlock(c_high=1, c_low=c1, out_ch=base // 2)
        self.l2_out = nn.Conv2d(base // 2, 1, 3, padding=1)

        self.learned_up = LearnedUpsample(
            feat_ch=base // 2,
            base_ch=base
        )

        self.final_refine = nn.Sequential(
            nn.Conv2d(1, base // 2, 3, padding=1, bias=False),
            nn.GroupNorm(4, base // 2),
            nn.GELU(),
            nn.Conv2d(base // 2, 1, 3, padding=1, bias=True)
        )

        self.out_sigma = nn.Conv2d(1, 1, 3, padding=1)

        self.tanh = nn.Tanh()

    def _scale_residual(self, L):
        mean = L.mean(dim=[2, 3], keepdim=True)
        return 0.1 * mean * self.tanh(L)

    def forward(self, feats):
        f1, f2, f3, f4 = feats

        f4 = self.tca_bottleneck(f4)
        f4 = self.global_gate(f4)

        f4 = self.conv_bottleneck(f4)
        h5 = self.d5_conv(f4)
        d5 = self.d5_out(h5)

        d5_up = F.interpolate(d5, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        f3 = self.sfr3(f3)
        h4 = self.l4_dcm(d5_up, f3)
        L4 = self._scale_residual(self.l4_out(h4))
        d4 = d5_up + L4

        d4_up = F.interpolate(d4, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f2 = self.sfr2(f2)
        h3 = self.l3_dcm(d4_up, f2)
        L3 = self._scale_residual(self.l3_out(h3))
        d3 = d4_up + L3

        d3_up = F.interpolate(d3, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f1 = self.sfr1(f1)
        h2 = self.l2_dcm(d3_up, f1)
        L2 = self._scale_residual(self.l2_out(h2))
        d2 = d3_up + L2

        d2_up = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        d1_mid = self.learned_up(d2_up, h2)

        d1 = F.interpolate(d1_mid, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = d1 + self.final_refine(d1)

        sigma = F.softplus(self.out_sigma(d1)) + 1e-6

        return d1, [d1, d2, d3, d4, d5], sigma


# ==========================================================
# Refine
# ==========================================================
class RefineBlockGuide(nn.Module):
    def __init__(self, alpha_init=0.5):
        super().__init__()

        self.edge = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.guide = nn.Sequential(
            nn.Conv2d(16, 1, 1, bias=False),
            nn.Sigmoid()
        )

        self.depth_embed = nn.Conv2d(1, 16, 1, bias=False)

        self.delta_raw = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )

        self.delta_sharp = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )

        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def forward(self, depth, rgb, sigma):
        if depth.shape[-2:] != rgb.shape[-2:]:
            rgb = F.interpolate(rgb, size=depth.shape[-2:], mode="bilinear", align_corners=False)
        if sigma.shape[-2:] != depth.shape[-2:]:
            sigma = F.interpolate(sigma, size=depth.shape[-2:], mode="bilinear", align_corners=False)

        e = self.edge(rgb)
        edge_strength = e.mean(dim=1, keepdim=True)
        guide = self.guide(e)

        confidence = torch.sigmoid(2.0 * edge_strength - 1.5 * sigma)

        if self.training and not hasattr(self, "_printed"):
            with torch.no_grad():
                conf_mean = confidence.mean().item()
                guide_mean = guide.mean().item()
            print(f"[Refine] confidence mean = {conf_mean:.3f} | guide mean = {guide_mean:.3f}")
            self._printed = True

        dx = torch.abs(depth[:, :, :, 1:] - depth[:, :, :, :-1])
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = torch.abs(depth[:, :, 1:, :] - depth[:, :, :-1, :])
        dy = F.pad(dy, (0, 0, 0, 1))
        grad_d = dx + dy

        agreement = torch.sigmoid(2.0 * grad_d)
        confidence = confidence * agreement

        g = guide * confidence

        d = self.depth_embed(depth)
        x = torch.cat([d, e], dim=1)

        delta_raw = self.delta_raw(x)
        delta_sharp = self.delta_sharp(x)
        delta_sharp = torch.tanh(1.5 * delta_sharp)

        if delta_raw.shape[-2:] != g.shape[-2:]:
            delta_raw = F.interpolate(delta_raw, size=g.shape[-2:], mode="bilinear", align_corners=False)
        if delta_sharp.shape[-2:] != g.shape[-2:]:
            delta_sharp = F.interpolate(delta_sharp, size=g.shape[-2:], mode="bilinear", align_corners=False)

        delta = g * delta_sharp + (1.0 - g) * delta_raw
        return depth + self.alpha * delta


class FastCDENetV12_Large(nn.Module):
    def __init__(self, backbone_name="mobilenetv3_large_100", pretrained=True):
        super().__init__()
        self.encoder = FCNet_V8_Large(backbone_name=backbone_name, pretrained=pretrained)
        self.decoder = LapDCMNet_V8_Large(self.encoder.out_channels)
        self.refine = RefineBlockGuide(alpha_init=0.5)

    def forward(self, x):
        feats = self.encoder(x)
        d1, multi_raw, sigma = self.decoder(feats)
        d_final = self.refine(d1, x, sigma)
        multi_raw[0] = d_final
        return d_final, sigma, multi_raw


# ==========================================================
# Masked Loss Utils
# ==========================================================
def masked_mean(x, mask, eps=1e-6):
    mask = mask.float()
    denom = mask.sum().clamp(min=eps)
    return (x * mask).sum() / denom


def masked_l1(pred, target, mask):
    return masked_mean(torch.abs(pred - target), mask)


def gradient_map(x):
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    dy = F.pad(dy, (0, 0, 0, 1))
    dx = F.pad(dx, (0, 1, 0, 0))
    return dx, dy


def gradient_loss(pred, target, mask):
    dx_p, dy_p = gradient_map(pred)
    dx_t, dy_t = gradient_map(target)

    mask_x = mask[:, :, :, :-1] & mask[:, :, :, 1:]
    mask_y = mask[:, :, :-1, :] & mask[:, :, 1:, :]

    mask_x = F.pad(mask_x.float(), (0, 1, 0, 0)) > 0
    mask_y = F.pad(mask_y.float(), (0, 0, 0, 1)) > 0

    loss_x = masked_mean(torch.abs(dx_p - dx_t), mask_x)
    loss_y = masked_mean(torch.abs(dy_p - dy_t), mask_y)
    return loss_x + loss_y


def edge_loss(pred, target, mask):
    kx = torch.tensor(
        [[[-1, 0, 1],
          [-2, 0, 2],
          [-1, 0, 1]]],
        device=pred.device,
        dtype=torch.float32
    ).unsqueeze(0)
    ky = torch.tensor(
        [[[-1, -2, -1],
          [0, 0, 0],
          [1, 2, 1]]],
        device=pred.device,
        dtype=torch.float32
    ).unsqueeze(0)

    gx_p = F.conv2d(pred, kx, padding=1)
    gy_p = F.conv2d(pred, ky, padding=1)
    gx_t = F.conv2d(target, kx, padding=1)
    gy_t = F.conv2d(target, ky, padding=1)

    gdiff = torch.abs(gx_p - gx_t) + torch.abs(gy_p - gy_t)
    return masked_mean(gdiff, mask)


def scale_invariant_loss(pred, target, mask, variance_focus=0.85):
    pred = torch.clamp(pred, 1e-3)
    target = torch.clamp(target, 1e-3)

    valid = mask.bool()
    if valid.sum() == 0:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    diff = torch.log(pred[valid]) - torch.log(target[valid])
    n = diff.numel()

    if n == 0:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    loss = (diff ** 2).sum() / n - variance_focus * (diff.sum() ** 2) / (n ** 2)
    return torch.clamp(loss, min=0.0)


def uncertainty_loss(pred, sigma, target, mask):
    sigma = torch.clamp(sigma, 1e-3, 10.0)
    pred = torch.clamp(pred, 1e-3)
    target = torch.clamp(target, 1e-3)

    diff = torch.abs(pred - target)
    loss = diff / sigma + torch.abs(torch.log(sigma))
    loss = torch.clamp(loss, 0.0, 50.0)
    return masked_mean(loss, mask)


def multi_scale_loss(multi, target, mask):
    if multi is None or len(multi) == 0:
        return torch.tensor(0.0, device=target.device, dtype=target.dtype)

    losses = []
    for m in multi:
        t = F.interpolate(target, size=m.shape[-2:], mode="bilinear", align_corners=False)
        mk = F.interpolate(mask.float(), size=m.shape[-2:], mode="nearest") > 0.5
        losses.append(masked_l1(m, t, mk))

    return sum(losses) / len(losses)


def stable_innovative_loss(pred, sigma, target, mask, multi):
    H, W = target.shape[-2:]
    pred = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
    sigma = F.interpolate(sigma, size=(H, W), mode="bilinear", align_corners=False)

    L_grad = gradient_loss(pred, target, mask) * 0.001
    L_edge = edge_loss(pred, target, mask) * 0.002
    L_multi = multi_scale_loss(multi, target, mask) * 0.05
    L_route1 = L_grad + L_edge + L_multi

    eps = 1e-3
    inv_pred = 1.0 / torch.clamp(pred, eps)
    inv_gt = 1.0 / torch.clamp(target, eps)

    L_silog_inv = scale_invariant_loss(inv_pred, inv_gt, mask, variance_focus=0.85)
    L_uncert = uncertainty_loss(pred, sigma, target, mask)

    L_route2 = 0.4 * L_silog_inv + 0.6 * L_uncert
    return L_route1 + L_route2


# ==========================================================
# KITTI crop
# ==========================================================
def make_kitti_crop_mask(mask, crop_type="garg"):
    """
    mask: [B, 1, H, W] bool tensor
    crop_type: "garg", "eigen", or None
    """
    if crop_type is None:
        return mask

    B, _, H, W = mask.shape
    crop_mask = torch.zeros_like(mask, dtype=torch.bool)

    if crop_type.lower() == "garg":
        y1, y2 = int(0.40810811 * H), int(0.99189189 * H)
        x1, x2 = int(0.03594771 * W), int(0.96405229 * W)
    elif crop_type.lower() == "eigen":
        y1, y2 = int(0.3324324 * H), int(0.91351351 * H)
        x1, x2 = int(0.0359477 * W), int(0.96405229 * W)
    else:
        raise ValueError(f"Unsupported crop_type: {crop_type}")

    crop_mask[:, :, y1:y2, x1:x2] = True
    return mask & crop_mask


# ==========================================================
# 评价指标
# ==========================================================
@torch.no_grad()
def compute_depth_metrics(pred, target, mask, eps=1e-6, crop_type="garg"):
    eval_mask = make_kitti_crop_mask(mask.bool(), crop_type=crop_type)

    pred = pred[eval_mask]
    target = target[eval_mask]

    if pred.numel() == 0:
        return {
            "abs_rel": 0.0,
            "rmse": 0.0,
            "a1": 0.0
        }

    pred = torch.clamp(pred, min=eps)
    target = torch.clamp(target, min=eps)

    abs_rel = torch.mean(torch.abs(pred - target) / target).item()
    rmse = torch.sqrt(torch.mean((pred - target) ** 2)).item()

    ratio = torch.max(pred / target, target / pred)
    a1 = torch.mean((ratio < 1.25).float()).item()

    return {
        "abs_rel": abs_rel,
        "rmse": rmse,
        "a1": a1
    }


# ==========================================================
# 工具函数
# ==========================================================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def inspect_sample(dataset, idx=0):
    img, depth, mask = dataset[idx]
    print("RGB shape   :", img.shape)
    print("DEPTH shape :", depth.shape)
    print("MASK shape  :", mask.shape)

    valid = depth[mask]
    if valid.numel() > 0:
        print("DEPTH valid min/max:", valid.min().item(), valid.max().item())
        print("VALID ratio:", mask.float().mean().item())
    else:
        print("当前样本没有有效深度")


# ==========================================================
# 验证
# ==========================================================
@torch.no_grad()
def validate(model, loader, device, crop_type="garg"):
    model.eval()

    loss_sum = 0.0
    count = 0

    abs_rel_sum = 0.0
    rmse_sum = 0.0
    a1_sum = 0.0

    for rgb, depth, mask in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            pred, sigma, multi = model(rgb)
            loss = stable_innovative_loss(pred, sigma, depth, mask, multi)

        pred = F.interpolate(pred, size=depth.shape[-2:], mode="bilinear", align_corners=False)

        metrics = compute_depth_metrics(pred, depth, mask, crop_type=crop_type)

        bs = rgb.size(0)
        loss_sum += loss.item() * bs
        abs_rel_sum += metrics["abs_rel"] * bs
        rmse_sum += metrics["rmse"] * bs
        a1_sum += metrics["a1"] * bs
        count += bs

    return {
        "loss": loss_sum / max(count, 1),
        "abs_rel": abs_rel_sum / max(count, 1),
        "rmse": rmse_sum / max(count, 1),
        "a1": a1_sum / max(count, 1),
    }


# ==========================================================
# 主训练函数
# ==========================================================
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ===================== 路径配置 =====================
    RGB_ROOT = r"D:/littlePage/KITTI_rgb/train"
    DEPTH_ROOT = r"D:/littlePage/KITTI/train"

    # 自动读取所有 drive
    DRIVE_NAMES = sorted([
        d for d in os.listdir(RGB_ROOT)
        if os.path.isdir(os.path.join(RGB_ROOT, d)) and "drive" in d
    ])

    IMAGE_SIZE = (192, 640)
    MAX_DEPTH = 80.0

    BATCH_SIZE = 8
    NUM_WORKERS = 4
    EPOCHS = 35
    LR = 5e-5
    WEIGHT_DECAY = 1e-4
    CLIP_GRAD = 5.0
    VAL_RATIO = 0.1

    EVAL_CROP = "garg"   # 可选: "garg", "eigen", None

    SAVE_DIR = "checkpoints_kitti"
    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"Detected drives: {len(DRIVE_NAMES)}")

    # ===================== 数据集 =====================
    # 这里分开实例化 train / val，避免 random_split 后共享 augment 状态
    full_dataset_for_split = KITTIDepthDataset(
        rgb_root=RGB_ROOT,
        depth_root=DEPTH_ROOT,
        drive_names=DRIVE_NAMES,
        image_size=IMAGE_SIZE,
        augment=True,
        max_depth=MAX_DEPTH
    )

    inspect_sample(full_dataset_for_split, idx=0)

    val_size = max(1, int(len(full_dataset_for_split) * VAL_RATIO))
    train_size = len(full_dataset_for_split) - val_size

    train_subset_tmp, val_subset_tmp = random_split(
        full_dataset_for_split,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_indices = train_subset_tmp.indices
    val_indices = val_subset_tmp.indices

    train_base_dataset = KITTIDepthDataset(
        rgb_root=RGB_ROOT,
        depth_root=DEPTH_ROOT,
        drive_names=DRIVE_NAMES,
        image_size=IMAGE_SIZE,
        augment=True,
        max_depth=MAX_DEPTH
    )

    val_base_dataset = KITTIDepthDataset(
        rgb_root=RGB_ROOT,
        depth_root=DEPTH_ROOT,
        drive_names=DRIVE_NAMES,
        image_size=IMAGE_SIZE,
        augment=False,
        max_depth=MAX_DEPTH
    )

    train_dataset = Subset(train_base_dataset, train_indices)
    val_dataset = Subset(val_base_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(NUM_WORKERS > 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(NUM_WORKERS > 0)
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples  : {len(val_dataset)}")

    # ===================== 模型 =====================
    model = FastCDENetV12_Large(pretrained=True).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Model Total Params: {total_params / 1e6:.3f} M")
    print(f"Trainable Params : {trainable_params / 1e6:.3f} M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )

    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")

    # ===================== 训练 =====================
    for epoch in range(EPOCHS):
        model.train()
        model.refine._printed = False

        running_loss = 0.0
        total_batches = len(train_loader)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}] --------------------------------")

        for batch_idx, (rgb, depth, mask) in enumerate(train_loader):
            rgb = rgb.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                pred, sigma, multi = model(rgb)
                loss = stable_innovative_loss(pred, sigma, depth, mask, multi)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                avg_loss = running_loss / (batch_idx + 1)
                lr_now = optimizer.param_groups[0]['lr']
                print(
                    f"  Batch {batch_idx + 1:4d}/{total_batches} | "
                    f"Loss: {loss.item():.5f} | "
                    f"Avg: {avg_loss:.5f} | "
                    f"LR: {lr_now:.2e}"
                )

        scheduler.step()
        train_loss = running_loss / max(total_batches, 1)

        val_metrics = validate(model, val_loader, device, crop_type=EVAL_CROP)

        print(
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_metrics['loss']:.5f} | "
            f"AbsRel: {val_metrics['abs_rel']:.5f} | "
            f"RMSE: {val_metrics['rmse']:.5f} | "
            f"A1: {val_metrics['a1']:.5f}"
        )

        # 保存 last
        last_path = os.path.join(SAVE_DIR, "last_kitti_depth.pth")
        torch.save(model.state_dict(), last_path)

        # 保存 best
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_path = os.path.join(SAVE_DIR, "best_kitti_depth.pth")
            torch.save(model.state_dict(), best_path)
            print(f"Saved best model -> {best_path}")

    print("Training finished.")


if __name__ == "__main__":
    main()