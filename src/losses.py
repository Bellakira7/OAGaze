#
# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Samy Tafasca <samy.tafasca@idiap.ch>
#
# SPDX-License-Identifier: CC-BY-NC-4.0
#

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def compute_sharingan_loss(gaze_vec_gt, gaze_heatmap_gt, inout_gt, gaze_vec_pred, gaze_heatmap_pred, inout_pred, gaze_box_gt, w_hm=1000, w_ang=3, w_bce=0, w_gb=10):
    heatmap_loss = torch.tensor(0.0)
    angular_loss = torch.tensor(0.0)
    gb_loss = torch.tensor(0.0)  
    if torch.sum(inout_gt) > 0:  # to avoid case where all samples of the batch are outside (i.e. division by 0)
        heatmap_loss = compute_heatmap_loss(gaze_heatmap_pred, gaze_heatmap_gt, inout_gt)
        angular_loss = compute_angular_loss(gaze_vec_pred, gaze_vec_gt, inout_gt)
        gb_loss = compute_gaze_box_loss(gaze_heatmap_pred, gaze_box_gt)

    bce_loss = compute_bce_loss(inout_pred, inout_gt, use_focal_loss=False)
    total_loss = w_hm * heatmap_loss + w_ang * angular_loss + w_bce * bce_loss + w_gb * gb_loss
    logs = {
        "heatmap_loss": heatmap_loss.item(),
        "angular_loss": angular_loss.item(),
        "gazebox_loss": gb_loss.item(),
        "bce_loss": bce_loss.item(),
        "total_loss": total_loss.item(),
    }

    return total_loss, logs

def compute_gaze_box_loss(gaze_hm: torch.Tensor,
                          boxes_xyxy: torch.Tensor,
                          img_wh: Tuple[int, int] = (224, 224),
                          hm_size: int = 64,
                          eps: float = 1e-6) -> torch.Tensor:
    """
    gaze_hm: [B, 64, 64]  （你在 training_step 里已经选了最后一个人，并得到这个形状）
    boxes_xyxy: [B, 4]    (x1,y1,x2,y2)，像素坐标（基于原图），或 [0,1] 归一化都行
    返回：Lgb = 1 - (框内能量 / 总能量)，数值越小越好
    """
    B, H, W = gaze_hm.shape
    device = gaze_hm.device
    # 把 box 映射到 heatmap 尺度
    x_scale = hm_size / float(img_wh[0])
    y_scale = hm_size / float(img_wh[1])
    if boxes_xyxy.max() <= 1.0:
        # 归一化坐标 -> 64尺度
        x_scale = hm_size
        y_scale = hm_size

    x1 = (boxes_xyxy[:, 0] * x_scale).clamp(0, hm_size - 1)
    y1 = (boxes_xyxy[:, 1] * y_scale).clamp(0, hm_size - 1)
    x2 = (boxes_xyxy[:, 2] * x_scale).clamp(0, hm_size - 1)
    y2 = (boxes_xyxy[:, 3] * y_scale).clamp(0, hm_size - 1)

    # 构造 box mask
    yy = torch.arange(hm_size, device=device).view(1, hm_size, 1).expand(B, hm_size, hm_size)
    xx = torch.arange(hm_size, device=device).view(1, 1, hm_size).expand(B, hm_size, hm_size)
    in_x = (xx >= x1.view(B,1,1)) & (xx <= x2.view(B,1,1))
    in_y = (yy >= y1.view(B,1,1)) & (yy <= y2.view(B,1,1))
    mask = (in_x & in_y).float()  # [B, 64, 64]
    hm = torch.relu(gaze_hm)  # 或对 logits 用 sigmoid
    area = mask.sum(dim=(1,2)).clamp_min(1.0)
    mean_in_box = (hm * mask).sum(dim=(1,2)) / (area + eps)
    lgb = 1.0 - mean_in_box
    return lgb.mean()

def compute_dist_loss(gp_pred, gp_gt, io_gt):
    dist_loss = (gp_pred - gp_gt).pow(2).sum(dim=1)
    dist_loss = torch.mul(dist_loss, io_gt)
    dist_loss = torch.sum(dist_loss) / torch.sum(io_gt)
    return dist_loss

def compute_heatmap_loss(hm_pred, hm_gt, io_gt):
    heatmap_loss = F.mse_loss(hm_pred, hm_gt, reduce=False).mean([1, 2])
    heatmap_loss = torch.mul(heatmap_loss, io_gt)
    heatmap_loss = torch.sum(heatmap_loss) / torch.sum(io_gt)
    return heatmap_loss

def compute_angular_loss(gv_pred, gv_gt, io_gt):
    angular_loss = (1 - torch.einsum("ij,ij->i", gv_pred, gv_gt)) / 2
    angular_loss = torch.mul(angular_loss, io_gt)
    angular_loss = torch.sum(angular_loss) / torch.sum(io_gt)
    return angular_loss

def compute_bce_loss(io_pred, io_gt, use_focal_loss=False, gamma=2):
    if use_focal_loss:
        bce_loss = F.binary_cross_entropy_with_logits(io_pred, io_gt, reduction="none")
        pt = torch.exp(-bce_loss)
        focal_loss = (1 - pt) ** gamma * bce_loss
        bce_loss = torch.mean(focal_loss)
    else:
        bce_loss = F.binary_cross_entropy_with_logits(io_pred, io_gt)
    return bce_loss
