#
# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Samy Tafasca <samy.tafasca@idiap.ch>
#
# SPDX-License-Identifier: CC-BY-NC-4.0
#

import torch
import torchvision.transforms.functional as TF
import numpy as np

import torchmetrics as tm
from torchmetrics.functional.classification.auroc import binary_auroc
from torchmetrics.functional.classification import binary_precision
import torch.nn.functional as F


from src.utils.common import generate_binary_gaze_heatmap, spatial_argmax2d, is_point_in_box


class PLAH(tm.Metric):
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self):
        """
        Computes Precision of Looking At Heads (PLAH) for general datasets.
        """
        super().__init__()
        self.add_state("sum_plah", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_pos_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self,
        gaze_pt_pred: torch.Tensor,
        gaze_pt_gt: torch.Tensor,
        head_bboxes_gt: torch.Tensor,
        inout_gt: torch.Tensor,
    ):
        for gp_pred, gp_gt, hb_gt, io_gt in zip(gaze_pt_pred, gaze_pt_gt, head_bboxes_gt, inout_gt):
            if io_gt == 1:
                lah_pred = is_point_in_box(gp_pred, hb_gt).any().float().unsqueeze(0)
                lah_gt = is_point_in_box(gp_gt, hb_gt).any().int().unsqueeze(0)
                self.sum_plah += binary_precision(lah_pred, lah_gt, threshold=0.5)
                self.num_pos_obs += lah_pred.sum()

    def compute(self):
        if self.num_pos_obs != 0:
            plah = self.sum_plah / self.num_pos_obs
        else:
            plah = torch.tensor(-1000.0, device=self.device)
        return plah
    
class GFTestPLAH(tm.Metric):
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self):
        """
        Computes Precision of Looking At Heads (PLAH) for general datasets.
        """
        super().__init__()
        self.add_state("sum_plah", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_pos_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self,
        gaze_pt_pred: torch.Tensor,
        gaze_pt_gt: torch.Tensor,
        head_bboxes_gt: torch.Tensor,
        inout_gt: torch.Tensor,
    ):
        for gp_pred, gp_gt, hb_gt, io_gt in zip(gaze_pt_pred, gaze_pt_gt, head_bboxes_gt, inout_gt):
            if io_gt == 1:
                lah_pred = is_point_in_box(gp_pred, hb_gt).any().float().unsqueeze(0)
                lah_gt = (is_point_in_box(gp_gt, hb_gt).sum(0) >= 2).any().int().unsqueeze(0)
                self.sum_plah += binary_precision(lah_pred, lah_gt, threshold=0.5)
                self.num_pos_obs += lah_pred.sum()
                self.num_obs += 1

    def compute(self):
        if self.num_pos_obs != 0:
            plah = self.sum_plah / self.num_pos_obs
        else:
            plah = torch.tensor(-1000.0, device=self.device)
        return plah

class Distance(tm.Metric):
    higher_is_better = False
    full_state_update: bool = False

    def __init__(self):
        super().__init__()
        self.add_state("sum_dist", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self,
        gaze_point_pred: torch.Tensor,
        gaze_point_gt: torch.Tensor,
        inout_gt: torch.Tensor,
    ):
        mask = inout_gt == 1
        if mask.any():
            self.sum_dist += (gaze_point_gt[mask] - gaze_point_pred[mask]).pow(2).sum(1).sqrt().sum()
            self.num_obs += mask.sum()

    def compute(self):
        if self.num_obs != 0:
            dist = self.sum_dist / self.num_obs  # type: ignore
        else:
            dist = torch.tensor(-1000.0, device=self.device)
        return dist


class GFTestDistance(tm.Metric):
    higher_is_better = False
    full_state_update: bool = False

    def __init__(self):
        super().__init__()
        self.add_state("sum_dist_to_avg", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_avg_dist", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_min_dist", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, gaze_point_pred: torch.Tensor, gaze_point_gt: torch.Tensor):
        for k, (gp_pred, gp_gt) in enumerate(zip(gaze_point_pred, gaze_point_gt)):
            gp_gt = gp_gt[gp_gt[:, 0] != -1]  # discard invalid gaze points
            # Compute average gaze point
            gp_gt_avg = gp_gt.mean(0)
            # Compute distance from pred to avg gt point
            self.sum_dist_to_avg += (gp_gt_avg - gp_pred).pow(2).sum().sqrt()
            # Compute avg distance between pred and gt points
            self.sum_avg_dist += (gp_gt - gp_pred).pow(2).sum(1).sqrt().mean()
            # Compute min distance between pred and gt points
            self.sum_min_dist += (gp_gt - gp_pred).pow(2).sum(1).sqrt().min()
        self.num_obs += len(gaze_point_pred)

    def compute(self):
        dist_to_avg = self.sum_dist_to_avg / self.num_obs
        avg_dist = self.sum_avg_dist / self.num_obs
        min_dist = self.sum_min_dist / self.num_obs
        return dist_to_avg, avg_dist, min_dist

# class AUC(tm.Metric):
#     higher_is_better: bool = True
#     full_state_update: bool = False

#     def __init__(self, out_size=64, resize_size=5):
#         """
#         Computes AUC using global merge logic (original code approach).
#         """
#         super().__init__()
#         self.out_size = out_size
#         self.resize_size = resize_size
#         # 存储所有样本的预测热力图和真实热力图
#         self.add_state("all_predmaps", default=[], dist_reduce_fx="cat")
#         self.add_state("all_gtmaps", default=[], dist_reduce_fx="cat")
#         self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

#     def update(
#         self,
#         gaze_heatmap_pred: torch.Tensor,
#         gaze_heatmap_gt: torch.Tensor,
#         inout_gt: torch.Tensor,
#     ):
#         import cv2
#         import numpy as np
        
#         batch_size = gaze_heatmap_pred.shape[0]
        
#         for i in range(batch_size):
#             if inout_gt[i] == 1:
#                 # 转换为numpy并处理，与原代码逻辑一致
#                 hm_pred = gaze_heatmap_pred[i].cpu().detach().numpy()
#                 gt_point = gaze_heatmap_gt[i].cpu().detach().numpy()
                
#                 # 原代码中的处理逻辑
#                 hm_pred = np.squeeze(hm_pred)
                
#                 # 调整热力图尺寸
#                 hm_pred_resized = cv2.resize(hm_pred, (self.resize_size, self.resize_size))
                
#                 # 创建真实的热力图（one-hot编码）
#                 # 这里需要根据你的真实数据格式调整
#                 # 假设gaze_heatmap_gt包含的是归一化的凝视点坐标
#                 if gt_point.ndim == 1:  # 如果是坐标点 [x, y]
#                     gt_heatmap = np.zeros((self.resize_size, self.resize_size))
#                     x, y = list(map(int, gt_point * self.resize_size))
#                     # 确保坐标在有效范围内
#                     x = max(0, min(self.resize_size-1, x))
#                     y = max(0, min(self.resize_size-1, y))
#                     gt_heatmap[y, x] = 1.0
#                 else:  # 如果已经是热力图
#                     gt_heatmap = cv2.resize(gt_point, (self.resize_size, self.resize_size))
#                     gt_heatmap = (gt_heatmap > 0).astype(np.float32)
                
#                 # 展平并存储
#                 hm_pred_flat = hm_pred_resized.reshape(-1)
#                 gt_heatmap_flat = gt_heatmap.reshape(-1)
                
#                 self.all_predmaps.append(torch.from_numpy(hm_pred_flat))
#                 self.all_gtmaps.append(torch.from_numpy(gt_heatmap_flat))
                
#         self.num_obs += inout_gt.sum()

#     def compute(self):
#         if self.num_obs == 0:
#             return torch.tensor(-1000.0, device=self.device)
        
#         # 合并所有样本的热力图
#         if len(self.all_predmaps) > 0:
#             all_pred = torch.cat(self.all_predmaps)
#             all_gt = torch.cat(self.all_gtmaps)
            
#             # 计算全局AUC
#             from sklearn.metrics import roc_auc_score
#             try:
#                 auc = roc_auc_score(all_gt.cpu().numpy(), all_pred.cpu().numpy())
#                 return torch.tensor(auc, device=self.device)
#             except ValueError:
#                 # 处理AUC计算错误的情况（如只有一个类别）
#                 return torch.tensor(-1000.0, device=self.device)
#         else:
#             return torch.tensor(-1000.0, device=self.device)

class AUC(tm.Metric):
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self):
        """
        Computes AUC for general datasets.
        """
        super().__init__()
        self.add_state("sum_auc", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self,
        gaze_heatmap_pred: torch.Tensor,
        gaze_heatmap_gt: torch.Tensor,
        inout_gt: torch.Tensor,
    ):
        for hm_pred, hm_gt, io_gt in zip(gaze_heatmap_pred, gaze_heatmap_gt, inout_gt):
            if io_gt == 1:
                hm_gt_binary = (hm_gt > 0).int()
                self.sum_auc += binary_auroc(hm_pred, hm_gt_binary)
        self.num_obs += inout_gt.sum()

    def compute(self):
        if self.num_obs != 0:
            auc = self.sum_auc / self.num_obs
        else:
            auc = torch.tensor(-1000.0, device=self.device)
        return auc

class GOOAUC(tm.Metric):
    """
    分布式一致的全局 AUC（旧版逻辑）：
    - 预测热图下采样到 5x5
    - 规范化 GT 点 (x,y in [0,1]) -> 5x5 one-hot
    - micro：把所有样本的所有像素拼成一条向量再算一次 AUROC
    - 不使用 inout_gt 过滤
    - DDP: 通过 dist_reduce_fx='cat' 在 compute() 时跨进程拼接，保证全局一致
    """
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self):
        super().__init__()
        # 注意：使用 'cat' 以便在 compute() 时跨进程拼接（DDP 全局一致）
        self.add_state(
            "preds_flat",
            default=torch.empty(0, dtype=torch.float32),
            dist_reduce_fx="cat",
        )
        self.add_state(
            "targets_flat",
            default=torch.empty(0, dtype=torch.int64),
            dist_reduce_fx="cat",
        )

    @torch.no_grad()
    def update(
        self,
        gaze_heatmap_pred: torch.Tensor,  # [B,H,W] 或 [B,1,H,W]
        gaze_point_gt: torch.Tensor,      # [B,2], 规范化到 [0,1]，(x,y)
        inout_gt: torch.Tensor = None,    # 兼容参数；不使用
    ):
        # 统一到 [B,1,H,W]
        if gaze_heatmap_pred.ndim == 3:
            gaze_heatmap_pred = gaze_heatmap_pred.unsqueeze(1)
        B, _, H, W = gaze_heatmap_pred.shape

        # 1) 预测热图 -> 下采样到 5x5
        hm_pred_5 = F.interpolate(
            gaze_heatmap_pred, size=(5, 5), mode="bilinear", align_corners=False
        ).squeeze(1)  # [B,5,5]

        # 2) 规范化 GT 点 -> 5x5 one-hot（floor + clamp 到 [0,4]）
        gx = (gaze_point_gt[:, 0] * 5).floor().clamp_(0, 4).long()
        gy = (gaze_point_gt[:, 1] * 5).floor().clamp_(0, 4).long()
        hm_gt_5 = torch.zeros((B, 5, 5), device=gaze_heatmap_pred.device, dtype=torch.int64)
        hm_gt_5[torch.arange(B, device=hm_gt_5.device), gy, gx] = 1  # one-hot

        # 3) 展平并累积（micro）
        #   存为 1D 向量；在 compute() 时由 torchmetrics 自动按 rank 拼接（cat）
        self.preds_flat   = torch.cat([self.preds_flat,   hm_pred_5.reshape(B, -1).flatten()])
        self.targets_flat = torch.cat([self.targets_flat, hm_gt_5.reshape(B, -1).flatten()])

    def compute(self):
        # 在分布式场景下，此处会先按 dist_reduce_fx='cat' 跨进程拼接，再进入计算
        if self.targets_flat.numel() == 0:
            return torch.tensor(float("nan"), device=self.device)
        # 与旧实现一致：直接用热图值计算 AUROC（不额外做 sigmoid）
        return binary_auroc(self.preds_flat.float(), self.targets_flat.int())

class GFTestAUC(tm.Metric):
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self):
        """
        Computes AUC for GazeFollow Test set. The AUC is computed for each image in the batch, after resizing the predicted
        heatmap to the original size of the image. The ground-truth binary heatmap is generated from the ground-truth gaze
        point(s) in the original image size. At the end, the mean is returned.
        """

        super().__init__()
        self.add_state("sum_auc", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_obs", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(
        self,
        gaze_heatmap_pred: torch.Tensor,
        gaze_pt: torch.Tensor,
    ):
        size = gaze_heatmap_pred.shape[1:]  # (b, h, w) >> (h, w)
        for hm_pred, gp_gt in zip(gaze_heatmap_pred, gaze_pt):
            import pdb;pdb.set_trace()
            gp_gt = gp_gt[gp_gt[:, 0] != -1]  # discard invalid gaze points
            hm_gt_binary = generate_binary_gaze_heatmap(gp_gt, size=size)
            self.sum_auc += binary_auroc(hm_pred, hm_gt_binary)
        self.num_obs += len(gaze_heatmap_pred)

    def compute(self):
        auc = self.sum_auc / self.num_obs
        return auc
