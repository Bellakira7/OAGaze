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

import torch
import torchmetrics as tm

class wUoC(tm.Metric):
    """
    VOC-style mean Average Precision (mAP) using wUoC overlap instead of IoU.

    定义：
        wUoC = min(p/g, g/p) * ((p ∪ g) / a)
        p = 预测框面积, g = GT框面积, a = 两框最小包络框面积

    用法：
        metric = wUoC_AP(min_overlap=0.5)
        metric.update(pred_boxes, gt_boxes, pred_scores, gt_labels)
        result = metric.compute()
    """

    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, min_overlap: float = 0.5, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.min_overlap = min_overlap
        self.eps = eps
        self.add_state("all_detections", default=[], dist_reduce_fx="cat")
        self.add_state("all_ground_truths", default=[], dist_reduce_fx="cat")

    # ---- 基础几何函数 ----
    @staticmethod
    def _area(box):
        return (box[:, 2] - box[:, 0]).clamp(0) * (box[:, 3] - box[:, 1]).clamp(0)

    @staticmethod
    def _union(b1, b2):
        a1, a2 = wUoC._area(b1), wUoC._area(b2)
        ix1, iy1 = torch.max(b1[:, 0], b2[:, 0]), torch.max(b1[:, 1], b2[:, 1])
        ix2, iy2 = torch.min(b1[:, 2], b2[:, 2]), torch.min(b1[:, 3], b2[:, 3])
        inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
        return a1 + a2 - inter

    @staticmethod
    def _closure(b1, b2):
        x1, y1 = torch.min(b1[:, 0], b2[:, 0]), torch.min(b1[:, 1], b2[:, 1])
        x2, y2 = torch.max(b1[:, 2], b2[:, 2]), torch.max(b1[:, 3], b2[:, 3])
        return (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    def _wuoc(self, b1, b2):
        eps = self.eps
        p, g = self._area(b1), self._area(b2)
        u, a = self._union(b1, b2), self._closure(b1, b2)
        size_w = torch.min(p / (g + eps), g / (p + eps))
        return size_w * (u / (a + eps))

    # ---- 更新阶段 ----
    def update(self, preds, gts, scores, labels):
        """
        preds: [N,4], 预测框
        gts:   [M,4], GT 框
        scores: [N], 预测置信度
        labels: [N]  类别
        """
        dets = torch.cat([preds, scores[:, None], labels[:, None]], dim=1)  # x1,y1,x2,y2,score,label
        gts_full = gts
        self.all_detections.append(dets)
        self.all_ground_truths.append(gts_full)

    # ---- 计算阶段 ----
    def compute(self):
        detections = torch.cat(self.all_detections, dim=0)
        gts = torch.cat(self.all_ground_truths, dim=0)
        if detections.numel() == 0 or gts.numel() == 0:
            return torch.tensor(0.0)

        labels = detections[:, 5].unique()
        aps = []

        for cls in labels:
            cls_dets = detections[detections[:, 5] == cls]
            cls_gts = gts[gts[:, 4] == cls] if gts.size(1) == 5 else gts

            if cls_gts.numel() == 0:
                continue

            cls_dets = cls_dets[cls_dets[:, 4].argsort(descending=True)]
            tp, fp = torch.zeros(len(cls_dets)), torch.zeros(len(cls_dets))
            matched = torch.zeros(len(cls_gts))

            for i, det in enumerate(cls_dets):
                bb_det = det[:4].unsqueeze(0).repeat(len(cls_gts), 1)
                bb_gt = cls_gts[:, :4]
                wuoc_vals = self._wuoc(bb_det, bb_gt)
                best_i = torch.argmax(wuoc_vals)
                best = wuoc_vals[best_i]
                if best >= self.min_overlap and not matched[best_i]:
                    tp[i] = 1
                    matched[best_i] = 1
                else:
                    fp[i] = 1

            tp_cum, fp_cum = torch.cumsum(tp, 0), torch.cumsum(fp, 0)
            rec = tp_cum / (len(cls_gts) + self.eps)
            prec = tp_cum / (tp_cum + fp_cum + self.eps)
            for i in range(len(prec) - 2, -1, -1):
                prec[i] = torch.maximum(prec[i], prec[i + 1])
            idx = torch.where(rec[1:] != rec[:-1])[0] + 1
            ap = torch.sum((rec[idx] - rec[idx - 1]) * prec[idx])
            aps.append(ap)

        if len(aps) == 0:
            return torch.tensor(0.0)
        return torch.mean(torch.tensor(aps))


# class wUoC(tm.Metric):
#     """
#     Weighted Union over Closure (wUoC) from GaTector.

#     连续版: 返回平均 wUoC（标量）
#     阈值版: 统计 wUoC >= t 的命中率（类似 IoU@0.5 / @0.75）

#     定义:
#         wUoC = min(p/g, g/p) * ( (p ∪ g) / a )
#       其中:
#         p = 预测框面积
#         g = GT 框面积
#         a = 两框最小包络框(closure)面积
#     注:
#       - 与 mSoC 不同，本实现保留“无交集”的样本（交并比由 (p∪g)/a 给出）
#       - 对退化框/零面积采用 eps 保护，避免除零
#     """

#     higher_is_better: bool = True
#     full_state_update: bool = False

#     def __init__(self, thresholds=None, eps: float = 1e-6, **kwargs):
#         super().__init__(**kwargs)
#         self.eps = eps

#         # 连续版累计
#         self.add_state("sum_wuoc", default=torch.tensor(0.0), dist_reduce_fx="sum")
#         self.add_state("num_samples", default=torch.tensor(0.0), dist_reduce_fx="sum")

#         # 阈值版（可选）
#         if thresholds is None:
#             self._thresholds = None
#             # 为分布式保持形状一致性，放一个占位
#             self.add_state("thr_hits", default=torch.tensor(0.0), dist_reduce_fx="sum")
#         else:
#             if not isinstance(thresholds, (list, tuple)):
#                 thresholds = [thresholds]
#             thr = sorted(set(float(t) for t in thresholds))
#             self.register_buffer("thresholds", torch.tensor(thr, dtype=torch.float32), persistent=False)
#             self._thresholds = True
#             self.add_state("thr_hits", default=torch.zeros(len(thr), dtype=torch.float32), dist_reduce_fx="sum")

#     @staticmethod
#     def _box_area(box: torch.Tensor):
#         # box: [N,4] (x1,y1,x2,y2)
#         return (box[:, 2] - box[:, 0]).clamp(0) * (box[:, 3] - box[:, 1]).clamp(0)

#     @staticmethod
#     def _box_union_area(b1: torch.Tensor, b2: torch.Tensor):
#         a1 = wUoC._box_area(b1)
#         a2 = wUoC._box_area(b2)
#         ix1 = torch.max(b1[:, 0], b2[:, 0])
#         iy1 = torch.max(b1[:, 1], b2[:, 1])
#         ix2 = torch.min(b1[:, 2], b2[:, 2])
#         iy2 = torch.min(b1[:, 3], b2[:, 3])
#         inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
#         return a1 + a2 - inter

#     @staticmethod
#     def _box_closure_area(b1: torch.Tensor, b2: torch.Tensor):
#         x1 = torch.min(b1[:, 0], b2[:, 0])
#         y1 = torch.min(b1[:, 1], b2[:, 1])
#         x2 = torch.max(b1[:, 2], b2[:, 2])
#         y2 = torch.max(b1[:, 3], b2[:, 3])
#         return (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

#     def update(self, pred_boxes: torch.Tensor, gt_boxes: torch.Tensor):
#         """
#         pred_boxes: [N,4] or [4]  (x1,y1,x2,y2)
#         gt_boxes:   [N,4] or [4]
#         """
#         if pred_boxes.ndim == 1:
#             pred_boxes = pred_boxes.unsqueeze(0)
#         if gt_boxes.ndim == 1:
#             gt_boxes = gt_boxes.unsqueeze(0)

#         p_area = self._box_area(pred_boxes)   # [N]
#         g_area = self._box_area(gt_boxes)     # [N]
#         a_area = self._box_closure_area(pred_boxes, gt_boxes)  # [N]
#         union_area = self._box_union_area(pred_boxes, gt_boxes)  # [N]

#         # 尺度权重 min(p/g, g/p)
#         eps = self.eps
#         size_weight = torch.min(
#             p_area / (g_area + eps),
#             g_area / (p_area + eps)
#         )

#         wuoc = size_weight * (union_area / (a_area + eps))

#         # 连续版累计
#         self.sum_wuoc += wuoc.sum()
#         self.num_samples += wuoc.numel()

#         # 阈值版累计
#         if self._thresholds:
#             thr = self.thresholds.to(wuoc.device)   # [T]
#             hits = (wuoc.unsqueeze(1) >= thr.unsqueeze(0)).sum(dim=0).to(self.thr_hits.dtype)  # [T]
#             self.thr_hits += hits

#     def compute(self):
#         if self.num_samples > 0:
#             return self.sum_wuoc / self.num_samples
#         else:
#             return torch.tensor(0.0, device=self.device)

#     def compute_thresholded(self):
#         """
#         返回:
#             {'wuoc': 平均值, 'wuoc@0.50': 命中率, ...}
#         """
#         out = {"wuoc": self.compute()}
#         if self._thresholds:
#             total = torch.clamp(self.num_samples, min=1.0)
#             for i, thr in enumerate(self.thresholds.tolist()):
#                 out[f"wuoc@{thr:.2f}"] = (self.thr_hits[i] / total).to(self.device)
#         return out

class mSoC(tm.Metric):
    """
    Modified Size over Closure (mSoC) from GaTector (Eq.10, Supplementary).

    连续版: 平均 mSoC（compute 返回标量，与原实现兼容）
    阈值版: 统计 mSoC >= t 的命中率（类似 IoU@0.5 / @0.75）

    本版改动：**没有交集的样本不参与计算**（不计入分子与分母）。
    """

    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, thresholds=None, **kwargs):
        super().__init__(**kwargs)
        # 连续版累计
        self.add_state("sum_msoc", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_samples", default=torch.tensor(0.0), dist_reduce_fx="sum")
        # 阈值版累计（可选）
        if thresholds is None:
            self._thresholds = None
            self.add_state("thr_hits", default=torch.tensor(0.0), dist_reduce_fx="sum")
        else:
            if not isinstance(thresholds, (list, tuple)):
                thresholds = [thresholds]
            thr = sorted(set(float(t) for t in thresholds))
            self.register_buffer("thresholds", torch.tensor(thr, dtype=torch.float32), persistent=False)
            self._thresholds = True
            self.add_state("thr_hits", default=torch.zeros(len(thr), dtype=torch.float32), dist_reduce_fx="sum")

    @staticmethod
    def box_area(box):
        return (box[:, 2] - box[:, 0]).clamp(0) * (box[:, 3] - box[:, 1]).clamp(0)

    @staticmethod
    def box_union(box1, box2):
        area1 = mSoC.box_area(box1)
        area2 = mSoC.box_area(box2)
        inter_x1 = torch.max(box1[:, 0], box2[:, 0])
        inter_y1 = torch.max(box1[:, 1], box2[:, 1])
        inter_x2 = torch.min(box1[:, 2], box2[:, 2])
        inter_y2 = torch.min(box1[:, 3], box2[:, 3])
        inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
        return area1 + area2 - inter_area

    @staticmethod
    def box_closure(box1, box2):
        x1 = torch.min(box1[:, 0], box2[:, 0])
        y1 = torch.min(box1[:, 1], box2[:, 1])
        x2 = torch.max(box1[:, 2], box2[:, 2])
        y2 = torch.max(box1[:, 3], box2[:, 3])
        return (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    @staticmethod
    def box_intersection_area(box1, box2):
        inter_x1 = torch.max(box1[:, 0], box2[:, 0])
        inter_y1 = torch.max(box1[:, 1], box2[:, 1])
        inter_x2 = torch.min(box1[:, 2], box2[:, 2])
        inter_y2 = torch.min(box1[:, 3], box2[:, 3])
        return (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

    def update(self, pred_boxes: torch.Tensor, gt_boxes: torch.Tensor):
        """
        Args:
            pred_boxes: [N,4] or [4]  (x1,y1,x2,y2)
            gt_boxes:   [N,4] or [4]
        """
        if pred_boxes.ndim == 1:
            pred_boxes = pred_boxes.unsqueeze(0)
        if gt_boxes.ndim == 1:
            gt_boxes = gt_boxes.unsqueeze(0)

        # 仅保留有交集的样本
        inter_area = self.box_intersection_area(pred_boxes, gt_boxes)
        valid_mask = inter_area > 0  # 接触边界（面积=0）也视为无交集 -> 不参与
        if not valid_mask.any():
            return  # 本次没有有效样本，直接返回

        pb = pred_boxes[valid_mask]
        gb = gt_boxes[valid_mask]

        p_area = self.box_area(pb)
        g_area = self.box_area(gb)
        a_area = self.box_closure(pb, gb)
        union_area = self.box_union(pb, gb)

        # Eq.(10): mSoC = min(p/a, g/a) × (p ∪ g)/a
        denom = (a_area + 1e-6)
        size_weight = torch.min(p_area / denom, g_area / denom)
        msoc = size_weight * (union_area / denom)
        # a_area 对于有效样本正常 > 0；保险起见保留判断
        msoc = torch.where(a_area > 0, msoc, torch.zeros_like(msoc))
        # 连续版累计（只计入有效样本）
        self.sum_msoc += msoc.sum()
        self.num_samples += msoc.numel()

        # 阈值版累计（只计入有效样本）
        if self._thresholds:
            thr = self.thresholds.to(msoc.device)  # [T]
            hits = (msoc.unsqueeze(1) >= thr.unsqueeze(0)).sum(dim=0).to(self.thr_hits.dtype)  # [T]
            self.thr_hits += hits

    def compute(self):
        """保持兼容：默认返回平均 mSoC（只对有交集的样本求平均）。"""
        if self.num_samples > 0:
            return self.sum_msoc / self.num_samples
        else:
            return torch.tensor(0.0, device=self.device)

    def compute_thresholded(self):
        """
        返回 dict：{'msoc': 平均值, 'msoc@0.50': 命中率, ...}
        这里的命中率分母同样是“有交集的样本数”。
        """
        out = {"msoc": self.compute()}
        if self._thresholds:
            total = torch.clamp(self.num_samples, min=1.0)
            for i, thr in enumerate(self.thresholds.tolist()):
                out[f"msoc@{thr:.2f}"] = (self.thr_hits[i] / total).to(self.device)
        return out



class DetectionMAP(tm.Metric):
    """
    COCO-style mAP metric for bbox detection (class-aware or class-agnostic).
    """
    higher_is_better = True
    full_state_update = False

    def __init__(self, coco_gt_json, useCats=True):
        """
        Args:
            coco_gt_json: path to COCO-format ground truth JSON
            useCats: whether to consider class labels (default True)
        """
        super().__init__()
        self.coco_gt = COCO(coco_gt_json)
        self.useCats = useCats
        self.add_state("results", default=[], dist_reduce_fx=None)

    def update(self, preds, targets):
        """
        Args:
            preds: list[dict] with keys ["boxes", "scores", "labels", "image_id"]
            targets: not used (kept for Lightning consistency)
        """
        # Convert each box to COCO format [x, y, w, h]
        for p in preds:
            boxes = p["boxes"]
            if isinstance(boxes, torch.Tensor):
                boxes = boxes.detach().cpu().tolist()
            scores = p["scores"].detach().cpu().tolist()
            labels = p["labels"].detach().cpu().tolist()
            image_id = int(p["image_id"])
            for b, s, l in zip(boxes, scores, labels):
                x1, y1, x2, y2 = b
                coco_box = [x1, y1, x2 - x1, y2 - y1]
                self.results.append({
                    "image_id": image_id,
                    "category_id": int(l),
                    "bbox": coco_box,
                    "score": float(s)
                })

    def compute(self):
        if len(self.results) == 0:
            return torch.tensor(0.0, device=self.device)
        # save temp json for pycocotools
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        json.dump(self.results, open(tmp.name, "w"))
        coco_dt = self.coco_gt.loadRes(tmp.name)
        coco_eval = COCOeval(self.coco_gt, coco_dt, iouType="bbox")
        coco_eval.params.useCats = self.useCats
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        ap = coco_eval.stats[0]  # mAP@[0.5:0.95]
        return torch.tensor(ap, device=self.device)