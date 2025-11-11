#
# SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Samy Tafasca <samy.tafasca@idiap.ch>
#
# SPDX-License-Identifier: CC-BY-NC-4.0
#

import math
import pickle
import warnings
from collections import OrderedDict
from functools import partial
from typing import Dict, List, Optional, Tuple, Union
import json


import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=r"The feature ([^\s]+) is currently marked under review")
import os
import einops
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import draw_bounding_boxes
from torchvision.ops import box_convert
from torchvision.transforms.functional import to_pil_image
from PIL import Image, ImageDraw
import torch.optim as optim
import torchmetrics as tm
import torchvision.transforms.functional as TF
from termcolor import colored
from torchvision import models
from transformers import get_cosine_schedule_with_warmup

import wandb
from src.losses import compute_sharingan_loss
from src.metrics import AUC, Distance, GFTestAUC, GFTestDistance, GOOAUC, mSoC, wUoC
from src.utils.common import build_2d_sincos_posemb, pair, spatial_argmax2d
from torchmetrics.detection import MeanAveragePrecision  # NEW
from pathlib import Path
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from DINO.util.visualizer import COCOVisualizer
from DINO.util import box_ops
from DINO.models.dino.dino import build_dino
from DINO.models.dino.backbone import build_backbone
from DINO.models.dino.deformable_transformer import build_deformable_transformer
from DINO.datasets.coco_eval import CocoEvaluator
from torchvision.transforms.functional import to_pil_image
from DINO.datasets import transforms as DINO_T
from PIL import Image, ImageDraw, ImageFont
TERM_COLOR = "cyan"
import json

with open("/home/kong/ylq/sharingan/goo_name.json", "r") as f:
    CLASS_MAP = json.load(f)
IMG_MEAN = [0.44232, 0.40506, 0.36457]
IMG_STD = [0.28674, 0.27776, 0.27995]

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

def viz_batch(
    batch,
    gaze_heatmap_pred,   # [B, Hh, Wh] 或 [B, K, Hh, Wh]（会取最后一人）
    bbox_pred,           # [B, 4] 或 [B, >=6] (前四维是 xyxy，归一化到[0,1])
    gaze_pt_pred,        # [B, 2] 归一化坐标（本版本不再使用，但保留形参以不改动外部调用）
    out_dir="./viz_test",
    alpha=0.6,           # 热图透明度(0~1)
    cmap="jet"           # 伪彩色: 'jet' / 'turbo' / ...
):
    os.makedirs(out_dir, exist_ok=True)
    B = len(batch["image"])

    for i in range(B):
        # === 1) 原图尺寸 ===
        if "img_size" in batch and batch["img_size"] is not None:
            Worig, Horig = [int(x) for x in batch["img_size"][i].tolist()]
        elif "meta" in batch and isinstance(batch["meta"][i], dict) and "orig_size" in batch["meta"][i]:
            Worig, Horig = map(int, batch["meta"][i]["orig_size"])
        else:
            # 输入张量尺寸 [C, H, W]
            _, Horig, Worig = batch["image"][i].shape

        # === 2) 反归一化原图 ===
        img = batch["image"][i].detach().cpu()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = (img * std + mean).clamp(0, 1)
        img = (img * 255).byte().permute(1, 2, 0).numpy()
        img_pil = Image.fromarray(img).resize((Worig, Horig), Image.BILINEAR).convert("RGBA")

        # === 3) 热图 -> 原始分辨率，并做伪彩色叠加 ===
        hm = gaze_heatmap_pred[i]
        if hm.ndim == 3:  # [K, Hh, Wh] 的情况，取最后一人
            hm = hm[-1]
        hm = F.interpolate(
            hm.unsqueeze(0).unsqueeze(0),
            size=(Horig, Worig),
            mode="bilinear",
            align_corners=False
        )[0, 0]
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-6)
        hm_np = hm.detach().cpu().numpy()
        hm_u8 = (hm_np * 255).astype(np.uint8)

        try:
            cm = getattr(cv2, f"COLORMAP_{cmap.upper()}")
        except Exception:
            cm = cv2.COLORMAP_JET
        color_bgr = cv2.applyColorMap(hm_u8, cm)
        color_rgba = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGBA)
        color_rgba[..., 3] = (hm_np * 255 * alpha).astype(np.uint8)  # 透明度随热度变化

        heat_rgba = Image.fromarray(color_rgba, "RGBA")
        overlay = Image.alpha_composite(img_pil, heat_rgba).convert("RGBA")
        draw = ImageDraw.Draw(overlay)

        # === 4) 画预测框 ===
        bb = bbox_pred[i]['bbox'].detach().cpu()
        box = select_gaze_target_bbox(hm, bb, topk=1, bbox_format='cxcywh', normalized=True, scores=bbox_pred[i]['score'])
        # 若包含 score/class 等额外维度，取前四维
        # cx, cy, w, h → xyxy
        x1 = box[0]['bbox'][0]
        x2 = box[0]['bbox'][2]
        y1 = box[0]['bbox'][1]
        y2 = box[0]['bbox'][3]
        # 注意：按你的原逻辑保留了下面这行的再次放缩（不改动原有逻辑）
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0, 255), width=6)
        # draw.text((x1 + 3, y1 + 3), "pred", fill=(255, 0, 0, 255))

        # === 5) 画 GT 框 ===
        gt_box = batch["gaze_bbox"][i].detach().cpu()
        if gt_box.ndim > 1:
            gt_box = gt_box[0]
        gx1, gy1, gx2, gy2 = gt_box[:4].tolist()
        gx1 *= Worig; gx2 *= Worig; gy1 *= Horig; gy2 *= Horig
        # draw.rectangle([gx1, gy1, gx2, gy2], outline=(0, 255, 0, 255), width=3)
        # draw.text((gx1 + 3, gy1 + 3), "gt", fill=(0, 255, 0, 255))

        # === （删除）6) mSoC 计算与标注 ===
        # 已按要求移除

        # === （删除）7) 画视点 ===
        # 已按要求移除

        # === 8) 保存 Pred 热图叠加结果 ===
        name = os.path.splitext(os.path.basename(batch["path"][i]))[0] if "path" in batch else f"test_{i}"
        overlay.convert("RGB").save(os.path.join(out_dir, f"{name}_overlay.jpg"))

        # === 9) 额外：保存 GT 热图叠加图（新增逻辑） ===
        if "gaze_heatmap" in batch and batch["gaze_heatmap"] is not None:
            hm_gt = batch["gaze_heatmap"][i]
            if hm_gt.ndim == 3:   # 若为 [K, Hh, Wh]，同样取最后一人
                hm_gt = hm_gt[-1]
            hm_gt = F.interpolate(
                hm_gt.unsqueeze(0).unsqueeze(0),
                size=(Horig, Worig),
                mode="bilinear",
                align_corners=False
            )[0, 0]
            hm_gt = (hm_gt - hm_gt.min()) / (hm_gt.max() - hm_gt.min() + 1e-6)
            hm_gt_np = hm_gt.detach().cpu().numpy()
            hm_gt_u8 = (hm_gt_np * 255).astype(np.uint8)

            try:
                cm_gt = getattr(cv2, f"COLORMAP_{cmap.upper()}")
            except Exception:
                cm_gt = cv2.COLORMAP_JET
            color_bgr_gt = cv2.applyColorMap(hm_gt_u8, cm_gt)
            color_rgba_gt = cv2.cvtColor(color_bgr_gt, cv2.COLOR_BGR2RGBA)
            color_rgba_gt[..., 3] = (hm_gt_np * 255 * alpha).astype(np.uint8)

            heat_rgba_gt = Image.fromarray(color_rgba_gt, "RGBA")
            overlay_gt = Image.alpha_composite(img_pil, heat_rgba_gt).convert("RGBA")

            # 为了对齐显示，也把 pred/gt 框画到 GT 叠加图上（不改变其它逻辑）
            draw_gt = ImageDraw.Draw(overlay_gt)
            # draw_gt.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=3)
            # draw_gt.text((x1 + 3, y1 + 3), "pred", fill=(255, 0, 0, 255))
            draw_gt.rectangle([gx1, gy1, gx2, gy2], outline=(0, 255, 0, 255), width=6)
            # draw_gt.text((gx1 + 3, gy1 + 3), "gt", fill=(0, 255, 0, 255))

            overlay_gt.convert("RGB").save(os.path.join(out_dir, f"{name}_gt_overlay.jpg"))


class NestedTensor:
    def __init__(self, tensors, mask=None):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        self.tensors = self.tensors.to(device)
        if self.mask is not None:
            self.mask = self.mask.to(device)
        return self

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def select_gaze_target_bbox(
    heatmap,
    candidate_bboxes,
    topk=1,
    scores=None,
    bbox_format: str = "xyxy",   # "xyxy" or "cxcywh"
    normalized: bool = False,    # True 表示输入坐标是归一化到[0,1]
    criterion: str = "max",      # "max" 按框内最大热力值排序；"mean" 按框内平均热力值排序
):
    """
    从候选框中选出热力最“相关”的框。

    参数
    ----
    heatmap:        (H, W) 或 (1,H,W) 的张量/ndarray
    candidate_bboxes:[N,4] 的张量/ndarray/列表；格式由 bbox_format 指定
    topk:           取前多少个
    scores:         [N] 的张量/ndarray/列表（可选），用于同分时按置信度二次排序（降序）
    bbox_format:    "xyxy" 或 "cxcywh"
    normalized:     True 则 boxes 是归一化到 [0,1] 的
    criterion:      "max" 使用每个框内的最大热力值；"mean" 使用每个框内的平均热力值

    返回
    ----
    List[{"bbox": [x1,y1,x2,y2], "mean_energy": float, "max_energy": float, "index": int}]
    其中 bbox 为**热图像素坐标系**下的 xyxy。
    """
    import numpy as np
    import torch

    # --- heatmap -> numpy (H, W) ---
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()
    if heatmap.ndim == 3:
        heatmap = np.squeeze(heatmap)
    assert heatmap.ndim == 2, "heatmap must be 2D"
    H, W = heatmap.shape

    # --- boxes & scores -> numpy ---
    boxes = candidate_bboxes
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.detach().cpu().numpy()
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes[None, :]

    if scores is not None:
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()
        scores = np.asarray(scores, dtype=np.float32)
        assert scores.shape[0] == boxes.shape[0], "scores length must match boxes"
    else:
        # 用 -inf 作为占位，便于统一写排序键（无 scores 时等价于不看该维度）
        scores = np.full((boxes.shape[0],), -np.inf, dtype=np.float32)

    # --- 统一转换到热图像素坐标系下的 xyxy ---
    fmt = bbox_format.lower()
    if fmt not in ("xyxy", "cxcywh"):
        raise ValueError("bbox_format must be 'xyxy' or 'cxcywh'")

    if fmt == "cxcywh":
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        if normalized:
            cx = cx * W; w = w * W
            cy = cy * H; h = h * H
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
    else:  # "xyxy"
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        if normalized:
            x1 = x1 * W; x2 = x2 * W
            y1 = y1 * H; y2 = y2 * H

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # --- 逐框统计 mean/max 热力 ---
    stats = []  # (key_value, score, mean_energy, max_energy, [x1,y1,x2,y2], idx)
    for i, box in enumerate(boxes_xyxy):
        x1i, y1i, x2i, y2i = box.tolist()

        # 裁剪到图像范围
        x1i = max(0, min(W - 1, x1i))
        x2i = max(0, min(W - 1, x2i))
        y1i = max(0, min(H - 1, y1i))
        y2i = max(0, min(H - 1, y2i))

        if x2i <= x1i or y2i <= y1i:
            mean_energy = 0.0
            max_energy = 0.0
        else:
            xi1, yi1 = int(np.floor(x1i)), int(np.floor(y1i))
            xi2, yi2 = int(np.ceil(x2i)),  int(np.ceil(y2i))
            xi1 = max(0, min(W, xi1)); xi2 = max(0, min(W, xi2))
            yi1 = max(0, min(H, yi1)); yi2 = max(0, min(H, yi2))

            region = heatmap[yi1:yi2, xi1:xi2]
            if region.size > 0:
                mean_energy = float(region.mean())
                max_energy  = float(region.max())
            else:
                mean_energy = 0.0
                max_energy  = 0.0

        key_val = max_energy if criterion.lower() == "max" else mean_energy
        stats.append((key_val, float(scores[i]), mean_energy, max_energy, [x1i, y1i, x2i, y2i], i))

    # --- 排序（主键：criterion，次键：scores）---
    stats.sort(key=lambda t: (t[0], t[1]), reverse=True)
    keep = stats[:topk]

    out = [
        {
            "bbox":        np.asarray(t[4], dtype=np.float32),
            "mean_energy": float(t[2]),
            "max_energy":  float(t[3]),
            "index":       int(t[5]),
        }
        for t in keep
    ]
    return out




# def select_gaze_target_bbox(heatmap, candidate_bboxes, topk=1):
    # """
    # 从候选框中选出平均热力值最高的目标框。
    # """
    # if isinstance(heatmap, torch.Tensor):
    #     heatmap = heatmap.detach().cpu().numpy()
    # if isinstance(candidate_bboxes, torch.Tensor):
    #     candidate_bboxes = candidate_bboxes.detach().cpu().numpy()

    # H, W = heatmap.shape
    # energies = []

    # for box in candidate_bboxes:
    #     x1, y1, x2, y2 = [int(v) for v in box]
    #     x1, y1 = max(0, x1), max(0, y1)
    #     x2, y2 = min(W - 1, x2), min(H - 1, y2)
    #     region = heatmap[y1:y2, x1:x2]
    #     if region.size == 0:
    #         mean_energy = 0.0
    #     else:
    #         mean_energy = float(region.mean())
    #     energies.append(mean_energy)

    # idxs = np.argsort(energies)[::-1][:topk]
    # selected_boxes = [
    #     {"bbox": candidate_bboxes[i].tolist(), "mean_energy": energies[i]} for i in idxs
    # ]
    # return selected_boxes


# ==================================================================================================================
#                                           SHARINGAN LIGHTNING MODULE                                             #
# ==================================================================================================================
class SharinganModule(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()

        self.model = Sharingan(
            patch_size=cfg.model.sharingan.patch_size,
            token_dim=cfg.model.sharingan.token_dim,
            image_size=cfg.model.sharingan.image_size,
            gaze_feature_dim=cfg.model.sharingan.gaze_feature_dim,
            encoder_depth=cfg.model.sharingan.encoder_depth,
            encoder_num_heads=cfg.model.sharingan.encoder_num_heads,
            encoder_num_global_tokens=cfg.model.sharingan.encoder_num_global_tokens,
            encoder_mlp_ratio=cfg.model.sharingan.encoder_mlp_ratio,
            encoder_use_qkv_bias=cfg.model.sharingan.encoder_use_qkv_bias,
            encoder_drop_rate=cfg.model.sharingan.encoder_drop_rate,
            encoder_attn_drop_rate=cfg.model.sharingan.encoder_attn_drop_rate,
            encoder_drop_path_rate=cfg.model.sharingan.encoder_drop_path_rate,
            decoder_feature_dim=cfg.model.sharingan.decoder_feature_dim,
            decoder_hooks=cfg.model.sharingan.decoder_hooks,
            decoder_hidden_dims=cfg.model.sharingan.decoder_hidden_dims,
            decoder_use_bn=cfg.model.sharingan.decoder_use_bn,
        )

        # ==== DINO 检测适配器 ====
        if getattr(cfg, "dino", None) and getattr(cfg.dino, "enable", False):
            self.dino, self.det_criterion, self.postprocessors = self._init_dino(cfg)
        else:
            self.dino, self.det_criterion = None, None

        self.cfg = cfg
        self.dataset = cfg.experiment.dataset
        if self.dataset == "gazefollow" or self.dataset == 'gooreal':
            self.num_train_samples = cfg.data.gf.num_train_samples
        elif self.dataset == "videoattentiontarget":
            self.num_train_samples = math.ceil(cfg.data.vat.num_train_samples / cfg.data.stride)
        elif self.dataset == "childplay":
            self.num_train_samples = math.ceil(cfg.data.cp.num_train_samples / cfg.data.stride)
        else:
            raise ValueError(f"Dataset {self.dataset} not supported.")
        self.num_steps_in_epoch = math.ceil(self.num_train_samples / cfg.train.batch_size)
        self.test_step_outputs = []

        # Model weights Paths
        self.model_weights = cfg.model.weights
        self.gaze360_weights = cfg.model.pretraining.gaze360
        self.multivit_weights = cfg.model.pretraining.multivit

        # Define Metrics
        self.metrics = nn.ModuleDict(
            {
                "val_dist": Distance(),
                "val_auc": GOOAUC(),
                "val_ap": tm.AveragePrecision(task="binary"),
                # "val_msoc": mSoC(thresholds=[0.5, 0.75]),
                "val_wuoc": wUoC(),
                "val_map":  MeanAveragePrecision(box_format="xyxy", iou_type="bbox"),

                "test_ap": tm.AveragePrecision(task="binary"),
                "test_auc": GFTestAUC() if self.dataset == "gazefollow" else GOOAUC(),
                "test_dist": GFTestDistance() if self.dataset == "gazefollow"else Distance(),
                # "test_msoc": mSoC(thresholds=[0.5, 0.75]),
                "test_wuoc": wUoC(),
                "test_map": MeanAveragePrecision(box_format="xyxy", iou_type="bbox"),
            }
        )

        # Define Loss Function
        self.compute_loss = partial(compute_sharingan_loss, 
                                    w_hm=cfg.loss.weight_heatmap, 
                                    w_ang=cfg.loss.weight_angular, 
                                    w_bce=cfg.loss.weight_bce,
                                    w_gb=cfg.loss.weight_gb)

        # Initialize Weights
        self._init_weights()
        self.coco_evaluator = None
        self.dino_transform = DINO_T.Compose([
            DINO_T.RandomResize([800], max_size=1333),
            DINO_T.ToTensor(),
            DINO_T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        #vis
        self.viz_dir = getattr(getattr(cfg, "test", {}), "viz_dir", "./viz_test_freeze")
        os.makedirs(self.viz_dir, exist_ok=True)
        # 分数阈值（画预测框）
        self.viz_score_thr = getattr(getattr(cfg, "test", {}), "viz_score_thr", 0.3) #0.3

        # 读取 COCO 类别名（可选）
        try:
            with open('util/coco_id2name.json', 'r', encoding='utf-8') as f:
                _tmp = json.load(f)
                self.id2name = {int(k): v for k, v in _tmp.items()}
        except Exception:
            self.id2name = None

        # COCO 可视化器
        self._coco_vslzr = COCOVisualizer()

    @torch.no_grad()
    def _visualize_with_cocovis(self, batch: Dict, results: Optional[List[Dict]]):
        """
        使用 COCOVisualizer 保存两类图：
        1) GT 可视化（若 batch['target'] 存在）
        2) 预测可视化（基于 postprocessors['bbox'] 的结果）
        保存到 self.viz_dir。为避免 image_id/设备不一致等错误，这里显式写入 image_id，并把图像搬到 CPU。
        """
        if results is None:  # 没检测结果就不画预测
            results = [None] * len(batch["image"])
        targets = batch.get("target", None)
        B = len(batch["image"])
        thr = float(getattr(self, "viz_score_thr", 0.3))

        def _safe_int(x, default=0):
            try:
                if torch.is_tensor(x):
                    return int(x.item())
                return int(x)
            except Exception:
                return int(default)

        for i in range(B):
            # 图像搬到 CPU，避免 visualizer 的 renorm() 设备冲突
            img = batch["image"][i]                # (3,H,W) tensor
            img_cpu = img.detach().cpu()           # <<< 关键改动

            t = targets[i] if (isinstance(targets, list) and i < len(targets)) else None

            # ---------- 1) 画 GT ----------
            if t is not None and all(k in t for k in ("boxes","labels","orig_size")):
                # GT: cxcywh(0~1) → xyxy(像素) → 再转 cxcywh(像素)，符合 COCOVisualizer 期望
                boxes_xyxy = box_convert(t["boxes"], in_fmt="cxcywh", out_fmt="xyxy")
                oh, ow = t["orig_size"].tolist()
                scale = torch.tensor([ow, oh, ow, oh], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
                boxes_cxcywh_pix = box_ops.box_xyxy_to_cxcywh(boxes_xyxy * scale)

                if self.id2name is not None:
                    box_label = [self.id2name.get(int(l), str(int(l))) for l in t["labels"]]
                else:
                    box_label = [str(int(l)) for l in t["labels"]]

                gt_dict = {
                    "boxes": boxes_cxcywh_pix.cpu(),
                    "size":  torch.tensor([oh, ow]),
                    "box_label": box_label,
                    "image_id": _safe_int(t.get("image_id", batch.get("id", [0])[i] if "id" in batch else i)),
                }
                # 用 CPU 图像可视化
                self._coco_vslzr.visualize(img_cpu, gt_dict, savedir=self.viz_dir)

            # ---------- 2) 画 PRED ----------
            res = results[i]
            if res is None:
                continue
            scores = res["scores"].detach().cpu()
            keep = scores >= thr
            if keep.sum() == 0:
                continue

            boxes_xyxy = res["boxes"][keep]
            labels     = res["labels"][keep]
            boxes_cxcywh = box_ops.box_xyxy_to_cxcywh(boxes_xyxy)

            if t is not None and "orig_size" in t:
                oh, ow = t["orig_size"].tolist()
                sz = torch.tensor([oh, ow])
                img_id = _safe_int(t.get("image_id", i))
            else:
                H, W = img.shape[1], img.shape[2]
                sz = torch.tensor([H, W])
                img_id = _safe_int(batch.get("id", [i])[i] if "id" in batch else i)

            if self.id2name is not None:
                box_label = [self.id2name.get(int(l), str(int(l))) for l in labels]
            else:
                box_label = [str(int(l)) for l in labels]

            pred_dict = {
                "boxes": boxes_cxcywh.detach().cpu(),
                "size":  sz,
                "box_label": box_label,
                "image_id": img_id,
            }
            # 用 CPU 图像可视化
            self._coco_vslzr.visualize(img_cpu, pred_dict, savedir=self.viz_dir, dpi=100)


    # ---------- 可视化工具 ----------
    def _denorm_image(self, img: torch.Tensor) -> torch.Tensor:
        """
        img: (C,H,W), 0~1 或经标准化
        优先使用 cfg.data.norm.mean/std；否则按 ImageNet 默认。
        返回: uint8 (C,H,W), [0,255]
        """
        mean = std = None
        try:
            mean = torch.tensor(self.cfg.data.norm.mean, device=img.device)  # [3]
            std  = torch.tensor(self.cfg.data.norm.std,  device=img.device)
        except Exception:
            mean = torch.tensor([0.485, 0.456, 0.406], device=img.device)
            std  = torch.tensor([0.229, 0.224, 0.225], device=img.device)

        if img.ndim == 3:  # (C,H,W)
            x = img*std[:,None,None] + mean[:,None,None]
        else:
            raise ValueError("Expect (C,H,W) image.")

        x = (x.clamp(0,1)*255.0).round().to(torch.uint8)
        return x

    def _draw_points(self, pil_img: Image.Image, pts: List[List[float]], color=(0,255,0), r=4):
        """ 在 PIL 图上画点（像素坐标）。pts: [[x,y], ...] """
        draw = ImageDraw.Draw(pil_img)
        for x, y in pts:
            draw.ellipse([(x-r, y-r), (x+r, y+r)], outline=color, width=2)

    def _overlay_heatmap(self, base_pil: Image.Image, heatmap: torch.Tensor, alpha: float = 0.45) -> Image.Image:
        """
        heatmap: (Hh,Wh) 或 (1,Hh,Wh)，值域未归一化也可
        将热图 resize 到 base 尺寸并做伪彩叠加。
        """
        if heatmap.ndim == 3:
            heatmap = heatmap[0]
        hm = heatmap.detach().float()
        hm = hm - hm.min()
        if hm.max() > 0:
            hm = hm / hm.max()
        # 转成 0~255
        hm_u8 = (hm*255).byte().cpu().numpy()

        # 用 PIL 上色：转成灰度再转热色图（简单映射：灰度->红通道）
        hm_pil = Image.fromarray(hm_u8, mode="L").resize(base_pil.size, Image.BILINEAR).convert("RGBA")
        # 简单伪彩：灰度映射到红色通道
        r = hm_pil.split()[0]
        zeros = Image.new("L", base_pil.size, 0)
        heat_rgba = Image.merge("RGBA", (r, zeros, zeros, r))  # A 通道同 r 强度

        out = base_pil.convert("RGBA")
        out = Image.alpha_composite(out, heat_rgba)
        # 再调透明度
        out = Image.blend(base_pil.convert("RGBA"), out, alpha=alpha)
        return out.convert("RGB")

    def _format_target_boxes_xyxy_pixels(self, t: Dict) -> torch.Tensor:
        """
        将单个样本的 target (cxcywh, 0~1) + orig_size(H,W) -> xyxy (像素)
        """
        boxes_cxcywh = t["boxes"]  # (N,4)
        boxes_xyxy = box_convert(boxes_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")
        h, w = t["orig_size"].tolist()
        scale = torch.tensor([w, h, w, h], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
        return boxes_xyxy * scale

    @torch.no_grad()
    def _visualize_batch(
        self,
        batch: Dict,
        det_results: Optional[List[Dict]] = None,  # postprocessors["bbox"] 的输出（xyxy 像素，基于 orig_size）
    ):
        """
        只画：预测框（红，带 label:score）+ GT 框（绿），并保存到 self.viz_dir。
        关键修复：将以 orig_size 像素为基准的框，缩放到当前画布尺寸再画。
        """
        from torchvision.utils import draw_bounding_boxes
        from torchvision.transforms.functional import to_pil_image

        paths = batch.get("path", [])
        B = len(paths)
        score_thr = float(getattr(self, "viz_score_thr", 0.3))

        def _gt_xyxy_pixels(t: Dict) -> torch.Tensor:
            # target: cxcywh in [0,1] 相对原图 -> 像素 xyxy（基于 orig_size）
            boxes_cxcywh = t["boxes"]
            boxes_xyxy = box_convert(boxes_cxcywh, in_fmt="cxcywh", out_fmt="xyxy")
            oh, ow = t["orig_size"].tolist()
            scale = torch.tensor([ow, oh, ow, oh], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
            return (boxes_xyxy * scale).detach().cpu().to(torch.float32).contiguous()

        for i in range(B):
            img_path = paths[i] if i < len(paths) and isinstance(paths[i], str) else None
            img_path = '/home/kong/dataset/goosync/data1/gcx002/Datasets/goosynth/synth_to_gaze-dino/goosynth/val/' + img_path
            if not img_path or not os.path.exists(img_path):
                # 找不到原图则跳过该样本
                print(f"[viz] Skip: missing image file: {img_path}")
                continue

            # 读原图并确保与 orig_size 一致
            pil = Image.open(img_path).convert("RGB")
            if "target" in batch and isinstance(batch["target"], list) and "orig_size" in batch["target"][i]:
                oh, ow = [int(x) for x in batch["target"][i]["orig_size"].tolist()]
                if pil.size != (ow, oh):
                    pil = pil.resize((ow, oh), Image.BILINEAR)

            # 原图转 tensor 画布 (3, H, W) uint8 CPU
            canvas = torch.from_numpy(np.array(pil)).permute(2, 0, 1).to(torch.uint8).contiguous()

            # 预测框：xyxy@orig_size（无需缩放）
            if det_results is not None:
                boxes = det_results[i]["boxes"].detach().cpu().to(torch.float32)    # (N,4)
                scores = det_results[i]["scores"].detach().cpu()
                labels = det_results[i]["labels"].detach().cpu()
                keep = scores >= score_thr
                if keep.any():
                    boxes_keep = boxes[keep]
                    texts = [f"{int(l)}:{float(s):.2f}" for l, s in zip(labels[keep].tolist(), scores[keep].tolist())]
                    canvas = draw_bounding_boxes(canvas, boxes_keep, labels=texts, width=2, colors="red")

            # GT 框：xyxy@orig_size（无需缩放）
            if "target" in batch and isinstance(batch["target"], list):
                gt_xyxy = _gt_xyxy_pixels(batch["target"][i])
                if gt_xyxy.numel() > 0:
                    canvas = draw_bounding_boxes(canvas, gt_xyxy, labels=["gt"] * gt_xyxy.shape[0], width=2, colors="green")

            # 保存
            stem = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(self.viz_dir, f"{stem}.jpg")
            to_pil_image(canvas).save(out_path)

    def _format_targets_for_map(self, targets):
        """
        将 DETR 风格的 GT（cxcywh, [0,1]）+ orig_size(H,W) 转成
        torchmetrics.detection.MeanAveragePrecision 需要的：
        [{'boxes': FloatTensor[N,4](xyxy, 像素), 'labels': LongTensor[N]}, ...]
        """
        formatted = []
        for t in targets:
            # t['boxes']: (N,4) cx,cy,w,h 归一化到 0~1
            boxes_cxcywh = t["boxes"]
            boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh)
            # 放大到像素坐标
            h, w = t["orig_size"].tolist()  # (H, W)
            scale = torch.tensor([w, h, w, h], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
            boxes_xyxy = boxes_xyxy * scale

            formatted.append(
                {
                    "boxes": boxes_xyxy,            # FloatTensor[N,4], xyxy, 像素
                    "labels": t["labels"].long(),   # LongTensor[N]
                }
            )
        return formatted

    def _init_dino(self, cfg):
        """Initialize DINO backbone, criterion, and load pretrained weights."""
        from models.dino import build_dino  # 假设有这个构建函数
        from termcolor import colored

        dino, criterion, postprocessors = build_dino(cfg.dino)
        if hasattr(cfg.dino, "pretrained_path") and cfg.dino.pretrained_path:
            ckpt = torch.load(cfg.dino.pretrained_path, map_location="cpu")
        missing, unexpected = dino.load_state_dict(ckpt["model"], strict=False)
        if missing:
            print(f"Warning: missing keys when loading checkpoint: {len(missing)} (showing up to 10): {missing[:10]}")
        if unexpected:
            print(f"Warning: unexpected keys in checkpoint: {len(unexpected)} (showing up to 10): {unexpected[:10]}")
        dino.eval()

        # === 冻结参数 ===
        if getattr(cfg.dino, "freeze", None):
            dino.eval()
            for name, p in dino.named_parameters():
                # if name.startswith("backbone"):
                p.requires_grad = False
            print(colored("Froze DINO.", "cyan"))

        return dino, criterion, postprocessors

    def _init_weights(self):
        if self.model_weights is not None:
            model_ckpt = torch.load(self.model_weights, map_location="cpu")
            model_weights = OrderedDict(
                [
                    (name.replace("model.", ""), value)
                    for name, value in model_ckpt["state_dict"].items()
                ]
            )
            self.model.load_state_dict(model_weights, strict=False)
            print(
                colored(
                    f"Successfully loaded pre-trained weights for the entire model from {self.model_weights}.",
                    TERM_COLOR,
                )
            )
            del model_ckpt
        else:
            # Load weights for Multi ViT
            multivit_ckpt = torch.load(self.multivit_weights, map_location="cpu")
            image_tokenizer_weights = OrderedDict(
                [
                    (name.replace("input_adapters.rgb.", ""), value)
                    for name, value in multivit_ckpt["model"].items()
                    if "input_adapters.rgb" in name
                ]
            )
            self.model.image_tokenizer.load_state_dict(
                image_tokenizer_weights, strict=True
            )
            print(
                colored(
                    f"Successfully loaded weights for the image tokenizer from {self.multivit_weights}.",
                    TERM_COLOR,
                )
            )

            encoder_weights = OrderedDict(
                [
                    (name.replace("encoder.", ""), value)
                    for name, value in multivit_ckpt["model"].items()
                    if "encoder" in name
                ]
            )
            self.model.encoder.encoder.load_state_dict(encoder_weights, strict=True)
            print(
                colored(
                    f"Successfully loaded weights for the ViT encoder from {self.multivit_weights}.",
                    TERM_COLOR,
                )
            )

            # Load Gaze Encoder Gaze360 Pre-trained Weights
            gaze360_ckpt = torch.load(self.gaze360_weights, map_location="cpu")
            gaze360_weights = OrderedDict(
                [
                    (name.replace("base_head.", ""), value)
                    for name, value in gaze360_ckpt["model_state_dict"].items()
                    if "base_head" in name
                ]
            )
            self.model.gaze_encoder.backbone.load_state_dict(
                gaze360_weights, strict=True
            )
            print(
                colored(
                    f"Successfully loaded weights for the gaze backbone from {self.gaze360_weights}.",
                    TERM_COLOR,
                )
            )

            # Delete checkpoints
            del (
                multivit_ckpt,
                image_tokenizer_weights,
                encoder_weights,
                gaze360_ckpt,
                gaze360_weights,
            )

        # Freeze weights
        self.freeze()

    def _set_batchnorm_eval(self, module):
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()

    def _set_dropout_eval(self, module):
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.eval()

    def freeze_module(self, module):
        for param in module.parameters():
            param.requires_grad = False

    def freeze(self):
        # Freeze parameters based on sub-modules
        if self.cfg.train.freeze.gaze_encoder:
            print(colored(f"Freezing the Gaze Encoder layers.", TERM_COLOR))
            self.freeze_module(self.model.gaze_encoder)
        if self.cfg.train.freeze.image_tokenizer:
            print(colored(f"Freezing the Image Tokenizer layers.", TERM_COLOR))
            self.freeze_module(self.model.image_tokenizer)
        if self.cfg.train.freeze.vit_encoder:
            print(colored(f"Freezing the ViT Encoder layers.", TERM_COLOR))
            self.freeze_module(self.model.encoder)
        if self.cfg.train.freeze.gaze_decoder:
            print(colored(f"Freezing the Gaze Decoder layers.", TERM_COLOR))
            self.freeze_module(self.model.heatmap_decoder)
        if self.cfg.train.freeze.inout_decoder:
            print(colored(f"Freezing the InOut Decoder layers.", TERM_COLOR))
            self.freeze_module(self.model.inout_decoder)

    def forward(self, batch):
        if self.dino is not None:
            B, C, H, W = batch['image'].shape
            mask = torch.zeros((B, H, W), dtype=torch.bool, device=batch['image'].device)
            samples = self._build_dino_samples(batch['image'])
            det_out, od_memory, od_pos, od_mask, od_xy = self.dino(samples, batch['target'])
            self.model.dino_det_out = det_out
            # 将对象特征输入 Sharingan
            return self.model(batch, od_memory=od_memory, od_pos=od_pos, od_mask=od_mask, od_xy=od_xy)
        else:
            return self.model(batch)

    def _dino_param_groups(self):
        if self.dino is None:
            return []

        # 只拿需要训练的参数（可能被 freeze 过）
        dino_backbone = []
        dino_others = []
        for n, p in self.dino.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("backbone"):
                dino_backbone.append(p)
            else:
                dino_others.append(p)

        groups = []
        # 这些 lr 来自配置；没有就用默认
        lr_dino_head = getattr(self.cfg.optimizer.lr, "dino_head", self.cfg.optimizer.lr.base)
        lr_dino_backbone = getattr(self.cfg.optimizer.lr, "dino_backbone", self.cfg.optimizer.lr.base * 0.1)

        if dino_others:
            groups.append({"params": dino_others, "lr": lr_dino_head, "name": "dino.head"})
        if dino_backbone:
            groups.append({"params": dino_backbone, "lr": lr_dino_backbone, "name": "dino.backbone"})
        return groups

    def configure_optimizers(self):
        if self.dataset == "gazefollow" or self.dataset == 'gooreal':  # train all params
            # Optimizer
            optimizer = optim.AdamW(self.parameters(), 
                                    lr=self.cfg.optimizer.lr.base, 
                                    weight_decay=self.cfg.optimizer.weight_decay)
        else:  # train non frozen params with module-specific learning rates
            param_groups = [
                {
                    "params": self.model.gaze_encoder.parameters(),
                    "name": "gaze-encoder",
                    "lr": self.cfg.optimizer.lr.gaze_encoder,
                },
                {
                    "params": self.model.image_tokenizer.parameters(),
                    "name": "image-tokenizer",
                    "lr": self.cfg.optimizer.lr.image_tokenizer,
                },
                {
                    "params": self.model.encoder.parameters(),
                    "name": "vit-encoder",
                    "lr": self.cfg.optimizer.lr.vit_encoder,
                },
                {
                    "params": self.model.heatmap_decoder.parameters(),
                    "name": "gaze-decoder",
                    "lr": self.cfg.optimizer.lr.gaze_decoder,
                },
                {
                    "params": self.model.inout_decoder.parameters(),
                    "name": "inout-decoder",
                    "lr": self.cfg.optimizer.lr.inout_decoder,
                },
            ]
            optimizer = optim.AdamW(param_groups, 
                                    lr=self.cfg.optimizer.lr.base, 
                                    weight_decay=self.cfg.optimizer.weight_decay)

        # Scheduler: Cosine Annealing with Warmup or None
        if self.cfg.scheduler.type == "cosine_warmup":
            warmup_steps = self.cfg.scheduler.warmup_epochs * self.num_steps_in_epoch
            max_steps = self.cfg.train.epochs * self.num_steps_in_epoch
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max_steps)
            scheduler_config = {"scheduler": scheduler, "interval": "step", "frequency": 1}
            return {"optimizer": optimizer, "lr_scheduler": scheduler_config}
        return optimizer
        
    # def configure_optimizers(self):
    #     # —— Sharingan 主体的分组（保持你原来的写法）——
    #     if self.dataset in ["gazefollow", "gooreal"]:
    #         # 即便是“训全部参数”，也显式按模块分组，便于单独控 lr
    #         param_groups = [
    #             {"params": self.model.gaze_encoder.parameters(),  "name": "gaze-encoder",
    #             "lr": getattr(self.cfg.optimizer.lr, "gaze_encoder", self.cfg.optimizer.lr.base)},
    #             {"params": self.model.image_tokenizer.parameters(), "name": "image-tokenizer",
    #             "lr": getattr(self.cfg.optimizer.lr, "image_tokenizer", self.cfg.optimizer.lr.base)},
    #             {"params": self.model.encoder.parameters(), "name": "vit-encoder",
    #             "lr": getattr(self.cfg.optimizer.lr, "vit_encoder", self.cfg.optimizer.lr.base)},
    #             {"params": self.model.heatmap_decoder.parameters(), "name": "gaze-decoder",
    #             "lr": getattr(self.cfg.optimizer.lr, "gaze_decoder", self.cfg.optimizer.lr.base)},
    #             {"params": self.model.inout_decoder.parameters(), "name": "inout-decoder",
    #             "lr": getattr(self.cfg.optimizer.lr, "inout_decoder", self.cfg.optimizer.lr.base)},
    #         ]
    #     else:
    #         # 你已有的按模块分组
    #         param_groups = [
    #             {"params": self.model.gaze_encoder.parameters(),  "name": "gaze-encoder",
    #             "lr": self.cfg.optimizer.lr.gaze_encoder},
    #             {"params": self.model.image_tokenizer.parameters(), "name": "image-tokenizer",
    #             "lr": self.cfg.optimizer.lr.image_tokenizer},
    #             {"params": self.model.encoder.parameters(), "name": "vit-encoder",
    #             "lr": self.cfg.optimizer.lr.vit_encoder},
    #             {"params": self.model.heatmap_decoder.parameters(), "name": "gaze-decoder",
    #             "lr": self.cfg.optimizer.lr.gaze_decoder},
    #             {"params": self.model.inout_decoder.parameters(), "name": "inout-decoder",
    #             "lr": self.cfg.optimizer.lr.inout_decoder},
    #         ]

    #     # —— 关键：把 DINO 的组拼进来（若 dino 为 None 或被完全 freeze，会是空列表）——
    #     # param_groups += self._dino_param_groups()
    #     optimizer = optim.AdamW(
    #         param_groups,
    #         lr=self.cfg.optimizer.lr.base,                 # 只作“默认 lr”，不会覆盖各组里显式的 lr
    #         weight_decay=self.cfg.optimizer.weight_decay,
    #     )

    #     if self.cfg.scheduler.type == "cosine_warmup":
    #         warmup_steps = self.cfg.scheduler.warmup_epochs * self.num_steps_in_epoch
    #         max_steps = self.cfg.train.epochs * self.num_steps_in_epoch
    #         scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max_steps)
    #         return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
    #     return optimizer


    # def on_fit_start(self):
    #     # Define metrics
    #     if self.cfg.wandb.log:
    #         if self.dataset == "gazefollow" or self.dataset == 'gooreal':
    #             wandb.define_metric("metric/test/dist_to_avg", summary="min")
    #             wandb.define_metric("metric/test/avg_dist", summary="min")
    #             wandb.define_metric("metric/test/min_dist", summary="min")
    #         else:
    #             wandb.define_metric("metric/test/dist", summary="min")
    #             wandb.define_metric("metric/test/ap", summary="max")
    #         wandb.define_metric("metric/test/auc", summary="max")

    #         wandb.define_metric("loss/val", summary="min")
    #         wandb.define_metric("metric/val/dist", summary="min")
    #         wandb.define_metric("metric/val/auc", summary="max")
    #         wandb.define_metric("metric/val/ap", summary="max")

    #         wandb.define_metric("loss/train_epoch", summary="min")

    def on_train_epoch_start(self):
        # Set BN layers to eval mode for frozen modules
        if self.cfg.train.freeze.gaze_encoder:
            self.model.gaze_encoder.apply(self._set_batchnorm_eval)
            self.model.gaze_encoder.apply(self._set_dropout_eval)
        if self.cfg.train.freeze.image_tokenizer:
            self.model.image_tokenizer.apply(self._set_batchnorm_eval)
            self.model.image_tokenizer.apply(self._set_dropout_eval)
        if self.cfg.train.freeze.vit_encoder:
            self.model.encoder.apply(self._set_batchnorm_eval)
            self.model.encoder.apply(self._set_dropout_eval)
        if self.cfg.train.freeze.gaze_decoder:
            self.model.heatmap_decoder.apply(self._set_batchnorm_eval)
            self.model.heatmap_decoder.apply(self._set_dropout_eval)
        if self.cfg.train.freeze.inout_decoder:
            self.model.inout_decoder.apply(self._set_batchnorm_eval)
            self.model.inout_decoder.apply(self._set_dropout_eval)

    # def on_validation_start(self):
    #     if self.dino is not None and self.coco_evaluator is None:
    #         # 这里 base_ds 是你的 COCO-style Dataset 对象
    #         from datasets.coco_eval import CocoEvaluator
    #         base_ds = self.trainer.datamodule.val_dataset.coco if hasattr(self.trainer.datamodule, "val_dataset") else None
    #         self.coco_evaluator = CocoEvaluator(base_ds, iou_types=["bbox"], useCats=True)

    # def on_test_start(self):
    #     if self.dino is not None and self.coco_evaluator is None:
    #         # 这里 base_ds 是你的 COCO-style Dataset 对象
    #         from datasets.coco_eval import CocoEvaluator
    #         base_ds = self.trainer.datamodule.val_dataset.coco if hasattr(self.trainer.datamodule, "test_dataset") else None
    #         self.coco_evaluator = CocoEvaluator(base_ds, iou_types=["bbox"], useCats=True)

    def training_step(self, batch, batch_idx):
        n = len(batch["image"])
        ni = int(batch["inout"].sum().item())

        # Forward pass
        gaze_vec_pred, gaze_heatmap_pred, inout_pred, od_pred, bbox_pred = self(batch)
        # Retrieve the target annotated person (last person)
        gaze_vec_pred = gaze_vec_pred[:, -1, :]  # (b, n, 2) >> (b, 2)
        inout_pred = inout_pred[:, -1, :].squeeze(1)  # (b, n, 1) >> (b, 1) >> (b,)
        gaze_heatmap_pred = gaze_heatmap_pred[:, -1, ...]  # (b, n, 64, 64) >> (b, 64, 64)
        gaze_pt_pred = spatial_argmax2d(gaze_heatmap_pred, normalize=True)  # (b, 2)

        # Compute loss
        loss_gaze, logs = self.compute_loss(batch["gaze_vec"], batch["gaze_heatmap"], batch["inout"], 
                                       gaze_vec_pred, gaze_heatmap_pred, inout_pred, batch["gaze_bbox"])

        od_gt = batch["target"]  # list of dicts
        loss_dict = self.det_criterion(od_pred, od_gt)
        weight_dict = self.det_criterion.weight_dict
        # loss_det = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)

        total_loss = loss_gaze

        # Logging losses
        self.log("loss/train/heatmap", logs["heatmap_loss"], batch_size=ni, prog_bar=False, on_step=True, on_epoch=True)
        self.log("loss/train/angular", logs["angular_loss"], batch_size=ni, prog_bar=False, on_step=True, on_epoch=True)
        self.log("loss/train/gb", logs["gazebox_loss"], batch_size=ni, prog_bar=False, on_step=True, on_epoch=True)
        self.log("loss/train/bce", logs["bce_loss"], batch_size=n, prog_bar=False, on_step=True, on_epoch=True)
        self.log("loss/train/gaze_total", logs["total_loss"], batch_size=n, prog_bar=True, on_step=True, on_epoch=True)
        for k, v in loss_dict.items():
            self.log(f"loss/train/{k}", v, batch_size=n, prog_bar=False, on_step=True, on_epoch=True)
        # self.log("loss/train/det_total", loss_det, batch_size=n, prog_bar=True, on_step=True, on_epoch=True)
        # self.log("loss/train", total_loss, batch_size=n, prog_bar=True, on_step=True, on_epoch=True)
        return {"loss": total_loss}

    def validation_step(self, batch, batch_idx):
        n = len(batch["image"])
        ni = int(batch["inout"].sum().item())

        # Forward pass
        gaze_vec_pred, gaze_heatmap_pred, inout_pred, od_pred, bbox_pred = self(batch)
        # Retrieve the target annotated person (last person)
        gaze_vec_pred = gaze_vec_pred[:, -1, :]  # (b, n, 2) >> (b, 2)
        inout_pred = inout_pred[:, -1, :].squeeze(1)  # (b, n, 1) >> (b, 1) >> (b,)
        gaze_heatmap_pred = gaze_heatmap_pred[:, -1, ...]  # (b, n, 64, 64) >> (b, 64, 64)
        gaze_pt_pred = spatial_argmax2d(gaze_heatmap_pred, normalize=True)  # (b, 2)

        # Compute loss
        loss, logs = self.compute_loss(batch["gaze_vec"], batch["gaze_heatmap"], batch["inout"], 
                                       gaze_vec_pred, gaze_heatmap_pred, inout_pred, batch["gaze_bbox"])

        # Update metrics
        self.metrics["val_auc"].update(gaze_heatmap_pred, batch["gaze_pt"], batch["inout"])
        self.metrics["val_dist"].update(gaze_pt_pred, batch["gaze_pt"], batch["inout"])
        self.metrics["val_ap"].update(inout_pred.sigmoid(), batch["inout"].long())
        # self.metrics["val_msoc"].update(bbox_pred, batch["gaze_bbox"])

        if self.dino is not None:
            outputs = od_pred
            orig_target_sizes = torch.stack([t["orig_size"] for t in batch["target"]], dim=0)
            results = self.postprocessors["bbox"](outputs, orig_target_sizes)
            gt_for_map = self._format_targets_for_map(batch["target"])
            self.metrics["val_map"].update(results, gt_for_map)

        # Logging losses
        self.log("loss/val/heatmap", logs["heatmap_loss"], batch_size=ni, prog_bar=False, on_step=False, on_epoch=True)
        self.log("loss/val/angular", logs["angular_loss"], batch_size=ni, prog_bar=False, on_step=False, on_epoch=True)
        self.log("loss/val/gb", logs["gazebox_loss"], batch_size=ni, prog_bar=False, on_step=False, on_epoch=True)
        self.log("loss/val/bce", logs["bce_loss"], batch_size=n, prog_bar=False, on_step=False, on_epoch=True)
        self.log("loss/val", logs["total_loss"], batch_size=n, prog_bar=True, on_step=False, on_epoch=True)

        # msoc_vals = self.metrics["val_msoc"].compute()  # 返回一个 dict

        # # 记录平均 mSoC
        # self.log("metric/val/msoc", msoc_vals["mSoC"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)

        # # 记录阈值指标
        # if "mSoC@50" in msoc_vals:
        #     self.log("metric/val/msoc50", msoc_vals["mSoC@50"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
        # if "mSoC@75" in msoc_vals:
        #     self.log("metric/val/msoc75", msoc_vals["mSoC@75"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
        # if "mSoC@95" in msoc_vals:
        #     self.log("metric/val/msoc95", msoc_vals["mSoC@95"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)

        # Logging metrics
        self.log("metric/val/auc", self.metrics["val_auc"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
        self.log("metric/val/dist", self.metrics["val_dist"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
        self.log("metric/val/ap", self.metrics["val_ap"], batch_size=n, prog_bar=True, on_step=False, on_epoch=True)


    # def on_validation_epoch_end(self):
    #     # 只有启用 DINO 时才有检测输出
    #     if self.dino is None:
    #         return
    #     stats = self.metrics["val_map"].compute()  # dict: map, map_50, map_75, mar_1, mar_10, mar_100, ...

    #     # 仅在主进程打印，避免分布式重复
    #     if getattr(self.trainer, "is_global_zero", True):
    #         mAP    = float(stats["map"])
    #         mAP50  = float(stats["map_50"])
    #         mAP75  = float(stats["map_75"])
    #         mAR100 = float(stats.get("mar_100", 0.0))  # 保险起见用 get

    #         print(
    #             f"[val][epoch={self.current_epoch}] "
    #             f"mAP: {mAP:.4f} | "
    #             f"mAP@50: {mAP50:.4f} | "
    #             f"mAP@75: {mAP75:.4f} | "
    #             f"mAR@100: {mAR100:.4f}"
    #         )

    #     # 计算后重置，准备下个 epoch
    #     self.metrics["val_map"].reset()


    def test_step(self, batch, batch_idx):
        import os

        paths = batch["path"]

        # ✅ 仅保存前125张（0.png ~ 124.png）
        valid_names = {f"{i}.png" for i in range(125)}
        msoc_mask = [p in valid_names for p in paths]
        has_msoc = any(msoc_mask)

        n = len(batch["image"])
        ni = int(batch["inout"].sum().item())

        # === 模型前向推理 ===
        gaze_vec_pred, gaze_heatmap_pred, inout_pred, od_pred, bbox_pred = self(batch)
        gaze_vec_pred = gaze_vec_pred[:, -1, :]
        inout_pred = inout_pred[:, -1, :].squeeze(1)
        gaze_heatmap_pred = gaze_heatmap_pred[:, -1, ...]
        gaze_pt_pred = spatial_argmax2d(gaze_heatmap_pred, normalize=True)

        # === 检测任务部分 ===
        if self.dino is not None:
            outputs = od_pred
            orig_target_sizes = torch.stack([t["orig_size"] for t in batch["target"]], dim=0)
            results = self.postprocessors["bbox"](outputs, orig_target_sizes)
            gt_for_map = self._format_targets_for_map(batch["target"])
            self.metrics["test_map"].update(results, gt_for_map)

        # === 常规指标 ===
        if self.dataset == "gazefollow":
            self.metrics["test_auc"].update(gaze_heatmap_pred, batch["gaze_pt"])
            test_dist_to_avg, test_avg_dist, test_min_dist = self.metrics["test_dist"](gaze_pt_pred, batch["gaze_pt"])

            self.log("metric/test/auc", self.metrics["test_auc"], batch_size=n, prog_bar=True, on_step=False, on_epoch=True)
            self.log("metric/test/dist_to_avg", test_dist_to_avg, batch_size=n, prog_bar=True, on_step=False, on_epoch=True)
            self.log("metric/test/avg_dist", test_avg_dist, batch_size=n, prog_bar=True, on_step=False, on_epoch=True)
            self.log("metric/test/min_dist", test_min_dist, batch_size=n, prog_bar=True, on_step=False, on_epoch=True)
        else:
            self.metrics["test_auc"].update(gaze_heatmap_pred, batch["gaze_pt"], batch["inout"])
            self.metrics["test_dist"].update(gaze_pt_pred, batch["gaze_pt"], batch["inout"])
            self.metrics["test_ap"].update(inout_pred.sigmoid(), batch["inout"].long())

            self.log("metric/test/auc", self.metrics["test_auc"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
            self.log("metric/test/dist", self.metrics["test_dist"], batch_size=ni, prog_bar=True, on_step=False, on_epoch=True)
            self.log("metric/test/ap", self.metrics["test_ap"], batch_size=n, prog_bar=True, on_step=False, on_epoch=True)

        # === ✅ 保存 Synth Ground Truth 与 Detection ===
        # === ✅ 保存目标检测结果 ===
        if has_msoc:
            save_root = "./map_out"
            gt_dir = os.path.join(save_root, "ground-truth-synth")
            dr_dir = os.path.join(save_root, "detection-synth-results")
            os.makedirs(gt_dir, exist_ok=True)
            os.makedirs(dr_dir, exist_ok=True)

            # 加载类别映射
            with open("/home/kong/ylq/sharingan/goo_name.json", "r") as f:
                CLASS_MAP = json.load(f)

            # 遍历 batch 中的每张图
            for i, path in enumerate(paths):
                fname = os.path.basename(path)
                if fname not in valid_names:
                    continue
                base = os.path.splitext(fname)[0]

                # === 获取原始图像尺寸 ===
                # 格式为 (H, W)，取自 batch["target"][i]["orig_size"]
                orig_h, orig_w = batch["target"][i]["orig_size"].tolist()

                # === 保存 Ground Truth ===
                gt_file = os.path.join(gt_dir, f"{base}.txt")
                gt_boxes = batch["target"][i]["boxes"].detach().cpu().numpy()   # [N,4] (cx,cy,w,h)
                gt_labels = batch["target"][i]["labels"].detach().cpu().numpy()

                # 转 xyxy + 映射回原图尺寸
                gt_boxes_xyxy = gt_boxes.copy()
                gt_boxes_xyxy[:, 0] = (gt_boxes[:, 0] - gt_boxes[:, 2] / 2) * orig_w  # x1
                gt_boxes_xyxy[:, 1] = (gt_boxes[:, 1] - gt_boxes[:, 3] / 2) * orig_h  # y1
                gt_boxes_xyxy[:, 2] = (gt_boxes[:, 0] + gt_boxes[:, 2] / 2) * orig_w  # x2
                gt_boxes_xyxy[:, 3] = (gt_boxes[:, 1] + gt_boxes[:, 3] / 2) * orig_h  # y2

                with open(gt_file, "w") as f:
                    for box, label_id in zip(gt_boxes_xyxy, gt_labels):
                        cls_name = CLASS_MAP.get(str(int(label_id)), "unknown")
                        left, top, right, bottom = box
                        f.write(f"{cls_name} {left:.2f} {top:.2f} {right:.2f} {bottom:.2f}\n")

                # === 保存 Detection Results ===
                pred_file = os.path.join(dr_dir, f"{base}.txt")
                pred_boxes = bbox_pred[0]["bbox"].detach().cpu().numpy()  # [N,4] cxcywh
                scores = bbox_pred[0]["score"].detach().cpu().numpy()
                labels = bbox_pred[0]["class"].detach().cpu().numpy()

                # 转 xyxy + 映射回原图尺寸
                pred_boxes_xyxy = pred_boxes.copy()
                pred_boxes_xyxy[:, 0] = (pred_boxes[:, 0] - pred_boxes[:, 2] / 2) * orig_w  # x1
                pred_boxes_xyxy[:, 1] = (pred_boxes[:, 1] - pred_boxes[:, 3] / 2) * orig_h  # y1
                pred_boxes_xyxy[:, 2] = (pred_boxes[:, 0] + pred_boxes[:, 2] / 2) * orig_w  # x2
                pred_boxes_xyxy[:, 3] = (pred_boxes[:, 1] + pred_boxes[:, 3] / 2) * orig_h  # y2

                with open(pred_file, "w") as f:
                    for (left, top, right, bottom), conf, label_id in zip(pred_boxes_xyxy, scores, labels):
                        cls_name = CLASS_MAP.get(str(int(label_id)), "unknown")
                        f.write(f"{cls_name} {conf:.4f} {left:.2f} {top:.2f} {right:.2f} {bottom:.2f}\n")


        # === 输出结果（供 Lightning 汇总） ===
        step_output = {
            "gp_pred": gaze_pt_pred,
            "inout_pred": inout_pred,
            "gp_gt": batch["gaze_pt"],
            "inout_gt": batch["inout"],
            "path": batch["path"],
            "pid": batch["id"],
        }

        #vis

        # 用法（在 test_step 里）：
        viz_batch(batch, gaze_heatmap_pred, bbox_pred, gaze_pt_pred)


        self.test_step_outputs.append(step_output)

    def load_state_dict(self, state_dict, strict: bool = True):
        """
        加载模型参数时：
        - 忽略所有 dino.* 参数（不覆盖已初始化的 DINO 模块）
        - 自动跳过不匹配的键（不会报错，只打印信息）
        """
        # 1) 过滤掉 dino.* 键
        filtered = {k: v for k, v in state_dict.items() if not k.startswith("dino.")}

        # 2) 尝试宽松加载：忽略 missing/unexpected keys
        incompatible = super().load_state_dict(filtered, strict=False)

        # 3) 打印提示信息
        dropped_dino = [k for k in state_dict.keys() if k.startswith("dino.")]
        if dropped_dino:
            print(f"[load_state_dict] Ignored {len(dropped_dino)} dino.* keys from checkpoint.")

        if incompatible.missing_keys:
            print(f"[load_state_dict] ⚠️ Missing keys: {len(incompatible.missing_keys)} (ignored)")
        if incompatible.unexpected_keys:
            print(f"[load_state_dict] ⚠️ Unexpected keys: {len(incompatible.unexpected_keys)} (ignored)")

        print("[load_state_dict] ✅ Model weights loaded with flexible matching.")
        return incompatible




    # def on_test_epoch_end(self):
    #     tests = self.metrics["test_wuoc"].compute()
    #     self.log("metric/test/wuoc@0.50", tests["wuoc@0.50"], prog_bar=True)
    #     self.log("metric/test/wuoc@0.75", tests["wuoc@0.75"], prog_bar=True)
    #     self.log("metric/test/wuoc@0.95", tests["wuoc@0.95"], prog_bar=True)
        # Save test predictions
        # stats = self.metrics["test_map"].compute()  # dict: map, map_50, map_75, mar_1, mar_10, mar_100, ...

        # # 仅在主进程打印，避免分布式重复
        # if getattr(self.trainer, "is_global_zero", True):
        #     mAP    = float(stats["map"])
        #     mAP50  = float(stats["map_50"])
        #     mAP75  = float(stats["map_75"])
        #     mAR100 = float(stats.get("mar_100", 0.0))  # 保险起见用 get

        #     print(
        #         f"[val][epoch={self.current_epoch}] "
        #         f"mAP: {mAP:.4f} | "
        #         f"mAP@50: {mAP50:.4f} | "
        #         f"mAP@75: {mAP75:.4f} | "
        #         f"mAR@100: {mAR100:.4f}"
        #     )
        # self.metrics["test_map"].reset()
        # self._save_predictions(self.test_step_outputs, self.dataset)


    def _save_predictions(self, outputs, dataset):
        columns = ["gp_pred_x", "gp_pred_y", "inout_pred", "gp_gt_x", "gp_gt_y", "inout_gt", "pid", "path"]
        df_pred = pd.DataFrame(columns=columns)

        for output in outputs:
            batch_size = len(output["gp_pred"])
            for k in range(batch_size):
                if dataset == "gazefollow":
                    gp_gt = output["gp_gt"][k].cpu().numpy()
                    mask = gp_gt[:, 0] != -1.0
                    gp_gt_x, gp_gt_y = gp_gt[mask, 0], gp_gt[mask, 1]
                else:
                    gp_gt = output["gp_gt"][k].cpu().numpy()
                    gp_gt_x, gp_gt_y = gp_gt[0], gp_gt[1]

                gp_pred = output["gp_pred"][k].cpu().numpy()
                gp_pred_x, gp_pred_y = gp_pred[0], gp_pred[1]

                inout_pred = output["inout_pred"][k].cpu().numpy()
                inout_gt = output["inout_gt"][k].cpu().numpy()

                path = output["path"][k]
                pid = output["pid"][k].cpu().numpy().item()
                row = {
                    "gp_pred_x": gp_pred_x,
                    "gp_pred_y": gp_pred_y,
                    "inout_pred": inout_pred,
                    "gp_gt_x": gp_gt_x,
                    "gp_gt_y": gp_gt_y,
                    "inout_gt": inout_gt,
                    "pid": pid,
                    "path": path,
                }
                df_pred.loc[len(df_pred)] = row

        df_pred.to_csv(f"./test-predictions-{dataset}.csv", index=False)

    def _denorm_image(self, img: torch.Tensor) -> torch.Tensor:
        """
        返回 uint8 (C,H,W) 的 RGB 图像张量。尽量自适应三种常见情况：
        - 已按 mean/std 标准化（min<0 或 max>1）
        - 已是 0~1 浮点
        - 0~255（极少见）
        """
        x = img.detach().float().cpu()  # (C,H,W)
        if x.ndim != 3:
            raise ValueError(f"Expect (C,H,W), got {x.shape}")

        # 优先使用 cfg 中的 mean/std 做逆变换（如果看起来是标准化过的）
        if x.min() < 0.0 or x.max() > 1.0:
            try:
                mean = torch.tensor(self.cfg.data.norm.mean, dtype=x.dtype).view(-1,1,1)
                std  = torch.tensor(self.cfg.data.norm.std,  dtype=x.dtype).view(-1,1,1)
            except Exception:
                mean = torch.tensor([0.485, 0.456, 0.406], dtype=x.dtype).view(-1,1,1)
                std  = torch.tensor([0.229, 0.224, 0.225], dtype=x.dtype).view(-1,1,1)
            x = x * std + mean

        # 如果还>1，说明可能是 0~255
        if x.max() > 1.0:
            x = x / 255.0

        x = (x.clamp(0,1) * 255.0).round().to(torch.uint8)
        # 保证 3 通道
        if x.shape[0] == 1:
            x = x.expand(3, x.shape[1], x.shape[2]).contiguous()
        return x

    def _norm01(self, x: torch.Tensor):
        x = x - x.amin(dim=(-2,-1), keepdim=True)
        x = x / (x.amax(dim=(-2,-1), keepdim=True) + 1e-6)
        return x

    def _make_gt_heatmap_from_point(self, gp_xy, H, W, sigma=7.0):
        x0 = gp_xy[0].item() * (W-1); y0 = gp_xy[1].item() * (H-1)
        ys = torch.arange(H, device=gp_xy.device).float().view(H,1)
        xs = torch.arange(W, device=gp_xy.device).float().view(1,W)
        return torch.exp(-((xs-x0)**2 + (ys-y0)**2)/(2*sigma*sigma))

    def _save_fig(self, fig, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(path), dpi=140, bbox_inches="tight")
        plt.close(fig)

    def _build_dino_samples(self, images: torch.Tensor):
        """
        images: (B,3,H,W) 这是给 Sharingan 的图，一般已按 cfg.data.norm 归一化/缩放到 224。
        我们需要把它“还原成 0~1”，再走 DINO 的 transform（短边 800 等），
        然后 pad 到统一大小，构造 NestedTensor(B,3,Hpad,Wpad) + mask(B,Hpad,Wpad)。
        """
        B = images.shape[0]
        pil_list = []
        for i in range(B):
            img = images[i].detach().cpu().float()  # (3,H,W), CPU
            # 尝试按 cfg.data.norm 逆归一化 -> [0,1]
            try:
                mean = torch.tensor(IMG_MEAN).view(-1,1,1)
                std  = torch.tensor(IMG_STD).view(-1,1,1)
                img01 = (img * std + mean).clamp(0, 1)
            except Exception:
                # 如果本来就是 [0,1]，这步也安全
                img01 = img.clamp(0, 1)
            pil = to_pil_image((img01 * 255).byte())
            pil_list.append(pil)

        # 逐张应用 DINO 官方 transform（RandomResize+Normalize）
        dino_imgs = []
        for pil in pil_list:
            timg, _ = self.dino_transform(pil, None)  # (3,h,w), 已在 CPU
            dino_imgs.append(timg)

        # pad 成统一尺寸 + 生成 mask（True=padding）
        max_h = max(t.shape[1] for t in dino_imgs)
        max_w = max(t.shape[2] for t in dino_imgs)
        batch_t = torch.zeros(B, 3, max_h, max_w, dtype=dino_imgs[0].dtype)
        mask = torch.ones(B, max_h, max_w, dtype=torch.bool)
        for i, t in enumerate(dino_imgs):
            c, h, w = t.shape
            batch_t[i, :c, :h, :w] = t
            mask[i, :h, :w] = False

        # 搬回设备
        batch_t = batch_t.to(images.device)
        mask = mask.to(images.device)
        return NestedTensor(batch_t, mask)

    def _metrics_text_from_running_states(self, dataset, batch_dist_vals=None):
        """
        dataset: 字符串，'gazefollow' 或其它
        batch_dist_vals: 仅 gazefollow 分支可传入 (dist_to_avg, avg_dist, min_dist)
        返回如 "AUC(run)=0.812 | Dist(run)=0.094" 或 "AUC(run)=0.801 | Dist(avg=5.3, min=2.1)"
        """
        try:
            auc_run = float(self.metrics["test_auc"].compute())
        except Exception:
            auc_run = float("nan")

        if dataset == "gazefollow":
            # 你的 gazefollow 分支是“函数式”拿到当批 dist 值
            if batch_dist_vals is not None:
                _, avg_dist, min_dist = batch_dist_vals
                dist_txt = f"avg={avg_dist:.3f}, min={min_dist:.3f}"
            else:
                dist_txt = "avg=NA, min=NA"
            txt = f"AUC(run)={auc_run:.3f} | Dist({dist_txt})"
        else:
            # 其它数据集是 metric.update → 可直接 compute 得到“到目前为止”的运行值
            try:
                dist_run = float(self.metrics["test_dist"].compute())
                txt = f"AUC(run)={auc_run:.3f} | Dist(run)={dist_run:.3f}"
            except Exception:
                txt = f"AUC(run)={auc_run:.3f}"
        return txt

# ==================================================================================================================== #
#                                                SHARINGAN ARCHITECTURE                                                #
# ==================================================================================================================== #
class Sharingan(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        token_dim: int = 768,
        image_size: int = 224,
        heatmap_size: int = 64,
        gaze_feature_dim: int = 512,
        encoder_depth: int = 12,
        encoder_num_heads: int = 12,
        encoder_num_global_tokens: int = 1,
        encoder_mlp_ratio: float = 4.0,
        encoder_use_qkv_bias: bool = True,
        encoder_drop_rate: float = 0.0,
        encoder_attn_drop_rate: float = 0.0,
        encoder_drop_path_rate: float = 0.0,
        decoder_feature_dim: int = 256,
        decoder_hooks: list = [2, 5, 8, 11],
        decoder_hidden_dims: list = [96, 192, 384, 768],
        decoder_use_bn: bool = False,
        object_memory_dim: int = 256,
    ):

        super().__init__()

        self.patch_size = patch_size
        self.token_dim = token_dim
        self.image_size = pair(image_size)
        self.heatmap_size = heatmap_size
        self.gaze_feature_dim = gaze_feature_dim
        self.encoder_depth = encoder_depth
        self.encoder_num_heads = encoder_num_heads
        self.encoder_num_global_tokens = encoder_num_global_tokens
        self.encoder_mlp_ratio = encoder_mlp_ratio
        self.encoder_use_qkv_bias = encoder_use_qkv_bias
        self.encoder_drop_rate = encoder_drop_rate
        self.encoder_attn_drop_rate = encoder_attn_drop_rate
        self.encoder_drop_path_rate = encoder_drop_path_rate
        self.decoder_feature_dim = decoder_feature_dim
        self.decoder_hooks = decoder_hooks
        self.decoder_hidden_dims = decoder_hidden_dims
        self.decoder_use_bn = decoder_use_bn

        self.gaze_encoder = GazeEncoder(
            token_dim=token_dim, 
            feature_dim=gaze_feature_dim
        )

        self.image_tokenizer = SpatialInputTokenizer(
            num_channels=3,
            stride_level=1,
            patch_size=patch_size,
            token_dim=token_dim,
            use_sincos_pos_emb=True,
            is_learnable_pos_emb=False,
            image_size=image_size,
        )

        self.encoder = ViTEncoder(
            num_global_tokens=encoder_num_global_tokens,
            token_dim=token_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=encoder_mlp_ratio,
            use_qkv_bias=encoder_use_qkv_bias,
            drop_rate=encoder_drop_rate,
            attn_drop_rate=encoder_attn_drop_rate,
            drop_path_rate=encoder_drop_path_rate,
        )

        embed_size = image_size // patch_size
        self.heatmap_decoder = ConditionalDPTDecoder(
            token_dim=token_dim,
            feature_dim=decoder_feature_dim,
            patch_size=patch_size,
            hooks=decoder_hooks,
            hidden_dims=decoder_hidden_dims,
            use_bn=decoder_use_bn,
        )

        self.inout_decoder = LinearDecoder(
            input_dim=2 * token_dim,
            hidden_dims=[2 * 384, 2 * 192, 2 * 96, 2 * 48],
            output_dim=1,
            use_sigmoid=False,
        )

        self.obj_mem_adapter = nn.Sequential(
            nn.Linear(object_memory_dim, self.token_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.token_dim, self.token_dim),
        )
        self.obj_mem_ln = nn.LayerNorm(self.token_dim)

        self.obj_xattn = nn.MultiheadAttention(
            embed_dim=self.token_dim,
            num_heads=encoder_num_heads,
            batch_first=True
        )
        self.obj_ln1 = nn.LayerNorm(self.token_dim)
        self.obj_ffn = nn.Sequential(
            nn.Linear(self.token_dim, 4 * self.token_dim),
            nn.GELU(),
            nn.Linear(4 * self.token_dim, self.token_dim),
        )
        self.obj_ln2 = nn.LayerNorm(self.token_dim)
        self._dbg_counter = 0
        # self.obj_mem_builder = ObjectMemoryBuilder(
        #                         token_dim=token_dim,
        #                         object_memory_dim=object_memory_dim,   # 你 __init__ 里已有该超参，默认 256
        #                         hooks=decoder_hooks,                   # 直接沿用 DPT 的 hooks
        #                         hidden_dims=decoder_hidden_dims,       # 与 DPT 一致
        #                         patch_size=patch_size,
        #                     )
        self.rel_bias = RelPosBias(num_heads=encoder_num_heads)

    def forward(self, x, od_memory=None, od_pos=None, od_mask=None, od_xy=None):
        # Expected x = {"image": image, "heads": heads, "head_bboxes": head_bboxes}
        p = next(self.parameters())
        d, dev = p.dtype, p.device
        x["image"] = x["image"].to(device=dev, dtype=d)
        x["heads"] = x["heads"].to(device=dev, dtype=d)
        x["head_bboxes"] = x["head_bboxes"].to(device=dev, dtype=d)
        b, c, h, w = x["image"].shape
        _, n, _, _, _ = x["heads"].shape  # n = total nb of people

        # Encode Gaze Tokens ===================================================
        gaze_tokens, gaze_vec = self.gaze_encoder(x["heads"], x["head_bboxes"])  # (b, n, d), (b, n, 2)
        # Tokenize Inputs ===================================================
        image_tokens = self.image_tokenizer(x["image"])  # (b, t, d) / t = num_tokens, d = token_dim
        input_tokens = torch.cat([image_tokens, gaze_tokens], dim=1)  # (b, t+n, d)
        t = image_tokens.shape[1]

        # Encode Tokens =====================================================
        output_tokens = self.encoder(input_tokens, return_all_layers=True)  # (b, t+n+g, d) / +g for global tokens / for DPT

        # if od_memory is None:
        #     if hasattr(self, "obj_mem_builder") and (self.obj_mem_builder is not None):
        #         od_memory, od_pos, od_mask, od_xy = self.obj_mem_builder(output_tokens, image_size=(h, w))
        #     else:
        #         od_memory, od_pos, od_mask, od_xy = None, None, None, None

        # 5) object->gaze 跨注意：用对象记忆条件化“最后一层”的 gaze tokens  ===========
        if od_memory is not None:
            # K/V：对象记忆 + 位置，维度适配到 token_dim
            kv = od_memory if od_pos is None else (od_memory + od_pos)               # [B, L, Cobj]
            kv = self.obj_mem_ln(self.obj_mem_adapter(kv))                            # [B, L, token_dim]

            # Q：取最后一层输出里的 gaze 段作为查询（保持 batch_first）
            q = output_tokens[-1][:, t : t + n, :]                                    # [B, N, token_dim]

            # ---- RPE: 构造图像token网格 & 人头中心（归一化到[0,1]）----
            # ht = h // self.patch_size
            # wt = w // self.patch_size
            # assert ht * wt == t, "token数不匹配"
            # yy, xx = torch.meshgrid(
            #     torch.linspace(0.5/ht, 1-0.5/ht, ht, device=image_tokens.device),
            #     torch.linspace(0.5/wt, 1-0.5/wt, wt, device=image_tokens.device),
            #     indexing='ij'
            # )
            # grid_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)   # [T,2]

            # 若 head_bboxes 不是中心点，请先转中心并归一化；此处假设前两维即为 (cx,cy) in [0,1]
            head_centers = x["head_centers"].clamp(0,1)               # [B,N,2]
            # 计算每头偏置并 reshape 成 MHA 可接受的mask形状
            bias = self.rel_bias(od_xy, head_centers)                       # [B,H,N,T]                                      # 门控
            bias = bias.reshape(b * self.encoder_num_heads, n, kv.size(1))             # (B*H, N, T)          
            attn_out, _ = self.obj_xattn(q, kv, kv, key_padding_mask=od_mask, attn_mask=bias)         # [B, N, token_dim]
            q = self.obj_ln1(q + attn_out)
            q_ffn = self.obj_ffn(q)
            gaze_tokens_cond = self.obj_ln2(q + q_ffn)                                # [B, N, token_dim]

            # 用条件化后的 gaze tokens 覆盖最后一层的 gaze 段
            last = output_tokens[-1]
            output_tokens[-1] = torch.cat(
                [last[:, :t, :], gaze_tokens_cond, last[:, t + n :, :]],
                dim=1
            )
            # 同步覆盖 DPT 的 hooks 层，保证各尺度都读到条件化的人特定 token
            if hasattr(self, "decoder_hooks"):
                for hidx in self.decoder_hooks:
                    layer_tokens = output_tokens[hidx]
                    output_tokens[hidx] = torch.cat(
                        [layer_tokens[:, :t, :], gaze_tokens_cond, layer_tokens[:, t + n :, :]],
                        dim=1
                    )
        else:
            gaze_tokens_cond = gaze_tokens  # 回退：不做跨注意

        # Keep only gaze tokens (discard image tokens)
        output_gaze_tokens = output_tokens[-1][:, t : t + n, :].reshape(b * n, -1)

        # Decode Heatmap =====================================================
        hm_decoder_input = {"input": output_tokens, "image_size": (h, w), "num_people": n}
        gaze_hm = self.heatmap_decoder(hm_decoder_input)  # for Conditional DPT

        # Decode InOut ====================================================
        inout_decoder_input = torch.cat([output_gaze_tokens, gaze_tokens.view(b * n, -1)], dim=1)  # (b*n, 2*d)
        inout = self.inout_decoder(inout_decoder_input)  # (b*n, 1)
        inout = inout.view(b, n, -1)  # (b, n, 1)
        boxes = self.dino_det_out["pred_boxes"]  # [B, Q, 4]
        # boxes = x['target'][0]['boxes'].unsqueeze(0)
        dino_out = self.dino_det_out
        boxes = dino_out["pred_boxes"]       # [B, Q, 4]
        logits = dino_out["pred_logits"]     # [B, Q, num_classes]
        prob = logits.sigmoid()                  # [Q, num_classes]
        prob_no_bg = prob[:,:,:-1]
        scores, classes = prob_no_bg.max(dim=-1)    # [Q], [Q]

        score_thresh = 0.5
        topk = 100

        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        classes = classes[keep]

        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]
        scores = scores[order]
        classes = classes[order]

        boxes = boxes[:topk]
        scores = scores[:topk]
        classes = classes[:topk]

        bbox_preds = []
        bbox_preds.append({
            "bbox": boxes,                          # [1, 4]
            "score": scores,                        # [1]
            "class": classes,})
        # for i in range(b):
        #     # === Step 1. 转 xyxy ===
        #     candidate_boxes = boxes[i].detach().cpu()   # [Q, 4]
        #     candidate_boxes_xyxy = torch.zeros_like(candidate_boxes)
        #     candidate_boxes_xyxy[:, 0] = candidate_boxes[:, 0] - candidate_boxes[:, 2] / 2  # x1
        #     candidate_boxes_xyxy[:, 1] = candidate_boxes[:, 1] - candidate_boxes[:, 3] / 2  # y1
        #     candidate_boxes_xyxy[:, 2] = candidate_boxes[:, 0] + candidate_boxes[:, 2] / 2  # x2
        #     candidate_boxes_xyxy[:, 3] = candidate_boxes[:, 1] + candidate_boxes[:, 3] / 2  # y2

        #     # === Step 2. 得分和类别（去背景） ===
        #     prob = logits[i].sigmoid()                  # [Q, num_classes]
        #     prob_no_bg = prob[:, :-1]
        #     scores, classes = prob_no_bg.max(dim=-1)    # [Q], [Q]

        #     # === Step 3. 映射到 heatmap 分辨率 ===
        #     Hh, Wh = gaze_hm.shape[-2:]
        #     candidate_boxes_xyxy[:, [0, 2]] *= Wh
        #     candidate_boxes_xyxy[:, [1, 3]] *= Hh

        #     # === Step 4. 根据 gaze heatmap 选框 ===
        #     gaze_hm_i = gaze_hm[i, -1].detach().cpu()
        #     selected = select_gaze_target_bbox(gaze_hm_i, candidate_boxes_xyxy, topk=1, scores=scores)[0]

        #     idx = selected["index"]
        #     score = scores[idx].unsqueeze(0)           # Tensor [1]
        #     cls = classes[idx].float().unsqueeze(0)    # Tensor [1]

        #     # === Step 5. 归一化 bbox 到 [0,1] ===
        #     bbox = torch.tensor(selected["bbox"], dtype=torch.float32)
        #     bbox[[0, 2]] /= Wh
        #     bbox[[1, 3]] /= Hh
        #     bbox = bbox.clamp(0.0, 1.0)  # [4]

        #     # === Step 6. 构建 tensor 属性字典 ===
        #     bbox_preds.append({
        #         "bbox": bbox.unsqueeze(0),                          # [1, 4]
        #         "score": score,                        # [1]
        #         "class": cls,                          # [1]
        #         "image_idx": torch.tensor([i], dtype=torch.long)  # [1]
        #     })

        # ✅ bbox_preds 是长度为 B 的列表，元素都是 tensor 字典
        return gaze_vec, gaze_hm, inout, self.dino_det_out, bbox_preds



# ==================================================================================================================== #
#                                                   SHARINGAN BLOCKS                                                   #
# ==================================================================================================================== #


# ****************************************************** #
#                CONDITIONAL DPT DECODER                 #
# ****************************************************** #
class ConditionalDPTDecoder(nn.Module):
    def __init__(
        self,
        patch_size: Union[int, Tuple[int, int]] = 16,
        hooks: List[int] = [2, 5, 8, 11],
        hidden_dims: List[int] = [96, 192, 384, 768],
        token_dim: int = 768,
        feature_dim: int = 128,
        use_bn: bool = True,
    ):
        super().__init__()

        self.patch_size = pair(patch_size)
        self.hooks = hooks
        self.token_dim = token_dim
        self.hidden_dims = hidden_dims
        self.feature_dim = feature_dim
        self.use_bn = use_bn

        self.patch_h = self.patch_size[0]
        self.patch_w = self.patch_size[1]

        assert len(hooks) <= 4, f"The argument hooks can't have more than 4 elements."
        self.factors = [4, 8, 16, 32][-len(hooks) :]
        self.reassemble_blocks = nn.ModuleDict(
            {
                f"r{factor}": Reassemble(factor, hidden_dims[idx], feature_dim=feature_dim, token_dim=token_dim)
                for idx, factor in enumerate(self.factors)
            }
        )

        self.fusion_blocks = nn.ModuleDict(
            {
                f"f{factor}": FusionBlock(feature_dim, use_bn=use_bn)
                for idx, factor in enumerate(self.factors)
            }
        )

        self.gaze_projs = nn.ModuleDict(
            {
                f"g{factor}": nn.Linear(token_dim, feature_dim, bias=True)
                for idx, factor in enumerate(self.factors)
            }
        )

        self.head = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(feature_dim // 2, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        n = x["num_people"]
        img_h, img_w = x["image_size"]
        feat_h = img_h // self.patch_h
        feat_w = img_w // self.patch_w
        t = feat_h * feat_w  # num tokens

        # Retrieve intermediate encoder activations
        layers = x["input"]
        layers = [layers[hook] for hook in self.hooks]

        # Filter output tokens
        img_layers = [tokens[:, 0:t, :] for tokens in layers]  # [(b, t, d) ...]
        gaze_layers = [tokens[:, t : t + n, :] for tokens in layers]  # [(b, n, d) ...]
        b, _, _ = gaze_layers[-1].shape

        # Reshape tokens into spatial representation
        img_layers = [einops.rearrange(l, "b (fh fw) d -> b d fh fw", fh=feat_h, fw=feat_w) for l in img_layers]

        # Apply reassemble and fusion blocks
        for idx, (factor, img_layer, gaze_layer) in enumerate(
            zip(self.factors[::-1], img_layers[::-1], gaze_layers[::-1])
        ):
            f = self.reassemble_blocks[f"r{factor}"](img_layer)
            _, d, h, w = f.shape
            g = self.gaze_projs[f"g{factor}"](gaze_layer)  # (b, n, d) > # (b, n, d')
            f = torch.einsum("bdhw,bnd->bndhw", f, g).view(-1, self.feature_dim, h, w)  # (b, n, d', H/32, W/32) > (b*n, d', H/32, W/32)
            if idx == 0:
                z = self.fusion_blocks[f"f{factor}"](f)  # (b*n, d', H/f, W/f)
            else:
                z = self.fusion_blocks[f"f{factor}"](f, z)  # (b*n, d', H/f, W/f)

        # Apply prediction head and downscale (224 > 64)
        z = self.head(z)  # (b*n, d', H/2, W/2) > (b*n, 1, H/2, W/2)
        z = F.interpolate(z, size=(64, 64), mode="bilinear", align_corners=False)  # (b*n, 1, H, W) > (b*n, 1, 64, 64)
        z = z.view(b, n, 64, 64)  # (b*n, 1, 64, 64) > (b, n, 64, 64)
        return z


class Interpolate(nn.Module):
    """Interpolation module."""

    def __init__(self, scale_factor, mode, align_corners=False):
        """Init.
        Args:
            scale_factor (float): scaling
            mode (str): interpolation mode
        """
        super(Interpolate, self).__init__()

        self.interp = nn.functional.interpolate
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        """Forward pass.
        Args:
            x (tensor): input
        Returns:
            tensor: interpolated data
        """
        x = self.interp(x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners)
        return x

    def __repr__(self):
        return f"Interpolate(scale_factor={self.scale_factor}, mode={self.mode}, align_corners={self.align_corners})"


class Reassemble(nn.Module):
    def __init__(self, factor, hidden_dim, feature_dim=256, token_dim=768):
        super().__init__()

        assert factor in [4, 8, 16, 32], f"Argument `factor` not supported. Choose from [0.5, 4, 8, 16, 32]."
        self.factor = factor
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        self.token_dim = token_dim

        if factor == 4:
            self.resample = nn.Sequential(
                nn.Conv2d(token_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
                nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=0, bias=True),
            )
            self.proj = nn.Conv2d(hidden_dim, feature_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        elif factor == 8:
            self.resample = nn.Sequential(
                nn.Conv2d(token_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
                nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=2, stride=2, padding=0, bias=True),
            )
            self.proj = nn.Conv2d(hidden_dim, feature_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        elif factor == 16:
            self.resample = nn.Sequential(
                nn.Conv2d(token_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
            )
            self.proj = nn.Conv2d(hidden_dim, feature_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        elif factor == 32:
            self.resample = nn.Sequential(
                nn.Conv2d(token_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=True),
            )
            self.proj = nn.Conv2d(hidden_dim, feature_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)

    def forward(self, x):
        x = self.resample(x)
        x = self.proj(x)
        return x


class ResidualConvUnit(nn.Module):
    """Residual convolution module."""

    def __init__(self, feature_dim, use_bn=False):
        """Init.
        Args:
            features (int): dimension of feature maps
            use_bn (bool): whether to use batch normalization in the Residual Conv Units.
        """
        super().__init__()

        self.feature_dim = feature_dim
        self.use_bn = use_bn

        modules = nn.ModuleList(
            [
                nn.ReLU(inplace=False),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=3, stride=1, padding=1, bias=(not self.use_bn)),
                nn.ReLU(inplace=False),
                nn.Conv2d(feature_dim, feature_dim, kernel_size=3, stride=1, padding=1, bias=(not self.use_bn)),
            ]
        )
        if self.use_bn:
            modules.insert(2, nn.BatchNorm2d(feature_dim))
            modules.insert(5, nn.BatchNorm2d(feature_dim))
        self.residual_module = nn.Sequential(*modules)

    def forward(self, x):
        z = self.residual_module(x)
        return z + x


class FusionBlock(nn.Module):
    def __init__(self, feature_dim, use_bn=False):
        super().__init__()

        self.feature_dim = feature_dim
        self.use_bn = use_bn

        self.rcu1 = ResidualConvUnit(feature_dim, use_bn=use_bn)
        self.rcu2 = ResidualConvUnit(feature_dim, use_bn=use_bn)
        self.resample = Interpolate(2, "bilinear", align_corners=True)
        self.proj = nn.Conv2d(feature_dim, feature_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, *xs):
        assert (1 <= len(xs) <= 2), f"Can only accept inputs of length <= 2. Received len(xs)={len(xs)}"

        z = self.rcu1(xs[0])
        if len(xs) == 2:
            z = z + xs[1]
        z = self.rcu2(z)
        z = self.resample(z)
        z = self.proj(z)

        return z


# ****************************************************** #
#                     LINEAR DECODER                     #
# ****************************************************** #
class ResidualLinearBlock(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=384, output_dim=192):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=False)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.res_fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        z = torch.relu(self.bn1(self.fc1(x)))
        o = torch.relu(self.bn2(self.fc2(z)) + self.res_fc(x))
        return o


class LinearDecoder(nn.Module):
    def __init__(
        self,
        input_dim=768,
        hidden_dims=[384, 192, 96, 48],
        output_dim=2,
        use_sigmoid=True,
    ):
        super().__init__()

        self.use_sigmoid = use_sigmoid
        self.block1 = ResidualLinearBlock(input_dim=input_dim, hidden_dim=hidden_dims[0], output_dim=hidden_dims[1])
        self.block2 = ResidualLinearBlock(input_dim=hidden_dims[1], hidden_dim=hidden_dims[2], output_dim=hidden_dims[3])
        self.fc = nn.Linear(hidden_dims[3], output_dim)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.fc(x)
        if self.use_sigmoid:
            x = torch.sigmoid(x)
        return x


# ****************************************************** #
#                      GAZE ENCODER                      #
# ****************************************************** #
class GazeEncoder(nn.Module):
    def __init__(self, token_dim=768, feature_dim=512):
        super().__init__()

        self.feature_dim = feature_dim
        self.token_dim = token_dim

        base = models.resnet18(weights=None)  # type: ignore
        self.backbone = nn.Sequential(*list(base.children())[:-1])

        dummy_head = torch.empty((1, 3, 224, 224))
        dummy_head = self.backbone(dummy_head)
        embed_dim = dummy_head.size(1)

        self.gaze_proj = nn.Sequential(
            nn.Linear(embed_dim, token_dim),
            nn.ReLU(inplace=True),
            nn.Linear(token_dim, token_dim),
        )
        self.pos_proj = nn.Linear(4, token_dim)

        self.gaze_predictor = nn.Sequential(
            nn.Linear(embed_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, 2),  # 2 = number of outputs (x, y) unit vector
            nn.Tanh(),
        )

        # Initialize weights
        # self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, head, head_bbox):
        b, n, p = head_bbox.shape
        b, n, c, h, w = head.shape

        head_bbox_emb = self.pos_proj(head_bbox.view(-1, p))  # (b*n, token_dim)
        gaze_emb = self.backbone(head.view(-1, c, h, w)).flatten(1, -1) # (b*n, embed_dim)

        gaze_token = self.gaze_proj(gaze_emb) + head_bbox_emb  # (b*n, token_dim)
        gaze_token = gaze_token.view(b, n, -1) # (b, n, token_dim)

        gaze_vec = self.gaze_predictor(gaze_emb)  # (b*n, 2)
        gaze_vec = F.normalize(gaze_vec, p=2, dim=1)  # normalize to unit vector
        gaze_vec = gaze_vec.view(b, n, -1)  # (b, n, 2)

        return gaze_token, gaze_vec


# ****************************************************** #
#                      VIT ENCODER                       #
# ****************************************************** #
class ViTEncoder(nn.Module):
    def __init__(
        self,
        num_global_tokens: int = 1,
        token_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        use_qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        # Add global tokens
        self.num_global_tokens = num_global_tokens
        self.global_tokens = nn.Parameter(torch.zeros(1, num_global_tokens, token_dim))
        nn.init.trunc_normal_(self.global_tokens, std=0.02)

        # Add encoder layers
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.encoder = nn.Sequential(
            *[
                TransformerBlock(
                    dim=token_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_qkv_bias=use_qkv_bias,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[i],
                )
                for i in range(depth)
            ]
        )

        # Initialize weights
        self.apply(self._init_weights)
        # Initialize the weights of Q, K, V separately
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and ("qkv" in name):
                val = math.sqrt(6.0 / float(m.weight.shape[0] // 3 + m.weight.shape[1]))
                nn.init.uniform_(m.weight, -val, val)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def __len__(self):
        return len(self.encoder)

    def forward(self, input_tokens: torch.Tensor, return_all_layers: bool = True):

        # Add global tokens to input tokens
        global_tokens = einops.repeat(self.global_tokens, "() n d -> b n d", b=len(input_tokens))
        input_tokens = torch.cat([input_tokens, global_tokens], dim=1)

        # Pass tokens through Transformer
        if not return_all_layers:
            encoder_tokens = self.encoder(input_tokens)
        else:
            # Optionally access every intermediate layer
            encoder_tokens = []
            tokens = input_tokens
            for block in self.encoder:
                tokens = block(tokens)
                encoder_tokens.append(tokens)

        return encoder_tokens


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        use_qkv_bias=False,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, use_qkv_bias=use_qkv_bias, attn_drop_rate=attn_drop_rate, proj_drop_rate=drop_rate)
        self.drop_path = (DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity())
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(in_features=dim, hidden_features=int(dim * mlp_ratio), drop_rate=drop_rate)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop_rate=0.0):
        super().__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        use_qkv_bias=False,
        attn_drop_rate=0.0,
        proj_drop_rate=0.0,
    ):
        super().__init__()

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=use_qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_rate)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return "p={}".format(self.drop_prob)


# ****************************************************** #
#                SPATIAL INPUT TOKENIZER                 #
# ****************************************************** #
class SpatialInputTokenizer(nn.Module):
    """Tokenizer for spatial inputs, like images or heatmaps.
    Creates tokens from patches over the input image.

    :param num_channels: Number of input channels of the image/feature map
    :param stride_level: Stride level compared to the full-sized image (e.g. 4 for 1/4th the size of the image).
    :param patch_size: Int or tuple of the patch size over the full image size. Patch size for smaller inputs will be computed accordingly.
    :param token_dim: Dimension of output tokens.
    :param use_sincos_pos_emb: Set to True (default) to use fixed 2D sin-cos positional embeddings.
    :param is_learnable_pos_emb: Set to True to learn positional embeddings instead.
    :param image_size: Default image size. Used to initialize size of positional embeddings.
    """

    def __init__(
        self,
        num_channels: int,
        stride_level: int,
        patch_size: Union[int, Tuple[int, int]],
        token_dim: int = 768,
        use_sincos_pos_emb: bool = True,
        is_learnable_pos_emb: bool = False,
        image_size: Union[int, Tuple[int]] = 224,
    ):

        super().__init__()
        self.num_channels = num_channels
        self.stride_level = stride_level
        self.patch_size = pair(patch_size)
        self.token_dim = token_dim
        self.use_sincos_pos_emb = use_sincos_pos_emb
        self.is_learnable_pos_emb = is_learnable_pos_emb
        self.image_size = pair(image_size)
        self.num_patches = (self.image_size[0] // self.patch_size[0]) * (self.image_size[1] // self.patch_size[1])

        self.P_H = max(1, self.patch_size[0] // stride_level)
        self.P_W = max(1, self.patch_size[1] // stride_level)

        self._init_pos_emb()
        self.proj = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.token_dim,
            kernel_size=(self.P_H, self.P_W),
            stride=(self.P_H, self.P_W),
        )

    def _init_pos_emb(self):
        # Fixed-size positional embeddings. Can be interpolated to different input sizes
        h_pos_emb = self.image_size[0] // (self.stride_level * self.P_H)
        w_pos_emb = self.image_size[1] // (self.stride_level * self.P_W)

        if self.use_sincos_pos_emb:
            self.pos_emb = build_2d_sincos_posemb(h=h_pos_emb, w=w_pos_emb, embed_dim=self.token_dim)
            self.pos_emb = nn.Parameter(self.pos_emb, requires_grad=self.is_learnable_pos_emb)
        else:
            self.pos_emb = nn.Parameter(torch.zeros(1, self.token_dim, h_pos_emb, w_pos_emb))
            nn.init.trunc_normal_(self.pos_emb, mean=0.0, std=0.02, a=-2.0, b=2.0)

    def forward(self, x):
        # input.shape = BxCxHxW >> output.shape = BxNxD (where N=n_tokens, D=token_dim)

        B, C, H, W = x.shape

        assert (H % self.P_H == 0) and (W % self.P_W == 0), f"Image size {H}x{W} must be divisible by patch size {self.P_H}x{self.P_W}"
        N_H, N_W = H // self.P_H, W // self.P_W  # Number of patches in height and width

        # Create tokens [B, C, PH, PW] >> [B, D, H, W] >> [B, (H*W), D]
        x_tokens = einops.rearrange(self.proj(x), "b d h w -> b (h w) d")

        # Create positional embedding
        x_pos_emb = F.interpolate(self.pos_emb, size=(N_H, N_W), mode="bicubic", align_corners=False)
        x_pos_emb = einops.rearrange(x_pos_emb, "b d h w -> b (h w) d")

        # Add patches and positional embeddings
        x = x_tokens + x_pos_emb

        return x

# class DINOEncoderAdapter(nn.Module):
#     def __init__(self, dino_cfg, out_dim=256):
#         super().__init__()
#         from DINO.models.dino.backbone import build_backbone 
#         from DINO.models.dino.deformable_transformer import build_deformable_transformer
#         self.backbone = build_backbone(dino_cfg)
#         self.transformer = build_deformable_transformer(dino_cfg)
#         self.proj = nn.Linear(dino_cfg.MODEL.DIM, out_dim)  # 若维度不同，做线性适配

#     def forward(self, images: torch.Tensor):
#         """
#         images: [B, 3, H, W]
#         返回 (od_memory, od_pos, od_mask) 与上面 ObjectMemoryBuilder 一致
#         """
#         # 1) 提取多尺度特征 (list of [B, C, Hi, Wi]) 与 mask
#         srcs, masks, pos_embeds = self.backbone(images)

#         # 2) 送入 encoder，得到 memory（通常是 list -> flatten）
#         src_flatten, mask_flatten, pos_flatten, spatial_shapes, level_start_index, valid_ratios = \
#             flatten_multi_level(srcs, masks, pos_embeds)  # 你可自己写个工具函数

#         memory = self.transformer.encoder(
#             src_flatten, spatial_shapes, level_start_index, valid_ratios, key_padding_mask=mask_flatten, pos=pos_flatten
#         )  # [B, L, Cenc]

#         od_memory = self.proj(memory)                # [B, L, 256] -> 与 Sharingan 的 object_memory_dim 一致
#         od_pos    = self.proj(pos_flatten)           # [B, L, 256]
#         od_mask   = mask_flatten                     # [B, L] (bool)
#         return od_memory, od_pos, od_mask

class ObjectMemoryBuilder(nn.Module):
    """
    从 ViT encoder 的 token（在 hooks 层位）重建多尺度特征，形成：
      - od_memory: [B, L, Cobj]
      - od_pos:    [B, L, Cobj]  (2D正余弦位置编码)
      - od_mask:   [B, L]        (全 False，表示无 padding)
    其中 L = sum_i (Hi * Wi)，i 对应 1/32,1/16,1/8,1/4 多尺度。
    """
    def __init__(
        self,
        token_dim: int,
        object_memory_dim: int,
        hooks: List[int],
        hidden_dims: List[int],
        patch_size: Union[int, Tuple[int, int]] = 16,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.obj_dim = object_memory_dim
        self.hooks = hooks
        self.patch_size = pair(patch_size)
        # 与 ConditionalDPTDecoder 一致的尺度顺序
        self.factors = [4, 8, 16, 32][-len(hooks):]

        # 用与 DPT 相同的 Reassemble，把 token->多尺度特征图
        self.reassemble_blocks = nn.ModuleDict(
            {
                f"r{factor}": Reassemble(
                    factor=factor,
                    hidden_dim=hidden_dims[idx],
                    feature_dim=self.obj_dim,   # 注意：这里直接输出到 object_memory_dim
                    token_dim=self.token_dim,
                )
                for idx, factor in enumerate(self.factors)
            }
        )

    @torch.no_grad()
    def _build_pos(self, B: int, H: int, W: int, device, dtype):
        # 正余弦位置编码，维度对齐到 obj_dim
        pos = build_2d_sincos_posemb(h=H, w=W, embed_dim=self.obj_dim).to(device=device, dtype=dtype)  # [1, C, H, W]
        return pos.expand(B, -1, -1, -1)  # [B, C, H, W]

    def forward(self, encoder_layers: List[torch.Tensor], image_size: Tuple[int, int]):
        """
        encoder_layers: ViT 每一层输出（ViTEncoder(..., return_all_layers=True)）
        image_size: (Himg, Wimg)
        """
        img_h, img_w = image_size
        patch_h, patch_w = self.patch_size
        feat_h = img_h // patch_h
        feat_w = img_w // patch_w
        t = feat_h * feat_w  # 每层图像 token 数

        selected = [encoder_layers[hook] for hook in self.hooks]  # [B, T+N+G, D]
        img_layers = [tok[:, 0:t, :] for tok in selected]         # 只取图像 tokens
        img_layers = [
            einops.rearrange(l, "b (fh fw) d -> b d fh fw", fh=feat_h, fw=feat_w)
            for l in img_layers
        ]  # -> [B, D, FeatH, FeatW]

        feats, poss, masks, xys = [], [], [], []

        # 与 DPT 相同：从深到浅（例如 factors = [4, 8, 16, 32]，逆序后 32,16,8,4）
        for factor, img_layer in zip(self.factors[::-1], img_layers[::-1]):
            f = self.reassemble_blocks[f"r{factor}"](img_layer)   # [B, Cobj, H, W]
            B, C, H, W = f.shape
            pos = self._build_pos(B, H, W, f.device, f.dtype)     # [B, Cobj, H, W]

            # 1) 展平 feats/pos/mask（保持与现有顺序一致）
            feats.append(einops.rearrange(f,   "b c h w -> b (h w) c"))   # [B, H*W, Cobj]
            poss.append(einops.rearrange(pos, "b c h w -> b (h w) c"))    # [B, H*W, Cobj]
            masks.append(torch.zeros(B, H*W, dtype=torch.bool, device=f.device))

            # 2) 生成该尺度下每个槽的归一化中心坐标 [B, H*W, 2]
            #    注意：使用网格“中心点”，范围 [0,1]，并用与 feats 相同的展平顺序
            yy, xx = torch.meshgrid(
                torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=f.device),
                torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=f.device),
                indexing="ij",
            )  # yy/xx: [H, W]
            xy = torch.stack([xx, yy], dim=-1)                              # [H, W, 2]
            xy = einops.rearrange(xy, "h w c -> (h w) c").unsqueeze(0)      # [1, H*W, 2]
            xy = xy.expand(B, -1, -1).contiguous()                           # [B, H*W, 2]
            xys.append(xy)

        # 3) 按相同顺序拼接为最终序列长度 L
        od_memory = torch.cat(feats, dim=1)   # [B, L, Cobj]
        od_pos    = torch.cat(poss,  dim=1)   # [B, L, Cobj]
        od_mask   = torch.cat(masks, dim=1)   # [B, L]
        od_xy     = torch.cat(xys,   dim=1)   # [B, L, 2]   <-- 你要的坐标

        return od_memory, od_pos, od_mask, od_xy


class RelPosBias(nn.Module):
    def __init__(self, num_heads, hidden=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_heads)
        )

    def forward(self, key_xy, gaze_xy):
        # key_xy: [B,L,2]   gaze_xy: [B,N,2]
        B, L, _ = key_xy.shape
        N = gaze_xy.shape[1]
        delta = gaze_xy.unsqueeze(2) - key_xy.unsqueeze(1)         # [B,N,L,2]
        r = (delta[...,0]**2 + delta[...,1]**2).clamp_(1e-6).sqrt_().log()  # [B,N,L]
        feat = torch.stack([delta[...,0], delta[...,1], r], dim=-1)         # [B,N,L,3]
        bias = self.mlp(feat)                                               # [B,N,L,H]
        return bias.permute(0, 3, 1, 2).contiguous()  # [B,H,N,L]

class DINOAdapter(nn.Module):
    def __init__(self, dino_cfg, out_dim=256, use_decoder_objects=True, topk=100, score_thr=0.3):
        super().__init__()
        self.backbone = build_backbone(dino_cfg)
        self.transformer = build_deformable_transformer(dino_cfg)
        self.out_dim = out_dim
        self.use_decoder_objects = use_decoder_objects
        self.topk = topk
        self.score_thr = score_thr

        self.mem_proj = nn.Linear(dino_cfg.hidden_dim, out_dim)
        self.pos_proj = nn.Linear(dino_cfg.hidden_dim, out_dim)

        # 下面两行依你的 DINO 实现而定：有的模型把 head 挂在 self.transformer 外层
        self.class_embed = self.transformer.decoder.class_embed   # [Q,C]→[Q,num_classes]
        self.bbox_embed  = self.transformer.decoder.bbox_embed    # [Q,C]→[Q,4] (cx,cy,w,h in [0,1])

    @torch.no_grad()
    def forward(self, images):
        # 1) 多尺度 backbone
        srcs, pos_embeds = self.backbone(images)
        masks = [torch.zeros((s.tensors.shape[0], s.tensors.shape[2], s.tensors.shape[3]), 
                            dtype=torch.bool, device=s.device) for s in srcs]
        srcs_new = []
        for l in range(len(srcs)):
            src = self.input_proj[l](features[-1].tensors)
        # 2) 展平到序列
        src_flatten, mask_flatten, pos_flatten, spatial_shapes, level_start_index, valid_ratios = \
            flatten_multi_level(srcs, masks, pos_embeds)

        # 3) Encoder
        memory = self.transformer.encoder(
            src_flatten, spatial_shapes, level_start_index, valid_ratios,
            key_padding_mask=mask_flatten, pos=pos_flatten
        )  # [B,L,Cenc]

        od_memory = self.mem_proj(memory)       # [B,L,out_dim]
        od_pos    = self.pos_proj(pos_flatten)  # [B,L,out_dim]
        od_mask   = mask_flatten                # [B,L] (bool)

        # 构造每个 memory 槽中心坐标（归一化）
        B = od_memory.size(0)
        coords = []
        for (Hi, Wi) in spatial_shapes.tolist():
            yy, xx = torch.meshgrid(
                torch.linspace(0.5/Hi, 1-0.5/Hi, Hi, device=od_memory.device),
                torch.linspace(0.5/Wi, 1-0.5/Wi, Wi, device=od_memory.device),
                indexing='ij'
            )
            xy = torch.stack([xx, yy], dim=-1).reshape(1, Hi*Wi, 2).expand(B,-1,-1)
            coords.append(xy)
        od_xy = torch.cat(coords, dim=1)  # [B,L,2]

        det_out = None
        if self.use_decoder_objects:
            # 4) Decoder（获得对象查询）
            hs, _ = self.transformer.decoder(
                memory, spatial_shapes, level_start_index, valid_ratios,
                key_padding_mask=mask_flatten, pos=pos_flatten
            )  # hs: [num_layers,B,Q,Cenc]
            q = hs[-1]                                      # [B,Q,Cenc]
            logits = self.class_embed(q)                    # [B,Q,num_classes]
            boxes  = self.bbox_embed(q).sigmoid()           # [B,Q,4] (cx,cy,w,h)
            probs  = logits.softmax(-1)[..., :-1]           # 去背景
            scores, labels = probs.max(-1)                  # [B,Q], [B,Q]

            # 选 topk（每个 batch 独立）
            K = min(self.topk, q.size(1))
            topk_scores, topk_idx = torch.topk(scores, k=K, dim=1)
            topk_boxes  = boxes.gather(1, topk_idx.unsqueeze(-1).repeat(1,1,4))
            topk_labels = labels.gather(1, topk_idx)
            topk_probs  = probs.gather(1, topk_idx.unsqueeze(-1).repeat(1,1,probs.size(-1)))
            det_out = {
                "queries": q.gather(1, topk_idx.unsqueeze(-1).repeat(1,1,q.size(-1))),  # [B,K,Cenc]
                "boxes":   topk_boxes,    # [B,K,4]
                "scores":  topk_scores,   # [B,K]
                "labels":  topk_labels,   # [B,K]
                "class_probs": topk_probs # [B,K,num_classes]
            }

        return od_memory, od_pos, od_mask, od_xy, det_out

def flatten_multi_level(
    srcs: List[torch.Tensor],
    masks: Optional[List[torch.Tensor]] = None,
    pos_embeds: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Args:
        srcs:       list of [B, C, Hi, Wi]，多尺度特征（从 backbone 出来）
        masks:      list of [B, Hi, Wi] (bool)，True=padding，False=有效像素；若 None 将自动创建全 False
        pos_embeds: list of [B, C, Hi, Wi]，与每个 src 对齐；若 None 将按 2D sin-cos 生成

    Returns:
        src_flatten:   [B, sum(Hi*Wi), C]
        mask_flatten:  [B, sum(Hi*Wi)] (bool)
        pos_flatten:   [B, sum(Hi*Wi), C]
        spatial_shapes:[L, 2]，每层的 (Hi, Wi)
        level_start_index: [L]，每层在拼接序列中的起始 index
        valid_ratios:  [B, L, 2]，每层 (valid_w_ratio, valid_h_ratio)

    说明：
    - 输出张量的 level 顺序与传入的 srcs 顺序一致（通常从低分辨率到高分辨率，或反之，保持一致即可）。
    - mask 的语义遵循 Deformable-DETR：True 表示 padding（无效），False 表示有效像素。
    """
    assert isinstance(srcs, (list, tuple)) and len(srcs) > 0, "srcs must be a non-empty list of tensors"
    L = len(srcs)
    B, C, H0, W0 = srcs[0].tensors.shape

    # 准备 masks
    if masks is None:
        masks = [torch.zeros((B, s.shape[2], s.shape[3]), dtype=torch.bool, device=srcs[0].device) for s in srcs]
    else:
        assert len(masks) == L and all(m.dtype == torch.bool for m in masks), "masks must be bool and match srcs length"

    # 准备 pos_embeds（若未提供，按 2D sin-cos 生成，与各层 C/空间尺寸一致）
    if pos_embeds is None:
        from src.utils.common import build_2d_sincos_posemb  # 你工程里已有
        pos_embeds = []
        for s in srcs:
            B, C, H, W = s.tensors.shape
            pos = build_2d_sincos_posemb(h=H, w=W, embed_dim=C).to(device=s.device, dtype=s.dtype)  # [1, C, H, W]
            pos = pos.expand(B, -1, -1, -1)  # [B, C, H, W]
            pos_embeds.append(pos)
    else:
        assert len(pos_embeds) == L, "pos_embeds must match srcs length"

    src_flatten, mask_flatten, pos_flatten = [], [], []
    spatial_shapes = []

    for lvl in range(L):
        src = srcs[lvl]               # [B, C, Hi, Wi]
        mask = masks[lvl]             # [B, Hi, Wi] (bool)
        pos = pos_embeds[lvl]         # [B, C, Hi, Wi]
        B, C, H, W = src.tensors.shape

        spatial_shapes.append([H, W])

        # 展平为序列：HW 作为序列长度维度
        src = src.tensors.flatten(2).transpose(1, 2).contiguous()    # [B, HW, C]
        pos = pos.flatten(2).transpose(1, 2).contiguous()    # [B, HW, C]
        mask = mask.flatten(1).contiguous()                  # [B, HW]

        src_flatten.append(src)
        pos_flatten.append(pos)
        mask_flatten.append(mask)

    src_flatten  = torch.cat(src_flatten,  dim=1)  # [B, sum(HW), C]
    pos_flatten  = torch.cat(pos_flatten,  dim=1)  # [B, sum(HW), C]
    mask_flatten = torch.cat(mask_flatten, dim=1)  # [B, sum(HW)]

    spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)  # [L, 2]
    # 每层起始 index：例如 [0, H0W0, H0W0+H1W1, ...]
    level_elems = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).to(torch.long)
    level_start_index = torch.cat([level_elems.new_zeros(1), level_elems.cumsum(0)[:-1]], dim=0)   # [L]

    # 计算 valid ratios（假设 padding 在右与下）
    valid_ratios = torch.stack([get_valid_ratio(m) for m in masks], dim=1)  # [B, L, 2] -> (ratio_w, ratio_h)

    return src_flatten, mask_flatten, pos_flatten, spatial_shapes, level_start_index, valid_ratios


@torch.no_grad()
def get_valid_ratio(mask: torch.Tensor) -> torch.Tensor:
    """
    Deformable-DETR/DINO 用的有效比例估计。
    假设 padding 发生在右侧与下方（常见于把图片 pad 到多尺度特征能被整除的情况）。

    Args:
        mask: [B, H, W] (bool)  True=padding, False=有效

    Returns:
        ratios: [B, 2] = (valid_w_ratio, valid_h_ratio)
    """
    assert mask.dtype == torch.bool and mask.ndim == 3
    B, H, W = mask.shape
    # 有效像素统计（沿 height/width 方向，统计非 padding 的最大有效范围）
    # 参考官方实现：通过首列/首行统计有效行/列数量
    valid_H = (~mask).any(dim=2).float().sum(dim=1)  # 每个样本有效的行数
    valid_W = (~mask).any(dim=1).float().sum(dim=1)  # 每个样本有效的列数
    ratio_h = valid_H / float(H)
    ratio_w = valid_W / float(W)
    return torch.stack([ratio_w, ratio_h], dim=-1)   # [B, 2]