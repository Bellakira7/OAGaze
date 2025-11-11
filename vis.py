#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
demo.py — 单图推理：输入一张图片 → 生成注视热力图（不叠加原图）并保存“检测特征图”（均为原始分辨率）
"""

import os
import sys
import argparse
from types import SimpleNamespace
import yaml
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn.functional as F
import cv2  # NEW

# ========== 按你的工程改这里：导入你上面贴出的类 ==========
try:
    from src.modeling.sharingan import SharinganModule
except ModuleNotFoundError:
    print("[demo.py] 请将 'from src.modeling.sharingan import SharinganModule' 改为你工程中该类的真实文件名！")
    raise

IMG_MEAN = [0.44232, 0.40506, 0.36457]
IMG_STD  = [0.28674, 0.27776, 0.27995]


def colorize_u8(u8: np.ndarray, cmap_name: str = "JET") -> np.ndarray:
    """
    输入：0~255 的灰度 ndarray（H,W）
    输出：RGB 彩色 ndarray（H,W,3）
    """
    cmap = getattr(cv2, f"COLORMAP_{cmap_name.upper()}", cv2.COLORMAP_JET)
    bgr = cv2.applyColorMap(u8, cmap)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def _dict_to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _dict_to_ns(v) for k, v in obj.items()})
    elif isinstance(obj, list):
        return [_dict_to_ns(x) for x in obj]
    else:
        return obj

def _resolve_hydra_runtime_placeholders(d: dict):
    import os
    def _resolve(x):
        if isinstance(x, dict):
            return {k: _resolve(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_resolve(v) for v in x]
        if isinstance(x, str):
            return x.replace("${hydra:runtime.cwd}", os.getcwd())
        return x
    return _resolve(d)

def load_cfg_from_yaml(path: str) -> SimpleNamespace:
    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    raw = _resolve_hydra_runtime_placeholders(raw)
    ns = _dict_to_ns(raw)
    if not hasattr(ns, "data") or not hasattr(ns.data, "norm"):
        mean = IMG_MEAN
        std  = IMG_STD
        if not hasattr(ns, "data"):
            ns.data = SimpleNamespace()
        ns.data.norm = SimpleNamespace(mean=mean, std=std)
    if not hasattr(ns, "test"):
        ns.test = SimpleNamespace(batch_size=1, device=getattr(ns.train, "device", "cuda"))
    if not hasattr(ns, "val"):
        ns.val = SimpleNamespace(batch_size=1, device=getattr(ns.train, "device", "cuda"))
    if not hasattr(ns, "model"):
        ns.model = SimpleNamespace()
    if not hasattr(ns.model, "weights"):
        ns.model.weights = None
    return ns

def build_cfg(args) -> SimpleNamespace:
    if args.config is not None:
        cfg = load_cfg_from_yaml(args.config)
        if args.model_weights is not None:
            if not hasattr(cfg, 'model'):
                cfg.model = SimpleNamespace()
            cfg.model.weights = args.model_weights
        viz_dir = Path(args.out) / 'viz'
        if not hasattr(cfg, 'test'):
            cfg.test = SimpleNamespace()
        cfg.test.viz_dir = str(viz_dir)
        if not hasattr(cfg.test, 'viz_score_thr'):
            cfg.test.viz_score_thr = 0.3
        print('[config] Using weights from YAML:',
              '\n  multivit =', getattr(cfg.model.pretraining, 'multivit', None),
              '\n  gaze360  =', getattr(cfg.model.pretraining, 'gaze360', None),
              '\n  dino_ckpt=', getattr(cfg.dino, 'pretrained_path', None))
        return cfg

    cfg = SimpleNamespace()
    cfg.model = SimpleNamespace(
        weights = args.model_weights,
        pretraining = SimpleNamespace(
            multivit = args.multivit_weights,
            gaze360  = args.gaze360_weights,
        ),
        sharingan = SimpleNamespace(
            patch_size=16,
            token_dim=768,
            image_size=224,
            gaze_feature_dim=512,
            encoder_depth=12,
            encoder_num_heads=12,
            encoder_num_global_tokens=1,
            encoder_mlp_ratio=4.0,
            encoder_use_qkv_bias=True,
            encoder_drop_rate=0.0,
            encoder_attn_drop_rate=0.0,
            encoder_drop_path_rate=0.0,
            decoder_feature_dim=256,
            decoder_hooks=[2,5,8,11],
            decoder_hidden_dims=[96,192,384,768],
            decoder_use_bn=False,
        ),
    )
    cfg.experiment = SimpleNamespace(dataset='gooreal')
    cfg.data = SimpleNamespace(
        gf = SimpleNamespace(num_train_samples=10000),
        norm = SimpleNamespace(mean=IMG_MEAN, std=IMG_STD),
        stride = 1,
        vat = SimpleNamespace(num_train_samples=10000),
        cp  = SimpleNamespace(num_train_samples=10000),
    )
    cfg.train = SimpleNamespace(
        batch_size=1, epochs=1,
        freeze=SimpleNamespace(
            gaze_encoder=False,
            image_tokenizer=False,
            vit_encoder=False,
            gaze_decoder=False,
            inout_decoder=False,
        )
    )
    cfg.scheduler = SimpleNamespace(type='none', warmup_epochs=0)
    cfg.optimizer = SimpleNamespace(
        lr=SimpleNamespace(base=1e-4, gaze_encoder=1e-4, image_tokenizer=1e-4,
                           vit_encoder=1e-4, gaze_decoder=1e-4, inout_decoder=1e-4),
        weight_decay=0.05,
    )
    cfg.loss = SimpleNamespace(weight_heatmap=1.0, weight_angular=0.0, weight_bce=0.0, weight_gb=0.0)
    cfg.test = SimpleNamespace(viz_dir=str(Path(args.out) / 'viz'), viz_score_thr=0.3)
    cfg.dino = SimpleNamespace(
        enable=True,
        freeze=True,
        pretrained_path=args.dino_ckpt,
        hidden_dim=256,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
    )
    return cfg

def preprocess_image(image_path: str, image_size: int = 224, mean=IMG_MEAN, std=IMG_STD, device='cpu'):
    pil = Image.open(image_path).convert('RGB').resize((image_size, image_size), Image.BILINEAR)
    arr = np.array(pil).astype(np.float32) / 255.0
    arr = (arr - np.array(mean)) / np.array(std)
    ten = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).to(device)  # (1,3,H,W)
    return pil, ten

def make_dummy_head(pil_img: Image.Image, device='cpu'):
    W, H = pil_img.size
    w = int(0.4 * W)
    h = int(0.4 * H)
    cx = int(0.5 * W)
    cy = int(0.3 * H)
    x1 = max(0, cx - w//2); y1 = max(0, cy - h//2)
    x2 = min(W, cx + w//2); y2 = min(H, cy + h//2)
    head = pil_img.crop((x1, y1, x2, y2)).resize((224, 224), Image.BILINEAR)

    head_arr = np.array(head).astype(np.float32) / 255.0
    head_arr = (head_arr - np.array(IMG_MEAN)) / np.array(IMG_STD)
    head_t = torch.from_numpy(head_arr).permute(2,0,1).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,3,224,224)

    bbox = torch.tensor([ (cx/W), (cy/H), (w/W), (h/H) ], dtype=torch.float32, device=device).view(1,1,4)
    center = torch.tensor([ (cx/W), (cy/H) ], dtype=torch.float32, device=device).view(1,1,2)
    return head_t, bbox, center

def draw_boxes(pil: Image.Image, boxes_xyxy: torch.Tensor, scores: torch.Tensor = None, color=(255,0,0), width=3):
    img = pil.copy()
    drw = ImageDraw.Draw(img)
    W, H = img.size
    for i, b in enumerate(boxes_xyxy):
        x1,y1,x2,y2 = b.tolist()
        drw.rectangle([x1,y1,x2,y2], outline=color, width=width)
        # if scores is not None:
        #     txt = f"{float(scores[i]):.2f}"
        #     drw.text((x1+4, y1+4), txt, fill=color)
    return img

def feature_energy_map(od_memory: torch.Tensor, od_xy: torch.Tensor, out_size=(128,128)):
    assert od_memory.ndim == 3 and od_memory.size(0) == 1
    assert od_xy.ndim == 3 and od_xy.size(0) == 1
    H, W = out_size
    mem = od_memory[0]             # [L,C]
    xy  = od_xy[0].clamp(0,1)      # [L,2]
    energy = torch.linalg.norm(mem, dim=1)  # [L]
    grid = torch.zeros((H, W), dtype=torch.float32, device=mem.device)
    ys = (xy[:,1] * (H-1)).round().long().clamp(0, H-1)
    xs = (xy[:,0] * (W-1)).round().long().clamp(0, W-1)
    grid.index_put_((ys, xs), energy, accumulate=True)
    grid = grid - grid.min()
    if grid.max() > 0:
        grid = grid / grid.max()
    return (grid * 255).byte().cpu().numpy()

# ---------- NEW: 仅热力图着色，不叠加 ----------
def colorize_heatmap(hm: torch.Tensor, out_size_hw: tuple, cmap_name: str = "JET") -> Image.Image:
    """
    hm: (Hh,Wh) tensor，任意值域
    out_size_hw: (H, W) 输出尺寸（原图分辨率）
    返回：彩色热力图（RGB），不叠加原图
    """
    if hm.ndim == 3:
        hm = hm[0]
    H, W = out_size_hw
    hm = hm.detach().float().unsqueeze(0).unsqueeze(0)
    hm = F.interpolate(hm, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    hm = hm - hm.min()
    if hm.max() > 0:
        hm = hm / hm.max()
    hm_u8 = (hm * 255).byte().cpu().numpy()
    cmap_cv = getattr(cv2, f"COLORMAP_{cmap_name.upper()}", cv2.COLORMAP_JET)
    color = cv2.applyColorMap(hm_u8, cmap_cv)       # BGR
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)  # 转 RGB
    return Image.fromarray(color)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True, help='输入图片路径')
    ap.add_argument('--out', default='demo_out', help='输出目录')
    ap.add_argument('--model-weights', default=None, help='若提供整模型 Sharingan ckpt，将优先载入')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--config', type=str, default=None, help='YAML 配置文件路径（优先使用其中的参数）')
    ap.add_argument('--num-classes', type=int, default=81, help='(可选覆盖) 检测类别数，含背景')
    ap.add_argument('--num-queries', type=int, default=900, help='(可选覆盖) DINO 查询数')
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # 1) 构造配置 + 初始化模型（含 DINO）
    cfg = build_cfg(args)
    module = SharinganModule(cfg).to(device).eval()

    # 2) 读图与构造 batch（含一个“伪人头”）
    base_pil_full = Image.open(args.image).convert('RGB')
    H_full, W_full = base_pil_full.height, base_pil_full.width  # 原始分辨率
    base_pil_224, img_t = preprocess_image(args.image, image_size=int(cfg.model.sharingan.image_size),
                                           mean=getattr(cfg.data.norm, 'mean', IMG_MEAN),
                                           std=getattr(cfg.data.norm, 'std', IMG_STD), device=device)
    heads_t, head_bbox_t, head_center_t = make_dummy_head(base_pil_224, device=device)

    B, _, H, W = img_t.shape
    dummy_target = [{
        "boxes": torch.zeros((0,4), dtype=torch.float32, device=device),
        "labels": torch.zeros((0,), dtype=torch.long, device=device),
        "orig_size": torch.tensor([H, W], dtype=torch.long, device=device),  # 仅占位
        "image_id": torch.tensor([0], dtype=torch.long, device=device),
    }]

    batch = {
        "image": img_t,
        "heads": heads_t,
        "head_bboxes": head_bbox_t,
        "head_centers": head_center_t,
        "target": dummy_target,
        "path": [os.path.basename(args.image)],
        "id": torch.tensor([0], dtype=torch.long, device=device),
    }

    with torch.no_grad():
        # 3) DINO 前向（取 det_out + encoder memory）
        samples = module._build_dino_samples(batch['image'])
        det_out, od_memory, od_pos, od_mask, od_xy = module.dino(samples, batch['target'])

        # 4) Sharingan 前向（注入 DINO 特征）
        module.model.dino_det_out = det_out
        gaze_vec, gaze_hm, inout_pred, _, bbox_preds = module.model(
            batch, od_memory=od_memory, od_pos=od_pos, od_mask=od_mask, od_xy=od_xy
        )
        gaze_hm_ = gaze_hm[0, -1].detach().cpu()  # (64,64)

    # ---------- A) 保存原图（原始分辨率，不叠加） ----------
    base_pil_full.save(out_dir / "orig_fullres.jpg")

    # ---------- B) 热力图：仅热图彩色，不叠加，原始分辨率 ----------
    hm_full_img = colorize_heatmap(gaze_hm_, (H_full, W_full), cmap_name="JET")  # NEW
    hm_full_img.save(out_dir / "gaze_heatmap_fullres.jpg")

    # （可选）若你也想要 224x224 尺寸的纯热图：
    hm_224_img = colorize_heatmap(gaze_hm_, (base_pil_224.height, base_pil_224.width), cmap_name="JET")
    hm_224_img.save(out_dir / "gaze_heatmap_224.jpg")

    # ---------- C) 检测框：用 postprocessors 映射到原图像素后绘制 ----------
    # 使用原图尺寸作为 postprocessor 的目标大小（而非 224）
    orig_target_sizes = torch.tensor([[H_full, W_full]], dtype=torch.long, device=device)  # NEW
    det_results = module.postprocessors["bbox"](det_out, orig_target_sizes)                # NEW
    boxes_xyxy_full = det_results[0]["boxes"].cpu()       # (N,4) 像素坐标，已匹配原图
    scores_full     = det_results[0]["scores"].cpu()
    keep = scores_full >= 0.5
    boxes_xyxy_full = boxes_xyxy_full[keep]
    scores_full     = scores_full[keep]
    det_full = draw_boxes(base_pil_full, boxes_xyxy_full, scores_full, color=(255,0,0), width=6)
    det_full.save(out_dir / "dino_detections_fullres.jpg")

    # （可选）保留 224 尺寸的可视化（便于对比）
    # 这里仍用 det_out 的归一化框映射到 224：
    logits_224 = det_out["pred_logits"][0].sigmoid()[:, :-1]
    boxes_224  = det_out["pred_boxes"][0]
    scores_224, _ = logits_224.max(dim=-1)
    keep_224 = scores_224 >= 0.5
    boxes_224 = boxes_224[keep_224]; scores_224 = scores_224[keep_224]
    cx,cy,w,h = boxes_224[:,0], boxes_224[:,1], boxes_224[:,2], boxes_224[:,3]
    x1 = (cx - w/2) * base_pil_224.width
    y1 = (cy - h/2) * base_pil_224.height
    x2 = (cx + w/2) * base_pil_224.width
    y2 = (cy + h/2) * base_pil_224.height
    boxes_xyxy_224 = torch.stack([x1,y1,x2,y2], dim=-1).cpu()
    det_224 = draw_boxes(base_pil_224, boxes_xyxy_224, scores_224.cpu(), color=(255,0,0), width=6)
    det_224.save(out_dir / "dino_detections_224.jpg")

    # ---------- D) “检测特征图”：按原图分辨率保存为单图（不叠加） ----------
    # 生成 128x128 的能量图（0~255 灰度）
    feat_u8 = feature_energy_map(od_memory, od_xy, out_size=(128,128))

    # 着色 → 放大到原图分辨率 → 保存为彩色
    feat_rgb = colorize_u8(feat_u8, cmap_name=getattr(args, 'feature_cmap', 'JET'))
    Image.fromarray(feat_rgb).resize((W_full, H_full), Image.NEAREST)\
        .save(out_dir / "dino_feature_map_fullres.jpg")

    # 仍保留底层数值（灰度）以便后续分析
    np.save(out_dir / "dino_feature_map_128.npy", feat_u8)


    print(f"[demo.py] 已保存到：{out_dir.resolve()} (配置来源：{'YAML' if args.config else '命令行默认'})")
    print(" - orig_fullres.jpg")
    print(" - gaze_heatmap_fullres.jpg / gaze_heatmap_224.jpg")
    print(" - dino_detections_fullres.jpg / dino_detections_224.jpg")
    print(" - dino_feature_map_fullres.jpg / dino_feature_map_128.npy")

if __name__ == "__main__":
    main()
