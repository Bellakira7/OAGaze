# eval_wuoc_offline.py
# -*- coding: utf-8 -*-
import os
import json
import glob
import argparse
import operator
import numpy as np

EPS = 1e-9


def file_lines_to_list(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [x.strip() for x in f.readlines()]
    return lines


def voc_ap(rec, prec):
    """VOC2010+ 风格 AP（插值 + 数值积分）"""
    rec = rec[:]
    prec = prec[:]
    rec.insert(0, 0.0)
    rec.append(1.0)
    prec.insert(0, 0.0)
    prec.append(0.0)

    # 让 precision 单调不增
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])

    # 找到 recall 变化点
    i_list = []
    for i in range(1, len(rec)):
        if rec[i] != rec[i - 1]:
            i_list.append(i)

    # 积分
    ap = 0.0
    for i in i_list:
        ap += (rec[i] - rec[i - 1]) * prec[i]
    return ap


def parse_ground_truth(gt_dir):
    """读取 GT，返回：
    - gt_counter_per_class: {class_name: count}
    - gt_db_per_image: {image_id: [ {class_name, bbox(x1 y1 x2 y2), used(bool), difficult(bool)} ]}
    - gt_classes_sorted: 排序后的类别列表
    """
    gt_files = sorted(glob.glob(os.path.join(gt_dir, '*.txt')))
    if len(gt_files) == 0:
        raise FileNotFoundError(f'No ground-truth files under {gt_dir}')

    gt_counter_per_class = {}
    gt_db_per_image = {}

    for path in gt_files:
        image_id = os.path.splitext(os.path.basename(path))[0]
        objs = []
        for line in file_lines_to_list(path):
            parts = line.split()
            difficult = False
            if parts[-1].lower() == 'difficult':
                parts = parts[:-1]
                difficult = True
            # class + 4 coords
            cls = ' '.join(parts[:-4])
            x1, y1, x2, y2 = map(float, parts[-4:])
            objs.append({
                'class_name': cls,
                'bbox': [x1, y1, x2, y2],
                'used': False,
                'difficult': difficult
            })
            if not difficult:
                gt_counter_per_class[cls] = gt_counter_per_class.get(cls, 0) + 1
        gt_db_per_image[image_id] = objs

    gt_classes_sorted = sorted(gt_counter_per_class.keys())
    return gt_counter_per_class, gt_db_per_image, gt_classes_sorted


def parse_detections(dr_dir, gt_classes_sorted):
    """读取预测，按类别汇总并按分数降序：
    返回 det_by_class: {cls: [ {file_id, bbox(x1 y1 x2 y2), score} ... ] }
    """
    det_by_class = {c: [] for c in gt_classes_sorted}
    det_files = sorted(glob.glob(os.path.join(dr_dir, '*.txt')))
    if len(det_files) == 0:
        raise FileNotFoundError(f'No detection files under {dr_dir}')

    for path in det_files:
        image_id = os.path.splitext(os.path.basename(path))[0]
        for line in file_lines_to_list(path):
            parts = line.split()
            # class + score + 4 coords
            cls = ' '.join(parts[:-5])
            score = float(parts[-5])
            x1, y1, x2, y2 = map(float, parts[-4:])
            if cls in det_by_class:  # 只保留 GT 中出现过的类（VOC 评估习惯）
                det_by_class[cls].append({
                    'file_id': image_id,
                    'score': score,
                    'bbox': [x1, y1, x2, y2],
                })

    # 每类按分数排序
    for c in det_by_class:
        det_by_class[c].sort(key=operator.itemgetter('score'), reverse=True)
    return det_by_class


def area_xyxy(box):
    w = max(0.0, box[2] - box[0] + 1.0)
    h = max(0.0, box[3] - box[1] + 1.0)
    return w * h


def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1 + 1.0)
    h = max(0.0, y2 - y1 + 1.0)
    return w * h


def closure_area(a, b):
    x1 = min(a[0], b[0])
    y1 = min(a[1], b[1])
    x2 = max(a[2], b[2])
    y2 = max(a[3], b[3])
    w = max(0.0, x2 - x1 + 1.0)
    h = max(0.0, y2 - y1 + 1.0)
    return w * h


def wuoc_overlap(pred_xyxy, gt_xyxy):
    """Weighted Union over Closure:
       wUoC = min(p/g, g/p) * ((p ∪ g) / a)
       p,g: 各自面积；a: closure 面积；(p ∪ g) = p + g - inter
    """
    p = area_xyxy(pred_xyxy)
    g = area_xyxy(gt_xyxy)
    if p <= EPS or g <= EPS:
        return 0.0
    inter = intersection_area(pred_xyxy, gt_xyxy)
    union = p + g - inter
    a = closure_area(pred_xyxy, gt_xyxy)
    if a <= EPS:
        return 0.0
    w = min(p / g, g / p)
    return w * (union / a)


def evaluate_wuoc_once(gt_dir, dr_dir, min_wuoc=0.5, results_txt=None):
    """在单一 wUoC 阈值下，计算 mAP（VOC 流程），返回 (mAP, per_class_AP)"""
    gt_counter_per_class, gt_db_per_image, gt_classes = parse_ground_truth(gt_dir)
    det_by_class = parse_detections(dr_dir, gt_classes)

    sum_AP = 0.0
    per_class_AP = {}

    for cls in gt_classes:
        dets = det_by_class.get(cls, [])
        nd = len(dets)
        tp = np.zeros(nd, dtype=np.float32)
        fp = np.zeros(nd, dtype=np.float32)

        # 每张图的该类 GT 的“已匹配标记”要重置（复制一份）
        gt_used = {
            img: [dict(obj) for obj in objs]  # 浅复制每个 obj
            for img, objs in gt_db_per_image.items()
        }

        for i, det in enumerate(dets):
            img_id = det['file_id']
            pred = det['bbox']
            gts = [o for o in gt_used[img_id] if o['class_name'] == cls]

            ovmax = -1.0
            kmax = -1
            for k, gt in enumerate(gts):
                ov = wuoc_overlap(pred, gt['bbox'])
                if ov > ovmax:
                    ovmax, kmax = ov, k

            if ovmax >= min_wuoc and kmax >= 0:
                # 忽略 difficult
                if not gts[kmax].get('difficult', False) and not gts[kmax].get('used', False):
                    tp[i] = 1.0
                    gts[kmax]['used'] = True
                else:
                    fp[i] = 1.0
            else:
                fp[i] = 1.0

        # 按检测顺序（已按分数排好）累积
        fp = np.cumsum(fp)
        tp = np.cumsum(tp)

        rec = tp / max(float(gt_counter_per_class[cls]), 1.0)
        prec = tp / np.maximum(tp + fp, 1e-12)
        ap = voc_ap(list(rec), list(prec))
        per_class_AP[cls] = ap
        sum_AP += ap

    mAP = sum_AP / max(len(gt_classes), 1)
    # 结果落盘（可选）
    if results_txt is not None:
        with open(results_txt, 'a', encoding='utf-8') as f:
            f.write(f"wUoC@{min_wuoc:.2f} mAP = {mAP * 100:.2f}%\n")
            for c in sorted(per_class_AP.keys()):
                f.write(f"  {c}: {per_class_AP[c]*100:.2f}%\n")
    return mAP, per_class_AP


def evaluate_wuoc_coco_style(gt_dir, dr_dir, start=0.50, stop=0.95, step=0.05, results_txt=None):
    """COCO 风格：在多个阈值上取 AP 的平均"""
    ts = np.arange(start, stop + 1e-9, step)
    aps = []
    per_t = {}
    for t in ts:
        mAP, _ = evaluate_wuoc_once(gt_dir, dr_dir, min_wuoc=float(t), results_txt=None)
        aps.append(mAP)
        per_t[f"{t:.2f}"] = mAP
    mean_ap = float(np.mean(aps)) if len(aps) else 0.0
    if results_txt is not None:
        with open(results_txt, 'a', encoding='utf-8') as f:
            f.write("wUoC thresholds: " + ', '.join([f"{t:.2f}" for t in ts]) + "\n")
            f.write(f"wUoC mAP (COCO-style) = {mean_ap*100:.2f}%\n")
    return mean_ap, per_t


def main():
    parser = argparse.ArgumentParser(description="Offline wUoC evaluation (VOC-style files)")
    parser.add_argument("--root", type=str, default="./data/map_out",
                        help="根目录，包含 ground-truth-*/ 和 detection-*-results/")
    parser.add_argument("--dataset", type=str, default="synth", choices=["synth", "real"],
                        help="选择使用 ground-truth-synth / detection-synth-results 或 real")
    parser.add_argument("--gt_dir", type=str, default=None, help="直接指定 GT 目录（可覆盖 --root/--dataset）")
    parser.add_argument("--dr_dir", type=str, default=None, help="直接指定 DR 目录（可覆盖 --root/--dataset）")
    parser.add_argument("--threshold", type=float, default=0.50, help="单阈值 wUoC（例如 0.5）")
    parser.add_argument("--coco_style", action="store_true", help="使用 0.50:0.05:0.95 平均")
    parser.add_argument("--out", type=str, default=None, help="可选：结果写入的 txt（追加写入）")
    args = parser.parse_args()

    if args.gt_dir is None or args.dr_dir is None:
        if args.dataset == "synth":
            gt_dir = os.path.join(args.root, "ground-truth-synth")
            dr_dir = os.path.join(args.root, "detection-synth-results")
        else:
            gt_dir = os.path.join(args.root, "ground-truth-real")
            dr_dir = os.path.join(args.root, "detection-real-results")
    else:
        gt_dir = args.gt_dir
        dr_dir = args.dr_dir

    if args.coco_style:
        mean_ap, per_t = evaluate_wuoc_coco_style(gt_dir, dr_dir, results_txt=args.out)
        print(f"[wUoC] COCO-style mAP (0.50:0.05:0.95) = {mean_ap*100:.2f}%")
        for t, v in per_t.items():
            print(f"  @ {t}: {v*100:.2f}%")
    else:
        mAP, per_cls = evaluate_wuoc_once(gt_dir, dr_dir, min_wuoc=args.threshold, results_txt=args.out)
        print(f"[wUoC] mAP@{args.threshold:.2f} = {mAP*100:.2f}%")
        for c in sorted(per_cls.keys()):
            print(f"  {c}: {per_cls[c]*100:.2f}%")


if __name__ == "__main__":
    main()
