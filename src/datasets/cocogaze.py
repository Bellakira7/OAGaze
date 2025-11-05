# # # SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
# # #
# # # SPDX-FileContributor: (adapter) ChatGPT
# # #
# # # SPDX-License-Identifier: CC-BY-NC-4.0
# # #
# # """
# # COCO-style Gaze Dataset adapter
# # --------------------------------

# # This adapts the COCO dataset (with an extra `annotations_gaze` field) to the
# # same interface and return format as your `GazeFollowDataset` so it can plug
# # into the existing training / transforms / datamodule code without changes to
# # models.

# # Expected COCO JSON structure (subset):
# # {
# #   "images": [
# #     {"id": 1, "file_name": "train2017/000000000001.jpg", "width": W, "height": H}, ...
# #   ],
# #   "annotations_gaze": [
# #     {
# #       "id": 123,                # optional
# #       "image_id": 1,
# #       "head_point": [x, y],     # pixel coords of eye / head center
# #       "gaze_point": [gx, gy],   # pixel coords (or [-1, -1] if out-of-frame)
# #       "gaze_bbox":  [x1, y1, w, h], # optional, pixel bbox of target (COCO format)
# #       "category_id": 1,         # optional
# #       "inout": 1                # optional, 1=in, 0=out; if missing we infer from gaze_point
# #     },
# #     ...
# #   ]
# # }

# # Head detections for context people (optional):
# # - If provided, they should live in `root_heads/<file_name-without-ext>-head-detections.npy`.
# # - The file contains an Nx5 array [x1,y1,x2,y2,score]. We keep detections with
# #   `score >= head_thr` and IoU <= 0.5 with the target head box.

# # Returned sample dict keys (aligned with `GazeFollowDataset`):
# # - image: PIL.Image (transforms will convert to tensor)
# # - heads: list of PIL.Image crops (or tensor after transforms)
# # - head_bboxes: Tensor[M, 4] normalized [x1,y1,x2,y2] in [0,1]
# # - gaze_pt: Tensor[2] normalized in [0,1] (if out-of-frame and unknown, stays as given then handled by transforms)
# # - inout: Tensor[] float, 1.0=in, 0.0=out
# # - id: annotation id (fallback to index)
# # - img_size: Tensor(2) (W,H)
# # - path: str (image relative path)
# # - head_centers, gaze_heatmap, gaze_vec, head_masks: added post-transforms like in GazeFollowDataset
# # """

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou

from src.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomCropSafeGaze,
    RandomHeadBboxJitter,
    RandomHorizontalFlip,
    Resize,
    ToTensor,
)
from src.utils.common import (
    pair,
    expand_bbox,
    generate_gaze_heatmap,
    generate_mask,
    get_img_size,
    square_bbox,
)

from pycocotools.coco import COCO

IMG_MEAN = [0.44232, 0.40506, 0.36457]
IMG_STD = [0.28674, 0.27776, 0.27995]


# # # ============================================================================= #
# # #                              COCO GAZE DATASET                               #
# # # ============================================================================= #
# # class COCOGazeDataset(Dataset):
# #     def __init__(
# #         self,
# #         root: str,
# #         split: str = "train",
# #         mode: str = "gop",
# #         transform: Union[Compose, None] = None,
# #         tr: Tuple[float, float] = (-0.1, 0.1),
# #         heatmap_sigma: int = 3,
# #         heatmap_size: int = 64,
# #         num_people: int = 1,
# #         head_thr: float = 0.5,
# #         return_head_mask: bool = False,
# #         root_heads: Union[str, None] = None,
# #         # head box generation params
# #         head_box_margin: float = 0.15,
# #         head_box_expand_k: float = 0.10,
# #     ) -> None:
# #         super().__init__()

# #         assert split in ("train", "val", "test")
# #         assert (num_people == -1) or (num_people > 0)
# #         assert 0.0 <= head_thr <= 1.0

# #         # single root for everything
# #         self.root = root
# #         self.mode = mode
# #         self.ann_file = os.path.join(self.root, "annotations", f"{self.mode}_{split}.json")
# #         self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
# #         self.split = split
# #         self.transform = transform
# #         self.heatmap_sigma = heatmap_sigma
# #         self.heatmap_size = heatmap_size
# #         self.num_people = num_people
# #         self.head_thr = head_thr
# #         self.return_head_mask = return_head_mask
# #         self.jitter_bbox = RandomHeadBboxJitter(p=1.0 if split == "train" else 0.0, tr=tr)
# #         self.head_box_margin = head_box_margin
# #         self.head_box_expand_k = head_box_expand_k

# #         self.images, self.gaze_anns = self._load_coco()
# #         self.length = len(self.gaze_anns)

# #     # ------------------------------ utils --------------------------------- #
# #     def _load_coco(self):
# #         with open(self.ann_file, "r", encoding="utf-8") as f:
# #             data = json.load(f)
# #         images = {img["id"]: img for img in data.get("images", [])}
# #         gaze_anns = data.get("annotations_gaze", [])
# #         # Filter out entries without valid image_id or head_point
# #         valid = []
# #         for i, ann in enumerate(gaze_anns):
# #             img = images.get(ann.get("image_id"))
# #             hp = ann.get("head_point", None)
# #             if img is None or hp is None or len(hp) != 2:
# #                 continue
# #             ann = {**ann, "_index": i}
# #             valid.append(ann)
# #         return images, valid

# #     @staticmethod
# #     def _clamp_box_xyxy(box: torch.Tensor, w: int, h: int) -> torch.Tensor:
# #         box = box.clone()
# #         box[0::2] = torch.clamp(box[0::2], min=0.0, max=float(w))
# #         box[1::2] = torch.clamp(box[1::2], min=0.0, max=float(h))
# #         return box

# #     def _build_target_head_box(self, eye_xy: torch.Tensor, w: int, h: int) -> torch.Tensor:
# #         # Start with a square-ish box around the eye/head point using margins of image size.
# #         ex, ey = eye_xy.tolist()
# #         x_min = ex - (self.head_box_margin * w)
# #         y_min = ey - (self.head_box_margin * h)
# #         x_max = ex + (self.head_box_margin * w)
# #         y_max = ey + (self.head_box_margin * h)
# #         # Expand a bit
# #         k = self.head_box_expand_k
# #         dx = abs(x_max - x_min)
# #         dy = abs(y_max - y_min)
# #         x_min -= k * dx
# #         y_min -= k * dy
# #         x_max += k * dx
# #         y_max += k * dy
# #         head_box = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
# #         head_box = self._clamp_box_xyxy(head_box, w, h)
# #         return head_box

# #     def _load_context_heads(self, file_name: str, target_head_box: torch.Tensor) -> torch.Tensor:
# #         if self.root_heads is None:
# #             return torch.zeros((0, 4), dtype=torch.float32)
# #         # Build detection path mirroring image relative path
# #         stem, _ = os.path.splitext(file_name)
# #         det_path = os.path.join(self.root_heads, f"{stem}-head-detections.npy")
# #         if not os.path.exists(det_path):
# #             return torch.zeros((0, 4), dtype=torch.float32)
# #         det = np.load(det_path)
# #         if det.size == 0:
# #             return torch.zeros((0, 4), dtype=torch.float32)
# #         det = torch.tensor(det, dtype=torch.float32)  # [N,5] -> [x1,y1,x2,y2,score]
# #         scores = det[:, -1]
# #         heads = det[scores >= self.head_thr, :4]
# #         if heads.numel() == 0:
# #             return torch.zeros((0, 4), dtype=torch.float32)
# #         # Remove detections overlapping with target head
# #         ious = box_iou(heads, target_head_box.unsqueeze(0)).flatten()
# #         heads = heads[ious <= 0.5]
# #         return heads

# #     # ------------------------------ dataset -------------------------------- #
# #     def __len__(self) -> int:
# #         return self.length

# #     def __getitem__(self, index: int) -> Dict:
# #         ann = self.gaze_anns[index]
# #         img_info = self.images[ann["image_id"]]
# #         file_name = img_info["file_name"]
# #         if os.path.isabs(file_name):
# #             img_path = file_name
# #         else: 
# #             img_path = os.path.join(self.root, self.split, file_name)

# #         image = Image.open(img_path).convert("RGB")
# #         w, h = image.size

# #         # --- target head ---
# #         eye_xy = torch.tensor(ann["head_point"], dtype=torch.float32)
# #         head_box = self._build_target_head_box(eye_xy, w, h).unsqueeze(0)  # [1,4]
# #         # Slightly expand tight annotated head boxes (consistency with GF)
# #         head_box = expand_bbox(head_box, w, h, k=0.0)  # already expanded; keep API

# #         # --- context heads (optional) ---
# #         context_heads = torch.zeros((0, 4), dtype=torch.float32)
# #         if (self.num_people == -1) or (self.num_people > 1):
# #             context_heads = self._load_context_heads(file_name, head_box[0])
# #             if self.split == "train" and context_heads.numel() > 0:
# #                 perm = torch.randperm(context_heads.size(0))
# #                 context_heads = context_heads[perm]
# #             keep = context_heads.size(0) if self.num_people == -1 else max(0, self.num_people - 1)
# #             context_heads = context_heads[:keep]

# #         # --- concat & jitter & square ---
# #         head_bboxes = torch.concat([context_heads, head_box], dim=0).to(torch.float32)
# #         if self.split == "train" and head_bboxes.numel() > 0:
# #             head_bboxes = self.jitter_bbox(head_bboxes, w, h)
# #         head_bboxes = square_bbox(head_bboxes, w, h)

# #         # --- crop heads (allow negative padding handled by square_bbox) ---
# #         heads: List[Image.Image] = []
# #         for hb in head_bboxes:
# #             heads.append(image.crop(hb.int().tolist()))

# #         # --- normalize head bboxes ---
# #         head_bboxes_norm = head_bboxes / torch.tensor([w, h, w, h], dtype=torch.float32)
# #         head_bboxes_norm = torch.clamp(head_bboxes_norm, min=0.0, max=1.0)

# #         # --- gaze point ---
# #         gaze_pt_px = ann.get("gaze_point", [-1.0, -1.0])
# #         gaze_pt = torch.tensor(gaze_pt_px, dtype=torch.float32)
# #         # infer inout if not provided
# #         inout_v = ann.get("inout", None)
# #         if inout_v is None:
# #             inout_v = 0 if (gaze_pt[0] < 0 or gaze_pt[1] < 0) else 1
# #         inout = torch.tensor(float(inout_v), dtype=torch.float32)
# #         # normalize into [0,1] for consistency with GazeFollowDataset
# #         if inout.item() == 1.0:
# #             gaze_pt = gaze_pt / torch.tensor([w, h], dtype=torch.float32)
# #         else:
# #             # keep as is; downstream will zero heatmap for out-of-frame
# #             gaze_pt = gaze_pt

# #         # --- build sample ---
# #         sample: Dict = {
# #             "image": image,
# #             "heads": heads,
# #             "head_bboxes": head_bboxes_norm,
# #             "gaze_pt": gaze_pt,
# #             "inout": inout,
# #             "id": ann.get("id", ann.get("_index", index)),
# #             "img_size": torch.tensor((w, h), dtype=torch.long),
# #             "path": file_name,
# #         }

# #         # --- transforms ---
# #         if self.transform:
# #             sample = self.transform(sample)

# #         # --- pad missing people ---
# #         if self.num_people != -1:
# #             num_heads = sample["head_bboxes"].size(0)
# #             missing = max(0, self.num_people - num_heads)
# #             if missing > 0:
# #                 # pad bboxes
# #                 pad = (0, 0, missing, 0)
# #                 sample["head_bboxes"] = F.pad(sample["head_bboxes"], pad, value=0.0)
# #                 # pad heads
# #                 if isinstance(sample["heads"], torch.Tensor):
# #                     pad = (0, 0, 0, 0, 0, 0, missing, 0)
# #                     sample["heads"] = F.pad(sample["heads"], pad, value=0.0)
# #                 else:
# #                     # PIL list → add empty placeholders
# #                     sample["heads"] = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))] * missing + heads

# #         # --- compute head centers ---
# #         sample["head_centers"] = torch.hstack(
# #             [
# #                 (sample["head_bboxes"][:, [0]] + sample["head_bboxes"][:, [2]]) / 2,
# #                 (sample["head_bboxes"][:, [1]] + sample["head_bboxes"][:, [3]]) / 2,
# #             ]
# #         )

# #         # --- gaze heatmap ---
# #         if sample["inout"].item() == 1.0:
# #             sample["gaze_heatmap"] = generate_gaze_heatmap(
# #                 sample["gaze_pt"], sigma=self.heatmap_sigma, size=self.heatmap_size
# #             )
# #         else:
# #             sample["gaze_heatmap"] = torch.zeros((self.heatmap_size, self.heatmap_size), dtype=torch.float32)

# #         # --- gaze vector (from target person = last head) ---
# #         new_w, new_h = get_img_size(sample["image"])
# #         gaze_vec = sample["gaze_pt"] - sample["head_centers"][-1]
# #         gaze_vec = gaze_vec * torch.tensor([new_w, new_h], dtype=torch.float32)
# #         sample["gaze_vec"] = F.normalize(gaze_vec, p=2, dim=-1)

# #         # --- optional head masks ---
# #         if self.return_head_mask:
# #             sample["head_masks"] = generate_mask(sample["head_bboxes"], new_w, new_h)

# #         return sample


# # # ============================================================================= #
# # #                             COCO GAZE DATAMODULE                             #
# # # ============================================================================= #
# # class COCOGazeDataModule(pl.LightningDataModule):
# #     def __init__(
# #         self,
# #         root: str,
# #         mode: str = "gop",
# #         batch_size: Union[int, Dict[str, int]] = 32,
# #         image_size: Union[int, Tuple[int, int]] = (224, 224),
# #         heatmap_sigma: int = 3,
# #         heatmap_size: Union[int, Tuple[int, int]] = 64,
# #         num_people: Dict[str, int] = {"train": 1, "val": -1, "test": -1},
# #         return_head_mask: bool = False,
# #         head_thr: float = 0.5,
# #         root_heads: Union[str, None] = None,
# #         use_test_split: bool = False,
# #     ) -> None:
# #         super().__init__()
# #         self.root = root
# #         self.mode = mode
# #         self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
# #         self.image_size = pair(image_size)
# #         self.heatmap_sigma = heatmap_sigma
# #         self.heatmap_size = heatmap_size
# #         self.num_people = num_people
# #         self.return_head_mask = return_head_mask
# #         self.head_thr = head_thr
# #         self.use_test_split = use_test_split
# #         self.batch_size = (
# #             {stage: batch_size for stage in ["train", "val", "test"]}
# #             if isinstance(batch_size, int)
# #             else batch_size
# #         )

# #     def setup(self, stage: str) -> None:
# #         def ann_path(split: str) -> str:
# #             return os.path.join(self.root, "annotations", f"{self.mode}_{split}.json")

# #         if stage == "fit":
# #             train_tf = Compose(
# #                 [
# #                     RandomCropSafeGaze(aspect=1.0, p=0.8, p_safe=1.0),
# #                     RandomHorizontalFlip(p=0.5),
# #                     ColorJitter(
# #                         brightness=(0.5, 1.5),
# #                         contrast=(0.5, 1.5),
# #                         saturation=(0.0, 1.5),
# #                         hue=None,
# #                         p=0.8,
# #                     ),
# #                     Resize(img_size=self.image_size, head_size=(224, 224)),
# #                     ToTensor(),
# #                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
# #                 ]
# #             )
# #             self.train_dataset = COCOGazeDataset(
# #                 root=self.root,
# #                 split="train",
# #                 mode=self.mode,
# #                 transform=train_tf,
# #                 tr=(-0.1, 0.1),
# #                 heatmap_size=self.heatmap_size,
# #                 heatmap_sigma=self.heatmap_sigma,
# #                 num_people=self.num_people,
# #                 return_head_mask=self.return_head_mask,
# #                 head_thr=self.head_thr,
# #                 root_heads=self.root_heads,
# #             )

# #             val_tf = Compose(
# #                 [
# #                     Resize(img_size=self.image_size, head_size=(224, 224)),
# #                     ToTensor(),
# #                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
# #                 ]
# #             )
# #             self.val_dataset = COCOGazeDataset(
# #                 root=self.root,
# #                 split="val",
# #                 mode=self.mode,
# #                 transform=val_tf,
# #                 tr=(0.0, 0.0),
# #                 heatmap_size=self.heatmap_size,
# #                 heatmap_sigma=self.heatmap_sigma,
# #                 num_people=self.num_people,
# #                 return_head_mask=self.return_head_mask,
# #                 head_thr=self.head_thr,
# #                 root_heads=self.root_heads,
# #             )

# #         elif stage == "validate":
# #             val_tf = Compose(
# #                 [
# #                     Resize(img_size=self.image_size, head_size=(224, 224)),
# #                     ToTensor(),
# #                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
# #                 ]
# #             )
# #             self.val_dataset = COCOGazeDataset(
# #                 root=self.root,
# #                 split="val",
# #                 mode=self.mode,
# #                 transform=val_tf,
# #                 tr=(0.0, 0.0),
# #                 heatmap_size=self.heatmap_size,
# #                 heatmap_sigma=self.heatmap_sigma,
# #                 num_people=self.num_people,
# #                 return_head_mask=self.return_head_mask,
# #                 head_thr=self.head_thr,
# #                 root_heads=self.root_heads,
# #             )

# #         elif stage == "test":
# #             test_tf = Compose(
# #                 [
# #                     Resize(img_size=self.image_size, head_size=(224, 224)),
# #                     ToTensor(),
# #                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
# #                 ]
# #             )
# #             self.test_dataset = COCOGazeDataset(
# #                 root=self.root,
# #                 split="val",
# #                 mode=self.mode,
# #                 transform=test_tf,
# #                 tr=(0.0, 0.0),
# #                 heatmap_size=self.heatmap_size,
# #                 heatmap_sigma=self.heatmap_sigma,
# #                 num_people=self.num_people,
# #                 return_head_mask=self.return_head_mask,
# #                 head_thr=self.head_thr,
# #                 root_heads=self.root_heads,
# #             )

# #     def train_dataloader(self):
# #         return DataLoader(
# #             self.train_dataset,
# #             batch_size=self.batch_size["train"],
# #             shuffle=True,
# #             num_workers=4,
# #             pin_memory=True,
# #         )

# #     def val_dataloader(self):
# #         return DataLoader(
# #             self.val_dataset,
# #             batch_size=self.batch_size["val"],
# #             shuffle=False,
# #             num_workers=4,
# #             pin_memory=True,
# #         )

# #     def test_dataloader(self):
# #         return DataLoader(
# #             self.test_dataset,
# #             batch_size=self.batch_size["test"],
# #             shuffle=False,
# #             num_workers=4,
# #             pin_memory=True,
# #         )
# # SPDX-FileCopyrightText: Copyright © 2024 Idiap Research Institute <contact@idiap.ch>
# #
# # SPDX-FileContributor: (adapter) ChatGPT
# #
# # SPDX-License-Identifier: CC-BY-NC-4.0
# #
# """
# COCO-style Gaze Dataset adapter
# --------------------------------

# This adapts the COCO dataset (with an extra `annotations_gaze` field) to the
# same interface and return format as your `GazeFollowDataset` so it can plug
# into the existing training / transforms / datamodule code without changes to
# models.

# Expected COCO JSON structure (subset):
# {
#   "images": [
#     {"id": 1, "file_name": "train2017/000000000001.jpg", "width": W, "height": H}, ...
#   ],
#   "annotations_gaze": [
#     {
#       "id": 123,                # optional
#       "image_id": 1,
#       "head_point": [x, y],     # pixel coords of eye / head center
#       "gaze_point": [gx, gy],   # pixel coords (or [-1, -1] if out-of-frame)
#       "gaze_bbox":  [x1, y1, w, h], # optional, pixel bbox of target (COCO format)
#       "category_id": 1,         # optional
#       "inout": 1                # optional, 1=in, 0=out; if missing we infer from gaze_point
#     },
#     ...
#   ]
# }

# Head detections for context people (optional):
# - If provided, they should live in `root_heads/<file_name-without-ext>-head-detections.npy`.
# - The file contains an Nx5 array [x1,y1,x2,y2,score]. We keep detections with
#   `score >= head_thr` and IoU <= 0.5 with the target head box.

# Returned sample dict keys (aligned with `GazeFollowDataset`):
# - image: PIL.Image (transforms will convert to tensor)
# - heads: list of PIL.Image crops (or tensor after transforms)
# - head_bboxes: Tensor[M, 4] normalized [x1,y1,x2,y2] in [0,1]
# - gaze_pt: Tensor[2] normalized in [0,1] (if out-of-frame and unknown, stays as given then handled by transforms)
# - inout: Tensor[] float, 1.0=in, 0.0=out
# - id: annotation id (fallback to index)
# - img_size: Tensor(2) (W,H)
# - path: str (image relative path)
# - head_centers, gaze_heatmap, gaze_vec, head_masks: added post-transforms like in GazeFollowDataset
# """

# from __future__ import annotations

# import json
# import os
# from typing import Dict, List, Tuple, Union

# import numpy as np
# import pytorch_lightning as pl
# import torch
# import torch.nn.functional as F
# from PIL import Image
# from torch.utils.data import DataLoader, Dataset
# from torchvision.ops import box_iou

# from src.transforms import (
#     ColorJitter,
#     Compose,
#     Normalize,
#     RandomCropSafeGaze,
#     RandomHeadBboxJitter,
#     RandomHorizontalFlip,
#     Resize,
#     ToTensor,
# )
# from src.utils.common import (
#     pair,
#     expand_bbox,
#     generate_gaze_heatmap,
#     generate_mask,
#     get_img_size,
#     square_bbox,
# )


# IMG_MEAN = [0.44232, 0.40506, 0.36457]
# IMG_STD = [0.28674, 0.27776, 0.27995]


# # ============================================================================= #
# #                              COCO GAZE DATASET                               #
# # ============================================================================= #
# class COCOGazeDataset(Dataset):
#     def __init__(
#         self,
#         root: str,
#         split: str = "train",
#         mode: str = "gop",
#         transform: Union[Compose, None] = None,
#         tr: Tuple[float, float] = (-0.1, 0.1),
#         heatmap_sigma: int = 3,
#         heatmap_size: int = 64,
#         num_people: int = 1,
#         head_thr: float = 0.5,
#         return_head_mask: bool = False,
#         root_heads: Union[str, None] = None,
#         # head box generation params
#         head_box_margin: float = 0.15,
#         head_box_expand_k: float = 0.10,
#         aggregate_test: bool = True,
#         test_pad: int = 20,
#     ) -> None:
#         super().__init__()

#         assert split in ("train", "val", "test")
#         assert (num_people == -1) or (num_people > 0)
#         assert 0.0 <= head_thr <= 1.0

#         # single root for everything
#         self.root = root
#         self.mode = mode
#         if split == 'train':
#             self.ann_file = os.path.join(self.root, "annotations", f"{self.mode}_{split}.json")
#         else:
#             self.ann_file = os.path.join(self.root, "annotations", f"{self.mode}_val.json")
#         self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
#         self.split = split
#         self.transform = transform
#         self.heatmap_sigma = heatmap_sigma
#         self.heatmap_size = heatmap_size
#         self.num_people = num_people
#         self.head_thr = head_thr
#         self.return_head_mask = return_head_mask
#         self.jitter_bbox = RandomHeadBboxJitter(p=1.0 if split == "train" else 0.0, tr=tr)
#         self.head_box_margin = head_box_margin
#         self.head_box_expand_k = head_box_expand_k
#         self.aggregate_test = aggregate_test
#         self.test_pad = test_pad

#         self.images, self.gaze_anns = self._load_coco()
#         if self.split == "test":
#             self._imgid_to_anns = {}
#             self._img_ids = []
#             for ann in self.gaze_anns:
#                 iid = ann["image_id"]
#                 if iid not in self._imgid_to_anns:
#                     self._imgid_to_anns[iid] = []
#                     self._img_ids.append(iid)
#                 self._imgid_to_anns[iid].append(ann)
#             self.length = len(self._img_ids)
#         else:
#             self.length = len(self.gaze_anns)

#     # ------------------------------ utils --------------------------------- #
#     def _load_coco(self):
#         with open(self.ann_file, "r", encoding="utf-8") as f:
#             data = json.load(f)
#         images = {img["id"]: img for img in data.get("images", [])}
#         gaze_anns = data.get("annotations_gaze", [])
#         # Filter out entries without valid image_id or head_point
#         valid = []
#         for i, ann in enumerate(gaze_anns):
#             img = images.get(ann.get("image_id"))
#             hp = ann.get("head_point", None)
#             if img is None or hp is None or len(hp) != 2:
#                 continue
#             ann = {**ann, "_index": i}
#             valid.append(ann)
#         return images, valid

#     @staticmethod
#     def _clamp_box_xyxy(box: torch.Tensor, w: int, h: int) -> torch.Tensor:
#         box = box.clone()
#         box[0::2] = torch.clamp(box[0::2], min=0.0, max=float(w))
#         box[1::2] = torch.clamp(box[1::2], min=0.0, max=float(h))
#         return box

#     def _build_target_head_box(self, eye_xy: torch.Tensor, w: int, h: int) -> torch.Tensor:
#         # Start with a square-ish box around the eye/head point using margins of image size.
#         ex, ey = eye_xy.tolist()
#         x_min = ex - (self.head_box_margin * w)
#         y_min = ey - (self.head_box_margin * h)
#         x_max = ex + (self.head_box_margin * w)
#         y_max = ey + (self.head_box_margin * h)
#         # Expand a bit
#         k = self.head_box_expand_k
#         dx = abs(x_max - x_min)
#         dy = abs(y_max - y_min)
#         x_min -= k * dx
#         y_min -= k * dy
#         x_max += k * dx
#         y_max += k * dy
#         head_box = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
#         head_box = self._clamp_box_xyxy(head_box, w, h)
#         return head_box

#     def _load_context_heads(self, file_name: str, target_head_box: torch.Tensor) -> torch.Tensor:
#         if self.root_heads is None:
#             return torch.zeros((0, 4), dtype=torch.float32)
#         # Build detection path mirroring image relative path
#         stem, _ = os.path.splitext(file_name)
#         det_path = os.path.join(self.root_heads, f"{stem}-head-detections.npy")
#         if not os.path.exists(det_path):
#             return torch.zeros((0, 4), dtype=torch.float32)
#         det = np.load(det_path)
#         if det.size == 0:
#             return torch.zeros((0, 4), dtype=torch.float32)
#         det = torch.tensor(det, dtype=torch.float32)  # [N,5] -> [x1,y1,x2,y2,score]
#         scores = det[:, -1]
#         heads = det[scores >= self.head_thr, :4]
#         if heads.numel() == 0:
#             return torch.zeros((0, 4), dtype=torch.float32)
#         # Remove detections overlapping with target head
#         ious = box_iou(heads, target_head_box.unsqueeze(0)).flatten()
#         heads = heads[ious <= 0.5]
#         return heads

#     # ------------------------------ dataset -------------------------------- #
#     def __len__(self) -> int:
#         return self.length

#     def __getitem__(self, index: int) -> Dict:
#         # Aggregated test branch: group all gaze annotations of the same image
#         if self.split == "test":
#             img_id = self._img_ids[index]
#             img_info = self.images[img_id]
#             file_name = img_info["file_name"]
#             if os.path.isabs(file_name):
#                 img_path = file_name
#             else:
#                 if self.split == 'train':
#                     img_path = os.path.join(self.root, self.split, file_name)
#                 else:
#                     img_path = os.path.join(self.root, 'val', file_name)
#             image = Image.open(img_path).convert("RGB")
#             w, h = image.size

#             anns = self._imgid_to_anns[img_id]
#             first = anns[0]

#             # target head box from first annotation's head_point
#             eye_xy = torch.tensor(first["head_point"], dtype=torch.float32)
#             head_box = self._build_target_head_box(eye_xy, w, h).unsqueeze(0)
#             head_box = expand_bbox(head_box, w, h, k=0.0)

#             # optional context heads
#             context_heads = torch.zeros((0, 4), dtype=torch.float32)
#             if (self.num_people == -1) or (self.num_people > 1):
#                 context_heads = self._load_context_heads(file_name, head_box[0])
#                 keep = context_heads.size(0) if self.num_people == -1 else max(0, self.num_people - 1)
#                 context_heads = context_heads[:keep]

#             head_bboxes = torch.concat([context_heads, head_box], dim=0)
#             head_bboxes = square_bbox(head_bboxes, w, h)
#             heads = [image.crop(hb.int().tolist()) for hb in head_bboxes]
#             head_bboxes_norm = head_bboxes / torch.tensor([w, h, w, h], dtype=torch.float32)
#             head_bboxes_norm = torch.clamp(head_bboxes_norm, 0.0, 1.0)

#             # collect & pad gaze points (normalized if valid, else -1)
#             g_list = []
#             id_list = []
#             for a in anns:
#                 pt = a.get("gaze_point", [-1.0, -1.0])
#                 id_list.append(int(a.get("id", a.get("_index", -1))))
#                 if pt[0] >= 0 and pt[1] >= 0:
#                     g_list.append([pt[0] / w, pt[1] / h])
#                 else:
#                     g_list.append([-1.0, -1.0])
#             gp = torch.tensor(g_list, dtype=torch.float32)
#             P = int(self.test_pad)
#             N = gp.size(0)
#             if N > P:
#                 gp = gp[:P]
#                 id_list = id_list[:P]
#             elif N < P:
#                 pad_n = P - N
#                 gp = F.pad(gp, (0, 0, 0, pad_n), value=-1.0)
#                 id_list = id_list + ([-1] * pad_n)
#             sample = {
#                 "image": image,
#                 "heads": heads,
#                 "head_bboxes": head_bboxes_norm,
#                 "gaze_pt": gp,                     # (P, 2)
#                 "inout": torch.tensor(1.0),        # test aggregated
#                 "id": id_list,                     # length P
#                 "img_size": torch.tensor((w, h), dtype=torch.long),
#                 "path": file_name,
#             }

#             if self.transform:
#                 sample = self.transform(sample)

#             # pad missing people
#             if self.num_people != -1:
#                 num_heads = sample["head_bboxes"].size(0)
#                 missing = max(0, self.num_people - num_heads)
#                 if missing > 0:
#                     sample["head_bboxes"] = F.pad(sample["head_bboxes"], (0, 0, 0, missing), value=0.0)
#                     if isinstance(sample["heads"], torch.Tensor):
#                         sample["heads"] = F.pad(sample["heads"], (0, 0, 0, 0, 0, 0, 0, missing), value=0.0)
#                     else:
#                         sample["heads"] = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))] * missing + sample["heads"]

#             # centers
#             sample["head_centers"] = torch.hstack([
#                 (sample["head_bboxes"][:, [0]] + sample["head_bboxes"][:, [2]]) / 2,
#                 (sample["head_bboxes"][:, [1]] + sample["head_bboxes"][:, [3]]) / 2,
#             ])

#             # heatmap aggregation
#             new_w, new_h = get_img_size(sample["image"])
#             pts = sample["gaze_pt"]
#             heat = torch.zeros((self.heatmap_size, self.heatmap_size), dtype=torch.float32)
#             valid = (pts[:, 0] >= 0) & (pts[:, 1] >= 0)
#             if valid.any():
#                 for p in pts[valid]:
#                     heat += generate_gaze_heatmap(p, sigma=self.heatmap_sigma, size=self.heatmap_size)
#                 m = float(heat.max().item())
#                 if m > 0:
#                     heat = heat / m
#             sample["gaze_heatmap"] = heat

#             # gaze vector from mean valid
#             if valid.any():
#                 mean_pt = pts[valid].mean(dim=0)
#                 gaze_vec = mean_pt - sample["head_centers"][-1]
#                 gaze_vec = gaze_vec * torch.tensor([new_w, new_h], dtype=torch.float32)
#                 sample["gaze_vec"] = F.normalize(gaze_vec, p=2, dim=-1)
#             else:
#                 sample["gaze_vec"] = torch.zeros(2, dtype=torch.float32)

#             if self.return_head_mask:
#                 sample["head_masks"] = generate_mask(sample["head_bboxes"], new_w, new_h)

#             return sample

#         # --- default single-annotation path ---
#         ann = self.gaze_anns[index]
#         img_info = self.images[ann["image_id"]]
#         file_name = img_info["file_name"]
#         if os.path.isabs(file_name):
#             img_path = file_name
#         else:
#             if self.split == 'train':
#                 img_path = os.path.join(self.root, self.split, file_name)
#             else:
#                 img_path = os.path.join(self.root, 'val', file_name)


#         image = Image.open(img_path).convert("RGB")
#         w, h = image.size

#         # --- target head ---
#         eye_xy = torch.tensor(ann["head_point"], dtype=torch.float32)
#         head_box = self._build_target_head_box(eye_xy, w, h).unsqueeze(0)  # [1,4]
#         # Slightly expand tight annotated head boxes (consistency with GF)
#         head_box = expand_bbox(head_box, w, h, k=0.0)  # already expanded; keep API

#         # --- context heads (optional) ---
#         context_heads = torch.zeros((0, 4), dtype=torch.float32)
#         if (self.num_people == -1) or (self.num_people > 1):
#             context_heads = self._load_context_heads(file_name, head_box[0])
#             if self.split == "train" and context_heads.numel() > 0:
#                 perm = torch.randperm(context_heads.size(0))
#                 context_heads = context_heads[perm]
#             keep = context_heads.size(0) if self.num_people == -1 else max(0, self.num_people - 1)
#             context_heads = context_heads[:keep]

#         # --- concat & jitter & square ---
#         head_bboxes = torch.concat([context_heads, head_box], dim=0).to(torch.float32)
#         if self.split == "train" and head_bboxes.numel() > 0:
#             head_bboxes = self.jitter_bbox(head_bboxes, w, h)
#         head_bboxes = square_bbox(head_bboxes, w, h)

#         # --- crop heads (allow negative padding handled by square_bbox) ---
#         heads: List[Image.Image] = []
#         for hb in head_bboxes:
#             heads.append(image.crop(hb.int().tolist()))

#         # --- normalize head bboxes ---
#         head_bboxes_norm = head_bboxes / torch.tensor([w, h, w, h], dtype=torch.float32)
#         head_bboxes_norm = torch.clamp(head_bboxes_norm, min=0.0, max=1.0)

#         # --- gaze point ---
#         gaze_pt_px = ann.get("gaze_point", [-1.0, -1.0])
#         gaze_pt = torch.tensor(gaze_pt_px, dtype=torch.float32)
#         # infer inout if not provided
#         inout_v = ann.get("inout", None)
#         if inout_v is None:
#             inout_v = 0 if (gaze_pt[0] < 0 or gaze_pt[1] < 0) else 1
#         inout = torch.tensor(float(inout_v), dtype=torch.float32)
#         # normalize into [0,1] for consistency with GazeFollowDataset
#         if inout.item() == 1.0:
#             gaze_pt = gaze_pt / torch.tensor([w, h], dtype=torch.float32)
#         else:
#             # keep as is; downstream will zero heatmap for out-of-frame
#             gaze_pt = gaze_pt

#         # --- build sample ---
#         sample: Dict = {
#             "image": image,
#             "heads": heads,
#             "head_bboxes": head_bboxes_norm,
#             "gaze_pt": gaze_pt,
#             "inout": inout,
#             "id": ann.get("id", ann.get("_index", index)),
#             "img_size": torch.tensor((w, h), dtype=torch.long),
#             "path": file_name,
#         }

#         # --- transforms ---
#         if self.transform:
#             sample = self.transform(sample)

#         # --- pad missing people ---
#         if self.num_people != -1:
#             num_heads = sample["head_bboxes"].size(0)
#             missing = max(0, self.num_people - num_heads)
#             if missing > 0:
#                 # pad bboxes
#                 pad = (0, 0, missing, 0)
#                 sample["head_bboxes"] = F.pad(sample["head_bboxes"], pad, value=0.0)
#                 # pad heads
#                 if isinstance(sample["heads"], torch.Tensor):
#                     pad = (0, 0, 0, 0, 0, 0, missing, 0)
#                     sample["heads"] = F.pad(sample["heads"], pad, value=0.0)
#                 else:
#                     # PIL list → add empty placeholders
#                     sample["heads"] = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))] * missing + heads

#         # --- compute head centers ---
#         sample["head_centers"] = torch.hstack(
#             [
#                 (sample["head_bboxes"][:, [0]] + sample["head_bboxes"][:, [2]]) / 2,
#                 (sample["head_bboxes"][:, [1]] + sample["head_bboxes"][:, [3]]) / 2,
#             ]
#         )

#         # --- gaze heatmap ---
#         if sample["inout"].item() == 1.0:
#             sample["gaze_heatmap"] = generate_gaze_heatmap(
#                 sample["gaze_pt"], sigma=self.heatmap_sigma, size=self.heatmap_size
#             )
#         else:
#             sample["gaze_heatmap"] = torch.zeros((self.heatmap_size, self.heatmap_size), dtype=torch.float32)

#         # --- gaze vector (from target person = last head) ---
#         new_w, new_h = get_img_size(sample["image"])
#         gaze_vec = sample["gaze_pt"] - sample["head_centers"][-1]
#         gaze_vec = gaze_vec * torch.tensor([new_w, new_h], dtype=torch.float32)
#         sample["gaze_vec"] = F.normalize(gaze_vec, p=2, dim=-1)

#         # --- optional head masks ---
#         if self.return_head_mask:
#             sample["head_masks"] = generate_mask(sample["head_bboxes"], new_w, new_h)

#         return sample


# # ============================================================================= #
# #                             COCO GAZE DATAMODULE                             #
# # ============================================================================= #
# class COCOGazeDataModule(pl.LightningDataModule):
#     def __init__(
#         self,
#         root: str,
#         mode: str = "gop",
#         batch_size: Union[int, Dict[str, int]] = 32,
#         image_size: Union[int, Tuple[int, int]] = (224, 224),
#         heatmap_sigma: int = 3,
#         heatmap_size: Union[int, Tuple[int, int]] = 64,
#         num_people: Dict[str, int] = {"train": 1, "val": -1, "test": -1},
#         return_head_mask: bool = False,
#         head_thr: float = 0.5,
#         root_heads: Union[str, None] = None,
#         use_test_split: bool = False,
#         aggregate_test: bool = True,
#         test_pad: int = 20,
#     ) -> None:
#         super().__init__()
#         self.root = root
#         self.mode = mode
#         self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
#         self.image_size = pair(image_size)
#         self.heatmap_sigma = heatmap_sigma
#         self.heatmap_size = heatmap_size
#         self.num_people = num_people
#         self.return_head_mask = return_head_mask
#         self.head_thr = head_thr
#         self.use_test_split = use_test_split
#         self.aggregate_test = aggregate_test
#         self.test_pad = test_pad
#         self.batch_size = (
#             {stage: batch_size for stage in ["train", "val", "test"]}
#             if isinstance(batch_size, int)
#             else batch_size
#         )
        
#     def setup(self, stage: str) -> None:
#         def ann_path(split: str) -> str:
#             return os.path.join(self.root, "annotations", f"{self.mode}_{split}.json")

#         if stage == "fit":
#             train_tf = Compose(
#                 [
#                     RandomCropSafeGaze(aspect=1.0, p=0.8, p_safe=1.0),
#                     RandomHorizontalFlip(p=0.5),
#                     ColorJitter(
#                         brightness=(0.5, 1.5),
#                         contrast=(0.5, 1.5),
#                         saturation=(0.0, 1.5),
#                         hue=None,
#                         p=0.8,
#                     ),
#                     Resize(img_size=self.image_size, head_size=(224, 224)),
#                     ToTensor(),
#                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
#                 ]
#             )
#             self.train_dataset = COCOGazeDataset(
#                 root=self.root,
#                 split="train",
#                 mode=self.mode,
#                 transform=train_tf,
#                 tr=(-0.1, 0.1),
#                 heatmap_size=self.heatmap_size,
#                 heatmap_sigma=self.heatmap_sigma,
#                 num_people=self.num_people,
#                 return_head_mask=self.return_head_mask,
#                 head_thr=self.head_thr,
#                 root_heads=self.root_heads,
#             )

#             val_tf = Compose(
#                 [
#                     Resize(img_size=self.image_size, head_size=(224, 224)),
#                     ToTensor(),
#                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
#                 ]
#             )
#             self.val_dataset = COCOGazeDataset(
#                 root=self.root,
#                 split="val",
#                 mode=self.mode,
#                 transform=val_tf,
#                 tr=(0.0, 0.0),
#                 heatmap_size=self.heatmap_size,
#                 heatmap_sigma=self.heatmap_sigma,
#                 num_people=self.num_people,
#                 return_head_mask=self.return_head_mask,
#                 head_thr=self.head_thr,
#                 root_heads=self.root_heads,
#             )

#         elif stage == "validate":
#             val_tf = Compose(
#                 [
#                     Resize(img_size=self.image_size, head_size=(224, 224)),
#                     ToTensor(),
#                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
#                 ]
#             )
#             self.val_dataset = COCOGazeDataset(
#                 root=self.root,
#                 split="val",
#                 mode=self.mode,
#                 transform=val_tf,
#                 tr=(0.0, 0.0),
#                 heatmap_size=self.heatmap_size,
#                 heatmap_sigma=self.heatmap_sigma,
#                 num_people=self.num_people,
#                 return_head_mask=self.return_head_mask,
#                 head_thr=self.head_thr,
#                 root_heads=self.root_heads,
#             )

#         elif stage == "test":
#             test_tf = Compose(
#                 [
#                     Resize(img_size=self.image_size, head_size=(224, 224)),
#                     ToTensor(),
#                     Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
#                 ]
#             )
#             self.test_dataset = COCOGazeDataset(
#                 root=self.root,
#                 split="test",
#                 mode=self.mode,
#                 transform=test_tf,
#                 tr=(0.0, 0.0),
#                 heatmap_size=self.heatmap_size,
#                 heatmap_sigma=self.heatmap_sigma,
#                 num_people=self.num_people,
#                 return_head_mask=self.return_head_mask,
#                 head_thr=self.head_thr,
#                 root_heads=self.root_heads,
#                 aggregate_test=self.aggregate_test,
#                 test_pad=self.test_pad,
#             )

#     def train_dataloader(self):
#         return DataLoader(
#             self.train_dataset,
#             batch_size=self.batch_size["train"],
#             shuffle=True,
#             num_workers=4,
#             pin_memory=True,
#         )

#     def val_dataloader(self):
#         return DataLoader(
#             self.val_dataset,
#             batch_size=self.batch_size["val"],
#             shuffle=False,
#             num_workers=4,
#             pin_memory=True,
#         )

#     def test_dataloader(self):
#         return DataLoader(
#             self.test_dataset,
#             batch_size=self.batch_size["test"],
#             shuffle=False,
#             num_workers=4,
#             pin_memory=True,
#         )
class COCOGazeDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        mode: str = "gop",
        transform: Union[Compose, None] = None,
        tr: Tuple[float, float] = (-0.1, 0.1),
        heatmap_sigma: int = 3,
        heatmap_size: int = 64,
        num_people: int = 1,
        head_thr: float = 0.5,
        return_head_mask: bool = False,
        root_heads: Union[str, None] = None,
        # head box generation params
        head_box_margin: float = 0.15,
        head_box_expand_k: float = 0.10,
    ) -> None:
        super().__init__()

        assert split in ("train", "val", "test")
        assert (num_people == -1) or (num_people > 0)
        assert 0.0 <= head_thr <= 1.0

        # single root for everything
        self.root = root
        self.mode = mode
        # 注意：沿用你当前文件中的“非 train 都用 *_val.json”的策略
        if split == "train":
            self.ann_file = os.path.join(self.root, "annotations", f"{self.mode}_{split}.json")
        else:
            self.ann_file = os.path.join(self.root, "annotations", f"{self.mode}_val.json")
        # self.coco = COCO(self.ann_file)
        # if "info" not in self.coco.dataset:
        #     self.coco.dataset["info"] = {"description": "auto-added"}
        #     self.coco.createIndex()
        self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
        self.split = split
        self.transform = transform
        self.heatmap_sigma = heatmap_sigma
        self.heatmap_size = heatmap_size
        self.num_people = num_people
        self.head_thr = head_thr
        self.return_head_mask = return_head_mask
        self.jitter_bbox = RandomHeadBboxJitter(p=1.0 if split == "train" else 0.0, tr=tr)
        self.head_box_margin = head_box_margin
        self.head_box_expand_k = head_box_expand_k

        self.images, self.gaze_anns, self.anns, self.image_to_det_anns = self._load_coco()
        # 统一按“逐标注”计数
        self.length = len(self.gaze_anns)

    # ------------------------------ utils --------------------------------- #
    def _load_coco(self):
        with open(self.ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        images = {img["id"]: img for img in data.get("images", [])}
        gaze_anns = data.get("annotations_gaze", [])
        anns = data.get("annotations", [])
        # Filter out entries without valid image_id or head_point
        valid = []
        for i, ann in enumerate(gaze_anns):
            img = images.get(ann.get("image_id"))
            hp = ann.get("head_point", None)
            if img is None or hp is None or len(hp) != 2:
                continue
            ann = {**ann, "_index": i}
            valid.append(ann)

        valid_det = []
        for i, ann in enumerate(anns):
            img = images.get(ann.get("image_id"))
            if img is None:
                continue
            ann = {**ann, "_index": i}
            valid_det.append(ann)

        image_to_det_anns = {}
        for a in valid_det:
            img_id = a["image_id"]
            image_to_det_anns.setdefault(img_id, []).append(a)

        return images, valid, valid_det, image_to_det_anns

    @staticmethod
    def _clamp_box_xyxy(box: torch.Tensor, w: int, h: int) -> torch.Tensor:
        box = box.clone()
        box[0::2] = torch.clamp(box[0::2], min=0.0, max=float(w))
        box[1::2] = torch.clamp(box[1::2], min=0.0, max=float(h))
        return box

    def _build_target_head_box(self, eye_xy: torch.Tensor, w: int, h: int) -> torch.Tensor:
        ex, ey = eye_xy.tolist()
        x_min = ex - (self.head_box_margin * w)
        y_min = ey - (self.head_box_margin * h)
        x_max = ex + (self.head_box_margin * w)
        y_max = ey + (self.head_box_margin * h)
        k = self.head_box_expand_k
        dx = abs(x_max - x_min)
        dy = abs(y_max - y_min)
        x_min -= k * dx
        y_min -= k * dy
        x_max += k * dx
        y_max += k * dy
        head_box = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)
        head_box = self._clamp_box_xyxy(head_box, w, h)
        return head_box

    def _load_context_heads(self, file_name: str, target_head_box: torch.Tensor) -> torch.Tensor:
        if self.root_heads is None:
            return torch.zeros((0, 4), dtype=torch.float32)
        stem, _ = os.path.splitext(file_name)
        det_path = os.path.join(self.root_heads, f"{stem}-head-detections.npy")
        if not os.path.exists(det_path):
            return torch.zeros((0, 4), dtype=torch.float32)
        det = np.load(det_path)
        if det.size == 0:
            return torch.zeros((0, 4), dtype=torch.float32)
        det = torch.tensor(det, dtype=torch.float32)  # [N,5] -> [x1,y1,x2,y2,score]
        scores = det[:, -1]
        heads = det[scores >= self.head_thr, :4]
        if heads.numel() == 0:
            return torch.zeros((0, 4), dtype=torch.float32)
        ious = box_iou(heads, target_head_box.unsqueeze(0)).flatten()
        heads = heads[ious <= 0.5]
        return heads

    # ------------------------------ dataset -------------------------------- #
    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Dict:
        # 统一的“单标注”路径（train/val/test 相同）
        ann = self.gaze_anns[index]
        det_ann = self.anns[index]
        img_info = self.images[ann["image_id"]]
        file_name = img_info["file_name"]
        if os.path.isabs(file_name):
            img_path = file_name
        else:
            # 与当前文件一致：非 train 用 'val' 目录
            if self.split == 'train':
                img_path = os.path.join(self.root, self.split, file_name)
            else:
                img_path = os.path.join(self.root, 'val', file_name)

        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        # --- target head ---
        eye_xy = torch.tensor(ann["head_point"], dtype=torch.float32)
        head_box = self._build_target_head_box(eye_xy, w, h).unsqueeze(0)  # [1,4]
        head_box = expand_bbox(head_box, w, h, k=0.0)

        # --- context heads (optional) ---
        context_heads = torch.zeros((0, 4), dtype=torch.float32)
        if (self.num_people == -1) or (self.num_people > 1):
            context_heads = self._load_context_heads(file_name, head_box[0])
            if self.split == "train" and context_heads.numel() > 0:
                perm = torch.randperm(context_heads.size(0))
                context_heads = context_heads[perm]
            keep = context_heads.size(0) if self.num_people == -1 else max(0, self.num_people - 1)
            context_heads = context_heads[:keep]

        # --- concat & jitter & square ---
        head_bboxes = torch.concat([context_heads, head_box], dim=0).to(torch.float32)
        if self.split == "train" and head_bboxes.numel() > 0:
            head_bboxes = self.jitter_bbox(head_bboxes, w, h)
        head_bboxes = square_bbox(head_bboxes, w, h)

        # --- crop heads ---
        heads: List[Image.Image] = [image.crop(hb.int().tolist()) for hb in head_bboxes]

        # --- normalize head bboxes ---
        head_bboxes_norm = head_bboxes / torch.tensor([w, h, w, h], dtype=torch.float32)
        head_bboxes_norm = torch.clamp(head_bboxes_norm, 0.0, 1.0)

        # --- gaze point ---
        gaze_pt_px = ann.get("gaze_point", [-1.0, -1.0])
        
        gaze_pt = torch.tensor(gaze_pt_px, dtype=torch.float32)
        gaze_cat_id = ann.get("category_id", None)
        inout_v = ann.get("inout", None)
        if inout_v is None:
            inout_v = 0 if (gaze_pt[0] < 0 or gaze_pt[1] < 0) else 1
        inout = torch.tensor(float(inout_v), dtype=torch.float32)
        if inout.item() == 1.0:
            gaze_pt = gaze_pt / torch.tensor([w, h], dtype=torch.float32)

        # --- gaze box ---
        try:
            gaze_box = ann['gaze_bbox']
        except:
            pass
        gaze_box = torch.as_tensor(gaze_box, dtype=torch.float32).reshape(4)
        gaze_box[2:] += gaze_box[:2]
        gaze_bbox_norm = gaze_box / torch.tensor([w, h, w, h], dtype=torch.float32)
        gaze_bbox_norm = torch.clamp(gaze_bbox_norm, 0.0, 1.0)

        det_boxes, det_labels = [], []
        for a in self.image_to_det_anns.get(ann["image_id"], []):
            x, y, w_box, h_box = a["bbox"]
            det_boxes.append([x + 0.5 * w_box, y + 0.5 * h_box, w_box, h_box])
            det_labels.append(a["category_id"])

        if len(det_boxes) > 0:
            det_boxes = torch.as_tensor(det_boxes, dtype=torch.float32) / torch.tensor([w, h, w, h])
            det_boxes = torch.clamp(det_boxes, 0.0, 1.0)
            det_labels = torch.as_tensor(det_labels, dtype=torch.int64)
        else:
            det_boxes = torch.zeros((0, 4), dtype=torch.float32)
            det_labels = torch.zeros((0,), dtype=torch.int64)

        # --- DINO 期望的 target 结构 ---
        target = {
            "boxes": det_boxes,          # [N,4] normalized
            "labels": det_labels,        # [N]
            "image_id": torch.tensor([ann["image_id"]]),
            "orig_size": torch.as_tensor([h, w]),
            "size": torch.as_tensor([h, w]),
        }

        # --- build sample ---
        sample: Dict = {
            "image": image,
            "target": target,
            "heads": heads,
            "head_bboxes": head_bboxes_norm,
            "gaze_bbox": gaze_bbox_norm,
            "class": torch.tensor(gaze_cat_id), 
            "gaze_pt": gaze_pt,
            "inout": inout,
            "id": ann.get("id", ann.get("_index", index)),
            "img_size": torch.tensor((w, h), dtype=torch.long),
            "path": file_name,
        }

        # --- transforms ---
        if self.transform:
            sample = self.transform(sample)

        # --- pad missing people ---
        if self.num_people != -1:
            num_heads = sample["head_bboxes"].size(0)
            missing = max(0, self.num_people - num_heads)
            if missing > 0:
                sample["head_bboxes"] = F.pad(sample["head_bboxes"], (0, 0, missing, 0), value=0.0)
                if isinstance(sample["heads"], torch.Tensor):
                    sample["heads"] = F.pad(sample["heads"], (0, 0, 0, 0, 0, 0, missing, 0), value=0.0)
                else:
                    sample["heads"] = [Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))] * missing + heads

        # --- centers ---
        sample["head_centers"] = torch.hstack([
            (sample["head_bboxes"][:, [0]] + sample["head_bboxes"][:, [2]]) / 2,
            (sample["head_bboxes"][:, [1]] + sample["head_bboxes"][:, [3]]) / 2,
        ])

        # --- gaze heatmap ---
        if sample["inout"].item() == 1.0:
            sample["gaze_heatmap"] = generate_gaze_heatmap(sample["gaze_pt"], sigma=self.heatmap_sigma, size=self.heatmap_size)
        else:
            sample["gaze_heatmap"] = torch.zeros((self.heatmap_size, self.heatmap_size), dtype=torch.float32)

        # --- gaze vector ---
        new_w, new_h = get_img_size(sample["image"])
        gaze_vec = sample["gaze_pt"] - sample["head_centers"][-1]
        gaze_vec = gaze_vec * torch.tensor([new_w, new_h], dtype=torch.float32)
        sample["gaze_vec"] = F.normalize(gaze_vec, p=2, dim=-1)

        # --- optional head masks ---
        if self.return_head_mask:
            sample["head_masks"] = generate_mask(sample["head_bboxes"], new_w, new_h)
        return sample

class COCOGazeDataModule(pl.LightningDataModule):
    def __init__(
        self,
        root: str,
        mode: str = "gop",
        batch_size: Union[int, Dict[str, int]] = 32,
        image_size: Union[int, Tuple[int, int]] = (224, 224),
        heatmap_sigma: int = 3,
        heatmap_size: Union[int, Tuple[int, int]] = 64,
        num_people: Dict[str, int] = {"train": 1, "val": -1, "test": -1},
        return_head_mask: bool = False,
        head_thr: float = 0.5,
        root_heads: Union[str, None] = None,
        use_test_split: bool = False,
    ) -> None:
        super().__init__()
        self.root = root
        self.mode = mode
        self.root_heads = root_heads if root_heads is not None else os.path.join(self.root, "heads")
        self.image_size = pair(image_size)
        self.heatmap_sigma = heatmap_sigma
        self.heatmap_size = heatmap_size
        self.num_people = num_people
        self.return_head_mask = return_head_mask
        self.head_thr = head_thr
        self.use_test_split = use_test_split
        self.batch_size = (
            {stage: batch_size for stage in ["train", "val", "test"]}
            if isinstance(batch_size, int)
            else batch_size
        )

    def setup(self, stage: str) -> None:
        if stage == "fit":
            train_tf = Compose(
                [
                    RandomCropSafeGaze(aspect=1.0, p=0.8, p_safe=1.0),
                    RandomHorizontalFlip(p=0.5),
                    ColorJitter(
                        brightness=(0.5, 1.5),
                        contrast=(0.5, 1.5),
                        saturation=(0.0, 1.5),
                        hue=None,
                        p=0.8,
                    ),
                    Resize(img_size=self.image_size, head_size=(224, 224)),
                    ToTensor(),
                    Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
                ]
            )
            self.train_dataset = COCOGazeDataset(
                root=self.root,
                split="train",
                mode=self.mode,
                transform=train_tf,
                tr=(-0.1, 0.1),
                heatmap_size=self.heatmap_size,
                heatmap_sigma=self.heatmap_sigma,
                num_people=self.num_people,
                return_head_mask=self.return_head_mask,
                head_thr=self.head_thr,
                root_heads=self.root_heads,
            )

            val_tf = Compose(
                [
                    Resize(img_size=self.image_size, head_size=(224, 224)),
                    ToTensor(),
                    Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
                ]
            )
            self.val_dataset = COCOGazeDataset(
                root=self.root,
                split="val",
                mode=self.mode,
                transform=val_tf,
                tr=(0.0, 0.0),
                heatmap_size=self.heatmap_size,
                heatmap_sigma=self.heatmap_sigma,
                num_people=self.num_people,
                return_head_mask=self.return_head_mask,
                head_thr=self.head_thr,
                root_heads=self.root_heads,
            )

        elif stage == "validate":
            val_tf = Compose(
                [
                    Resize(img_size=self.image_size, head_size=(224, 224)),
                    ToTensor(),
                    Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
                ]
            )
            self.val_dataset = COCOGazeDataset(
                root=self.root,
                split="val",
                mode=self.mode,
                transform=val_tf,
                tr=(0.0, 0.0),
                heatmap_size=self.heatmap_size,
                heatmap_sigma=self.heatmap_sigma,
                num_people=self.num_people,
                return_head_mask=self.return_head_mask,
                head_thr=self.head_thr,
                root_heads=self.root_heads,
            )

        elif stage == "test":
            test_tf = Compose(
                [
                    Resize(img_size=self.image_size, head_size=(224, 224)),
                    ToTensor(),
                    Normalize(img_mean=IMG_MEAN, img_std=IMG_STD),
                ]
            )
            self.test_dataset = COCOGazeDataset(
                root=self.root,
                split="test",
                mode=self.mode,
                transform=test_tf,
                tr=(0.0, 0.0),
                heatmap_size=self.heatmap_size,
                heatmap_sigma=self.heatmap_sigma,
                num_people=self.num_people,
                return_head_mask=self.return_head_mask,
                head_thr=self.head_thr,
                root_heads=self.root_heads,
            )

    def train_dataloader(self):
        test = self.train_dataset[0]
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size["train"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        test = self.train_dataset[0]
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size["val"],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    def test_dataloader(self):
        test = self.test_dataset[0]
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size["test"],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=collate_fn,
        )

def collate_fn(samples):
    batch = {
        "image": torch.stack([s["image"] for s in samples]),   # torch.Tensor [B,3,H,W]
        "target": [s["target"] for s in samples],
        "heads": torch.stack([s["heads"] for s in samples]),
        "head_centers": torch.stack([s["head_centers"] for s in samples]),
        "gaze_heatmap": torch.stack([s["gaze_heatmap"] for s in samples]),
        "gaze_vec": torch.stack([s["gaze_vec"] for s in samples]),
        "class": torch.stack([s["class"] for s in samples]),
        "gaze_bbox": torch.stack([s["gaze_bbox"] for s in samples]),
        "gaze_pt": torch.stack([s["gaze_pt"] for s in samples]),
        "inout": torch.stack([s["inout"] for s in samples]),
        "head_bboxes": torch.stack([s["head_bboxes"] for s in samples]),
        "img_size": torch.stack([s["img_size"] for s in samples]),
        "path": [s["path"] for s in samples],
        "id": [s["id"] for s in samples],
    }

    return batch