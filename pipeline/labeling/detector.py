"""Open-vocabulary 2D detection with OWLv2 (google/owlv2-base-patch16-ensemble).

The model is split so the expensive, text-independent part can run under either
backend and everything after it is numpy:

  image (H,W,3) uint8
    -> preprocess()                 numpy/cv2: pad to square (bottom/right, black), resize 960, CLIP norm
    -> backend.image_features()     torch (transformers) or onnxruntime:
                                      class_embeds (P,512) L2-normalised, logit_shift (P,),
                                      logit_scale (P,) (already elu+1), boxes (P,4) cxcywh in [0,1]
    -> decode()                     numpy: logits vs cached text embeddings, per-class threshold, NMS

Text embeddings (one averaged, L2-normalised vector per vocab class) are computed once
with torch and cached in pipeline/labeling/cache/text_<model>_<vocabhash>.npz, so the
onnxruntime path needs no torch for an already-embedded vocabulary.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vocab import VocabClass

MODEL_ID = "google/owlv2-base-patch16-ensemble"
INPUT_SIZE = 960
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
CACHE_DIR = Path(__file__).with_name("cache")


# ----------------------------------------------------------------------------- preprocessing
def preprocess(img_rgb: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float]:
    """Return (pixel_values (1,3,size,size) float32, scale) where pixel = box_norm * scale."""
    import cv2

    h, w = img_rgb.shape[:2]
    s = max(h, w)
    sq = np.zeros((s, s, 3), np.float32)
    sq[:h, :w] = img_rgb.astype(np.float32) / 255.0
    if s != size:
        sq = cv2.resize(sq, (size, size), interpolation=cv2.INTER_LINEAR)
    sq = (sq - MEAN) / STD
    return np.ascontiguousarray(sq.transpose(2, 0, 1)[None]), float(s)


# ----------------------------------------------------------------------------- decoding
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def class_logits(feats: dict, text_embeds: np.ndarray) -> np.ndarray:
    """OWL class head in numpy: ((ce . q) + shift) * scale  -> (P,Q) logits."""
    q = text_embeds / (np.linalg.norm(text_embeds, axis=-1, keepdims=True) + 1e-6)
    return (feats["class_embeds"] @ q.T + feats["logit_shift"][:, None]) * feats["logit_scale"][:, None]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes a (N,4) and b (M,4)."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).clip(0).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).clip(0).prod(-1)
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou]
    return keep


@dataclass
class DecodeParams:
    threshold: float = 0.25          # default per-class score threshold
    nms_iou: float = 0.3             # per-class NMS
    cross_nms_iou: float = 0.8       # class-agnostic NMS (same box, different label)
    min_box_px: float = 8.0          # drop tiny boxes
    max_box_frac: float = 0.6        # drop boxes covering more than this fraction of the image
    max_dets: int = 60


def decode(
    feats: dict,
    text_embeds: np.ndarray,
    classes: list[VocabClass],
    scale: float,
    img_w: int,
    img_h: int,
    p: DecodeParams = DecodeParams(),
) -> list[dict]:
    """Turn per-patch features into detections [{label, score, box:[x0,y0,x1,y1]}] in pixels."""
    probs = sigmoid(class_logits(feats, text_embeds))          # (P,Q)
    best = probs.argmax(1)
    score = probs[np.arange(len(best)), best]
    thr = np.array([c.threshold if c.threshold is not None else p.threshold for c in classes])
    ignore = np.array([c.ignore for c in classes])
    keep = (score >= thr[best]) & ~ignore[best]
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return []
    cx, cy, bw, bh = (feats["boxes"][idx] * scale).T
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)
    wh = boxes[:, 2:] - boxes[:, :2]
    ok = (wh.min(1) >= p.min_box_px) & (wh.prod(1) <= p.max_box_frac * img_w * img_h)
    idx, boxes = idx[ok], boxes[ok]
    lab, sc = best[idx], score[idx]
    kept: list[int] = []
    for c in np.unique(lab):
        m = np.nonzero(lab == c)[0]
        kept += [int(m[k]) for k in nms(boxes[m], sc[m], p.nms_iou)]
    kept = np.array(kept, int)
    if len(kept):
        kk = nms(boxes[kept], sc[kept], p.cross_nms_iou)
        kept = kept[kk]
    kept = kept[np.argsort(-sc[kept])][: p.max_dets]
    return [
        {"label": classes[lab[i]].label, "score": round(float(sc[i]), 4),
         "box": [round(float(v), 1) for v in boxes[i]]}
        for i in kept
    ]


# ----------------------------------------------------------------------------- text embeddings
def vocab_hash(classes: list[VocabClass], model_id: str = MODEL_ID) -> str:
    blob = json.dumps([model_id] + [[c.label] + c.prompts for c in classes])
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def text_cache_path(classes: list[VocabClass], model_id: str = MODEL_ID) -> Path:
    return CACHE_DIR / f"text_{model_id.split('/')[-1]}_{vocab_hash(classes, model_id)}.npz"


def load_or_build_text_embeds(classes: list[VocabClass], backend=None, model_id: str = MODEL_ID) -> np.ndarray:
    path = text_cache_path(classes, model_id)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["labels"]) == [c.label for c in classes]:
            return z["embeds"].astype(np.float32)
    if backend is None or not hasattr(backend, "encode_text"):
        raise RuntimeError(
            f"no cached text embeddings at {path}; run once with the torch backend "
            "(or export the text encoder with export_onnx --text) to build them")
    embeds = np.stack([backend.encode_text(c.prompts) for c in classes]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeds=embeds, labels=np.array([c.label for c in classes]))
    return embeds


def _avg_normalised(e: np.ndarray) -> np.ndarray:
    e = e / (np.linalg.norm(e, axis=-1, keepdims=True) + 1e-6)
    m = e.mean(0)
    return m / (np.linalg.norm(m) + 1e-6)


# ----------------------------------------------------------------------------- backends
class TorchOwl:
    """transformers + torch backend (CPU)."""

    name = "torch"

    def __init__(self, model_id: str = MODEL_ID, threads: int | None = None):
        import torch
        from transformers import AutoTokenizer, Owlv2ForObjectDetection

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.model_id = model_id
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).eval()
        self.tok = AutoTokenizer.from_pretrained(model_id)

    def encode_text(self, prompts: list[str]) -> np.ndarray:
        t = self.tok(prompts, padding="max_length", max_length=16, truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            e = self.model.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        if not isinstance(e, self.torch.Tensor):  # some versions return a ModelOutput
            e = getattr(e, "pooler_output", None) if getattr(e, "text_embeds", None) is None else e.text_embeds
        return _avg_normalised(e.numpy())

    def image_features(self, pixel_values: np.ndarray) -> dict:
        with self.torch.no_grad():
            out = image_heads(self.model, self.torch.from_numpy(pixel_values))
        return {k: v[0].numpy() for k, v in zip(FEATURE_NAMES, out)}


FEATURE_NAMES = ("class_embeds", "logit_shift", "logit_scale", "boxes")


def image_heads(model, pixel_values):
    """Text-independent OWLv2 heads. Shared by the torch backend and the ONNX export."""
    import torch

    feature_map, _ = model.image_embedder(pixel_values=pixel_values)
    b, h, w, d = feature_map.shape
    feats = feature_map.reshape(b, h * w, d)
    head = model.class_head
    ce = head.dense0(feats)
    ce = ce / (torch.linalg.norm(ce, dim=-1, keepdim=True) + 1e-6)
    shift = head.logit_shift(feats)[..., 0]
    scale = head.elu(head.logit_scale(feats))[..., 0] + 1
    boxes = model.box_predictor(feats, feature_map)
    return ce, shift, scale, boxes


class OnnxOwl:
    """onnxruntime backend: needs the exported vision model (see export_onnx.py)."""

    name = "onnx"

    def __init__(self, onnx_path: str | Path, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        text_path = Path(onnx_path).with_name(Path(onnx_path).stem.replace("_vision", "") + "_text.onnx")
        self.text_sess = None
        if text_path.exists():
            self.text_sess = ort.InferenceSession(str(text_path), so, providers=["CPUExecutionProvider"])
            from tokenizers import Tokenizer  # no torch needed

            self.tok = Tokenizer.from_pretrained(MODEL_ID)
            self.tok.enable_padding(length=16, pad_id=0)
            self.tok.enable_truncation(16)

    def image_features(self, pixel_values: np.ndarray) -> dict:
        out = self.sess.run(list(FEATURE_NAMES), {"pixel_values": pixel_values.astype(np.float32)})
        return {k: v[0] for k, v in zip(FEATURE_NAMES, out)}

    def encode_text(self, prompts: list[str]) -> np.ndarray:
        if self.text_sess is None:
            raise RuntimeError("no text encoder ONNX next to the vision model")
        enc = self.tok.encode_batch(prompts)
        ids = np.array([e.ids for e in enc], np.int64)
        mask = np.array([e.attention_mask for e in enc], np.int64)
        (e,) = self.text_sess.run(["text_embeds"], {"input_ids": ids, "attention_mask": mask})
        return _avg_normalised(e)


def make_backend(kind: str = "auto", onnx_path: str | Path | None = None, threads: int | None = None):
    onnx_path = Path(onnx_path) if onnx_path else CACHE_DIR / "owlv2_vision.onnx"
    if kind == "onnx" or (kind == "auto" and onnx_path.exists()):
        return OnnxOwl(onnx_path, threads)
    return TorchOwl(threads=threads)
