"""Export OWLv2 to ONNX so detection can run with onnxruntime where torch is blocked.

Run this ONCE on any machine that has torch (Colab, a friend's laptop, CI):

    python -m pipeline.labeling.export_onnx --out pipeline/labeling/cache/owlv2_vision.onnx [--text] [--vocab ...]

Outputs:
  owlv2_vision.onnx   pixel_values (1,3,960,960) -> class_embeds (1,P,512), logit_shift (1,P),
                      logit_scale (1,P), boxes (1,P,4)       [P = 3600; ~400 MB fp32]
  owlv2_text.onnx     (with --text) input_ids/attention_mask (B,16) -> text_embeds (B,512)
  text_*.npz          text embeddings for the given vocab (always written next to the cache)

Then on the torch-less machine copy the files into pipeline/labeling/cache/ and run
`python -m pipeline.labeling.run ... --backend onnx`. With only the vision model, the
vocabulary is limited to vocabs whose text embeddings were cached (the default one is
committed); with --text any vocab works (needs the `tokenizers` package, no torch).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .detector import CACHE_DIR, FEATURE_NAMES, MODEL_ID, INPUT_SIZE, TorchOwl, image_heads, load_or_build_text_embeds
from .vocab import load_vocab


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(CACHE_DIR / "owlv2_vision.onnx"))
    ap.add_argument("--text", action="store_true", help="also export the text encoder")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify", action="store_true", help="compare onnxruntime vs torch on a random image")
    a = ap.parse_args(argv)

    import torch

    be = TorchOwl()
    model = be.model
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    class Vision(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return image_heads(self.m, pixel_values)

    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    t = time.time()
    torch.onnx.export(Vision(model).eval(), (x,), str(out), input_names=["pixel_values"],
                      output_names=list(FEATURE_NAMES), opset_version=a.opset, dynamo=False)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB) in {time.time() - t:.0f}s")

    if a.text:
        class Text(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, input_ids, attention_mask):
                e = self.m.owlv2.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
                return e if isinstance(e, torch.Tensor) else e.pooler_output

        tp = out.with_name(out.stem.replace("_vision", "") + "_text.onnx")
        ids = torch.ones(2, 16, dtype=torch.int64)
        torch.onnx.export(Text(model).eval(), (ids, ids), str(tp), input_names=["input_ids", "attention_mask"],
                          output_names=["text_embeds"], opset_version=a.opset, dynamo=False,
                          dynamic_axes={"input_ids": {0: "b"}, "attention_mask": {0: "b"}, "text_embeds": {0: "b"}})
        print(f"wrote {tp} ({tp.stat().st_size / 1e6:.0f} MB)")

    load_or_build_text_embeds(load_vocab(a.vocab), be)

    if a.verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        xn = np.random.default_rng(0).normal(size=(1, 3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
        ref = be.image_features(xn)
        t = time.time()
        got = sess.run(list(FEATURE_NAMES), {"pixel_values": xn})
        print(f"onnxruntime {time.time() - t:.1f}s")
        for k, g in zip(FEATURE_NAMES, got):
            print(f"  {k}: max abs diff {np.abs(g[0] - ref[k]).max():.2e}")


if __name__ == "__main__":
    main()
