"""Download CIFAR-100 from the HuggingFace mirror and export plain .npy arrays.

The official cs.toronto.edu mirror is ~0.06 MB/s from this server; the HF mirror
is ~0.8 MB/s.  Exporting arrays avoids torchvision's MD5 check (which would
force a re-download) and keeps the dataset immutable/read-only.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://hf-mirror.com/datasets/uoft-cs/cifar100/resolve/main/cifar100"
FILES = {"train": "train-00000-of-00001.parquet",
         "test": "test-00000-of-00001.parquet"}


def download(url, path, chunk=1 << 20):
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = path.stat().st_size if path.exists() else 0
    headers = {"User-Agent": "curl/8"}
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
        total = r.headers.get("Content-Length")
        total = int(total) + pos if total else None
        done = pos
        last = 0
        while True:
            b = r.read(chunk)
            if not b:
                break
            f.write(b)
            done += len(b)
            if done - last > 20 * 1024 * 1024:
                last = done
                rate = done / 1e6 / max(time.time() - t0, 1e-6)
                print(f"  {path.name}: {done/1e6:.1f}/{(total or 0)/1e6:.1f} MB "
                      f"({rate:.2f} MB/s)", flush=True)
    print(f"  {path.name}: {path.stat().st_size/1e6:.1f} MB done", flush=True)


def convert(parquet_path, out_dir, split):
    import pyarrow.parquet as pq
    from PIL import Image
    pf = pq.ParquetFile(parquet_path)
    images, labels = [], []
    n = 0
    for batch in pf.iter_batches(batch_size=2048, columns=["img", "fine_label"]):
        imgs = batch.column("img").to_pylist()
        labs = batch.column("fine_label").to_pylist()
        for d, lab in zip(imgs, labs):
            raw = d["bytes"] if isinstance(d, dict) else d
            arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            if arr.shape != (32, 32, 3):
                arr = np.asarray(Image.fromarray(arr).resize((32, 32)), dtype=np.uint8)
            images.append(arr)
            labels.append(int(lab))
        n += len(imgs)
        print(f"  {split}: decoded {n}", flush=True)
    np.save(out_dir / f"{split}_images.npy", np.stack(images))
    np.save(out_dir / f"{split}_labels.npy", np.asarray(labels, dtype=np.int64))
    return len(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/stt/ycm/LSCD/data")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    cache = root / "hf_cache"
    out = root / "cifar100_hf"
    out.mkdir(parents=True, exist_ok=True)
    for split, name in FILES.items():
        p = cache / name
        need = not p.exists() or p.stat().st_size < 1000
        if need and args.download:
            download(f"{BASE}/{name}", p)
        if p.exists():
            convert(p, out, split)
    meta = {"source": "HF uoft-cs/cifar100", "format": "npy HWC uint8",
            "train": int(len(np.load(out / "train_labels.npy", mmap_mode="r"))),
            "test": int(len(np.load(out / "test_labels.npy", mmap_mode="r")))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    sys.exit(main())
