"""[qemac-vision] The Qwen4 vision tower on a Metal GPU (macOS), for QEmac: the same prompt contract as
vision.VisionEncoder (expand -> ids, embeddings, M-RoPE positions, delta), with the encoder run by PolyStrata's
`strata-vision` (MIT; its own Qwen vision tower, Metal on macOS) as a resident helper process.

Why not vision.py with torch's Metal backend: torch stopped shipping Intel-Mac builds at 2.2, and strata-vision
already runs this tower on the AMD GPU of these Macs. The projector file it reads (the model's mmproj GGUF) holds
the same weights as this model's model.visual.* tensors, bit for bit (checked tensor by tensor for
Qwen4-35B-A3B-Heretic-IQ4_NL.mmproj.gguf against the QEngine checkpoint's base.safetensors).

The helper's protocol (strata-vision, resident):
  start:  "READY <n_embd> <reader> ..." on stdout
  stdin:  "ENC <image path> <output path>"  ->  "OK <n_tokens> <nx> <ny> <ms>" or "ERR <message>";  "QUIT"
  output: int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}, then float32 [n_tokens][n_embd], row i at merged-grid
          position (x = i % nx, y = i / nx): the row order of vision.py's expand (rows of the merged grid, left to right).
Only numpy and PIL are needed: no torch, nothing on the CUDA card."""
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request

import numpy as np
from PIL import Image

from qe_env import env_int, env_str

IMG_TOKEN = 1 << 30  # engine: ids >= this are image rows (kImgToken), as in vision.py
SVE_MAGIC = 0x31455653
DEFAULT_EXE = os.path.expanduser("~/.local/polystrata-mc/bin/strata-vision")


class BF16Rows:
    """Image embeddings [rows, hidden] as bf16 bits (uint16) in a contiguous numpy array, with the part of the torch
    tensor interface engine.Engine.start uses (contiguous, data_ptr, shape, numel)."""

    def __init__(self, a):
        self.a = np.ascontiguousarray(a, dtype=np.uint16)
        self.shape = self.a.shape

    def contiguous(self):
        return self

    def data_ptr(self):
        return self.a.ctypes.data

    def numel(self):
        return self.a.size


def f32_to_bf16(x):
    """float32 -> bf16 bits, round to nearest even (as torch's .to(torch.bfloat16)); NaN stays NaN."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    out = ((u + r) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        out[nan] = 0x7FC0
    return out


class MetalVisionEncoder:
    ondemand = False  # (vision.py's on-demand CUDA memory: nothing of it applies)

    def __init__(self, model_dir, mmproj, exe=None, max_pixels=4 * 1024 * 1024):
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        v = cfg["vision_config"]
        self.image_token = cfg["image_token_id"]
        self.merge = v["spatial_merge_size"]
        self.hidden = v.get("out_hidden_size") or (cfg.get("text_config") or cfg).get("hidden_size")
        self.exe = exe or env_str("QE_VISION_EXE") or DEFAULT_EXE
        self.mmproj = mmproj or env_str("QE_VISION_MMPROJ")
        if not self.mmproj or not os.path.exists(self.mmproj):
            raise RuntimeError("the Metal vision encoder needs the model's projector file: --vision-mmproj "
                               "<...mmproj.gguf> (or QE_VISION_MMPROJ)")
        if not (os.path.isfile(self.exe) and os.access(self.exe, os.X_OK)):
            raise RuntimeError(f"no strata-vision at {self.exe} (PolyStrata-mc's picture reader; --vision-exe or "
                               "QE_VISION_EXE)")
        # one token per (16 * merge)^2 = 32x32 pixels, as vision.py's --max-image-pixels
        f = 16 * self.merge
        self.max_tokens = max(1, max_pixels // (f * f))
        self.gate = contextlib.nullcontext  # (app.py sets the engine's driver gate: the encoder never touches CUDA)
        self.cache, self.cache_bytes = {}, 0
        self.cache_limit = env_int("QE_VISION_CACHE_MB", 512) << 20
        self.tmp = tempfile.mkdtemp(prefix="qe-vision-")
        self.lock = threading.Lock()
        self.proc = None
        self.info = ""
        self._start()

    def _start(self):
        args = [self.exe, "--mmproj", self.mmproj, "--gpu", "--max-tokens", str(self.max_tokens)]
        # stderr goes to the server's log (the helper's GPU, warm-up and errors); stdout carries the protocol
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                                     bufsize=1)
        line = self.proc.stdout.readline().strip()
        if not line.startswith("READY"):
            self._stop()
            raise RuntimeError(f"strata-vision did not start: {line or 'no answer'}")
        parts = line.split()
        n_embd = int(parts[1])
        if self.hidden and n_embd != self.hidden:
            self._stop()
            raise RuntimeError(f"the projector gives {n_embd}-wide rows, the model reads {self.hidden}")
        self.hidden = n_embd
        self.info = line

    def _stop(self):
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.wait(5)
            except Exception:
                p.kill()
                p.wait()

    def close(self):
        self._stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _encode_file(self, path):
        out = os.path.join(self.tmp, "rows.sve")
        for _ in range(2):  # a helper that died (or answered nothing) is started once more
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            try:
                self.proc.stdin.write(f"ENC {path} {out}\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline().strip()
            except (BrokenPipeError, OSError):
                line = ""
            if line.startswith("OK"):
                break
            if line.startswith("ERR"):
                raise ValueError(f"the vision encoder refused the image: {line[4:]}")
            self._stop()
        else:
            raise RuntimeError("the vision encoder (strata-vision) stopped")
        hdr = np.fromfile(out, np.int32, 5)
        if hdr.size != 5 or int(hdr[0]) != SVE_MAGIC:
            raise RuntimeError("the vision encoder wrote no rows")
        n, nx, ny, d = (int(x) for x in hdr[1:])
        if n != nx * ny or d != self.hidden:
            raise RuntimeError(f"unexpected encoder output: {n} rows on a {nx}x{ny} grid, width {d}")
        rows = np.fromfile(out, np.float32, n * d, offset=20).reshape(n, d)
        if not np.isfinite(rows).all():
            raise RuntimeError("the vision encoder returned non-finite rows")
        return rows, nx, ny

    def embed(self, data):
        """Raw image bytes -> (digest, embeddings BF16Rows [tokens, hidden], grid (t, h, w) in patches), cached."""
        dg = hashlib.sha256(data).digest()
        hit = self.cache.get(dg)
        if hit is not None:
            self.cache[dg] = self.cache.pop(dg)  # LRU order
            return (dg,) + hit
        img = Image.open(io.BytesIO(data))
        path = os.path.join(self.tmp, "image")
        with self.lock:
            if img.format in ("PNG", "JPEG", "BMP", "GIF"):  # stb_image reads these as they are
                with open(path, "wb") as fh:
                    fh.write(data)
            else:  # anything else (WebP, TIFF, ...) as PNG
                img.convert("RGB").save(path, "PNG")
            rows, nx, ny = self._encode_file(path)
        e = BF16Rows(f32_to_bf16(rows))
        grid = (1, ny * self.merge, nx * self.merge)
        self.cache[dg] = (e, grid)
        self.cache_bytes += e.numel() * 2
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            old = next(iter(self.cache))
            self.cache_bytes -= self.cache.pop(old)[0].numel() * 2
        return dg, e, grid

    def expand(self, ids, images):
        """vision.VisionEncoder.expand, numpy only: the i-th <|image_pad|> in ids becomes images[i]'s rows (content-derived
        ids >= IMG_TOKEN) with their M-RoPE positions. Returns (ids, embeddings or None, rope3 int32 [n, 3] or None,
        delta)."""
        pads = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(pads) != len(images):
            raise ValueError(f"{len(images)} images but {len(pads)} image placeholders")
        if not images:
            return ids, None, None, 0
        out, embs, pos = [], [], []
        cur, prev = 0, 0
        for p, data in zip(pads, images):
            text = ids[prev:p]
            out += text
            pos += [(cur + i,) * 3 for i in range(len(text))]
            cur += len(text)
            dg, e, (t, gh, gw) = self.embed(data)
            lh, lw = gh // self.merge, gw // self.merge
            base = int.from_bytes(dg[:4], "little") & (IMG_TOKEN - 1)
            out += [IMG_TOKEN | ((base + j) & (IMG_TOKEN - 1)) for j in range(lh * lw)]
            pos += [(cur, cur + r, cur + c) for r in range(lh) for c in range(lw)]
            cur += max(lh, lw)
            embs.append(e.a)
            prev = p + 1
        text = ids[prev:]
        out += text
        pos += [(cur + i,) * 3 for i in range(len(text))]
        cur += len(text)
        emb = BF16Rows(np.concatenate(embs))
        rope3 = np.asarray(pos, np.int32)
        return out, emb, rope3, cur - len(out)


def load_image_bytes(src):
    """data: URL, base64 string or http(s) URL -> raw bytes (vision.load_image_bytes, without its torch import)."""
    if src.startswith("data:"):
        return base64.b64decode(src.split(",", 1)[1])
    if src.startswith("http://") or src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=30) as r:
            return r.read()
    return base64.b64decode(src)
