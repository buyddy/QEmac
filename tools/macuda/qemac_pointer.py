"""qemac-make-pointer: a QEngine pointer, a small GGUF that stands for a QEngine model folder.

Apps that list models as GGUF files (ToshLLM's library) cannot offer a QEngine checkpoint, which is a folder of
safetensors files. A pointer is a GGUF with metadata only (no tensors):

  general.architecture   "qengine"
  general.name           the folder's name (apps file the model by it: a "Qwen4-..." pointer is a Qwen model)
  general.quantized_by   "QEngine" (ToshLLM shows it as the model's maker)
  qengine.model_dir      the folder, relative to the pointer (absolute when the folder is far from it)
  qengine.mmproj         a vision projector, named the same way (optional)
  qengine.model_type     config.json's model_type
  qengine.context_length / block_count / expert_count / expert_used_count / attention.head_count(_kv) /
  attention.key_length / attention.value_length
                         from config.json, for what apps read from a GGUF header: the trained context, the MoE
                         badge, and the head size ToshLLM checks a TurboQuant KV setting against before it starts
                         (QEmac itself ignores the caller's KV settings)

When an app starts a llama-server with `-m POINTER`, qemac-llama-server-mc (and ToshLLM MC's engine launcher) run the
folder the pointer names, with its projector when the app names none. llama.cpp itself cannot load a pointer.

  qemac-make-pointer FOLDER [FOLDER...] [--mmproj FILE] [--out FILE] [--force]

The pointer goes in the folder, named after it (FOLDER/<folder name>.gguf), so it moves with the folder; --out puts it
elsewhere (one folder only). Without --mmproj, the first *mmproj*.gguf in the folder is used, if any. An existing
pointer is replaced only with --force; a file that is not a pointer never is.

ToshLLM pairs a model with a projector only from the model's own folder, by name: that pairing gives it the Vision badge,
the model's settings and the vision switch. So a projector that lives elsewhere also gets a link beside the pointer,
<pointer name>.mmproj.gguf (a symbolic link: no copy). An existing file of that name that is not such a link is kept.
"""
import glob
import json
import os
import struct
import sys

ARCH = "qengine"
VERSION = 1
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_INTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}


def read_kv(path, prefixes=("general.", "qengine.")):
    """The string and integer metadata of a GGUF header whose keys start with one of `prefixes`; None if not a GGUF."""
    out = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            f.read(4)
            _, n_kv = struct.unpack("<QQ", f.read(16))

            def string():
                n, = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            for _ in range(n_kv):
                k = string()
                t, = struct.unpack("<I", f.read(4))
                want = k.startswith(prefixes)
                if t == 8:
                    v = string()
                    if want:
                        out[k] = v
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(cnt):
                            string()
                    else:
                        f.seek(_SIZES[et] * cnt, 1)
                elif t in _INTS:
                    v, = struct.unpack(_INTS[t], f.read(_SIZES[t]))
                    if want:
                        out[k] = v
                else:
                    f.seek(_SIZES[t], 1)
    except (OSError, KeyError, struct.error):
        return out or None
    return out


def is_pointer(kv):
    return bool(kv) and kv.get("general.architecture") == ARCH and "qengine.model_dir" in kv


def resolve(pointer, kv, key):
    """A path a pointer names (relative to the pointer's own folder), or None."""
    v = kv.get(key)
    if v is None:
        return None
    return os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(pointer)), os.path.expanduser(str(v))))


def qe_folder(path):
    """The QEngine checkpoint folder at `path`, or None: a config.json whose quantization_config.quant_method is
    "qengine", or, without that, QEngine's file layout (base.safetensors and experts-*.safetensors)."""
    if not os.path.isdir(path):
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    if str((cfg.get("quantization_config") or {}).get("quant_method") or "").lower() == "qengine":
        return os.path.realpath(path)
    if os.path.isfile(os.path.join(path, "base.safetensors")) and \
            glob.glob(os.path.join(glob.escape(path), "experts-*.safetensors")):
        return os.path.realpath(path)
    return None


def stored(target, pointer):
    """How the pointer names `target`: relative when it is in the pointer's folder, below it or one level up (they move
    together), else absolute."""
    rel = os.path.relpath(target, os.path.dirname(pointer))
    return target if rel.startswith(os.pardir + os.sep + os.pardir) else rel


def write(path, kv):
    """A GGUF v3 file with metadata only. kv: key -> str, or int (stored as uint32)."""
    def s(v):
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    body = b"".join(s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, int(v)))
                    for k, v in kv.items())
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body)
    os.replace(tmp, path)


def make(folder, out=None, mmproj=None, force=False):
    """Write the pointer for `folder`; returns its path. Raises ValueError with the reason when it cannot."""
    real = qe_folder(os.path.expanduser(folder))
    if not real:
        raise ValueError(f"{folder} is not a QEngine checkpoint folder (no config.json with quant_method qengine, and "
                         "no base.safetensors + experts-*.safetensors)")
    name = os.path.basename(real)
    out = os.path.abspath(os.path.expanduser(out)) if out else os.path.join(real, name + ".gguf")
    if os.path.exists(out):
        kv = read_kv(out)
        if not is_pointer(kv):
            raise ValueError(f"{out} exists and is not a QEngine pointer: not replaced")
        if not force:
            raise ValueError(f"{out} exists (points to {resolve(out, kv, 'qengine.model_dir')}): --force replaces it")
    if mmproj:
        mmproj = os.path.realpath(os.path.expanduser(mmproj))
    else:
        found = sorted(p for p in glob.glob(os.path.join(glob.escape(real), "*mmproj*.gguf"))
                       if not os.path.basename(p).startswith("._"))
        mmproj = found[0] if found else None
    if mmproj and (read_kv(mmproj, ("general.architecture",)) or {}).get("general.architecture") != "clip":
        raise ValueError(f"{mmproj} is not a vision projector (GGUF architecture clip)")
    with open(os.path.join(real, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    text = cfg.get("text_config") or cfg
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name, "general.quantized_by": "QEngine",
          "qengine.pointer_version": VERSION, "qengine.model_dir": stored(real, out),
          "qengine.model_type": str(cfg.get("model_type") or text.get("model_type") or "")}
    if mmproj:
        kv["qengine.mmproj"] = stored(mmproj, out)
    heads = text.get("num_attention_heads")
    head_dim = text.get("head_dim") or (text.get("hidden_size") // heads
                                        if isinstance(heads, int) and heads and isinstance(text.get("hidden_size"), int)
                                        else None)
    for key, v in (("context_length", text.get("max_position_embeddings")),
                   ("block_count", text.get("num_hidden_layers")),
                   ("expert_count", text.get("num_experts")), ("expert_used_count", text.get("num_experts_per_tok")),
                   ("attention.head_count", heads), ("attention.head_count_kv", text.get("num_key_value_heads")),
                   ("attention.key_length", head_dim), ("attention.value_length", head_dim)):
        if isinstance(v, int) and 0 < v < 2 ** 32:
            kv[f"qengine.{key}"] = v
    write(out, kv)
    return out, real, mmproj, pair_projector(out, mmproj)


def pair_projector(pointer, mmproj):
    """A link to `mmproj` beside the pointer, named as ToshLLM pairs projectors (<pointer stem>.mmproj.gguf), when the
    projector is not in the pointer's folder already. Returns what was done, for the report."""
    if not mmproj:
        return None
    here = os.path.dirname(pointer)
    if os.path.dirname(mmproj) == here:
        return "beside the pointer already"
    link = os.path.join(here, os.path.basename(pointer)[:-len(".gguf")] + ".mmproj.gguf")
    target = stored(mmproj, link)
    if os.path.islink(link):
        if os.readlink(link) == target:
            return f"linked as {link}"
        os.remove(link)          # one of ours, to an older projector
    elif os.path.exists(link):
        return f"{link} exists and is not a link: kept (ToshLLM pairs that one)"
    try:
        os.symlink(target, link)
    except OSError as e:
        return f"could not link it beside the pointer ({e}): ToshLLM will not show the model's vision settings"
    return f"linked as {link}"


def main(argv):
    folders, out, mmproj, force = [], None, None, False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__.strip())
            return 0
        if a in ("--out", "--mmproj") and i + 1 < len(argv):
            if a == "--out":
                out = argv[i + 1]
            else:
                mmproj = argv[i + 1]
            i += 1
        elif a == "--force":
            force = True
        elif a.startswith("-"):
            print(f"qemac-make-pointer: unknown option {a} (--help lists them)", file=sys.stderr)
            return 2
        else:
            folders.append(a)
        i += 1
    if not folders:
        print("usage: qemac-make-pointer FOLDER [FOLDER...] [--mmproj FILE] [--out FILE] [--force]", file=sys.stderr)
        return 2
    if len(folders) > 1 and (out or mmproj):
        print("qemac-make-pointer: --out and --mmproj take one folder", file=sys.stderr)
        return 2
    rc = 0
    for folder in folders:
        try:
            path, real, proj, paired = make(folder, out, mmproj, force)
        except (ValueError, OSError) as e:
            print(f"qemac-make-pointer: {e}", file=sys.stderr)
            rc = 1
            continue
        print(f"{path}: points to {real}" + (f"; vision projector {proj} ({paired})" if proj else
                                             "; no vision projector"))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
