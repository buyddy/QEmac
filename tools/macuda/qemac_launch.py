"""qemac-llama-server-mc: QEmac's QEngine server behind a llama-server command line (ToshLLM's "External llama-server
path"), as PolyStrata-mc's strata-llama-server-mc does for its engine.

A caller starts it as `llama-server -m MODEL --host H --port P -c N --mmproj F ...`. When MODEL is a QEngine model
folder (or a QEngine pointer GGUF that names one: qemac-make-pointer, for callers whose model list shows GGUF files
only) whose config.json model_type has a profile in the config file, this runs server/app.py on it with that
profile's settings. From the caller's arguments it takes only the model folder (-m / --model), the vision projector
(--mmproj), --host, --port and the context (-c / --ctx-size, llama.cpp's form: a token count, 0 = the profile's);
every other argument is ignored. The profile's reasoning_effort is the thinking level of requests that name none.
Every other model (a .gguf file, a folder without a profile) and the tool calls a caller makes (--version, --help,
--list-devices) go to the first program of the config's fallback list that exists (QEMAC_FALLBACK_SERVER first):
strata-llama-server-mc, then llama-server-mc, then ToshLLM's own.

It runs from the installed release (install.sh: bin/, lib/ with this file and the engine library, server/, venv/,
profiles.json) or from a QEmac checkout (tools/macuda/ here; the engine from build-macuda, Python from .venv).
Config: ~/Library/Application Support/QEmac/profiles.json. When it is missing or empty, the first run copies the default
there: profiles.json of the installed release, or tools/macuda/qemac-profiles.json in a checkout (QEMAC_CONFIG: another
file, read as it is). Logs, as strata-llama-server-mc keeps them:
  ~/Library/Logs/QEmac/qemac-launch.log                         one line per start (what ran, or where it went)
  ~/Library/Application Support/QEmac/models/<model>/qemac.log   the server's output, every run appended
  ~/Library/Application Support/QEmac/models/<model>/config.json the settings of the last run
The server's output also goes to this program's output, with llama-server's `slot print_timing:` lines after every
request (QE_REQUEST_LINES=llama), which ToshLLM reads its speeds from. SIGTERM, SIGINT or SIGHUP, or the caller
exiting, stop the server: SIGINT first (it puts the card down cleanly), SIGTERM after stop_grace_s, then SIGKILL.
QEMAC_DRY_RUN=1 prints what would run and starts nothing.
"""
import glob
import json
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.realpath(__file__))
DATA = os.path.expanduser(os.environ.get("QEMAC_DATA", "~/Library/Application Support/QEmac"))
INSTALLED = os.path.basename(HERE) == "lib" and os.path.isfile(os.path.join(HERE, "..", "RELEASE-VERSION"))
if INSTALLED:                                                                       # the release: lib/
    ROOT = os.path.realpath(os.path.join(HERE, ".."))
    TEMPLATE = os.path.join(ROOT, "profiles.json")
    WRAPPER = os.path.join(ROOT, "bin", "qemac-llama-server-mc")
    DEFAULT_PY = "venv/bin/python"
    DEFAULT_LIB = "lib/libqflash_q35.dylib"
else:                                                                               # a checkout: tools/macuda
    ROOT = os.path.realpath(os.path.join(HERE, "..", ".."))
    TEMPLATE = os.path.join(HERE, "qemac-profiles.json")
    WRAPPER = os.path.join(HERE, "qemac-llama-server-mc")
    DEFAULT_PY = ".venv/bin/python"
    DEFAULT_LIB = "build-macuda/libqflash_q35.dylib"
CONFIG = os.path.expanduser(os.environ.get("QEMAC_CONFIG", os.path.join(DATA, "profiles.json")))
LOG = os.path.expanduser(os.environ.get("QEMAC_LOG", "~/Library/Logs/QEmac/qemac-launch.log"))
PASSTHROUGH = {"--version", "--help", "-h", "--list-devices", "--list-cards", "--usage"}
DRY = bool(os.environ.get("QEMAC_DRY_RUN"))


def log(msg):
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def fail(msg):
    log(msg)
    sys.stderr.write(f"qemac-llama-server-mc: {msg}\n")
    sys.exit(1)


def path_of(p):
    """A config path: ~ expanded, a relative one from the install folder (or the QEmac checkout)."""
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def load_config():
    if not os.environ.get("QEMAC_CONFIG") and (not os.path.isfile(CONFIG) or os.path.getsize(CONFIG) == 0):
        try:
            os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
            shutil.copyfile(TEMPLATE, CONFIG)
            log(f"config: copied {TEMPLATE} to {CONFIG}")
        except OSError as e:
            log(f"config: could not copy the template to {CONFIG} ({e}); using the template")
            return json.load(open(TEMPLATE)), TEMPLATE
    try:
        with open(CONFIG) as f:
            return json.load(f), CONFIG
    except (OSError, ValueError) as e:
        fail(f"cannot read the config file {CONFIG}: {e}")


def fallback(argv, why, cfg=None):
    if DRY:
        print(f"llama-server fallback: {why}")
        sys.exit(0)
    if cfg is None:
        try:
            cfg = json.load(open(CONFIG if os.path.isfile(CONFIG) and os.path.getsize(CONFIG) else TEMPLATE))
        except (OSError, ValueError):
            cfg = {}
    env = os.environ.get("QEMAC_FALLBACK_SERVER")
    for exe in ([env] if env else []) + [os.path.expanduser(x) for x in cfg.get("fallback", [])]:
        if exe and os.path.realpath(exe) not in (os.path.realpath(WRAPPER), os.path.realpath(sys.argv[0])) \
                and os.path.isfile(exe) and os.access(exe, os.X_OK):
            log(f"{why}: {exe}")
            os.execv(exe, [exe] + argv)
    fail(f"{why}, and no llama-server to hand it to (set QEMAC_FALLBACK_SERVER, or a fallback in {CONFIG})")


def parse(argv):
    """The caller's -m, --mmproj, --host, --port and -c (both `--flag value` and `--flag=value`); None for a tool call."""
    names = {"-m": "model", "--model": "model", "--mmproj": "mmproj", "--host": "host", "--port": "port",
             "-c": "ctx", "--ctx-size": "ctx"}
    got = {"host": "127.0.0.1", "port": "8080"}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in PASSTHROUGH:
            return None
        k, _, v = a.partition("=")
        if k in names and v:
            got[names[k]] = v
        elif a in names and i + 1 < len(argv):
            got[names[a]] = argv[i + 1]
            i += 1
        i += 1
    return got


def gguf_strings(path, keys):
    """The string values of `keys` in a GGUF header ({} for anything else)."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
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
                if t == 8:
                    v = string()
                    if k in keys:
                        out[k] = v
                        if len(out) == len(keys):
                            break
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(cnt):
                            string()
                    else:
                        f.seek(sizes[et] * cnt, 1)
                else:
                    f.seek(sizes[t], 1)
    except (OSError, KeyError, struct.error):
        return out
    return out


def gguf_arch(path):
    """general.architecture of a GGUF file, or None."""
    return gguf_strings(path, ("general.architecture",)).get("general.architecture")


def read_pointer(path):
    """A QEngine pointer (qemac-make-pointer: a GGUF with no tensors, general.architecture "qengine"): the folder and
    the vision projector it names, relative to the pointer (projector None when it names none). None for any other
    file."""
    kv = gguf_strings(path, ("general.architecture", "qengine.model_dir", "qengine.mmproj"))
    if kv.get("general.architecture") != "qengine" or "qengine.model_dir" not in kv:
        return None
    base = os.path.dirname(os.path.realpath(path))
    named = [os.path.normpath(os.path.join(base, os.path.expanduser(kv[k]))) if kv.get(k) else None
             for k in ("qengine.model_dir", "qengine.mmproj")]
    return named[0], named[1]


def model_folder(model):
    """The QEngine folder the caller named, and the vision projector a pointer names (else None): the folder itself; a
    QEngine pointer GGUF (qemac-make-pointer), for a caller that lists GGUF files only (ToshLLM's library); or the folder
    of a file in it (config.json, a .safetensors file) for a caller whose picker takes files only. (None, None) for
    anything else (a .gguf model)."""
    if not model:
        return None, None
    if os.path.isdir(model):
        return os.path.realpath(model), None
    if os.path.isfile(model) and model.lower().endswith(".gguf"):
        ptr = read_pointer(model)
        if ptr is None:
            return None, None
        if not os.path.isdir(ptr[0]):
            fail(f"the QEngine pointer {model} names {ptr[0]}, which is not a folder (moved or deleted? make the pointer "
                 "again: qemac-make-pointer FOLDER)")
        return os.path.realpath(ptr[0]), ptr[1]
    if os.path.isfile(model):
        d = os.path.dirname(os.path.realpath(model))
        if os.path.isfile(os.path.join(d, "config.json")):
            return d, None
    return None, None


def find_mmproj(folder, given, vis, pointed=None):
    """The caller's --mmproj, else the pointer's projector, else the profile's mmproj, else the first file in the model
    folder or beside it matching mmproj_files; only a GGUF whose architecture is clip."""
    cands = [given] if given else []
    if pointed:
        cands.append(pointed)
    if vis.get("mmproj"):
        cands.append(path_of(vis["mmproj"]))
    for d in (folder, os.path.dirname(folder)):
        for p in vis.get("mmproj_files", []):
            cands += sorted(glob.glob(os.path.join(glob.escape(d), p)))
    for c in cands:
        if c and os.path.isfile(c):
            if gguf_arch(c) == "clip":
                return os.path.realpath(c)
            if c == given:
                log(f"--mmproj {given} is not a vision projector (GGUF architecture clip): looking for another")
    return None


def context(v, default):
    """llama.cpp's -c: a token count (128K / 1M are taken too, as serve.sh's --max-ctx takes them); 0, missing or
    unreadable: the profile's."""
    s = str(v).strip().upper() if v is not None else "0"
    mult = {"K": 1024, "M": 1024 * 1024}.get(s[-1:], 1)
    try:
        n = int(s[:-1] if mult > 1 else s) * mult
    except ValueError:
        log(f"-c {v!r} is not a token count: using {default}")
        print(f"qemac: -c {v!r} is not a token count: using {default}", file=sys.stderr)
        n = 0
    return n if n > 0 else int(default)


def supervise(cmd, env, cwd, run_log, grace):
    """Run the server, its output into run_log and to stdout; stop it on SIGTERM / SIGINT / SIGHUP or when the caller
    exits. Returns the exit status."""
    lf = open(run_log, "a", encoding="utf-8", errors="replace", buffering=1)
    lf.write(f"[qemac] {time.strftime('%Y-%m-%d %H:%M:%S')} server started: {shlex.join(cmd)}\n")
    child = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
    stopping = threading.Event()

    def stop(why):
        if stopping.is_set():
            return
        stopping.set()
        lf.write(f"[qemac] {time.strftime('%Y-%m-%d %H:%M:%S')} stopping the server ({why})\n")

        def run():
            for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 10.0), (signal.SIGKILL, 0.0)):
                try:
                    os.killpg(child.pid, sig)      # its own group: the image helper (strata-vision) too
                except ProcessLookupError:
                    return
                try:
                    child.wait(timeout=wait or None)
                    return
                except subprocess.TimeoutExpired:
                    continue

        threading.Thread(target=run, daemon=True).start()

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda n, _f: stop(signal.Signals(n).name))
    ppid = os.getppid()

    def watch_caller():
        while child.poll() is None:
            if os.getppid() != ppid:
                stop("the caller exited")
                return
            time.sleep(2)

    threading.Thread(target=watch_caller, daemon=True).start()
    out = sys.stdout.buffer
    for raw in iter(child.stdout.readline, b""):
        lf.write(raw.decode("utf-8", "replace"))
        if out:
            try:
                out.write(raw)
                out.flush()
            except (BrokenPipeError, OSError):
                out = None                       # the caller stopped reading: the log keeps everything
    rc = child.wait()
    lf.write(f"[qemac] {time.strftime('%Y-%m-%d %H:%M:%S')} server exited with status {rc}\n")
    lf.close()
    return 128 - rc if rc < 0 else rc


def main():
    argv = sys.argv[1:]
    got = parse(argv)
    if got is None:
        fallback(argv, "a llama-server tool call")
    folder, pointed_mmproj = model_folder(got.get("model"))
    if folder is None:
        fallback(argv, f"not a QEngine model folder ({got.get('model')})")
    cfg, cfg_path = load_config()
    try:
        mtype = json.load(open(os.path.join(folder, "config.json"))).get("model_type")
    except (OSError, ValueError) as e:
        fallback(argv, f"{folder}: no readable config.json ({e})", cfg)
    prof = cfg.get("profiles", {}).get(mtype or "")
    if prof is None:
        fallback(argv, f"no QEmac profile for {os.path.basename(folder)} (model_type {mtype})", cfg)
    missing = [p for p in prof.get("required_files", []) if not glob.glob(os.path.join(glob.escape(folder), p))]
    if missing:
        fallback(argv, f"{folder} is not a complete QEngine checkpoint (no {', '.join(missing)})", cfg)

    srv = cfg.get("server", {})
    py = path_of(srv.get("python") or DEFAULT_PY)
    lib = path_of(prof.get("library") or DEFAULT_LIB)
    sock = os.path.expanduser(srv.get("socket", "/tmp/tinygpu-fw.sock"))
    if not DRY:
        if not os.access(py, os.X_OK):
            fail(f"no Python at {py} (" + ("run the release's install.sh again" if INSTALLED else
                 "in the QEmac checkout: python3.10 -m venv .venv && .venv/bin/pip install -r requirements-macos.txt")
                 + ")")
        if not os.path.isfile(lib):
            fail(f"no engine library at {lib} (" + ("run the release's install.sh again" if INSTALLED else
                 "build it: tools/macuda/build.sh") + ")")
        if not os.path.exists(sock):
            fail(f"the firmware server's socket {sock} is missing (is tinygpu-fw-server running?)")

    name = os.path.basename(folder)
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-") or "model"
    run = os.path.join(DATA, "models", slug)
    os.makedirs(run, exist_ok=True)
    ctx = context(got.get("ctx"), prof.get("max_ctx", 220160))

    vis = prof.get("vision", {}) or {}
    mmproj = vexe = None
    if vis.get("enabled"):
        mmproj = find_mmproj(folder, got.get("mmproj"), vis, pointed_mmproj)
        exes = vis.get("exe", "~/.local/polystrata-mc/bin/strata-vision")
        exes = [path_of(x) for x in (exes if isinstance(exes, list) else [exes])]
        vexe = next((x for x in exes if os.path.isfile(x) and os.access(x, os.X_OK)), None)
        if mmproj and not vexe:
            log(f"vision: no strata-vision at {', '.join(exes)} (PolyStrata-mc's installer puts it there): images "
                "are off")
            mmproj = None
    elif got.get("mmproj"):
        log(f"vision is off in the {mtype} profile: --mmproj {got['mmproj']} not used")

    cmd = [py, os.path.join(ROOT, "server", "app.py"), "--model", folder, "--host", got["host"], "--port",
           str(got["port"]), "--devices", str(srv.get("devices", "0")), "--max-ctx", str(ctx)] + \
        [str(a) for a in prof.get("args", [])]
    effort = prof.get("reasoning_effort")   # the thinking level of requests that name none (null: the template's)
    if effort not in (None, ""):
        cmd += ["--reasoning-effort", str(effort)]
    if mmproj:
        cmd += ["--vision", "1", "--vision-device", "metal", "--vision-mmproj", mmproj, "--vision-exe", vexe,
                "--max-image-pixels", str(int(vis.get("max_image_pixels", 4 * 1024 * 1024)))]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update({str(k): str(v) for k, v in (prof.get("env") or {}).items()})
    env["TINYNV_SOCKET"] = sock
    env["QE_LIB"] = lib
    env.setdefault("QE_REQUEST_LINES", "llama")   # ToshLLM reads each request's speeds from these lines
    env["PYTHONUNBUFFERED"] = "1"

    run_cfg = {"model": folder, "model_type": mtype, "profile": prof.get("title", mtype), "config": cfg_path,
               "host": got["host"], "port": int(got["port"]), "max_ctx": ctx, "reasoning_effort": effort,
               "mmproj": mmproj, "log": os.path.join(run, "qemac.log"), "command": cmd,
               "env": {k: env[k] for k in sorted(set(prof.get("env") or {}) | {"TINYNV_SOCKET", "QE_LIB",
                                                                            "QE_REQUEST_LINES"})}}
    if DRY:
        print(json.dumps(run_cfg, indent=1))
        return 0
    with open(os.path.join(run, "config.json"), "w") as f:
        json.dump(run_cfg, f, indent=1)
    log(f"qemac for {folder} ({mtype}) on {got['host']}:{got['port']}; context {ctx}; "
        f"reasoning effort {effort or 'default'}; mmproj {mmproj}; "
        f"{os.path.join(run, 'config.json')}")
    sys.stderr.write(f"qemac-llama-server-mc: QEmac QEngine server, profile {mtype}, config {cfg_path}, log "
                     f"{run_cfg['log']} (the caller's other settings are not used)\n")
    return supervise(cmd, env, ROOT, run_cfg["log"], float(srv.get("stop_grace_s", 20)))


if __name__ == "__main__":
    sys.exit(main())
