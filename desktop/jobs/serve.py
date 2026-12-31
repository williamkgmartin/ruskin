#!/usr/bin/env python3
"""Serves one model with RuskInfer. Lives next to jobs.py inside the private distro.

serve.py set PORT      read {"model", "name", "adapter", "preset", "context"} from stdin: what to serve next
serve.py run           serve it until it is stopped
serve.py status        what is being served, and how far along loading is
serve.py stop          stop, and return once the GPU is free

`run` holds the queue's own lock, so training and serving never share the GPU.
"""
import json, os, re, signal, socket, subprocess, sys, time, urllib.error, urllib.request

import jobs
from jobs import ROOT, Refused, change, locked, write

STATE, LOG = ROOT / "serve.json", ROOT / "serve.log"
START = 20  # seconds between `set` and `run` taking over
GRACE = 20  # seconds to end by itself
GONE = 30  # seconds to give its memory back after that
# RuskInfer takes files only. Ruskin finds or downloads the file a name stands for, the same one training used, and makes way for RuskInfer
BY_NAME = "import os, sys; from ruskin.hf_hub import resolve_model_path as f; a = sys.argv[1:]; a[3] = f(a[3]); os.execv(a[0], a)"
web = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def state():
    try:
        return json.loads(STATE.read_text())
    except FileNotFoundError:
        return {}


def held(name, wait=0):
    f = locked(name, wait)
    if f:
        f.close()
    return f is None


def alive(group):
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False


def health(port):
    try:
        with web.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # 503 while loading or broken, with the same document
        try:
            return json.load(e)
        except ValueError:
            return {}
    except (OSError, ValueError):
        return {}


def set_next(port, req):
    port = int(port)
    if not isinstance(req, dict) or not req.get("model") or not 1024 <= port <= 65535:
        raise Refused("Choose a model.")
    if held(".serve", 1):
        raise Refused("Already serving.")
    if held(".runner", 1):
        raise Refused("Training is using the GPU.")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise Refused(f"Port {port} is in use.")
    name = str(req.get("name") or req["model"])[:200]
    d = {"name": name, "model": jobs.linux_path(req["model"]), "port": port, "preset": req.get("preset") or "standard", "context": req.get("context"), "at": time.time()}
    if req.get("adapter"):
        if not os.path.isfile(req["adapter"]):
            raise Refused("The trained model is missing.")
        slug = re.sub(r"[^\w.-]+", "-", name).strip("-")
        d |= {"adapter": req["adapter"], "id": "trained" if slug in ("", "base") else slug}  # RuskInfer calls the plain model "base"
    with change():
        write(STATE, d)
    return status()


def command(s):
    argv = [str(jobs.BIN / "ruskinfer"), "serve", "--model", s["model"], "--port", str(s["port"]), "--preset", s["preset"]]
    if s.get("context"):
        argv += ["--max-seq-len", str(int(s["context"]))]
    if s.get("adapter"):
        argv += ["--lora", f"{s['id']}={s['adapter']}"]
    if re.match(r"hf:|[^/.~][^/]*/[^/]+:", s["model"]):  # hf:owner/repository:quant, with or without the hf:
        argv = [str(jobs.BIN / "python"), "-c", BY_NAME, *argv]
    return argv


def ended(error=None):
    with change():
        write(STATE, state() | {"ended": time.time(), "error": error})


def run():
    mine = locked(".serve", 5)
    if mine is None:
        return {"already": True}
    s = state()
    if not s or s.get("ended"):
        return {"nothing": True}
    gpu = locked(".runner", 5)
    if gpu is None:
        ended("Training is using the GPU.")
        return {"busy": True}
    error, told = None, None
    with open(LOG, "wb") as log:
        try:
            p = subprocess.Popen(command(s), stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=ROOT, env=os.environ | {"TQDM_POSITION": "-1"},
                                 pass_fds=(mine.fileno(), gpu.fileno()), preexec_fn=jobs.dies_with_us(), start_new_session=True)
        except OSError as e:
            ended(str(e))
            return {"failed": True}
        looked = time.time()
        while p.poll() is None:
            now = time.time()
            if told is None:
                if now - looked > 3:  # a broken engine can stay up: end it, so the GPU is free again
                    looked, h = now, health(s["port"])
                    if h.get("status") == "error":
                        error = h.get("message") or "RuskInfer stopped working."
                if error or state().get("stop"):
                    told = now
                    p.terminate()
            elif now - told > GRACE:
                break
            time.sleep(0.2)
        try:
            os.killpg(p.pid, signal.SIGKILL)  # also whatever its main process left behind
        except ProcessLookupError:
            pass
        code = p.wait()
        end = time.time() + GONE
        while time.time() < end and alive(p.pid):  # the engine: its GPU memory and pinned RAM take seconds to come back
            time.sleep(0.1)
    if told is None:
        error = jobs.explain(jobs.tail(LOG), code)
    elif error:
        error = jobs.explain(error.split("\n")[:1], 1)
    ended(error)
    return {"finished": True}


def status():
    s = state()
    d = {k: s.get(k) for k in ("name", "model", "adapter", "id", "port", "error")} | {"status": "off", "log": jobs.tail(LOG)}
    if not s or s.get("ended"):
        return d
    if not held(".serve"):
        if s.get("stop") or time.time() - s["at"] > START:
            return d  # the PC was turned off, or it never started
        return d | {"status": "loading", "log": []}
    if s.get("stop"):
        return d | {"status": "stopping"}
    h = health(s["port"])
    if h.get("status") == "ok":
        return d | {"status": "ready", "id": s.get("id") or h.get("model")}
    d["status"] = "loading"
    done = jobs.progress(d["log"][-1] if d["log"] else "")
    bytes_ = h.get("progress") or {}
    if h.get("status") == "loading":
        if bytes_.get("total_bytes") and h.get("phase") != "warmup":
            d["percent"] = min(100, int(100 * bytes_["done_bytes"] / bytes_["total_bytes"]))
    elif done:
        d["download"] = done
    return d


def stop():
    with change():
        s = state()
        if s and not s.get("ended"):
            write(STATE, s | {"stop": 1})
    if held(".serve", GRACE + GONE + 5):
        raise Refused("RuskInfer did not stop.")
    return status()


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "set":
            r = set_next(argv[1], json.load(sys.stdin))
        elif argv in (["run"], ["status"], ["stop"]):
            r = {"run": run, "status": status, "stop": stop}[argv[0]]()
        else:
            sys.exit(__doc__)
    except (Refused, ValueError, OSError, subprocess.CalledProcessError) as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
