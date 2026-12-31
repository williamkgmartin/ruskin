#!/usr/bin/env python3
"""The desktop app's job queue. Lives inside the private distro and uses only the standard library.

jobs.py add            read {"kind", "name", "args"} from stdin, print the new job
jobs.py list           every job, with its progress and result
jobs.py show ID        one job, with its loss curve and the end of its output
jobs.py stop ID        a queued job leaves the queue; a running one finishes its step and saves. Twice: kill it
jobs.py retry ID       put it back in the queue; continues from its checkpoint if it has one
jobs.py remove ID      delete a job that is not running, and its files
jobs.py run            work through the queue, one job at a time, then exit

One folder per job: request.json (never changes), state.json, output.txt, out/ (what the job made).
A new kind of job is one more entry in KINDS.
"""
import ctypes, errno, fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("RUSKIN_JOBS") or Path.home() / "jobs")
BIN = Path(os.environ.get("RUSKIN_BIN") or Path.home() / "env/bin")
GIVE_UP = 3  # interrupted this often without saving anything new


class Refused(Exception):
    pass


# ---- kinds of job: check(args) -> args to store, command(args, out, resume) -> argv, report(out) -> dict

def train_check(args):
    for k in ("model", "data"):
        if not args.get(k):
            raise Refused(f"{k} is missing")
    for k, v in args.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", k) or k in ("out", "resume", "force"):
            raise Refused(f"unknown setting: {k}")
        if not isinstance(v, (str, int, float)):
            raise Refused(f"bad value for {k}")
    args = args | {k: linux_path(args[k]) for k in ("model", "data", "eval_data") if args.get(k)}
    return args | {k: keep_file(args[k]) for k in ("data", "eval_data") if args.get(k)}


def train_command(args, out, resume):
    argv = [str(BIN / "ruskin"), "train", f"--out={out}"]
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is not False:
            argv.append(f"{flag}={v}")
    return argv + ["--resume"] * resume


def train_report(out):
    """Progress, and the held-out score of the base model (step 0) against the trained one (latest)."""
    base = trained = last = None
    try:
        lines = (out / "log.jsonl").read_text().splitlines()
    except FileNotFoundError:
        return {}
    for line in lines:
        try:
            r = json.loads(line, parse_constant=lambda _: None)  # NaN is not JSON to anyone else
        except ValueError:
            continue  # half-written
        if "eval_loss" in r:
            score = {"step": r["step"], "loss": r["eval_loss"], "exact": r["eval_exact"], "tokens": r["eval_tok_acc"], "examples": r.get("eval_examples")}
            if r["step"] == 0:
                base, trained, last = score, None, None  # also where a run that started over begins
            else:
                trained = score
        elif "loss" in r:
            last = r
    d = {}
    if last:
        d["progress"] = {"step": last["step"], "steps": last.get("total_steps"), "loss": last["loss"], "tok_s": last.get("tok_s"),
                         "step_s": last.get("step_s"), "vram_gb": last.get("peak_vram_gb")}
    if base:
        d["held_out"] = {"base": base, "trained": trained}
    adapters = [str(p) for p in (out / "adapter_sparse.gguf", out / "adapter.gguf") if p.exists()]
    if adapters:
        d["adapter"] = adapters[0]
    return d


def train_curve(out):
    """[step, loss] of every training step, thinned to what a chart can show."""
    points = {}
    try:
        for line in (out / "log.jsonl").read_text().splitlines():
            try:
                r = json.loads(line, parse_constant=lambda _: None)
            except ValueError:
                continue
            if "eval_loss" in r and r["step"] == 0:
                points = {}
            elif r.get("loss") is not None:
                points[r["step"]] = r["loss"]
    except FileNotFoundError:
        pass
    points = [[s, v] for s, v in sorted(points.items())]
    every = len(points) // 400 + 1
    return points[::every] + points[-1:] * (len(points) % every != 1 and every > 1)


KINDS = {"train": (train_check, train_command, train_report)}
CURVES = {"train": train_curve}


# ---- storage

def write(path, data):
    tmp, text = path.with_suffix(".tmp"), json.dumps(data)
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except OSError as e:
        if e.errno != errno.ENOSPC or not path.exists():
            raise
        with open(path, "r+") as f:  # the disk is full, but the old file's own block can still be written
            f.write(text)
            f.truncate()


def linux_path(path):
    """C:\\Users\\... as Linux sees it. Anything else stays as it is."""
    if not re.match(r"[A-Za-z]:[\\/]", str(path)):
        return str(path)
    return subprocess.run(["wslpath", "-u", path], capture_output=True, text=True, check=True).stdout.rstrip("\n")


def keep_file(path):
    """A queued job may start hours later, so it gets its own copy of the dataset. Equal files share one."""
    if path.startswith("hf:"):
        return path
    src = Path(path).expanduser()
    if not src.is_file():
        raise Refused(f"file not found: {path}")
    with open(src, "rb") as f:
        name = hashlib.file_digest(f, "sha256").hexdigest()[:16] + src.suffix
    dst = ROOT / "data" / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{name}.{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return str(dst)


def tail(path, start=0):
    """The last lines of a program's output, from byte `start` on. A line that was rewritten in place, like a progress bar, counts once."""
    try:
        with open(path, "rb") as f:
            f.seek(max(start, f.seek(0, 2) - 20000))
            text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", f.read().decode("utf-8", "replace"))
    except FileNotFoundError:
        return []
    lines = [next((s for s in reversed(line.split("\r")) if s.strip()), "").rstrip() for line in text.split("\n")]
    return [s for s in lines if s][-40:]


KNOWN = (
    (r"CUDA out of memory", "The graphics card ran out of memory. Close other programs that use it, then try again."),
    (r"needs ~([\d.]+) GiB RAM, past the ([\d.]+) GiB", r"This needs about \1 GB of memory (RAM), but only \2 GB can be used."),
    (r"No space left on device|inline_container\.cc.*unexpected pos", "The disk is full. Free some space, then try again."),  # the second is PyTorch's way to say it
    (r"Repository ?Not ?Found", "Not found on Hugging Face, or private. Check the name."),
    (r"name resolution|ConnectError|ConnectionError|ConnectTimeout", "Could not reach Hugging Face. Check the internet connection, then try again."))


def explain(lines, code):
    """Why a program failed, from the end of its output: what to do about it where that is known, else its last line."""
    if code == -signal.SIGKILL:
        return "Linux ended it, most likely because the PC ran out of memory (RAM)."
    for line in reversed(lines[-8:]):
        for pattern, message in KNOWN:
            if m := re.search(pattern, line):
                return m.expand(message)
        if re.match(r"(error|Error): ", line):
            break  # Ruskin's own message, not the end of a longer one
    return (lines or [""])[-1].strip() or (f"Killed by signal {-code}" if code < 0 else f"Exit code {code}")


def progress(line):
    """A download's progress bar, taken apart."""
    m = re.search(r"(\d+)%\|[^|]*\|\s*([\d.]+\w?)/([\d.]+\w?)", line)
    return m and {"percent": int(m[1]), "done": m[2], "total": m[3]}


class Job:
    def __init__(self, id):
        if not re.fullmatch(r"\d{1,6}", str(id)):
            raise Refused(f"no such job: {id}")
        self.id = int(id)
        self.dir = ROOT / f"{self.id:06d}"
        self.out = self.dir / "out"
        if not (self.dir / "state.json").exists():
            raise Refused(f"no such job: {id}")
        self.request = json.loads((self.dir / "request.json").read_text())

    @property
    def state(self):
        return json.loads((self.dir / "state.json").read_text())

    def set(self, **changes):
        write(self.dir / "state.json", self.state | changes)

    def saved(self):
        try:
            return (self.out / "ckpt.pt").stat().st_mtime
        except FileNotFoundError:
            return 0

    def tail(self):
        return tail(self.dir / "output.txt")

    def last_words(self):
        return (self.tail() or [""])[-1].strip()

    def show(self):
        s = self.state
        d = {"id": self.id, **self.request, **s, **KINDS[self.request["kind"]][2](self.out)}
        if s["status"] == "running" and "progress" not in d:
            if done := progress(self.last_words()):
                d["download"] = done
        return d

    def details(self):
        return self.show() | {"curve": CURVES[self.request["kind"]](self.out), "log": self.tail()}


def jobs():
    return [Job(p.name) for p in sorted(ROOT.glob("[0-9]*")) if (p / "state.json").exists()]


def locked(name, wait):
    """An open lock file, or None if someone else still holds it after `wait` seconds."""
    ROOT.mkdir(parents=True, exist_ok=True)
    f = open(ROOT / name, "w")
    end = time.time() + wait
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            if time.time() > end:
                f.close()
                return None
            time.sleep(0.1)


def change():
    """Held while a job changes state, so stop, retry, remove and the runner cannot cross."""
    f = locked(".change", 30)
    if f is None:
        raise Refused("the queue is busy")
    return f


# ---- commands

def add(req):
    if not isinstance(req, dict) or req.get("kind") not in KINDS or not isinstance(req.get("args"), dict):
        raise Refused("unknown kind of job")
    args = KINDS[req["kind"]][0](req["args"])
    with change():
        # A counter, not the highest folder: the number of a removed job is never used again
        counter = ROOT / ".last"
        id = int(counter.read_text()) + 1 if counter.exists() else 1
        d = ROOT / f"{id:06d}"
        d.mkdir()
        write(counter, id)
        write(d / "request.json", {"kind": req["kind"], "name": str(req.get("name") or f"Job {id}")[:200], "args": args})
        write(d / "state.json", {"status": "queued", "added": time.time()})  # last: this makes the job exist
    return Job(id).show()


def stop(id):
    with change():
        j = Job(id)
        status = j.state["status"]
        if status == "queued":
            j.set(status="stopped")
        elif status == "running":
            j.set(stop=min(2, j.state.get("stop", 0) + 1))
    return j.show()


def retry(id):
    with change():
        j = Job(id)
        if j.state["status"] in ("queued", "running"):
            raise Refused("already in the queue")
        j.set(status="queued", error=None, stop=0, tries=0)
    return j.show()


def remove(id):
    with change():
        j = Job(id)
        if j.state["status"] == "running":
            raise Refused("stop it first")
        (j.dir / "state.json").unlink()  # gone at once, even if deleting the rest is cut short
        shutil.rmtree(j.dir, ignore_errors=True)
    return {"removed": j.id}


def next_job():
    """Only called with the runner lock held and nothing running, so a job marked running was cut off."""
    with change():
        waiting = []
        for j in jobs():
            s = j.state
            if s["status"] == "running":
                tries = 1 if j.saved() > s["started"] else s.get("tries", 1)
                if s.get("stop"):
                    j.set(status="stopped", ended=time.time())
                    continue
                if tries >= GIVE_UP:
                    j.set(status="failed", ended=time.time(), error=f"Interrupted {tries} times without progress.")
                    continue
                j.set(status="queued", tries=tries)
                return start(j)  # first, whatever its number: it was already under way
            if s["status"] == "queued":
                waiting.append(j)
        return start(waiting[0]) if waiting else None


def start(j):
    j.set(status="running", started=time.time(), ended=None, error=None, stop=0, tries=j.state.get("tries", 0) + 1)
    return j


def dies_with_us():
    libc, parent = ctypes.CDLL(None), os.getpid()

    def child():
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: a job never outlives its runner by more than a step
        if os.getppid() != parent:
            os._exit(1)

    return child


def run():
    lock = locked(".runner", 5)  # the wait covers a runner that is just leaving
    if lock is None:
        return {"already": True}
    child = dies_with_us()
    while j := next_job():
        resume = j.saved() > 0
        j.out.mkdir(exist_ok=True)
        argv = KINDS[j.request["kind"]][1](j.request["args"], j.out, resume)
        code, error = None, None
        with open(j.dir / "output.txt", "ab") as log:
            began = log.tell()
            try:
                # The job inherits the lock, so no second runner can start next to it even if this one is killed
                p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=j.dir,
                                     env=os.environ | {"TQDM_POSITION": "-1"},  # download progress even without a terminal
                                     pass_fds=(lock.fileno(),), preexec_fn=child, start_new_session=True)
            except OSError as e:
                error = str(e)
            else:
                sent = 0
                while (code := p.poll()) is None:
                    want = j.state.get("stop", 0)
                    if want > sent:
                        sent = want
                        if want == 1:
                            p.terminate()  # training finishes the step, saves and exits
                        else:
                            os.killpg(p.pid, signal.SIGKILL)
                    time.sleep(0.3)
        with change():
            if j.state.get("stop"):
                status = "stopped"
            elif code == 0:
                status = "done"
            else:
                status = "failed"
                error = error or explain(tail(j.dir / "output.txt", began), code)
            j.set(status=status, ended=time.time(), error=error)
    return {"finished": True}


def main(argv):
    cmd, ids = (argv + [""])[0], argv[1:]
    try:
        if cmd == "add" and not ids:
            r = add(json.load(sys.stdin))
        elif cmd == "list" and not ids:
            r = []
            for j in jobs():
                try:
                    r.append(j.show())
                except FileNotFoundError:
                    pass  # removed meanwhile
        elif cmd == "run" and not ids:
            r = run()
        elif cmd == "show" and len(ids) == 1:
            r = Job(ids[0]).details()
        elif cmd in ("stop", "retry", "remove") and len(ids) == 1:
            r = {"stop": stop, "retry": retry, "remove": remove}[cmd](ids[0])
        else:
            sys.exit(__doc__)
    except (Refused, ValueError, OSError, subprocess.CalledProcessError) as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
