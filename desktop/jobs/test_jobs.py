"""python3 -m unittest desktop/jobs/test_jobs.py. A stand-in for `ruskin train` writes the same files."""
import errno, json, os, signal, subprocess, sys, tempfile, time, unittest, unittest.mock
from pathlib import Path

import jobs

JOBS = Path(__file__).with_name("jobs.py")
FAKE = f"#!{sys.executable}\n" + r'''
import json, os, signal, sys, time
a = dict(x[2:].split("=", 1) if "=" in x else (x[2:], True) for x in sys.argv[2:])
out, steps, stop = a["out"], int(a["steps"]), []
print("args", json.dumps(a), flush=True)
if a["model"] == "bad": sys.exit("\x1b[31merror:\x1b[0m model not found")
if a["model"] == "typo": sys.exit("""  File "x.py", line 1, in f
huggingface_hub.errors.RepositoryNotFoundError: 401 Client Error. (Request ID: Root=1-6b36)

Repository Not Found for url: https://huggingface.co/api/models/a/b.
For more details, see https://huggingface.co/docs/huggingface_hub/authentication
Invalid username or password.""")
if a["model"] == "killed": print("step 3/9 loss 0.5", flush=True); os.kill(os.getpid(), signal.SIGKILL)
if a["model"] == "crash": os.kill(os.getppid(), signal.SIGKILL); time.sleep(0.2); os.kill(os.getpid(), signal.SIGKILL)
signal.signal(signal.SIGTERM, lambda *_: a["model"] == "deaf" or stop.append(1))
log = open(out + "/log.jsonl", "a")
def rec(**r): log.write(json.dumps(r) + "\n"); log.flush()
def held(s): rec(step=s, eval_loss=2 / (s + 1), eval_exact=s / 100, eval_tok_acc=.5, eval_examples=8)
first = 1
if a.get("resume"): first = int(open(out + "/ckpt.pt").read()) + 1
else: held(0)
for s in range(first, steps + 1):
    time.sleep(0.1)
    rec(step=s, loss=1 / s, tok_s=9, total_steps=steps)
    open(out + "/ckpt.pt", "w").write(str(s))
    if stop: break
else: held(steps)
open(out + "/adapter.gguf", "w")
'''


class Queue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        (t / "bin").mkdir()
        (t / "bin/ruskin").write_text(FAKE)
        (t / "bin/ruskin").chmod(0o755)
        self.data = t / "data set.jsonl"
        self.data.write_text("{}\n")
        self.root = t / "jobs"
        self.env = os.environ | {"RUSKIN_JOBS": str(self.root), "RUSKIN_BIN": str(t / "bin")}
        self.runners = []

    def tearDown(self):
        for r in self.runners:
            r.kill()
            r.wait()
        time.sleep(0.3)
        self.tmp.cleanup()

    def cmd(self, *a, input="", ok=True):
        p = subprocess.run([sys.executable, JOBS, *map(str, a)], input=input, text=True, capture_output=True, env=self.env, timeout=60)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return json.loads(p.stdout)

    def add(self, model="m", steps=3, **args):
        return self.cmd("add", input=json.dumps({"kind": "train", "name": model, "args": {"model": model, "data": str(self.data), "steps": steps} | args}))["id"]

    def runner(self):
        self.runners.append(subprocess.Popen([sys.executable, JOBS, "run"], env=self.env, stdout=subprocess.DEVNULL))
        return self.runners[-1]

    def job(self, id):
        return next(j for j in self.cmd("list") if j["id"] == id)

    def until(self, id, test):
        end = time.time() + 20
        while not test(j := self.job(id)):
            self.assertLess(time.time(), end, j)
            time.sleep(0.05)
        return j

    def test_runs_in_order_and_compares_with_the_base_model(self):
        a, b = self.add(), self.add("other", 5)
        self.cmd("run")
        ja, jb = self.cmd("list")
        self.assertEqual([ja["status"], jb["status"]], ["done", "done"])
        self.assertLessEqual(ja["ended"], jb["started"])
        self.assertEqual(ja["held_out"]["base"]["loss"], 2)
        self.assertEqual((ja["held_out"]["trained"]["step"], ja["held_out"]["trained"]["loss"]), (3, 0.5))
        self.assertEqual(jb["progress"]["steps"], 5)
        self.assertTrue(Path(jb["adapter"]).exists())

    def test_a_failure_is_explained_and_does_not_stop_the_queue(self):
        a, b = self.add("bad"), self.add()
        self.cmd("run")
        self.assertEqual((self.job(a)["status"], self.job(a)["error"]), ("failed", "error: model not found"))
        self.assertEqual(self.job(b)["status"], "done")

    def test_the_dataset_is_kept_as_it_was_when_queued(self):
        a, b = self.add(), self.add()
        self.data.unlink()
        self.cmd("run")
        ja, jb = self.cmd("list")
        self.assertEqual((ja["status"], ja["args"]["data"]), ("done", jb["args"]["data"]))
        self.assertEqual(Path(ja["args"]["data"]).suffix, ".jsonl")

    def test_stop_saves_then_retry_continues(self):
        a = self.add(steps=30)
        r = self.runner()
        self.until(a, lambda j: j.get("progress"))
        self.cmd("remove", a, ok=False)
        self.cmd("stop", a)
        j = self.until(a, lambda j: j["status"] == "stopped")
        r.wait(10)
        at = j["progress"]["step"]
        self.assertLess(at, 30)
        self.assertIsNone(j["held_out"]["trained"])
        self.cmd("retry", a)
        self.cmd("run")
        j = self.job(a)
        self.assertEqual((j["status"], j["progress"]["step"], j["held_out"]["trained"]["step"]), ("done", 30, 30))
        self.assertEqual(j["held_out"]["base"]["loss"], 2)
        steps = [json.loads(l)["step"] for l in (self.root / "000001/out/log.jsonl").read_text().splitlines() if '"tok_s"' in l]
        self.assertEqual(steps, list(range(1, 31)))

    def test_stop_twice_kills_and_a_queued_job_can_be_taken_out(self):
        a, b = self.add("deaf", 200), self.add()
        self.runner()
        self.until(a, lambda j: j.get("progress"))
        self.cmd("stop", b)
        self.cmd("stop", a)
        time.sleep(0.8)
        self.assertEqual(self.job(a)["status"], "running")
        self.cmd("stop", a)
        self.until(a, lambda j: j["status"] == "stopped")
        self.assertEqual(self.job(b)["status"], "stopped")

    def test_continues_after_the_runner_is_killed(self):
        a = self.add(steps=20)
        r = self.runner()
        self.until(a, lambda j: j.get("progress", {}).get("step", 0) >= 3)
        r.kill()
        r.wait()
        self.cmd("run")
        self.assertEqual((self.job(a)["status"], self.job(a)["progress"]["step"]), ("done", 20))
        self.assertIn('"resume": true', (self.root / "000001/output.txt").read_text())

    def test_a_job_that_takes_everything_down_is_given_up(self):
        a, b = self.add("crash"), self.add()
        for _ in range(4):
            r = self.runner()
            r.wait(20)
        self.assertIn("Interrupted 3 times", self.job(a)["error"])
        self.assertEqual(self.job(b)["status"], "done")

    def test_only_one_runner_and_added_jobs_are_picked_up(self):
        a = self.add(steps=80)
        r = self.runner()
        self.until(a, lambda j: j.get("progress"))
        b = self.add()
        self.assertEqual(self.cmd("run"), {"already": True})
        r.wait(20)
        self.assertEqual([j["status"] for j in self.cmd("list")], ["done", "done"])

    def test_bad_requests(self):
        for req in ({"kind": "eval", "args": {}}, {"kind": "train", "args": {"model": "m"}}, [],
                    {"kind": "train", "args": {"model": "m", "data": "/nope"}},
                    {"kind": "train", "args": {"model": "m", "data": str(self.data), "out": "/etc"}}):
            self.assertIn("error", self.cmd("add", input=json.dumps(req), ok=False))
        self.cmd("stop", "../x", ok=False)
        self.assertEqual(self.cmd("list"), [])

    def test_details(self):
        a = self.add(steps=900)
        out = self.root / "000001/out"
        out.mkdir()
        (out / "log.jsonl").write_text("".join(json.dumps({"step": s, "loss": None if s == 5 else 1 / s}) + "\n" for s in range(1, 901)))
        (self.root / "000001/output.txt").write_text("Downloading\nm.gguf:   1%|  | 1G/9G [00]\rm.gguf:  35%|##   | 3.1G/9.0G [00:01<00:02]")
        j = self.cmd("show", a)
        self.assertEqual((j["curve"][0], j["curve"][-1][0], len(j["log"])), ([1, 1.0], 900, 2))
        self.assertLess(len(j["curve"]), 402)
        self.cmd("remove", a)
        b = self.add()
        d = self.root / "000002"
        (d / "output.txt").write_text("m.gguf:  35%|##   | 3.1G/9.0G [00:01<00:02]")
        (d / "state.json").write_text('{"status": "running"}')
        self.assertEqual(self.job(b)["download"], {"percent": 35, "done": "3.1G", "total": "9.0G"})

    def test_numbers_are_not_reused(self):
        a = self.add()
        self.cmd("remove", a)
        self.assertEqual(self.add(), a + 1)


    def test_failures_say_what_to_do(self):
        ids = [self.add(m) for m in ("typo", "killed", "bad")]
        self.runner().wait(30)
        errors = [self.job(i)["error"] for i in ids]
        self.assertIn("Check the name", errors[0])
        self.assertIn("ran out of memory (RAM)", errors[1])
        self.assertEqual(errors[2], "error: model not found")  # already clear

    def test_known_failures(self):
        """The ends of real logs."""
        for text, want in (
            ("Error: CUDA out of memory. Tried to allocate 48.00 MiB. GPU 0 has a total capacity of 7.62 GiB", "graphics card"),
            ("OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.", "graphics card"),
            ("error: this plan needs ~10.8 GiB RAM, past the 3.5 GiB budget (the step's stashed activations)", "needs about 10.8 GB of memory (RAM), but only 3.5 GB"),
            ("Error: [enforce fail at inline_container.cc:672] . unexpected pos 62752640 vs 62752592", "disk is full"),
            ("OSError: [Errno 28] No space left on device", "disk is full"),
            ("httpx.ConnectError: [Errno -3] Temporary failure in name resolution", "internet"),
            ("CUDA out of memory, trying again\nError: something else", "Error: something else"),
            ("", "Exit code 1"),
        ):
            self.assertIn(want, jobs.explain(text.split("\n") if text else [], 1))

    def test_a_full_disk_does_not_stop_the_queue(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "state.json"
            jobs.write(f, {"status": "running", "a": "long" * 50})
            with unittest.mock.patch.object(Path, "write_text", side_effect=OSError(errno.ENOSPC, "No space left on device")):
                jobs.write(f, {"status": "failed"})
                self.assertRaises(OSError, jobs.write, Path(t) / "new.json", {})
            self.assertEqual(json.loads(f.read_text()), {"status": "failed"})


if __name__ == "__main__":
    unittest.main()
