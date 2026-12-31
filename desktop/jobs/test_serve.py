"""python3 desktop/jobs/test_serve.py. serve.py against a stand-in for RuskInfer."""
import json, os, shutil, socket, subprocess, sys, tempfile, time, unittest, urllib.request
from pathlib import Path

HERE = Path(__file__).parent


class Serve(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        (t / "bin").mkdir()
        shutil.copy(HERE / "fake_ruskinfer.py", t / "bin/ruskinfer")
        (t / "bin/ruskin").write_text("#!/bin/sh\nexec sleep 30\n")
        for f in ("ruskin", "ruskinfer"):
            (t / "bin" / f).chmod(0o755)
        (t / "adapter.gguf").write_text("x")
        self.t, self.env = t, os.environ | {"RUSKIN_JOBS": str(t / "jobs"), "RUSKIN_BIN": str(t / "bin")}
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.runners = []

    def tearDown(self):
        for r in self.runners:
            r.kill()
            r.wait()
        time.sleep(0.3)
        self.tmp.cleanup()

    def cmd(self, *a, script="serve.py", input="", ok=True):
        p = subprocess.run([sys.executable, HERE / script, *map(str, a)], input=input, text=True, capture_output=True, env=self.env, timeout=60)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return json.loads(p.stdout)

    def run_(self, script="serve.py"):
        self.runners.append(subprocess.Popen([sys.executable, HERE / script, "run"], env=self.env, stdout=subprocess.DEVNULL))
        return self.runners[-1]

    def serve(self, model="m", **more):
        r = self.cmd("set", self.port, input=json.dumps({"model": model} | more))
        self.assertEqual(r["status"], "loading")
        return self.run_()

    def until(self, test):
        end = time.time() + 40
        while not test(s := self.cmd("status")):
            self.assertLess(time.time(), end, s)
            time.sleep(0.05)
        return s

    def test_loads_serves_and_stops(self):
        self.assertEqual(self.cmd("status")["status"], "off")
        r = self.serve(name="my examples é", adapter=str(self.t / "adapter.gguf"), preset="fast", context=4096)
        self.until(lambda s: s.get("percent", 0) > 10)
        s = self.until(lambda s: s["status"] == "ready")
        self.assertEqual((s["id"], s["name"]), ("my-examples-é", "my examples é"))
        args = json.loads(s["log"][0][5:])
        self.assertEqual(args[4:], ["--preset", "fast", "--max-seq-len", "4096", "--lora", f"my-examples-é={self.t}/adapter.gguf"])
        self.cmd("set", self.port, input='{"model": "x"}', ok=False)
        s = self.cmd("stop")
        self.assertEqual((s["status"], s["error"]), ("off", None))
        r.wait(5)
        with self.assertRaises(OSError):
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)

    def test_a_plain_model_uses_the_name_ruskinfer_gives_it(self):
        self.serve()
        self.assertEqual(self.until(lambda s: s["status"] == "ready")["id"], "fake-model")

    def test_download_progress(self):
        self.serve("download")
        self.assertEqual(self.until(lambda s: s.get("download", {}).get("percent", 0) >= 50)["download"]["total"], "10.0G")

    def test_a_model_by_name_is_the_file_training_used(self):
        """RuskInfer only takes files, so Ruskin finds or downloads the one the name stands for."""
        (self.t / "ruskin").mkdir()
        (self.t / "ruskin/__init__.py").touch()
        (self.t / "ruskin/hf_hub.py").write_text("def resolve_model_path(spec):\n    if 'No-Such' in spec: raise FileNotFoundError('no ' + spec)\n    return '/cache/' + spec.split(':')[-1] + '.gguf'\n")
        (self.t / "bin/python").symlink_to(sys.executable)
        self.env["PYTHONPATH"] = str(self.t)
        self.serve("owner/repo:Q4", adapter=str(self.t / "adapter.gguf"))
        s = self.until(lambda s: s["status"] == "ready")
        self.assertEqual(json.loads(s["log"][0][5:])[:2], ["--model", "/cache/Q4.gguf"])
        self.assertEqual(self.cmd("stop")["status"], "off")
        self.serve("owner/No-Such:Q4")
        self.assertIn("no owner/No-Such:Q4", self.until(lambda s: s["status"] == "off")["error"])

    def test_failures_are_explained(self):
        self.serve("bad")
        self.assertEqual(self.until(lambda s: s["status"] == "off")["error"], "Error: model not found")

    def test_a_broken_engine_gives_the_gpu_back(self):
        self.serve("breaks").wait(20)
        s = self.cmd("status")
        self.assertEqual((s["status"], s["error"]), ("off", "The graphics card ran out of memory. Close other programs that use it, then try again."))

    def test_one_that_ignores_stop_is_killed(self):
        self.serve("deaf")
        self.until(lambda s: s["status"] == "ready")
        self.assertEqual(self.cmd("stop")["status"], "off")

    def test_off_means_the_gpu_is_free(self):
        self.serve("slow")
        self.until(lambda s: s["status"] == "ready")
        self.assertEqual(self.cmd("stop")["status"], "off")
        self.assertTrue((self.t / "jobs/freed").exists())

    def test_ends_with_its_runner(self):
        r = self.serve()
        self.until(lambda s: s["status"] == "ready")
        r.kill()
        r.wait()
        time.sleep(0.5)
        s = self.cmd("status")
        self.assertEqual(s["status"], "loading")  # within the time a start may take
        self.assertEqual(self.cmd("stop")["status"], "off")

    def test_never_beside_training(self):
        self.cmd("add", script="jobs.py", input=json.dumps({"kind": "train", "args": {"model": "m", "data": str(self.t / "adapter.gguf")}}))
        self.serve()
        self.until(lambda s: s["status"] == "ready")
        self.assertEqual(self.cmd("run", script="jobs.py"), {"already": True})
        self.cmd("stop")
        self.run_("jobs.py")
        while self.cmd("list", script="jobs.py")[0]["status"] != "running":
            time.sleep(0.05)
        self.assertEqual(self.cmd("set", self.port, input='{"model": "m"}', ok=False)["error"], "Training is using the GPU.")

    def test_bad_requests(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            self.assertIn("in use", self.cmd("set", s.getsockname()[1], input='{"model": "m"}', ok=False)["error"])
        for req in ("{}", "[]", '{"model": "m", "adapter": "/nope"}'):
            self.cmd("set", self.port, input=req, ok=False)
        self.assertEqual(self.cmd("run"), {"nothing": True})


if __name__ == "__main__":
    unittest.main()
