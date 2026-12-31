#!/usr/bin/env python3
"""Tests only: answers like `ruskinfer serve`, without a model or a GPU."""
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

a = sys.argv[2:]
get = lambda k: a[a.index(k) + 1] if k in a else None
model, lora = get("--model"), (get("--lora") or "").split("=")[0]
print("args", json.dumps(a), flush=True)
if model == "bad": sys.exit("Error: model not found")
if model == "deaf": signal.signal(signal.SIGTERM, signal.SIG_IGN)
if model == "slow" and not os.fork():  # an engine that is still giving memory back 2 s after it was killed
    group = os.getpgrp(); os.setpgid(0, 0); os.closerange(3, 256)
    if not (engine := os.fork()): os.setpgid(0, group); time.sleep(60); os._exit(0)
    os.waitid(os.P_PID, engine, os.WEXITED | os.WNOWAIT); time.sleep(2); open("freed", "w").close(); os._exit(0)
if model == "download":
    for i in range(0, 101, 5): print(f"\rm.gguf: {i:3}%|##   | {i / 10}G/10.0G [00:01<00:02]", end="", file=sys.stderr, flush=True); time.sleep(.1)
born = time.time()
ORIGINS = ("http://tauri.localhost", "tauri://localhost", "null")  # RuskInfer's own list; "null" is a page opened from disk


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def head(self, code, kind, length=None):
        self.send_response(code); self.send_header("Content-Type", kind)
        if self.headers.get("Origin") in ORIGINS:
            for k, v in (("Origin", self.headers["Origin"]), ("Headers", "content-type"), ("Methods", "POST")): self.send_header(f"Access-Control-Allow-{k}", v)
        if length is None: self.send_header("Connection", "close"); self.close_connection = True
        else: self.send_header("Content-Length", str(length))
        self.end_headers()
    def do_OPTIONS(self): self.head(200, "text/plain", 0)
    def do_GET(self):
        up = time.time() - born
        if model == "breaks" and up > 1: code, d = 503, {"status": "error", "message": "CUDA out of memory"}
        elif up < 2: code, d = 503, {"status": "loading", "phase": "weights", "progress": {"done_bytes": int(up * 50), "total_bytes": 100}}
        else: code, d = 200, {"status": "ok", "model": "fake-model"}
        b = json.dumps(d).encode(); self.head(code, "application/json", len(b)); self.wfile.write(b)
    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.head(200, "text/event-stream")
        say = lambda d: (self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"), self.wfile.flush())
        text, turns = r["messages"][-1]["content"], len(r["messages"])
        if text == "fail": say({"error": {"message": "The prompt is too long."}}); return
        if r.get("chat_template_kwargs", {}).get("enable_thinking", True): say({"choices": [{"delta": {"reasoning_content": "Let me think."}}]})
        who = "Trained" if lora and r["model"] == lora else "Base" if r["model"] in ("base", "fake-model") else "Unknown " + r["model"]
        try:
            for w in f"{who} answer {turns} to “{text}”".split(" ") + ["on"] * (300 if text == "long" else 0): say({"choices": [{"delta": {"content": w + " "}}]}); time.sleep(.03)
            say({"choices": [{"delta": {}, "finish_reason": "stop"}]}); self.wfile.write(b"data: [DONE]\n\n")
        except OSError: print("reader left", flush=True)


ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer(("127.0.0.1", int(get("--port"))), H).serve_forever()
