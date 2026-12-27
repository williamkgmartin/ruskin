#!/usr/bin/env python3
"""Install a clean Windows 11 in a VM, then let cd/agent.ps1 use ruskin-setup.exe like a person would.

run.py windows.iso ruskin-setup.exe workdir
Screenshots land in workdir/shots. Exit 1 if a check fails; checks named LINUX only warn, because WSL2
needs three levels of virtualization here.
"""
import http.server, json, pathlib, shutil, socket, subprocess, sys, threading, time

iso, exe, work = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
here = pathlib.Path(__file__).resolve().parent
shots = work / "shots"
shots.mkdir(parents=True, exist_ok=True)
T0 = time.time()
checks, ended, talked = [], threading.Event(), threading.Event()


def say(text):
    for line in text.splitlines():
        print(f"[{(time.time() - T0) / 60:5.1f}m] {line}", flush=True)


class Qmp:
    def __init__(self, path):
        self.lock = threading.Lock()
        for _ in range(100):
            try:
                self.s = socket.socket(socket.AF_UNIX)
                self.s.connect(str(path))
                break
            except OSError:
                time.sleep(0.1)
        self.f = self.s.makefile("rw")
        self.f.readline()
        self("qmp_capabilities")

    def __call__(self, cmd, **args):
        with self.lock:
            self.f.write(json.dumps({"execute": cmd, "arguments": args}) + "\n")
            self.f.flush()
            while True:
                r = json.loads(self.f.readline())
                if "return" in r or "error" in r:
                    return r

    def press(self, keys):
        self("send-key", keys=[{"type": "qcode", "data": k} for k in keys.split("-")])

    def shot(self, name):
        r = self("screendump", filename=str(shots / f"{int(time.time() - T0):05d}-{name}.png"), format="png")
        if "error" in r:
            say(f"screenshot failed: {r['error']}")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        talked.set()
        body = exe.read_bytes() if self.path == "/ruskin-setup.exe" else b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        text = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace")
        match self.path:
            case "/say":
                say(text)
            case "/check":
                checks.append(text)
                say(f"** {text}")
            case "/press":
                say(f"pressing {text}")
                qmp.press(text)
            case "/shot":
                qmp.shot(text)
            case "/end":
                ended.set()
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


subprocess.run(["xorriso", "-as", "mkisofs", "-quiet", "-J", "-r", "-V", "ANSWERS", "-o", work / "answers.iso", here / "cd"], check=True)
subprocess.run(["qemu-img", "create", "-q", "-f", "qcow2", work / "disk.qcow2", "80G"], check=True)
shutil.copy("/usr/share/OVMF/OVMF_VARS_4M.fd", work / "vars.fd")
threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever, daemon=True).start()

vm = subprocess.Popen([
    "qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host,hv_relaxed,hv_vapic,hv_spinlocks=0x1fff,hv_time",
    "-smp", "4,sockets=1", "-m", "11G", "-display", "none", "-vga", "std",
    "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
    "-drive", f"if=pflash,format=raw,file={work}/vars.fd",
    "-drive", f"id=hd,if=none,format=qcow2,cache=unsafe,discard=unmap,file={work}/disk.qcow2", "-device", "ide-hd,drive=hd,bus=ide.0,bootindex=1",
    "-drive", f"id=cd,if=none,media=cdrom,readonly=on,file={iso}", "-device", "ide-cd,drive=cd,bus=ide.1,bootindex=2",
    "-drive", f"id=an,if=none,media=cdrom,readonly=on,file={work}/answers.iso", "-device", "ide-cd,drive=an,bus=ide.2",
    "-nic", "user,model=e1000e", "-qmp", f"unix:{work}/qmp,server,nowait",
])
qmp = Qmp(work / "qmp")
say("VM started")


def booting():
    # "Press any key to boot from CD" on the empty disk
    for _ in range(25):
        qmp.press("ret")
        time.sleep(1)


threading.Thread(target=booting, daemon=True).start()
LIMIT, last = 100 * 60, 0
while not ended.wait(5):
    now = time.time() - T0
    if vm.poll() is not None:
        say(f"VM stopped: {vm.returncode}")
        break
    if now - last > (120 if not talked.is_set() else 300):
        qmp.shot("windows-setup" if not talked.is_set() else "running")
        last = now
    if now > (50 * 60 if not talked.is_set() else LIMIT):
        say("out of time")
        qmp.shot("timeout")
        break
vm.kill()

print("\n" + "\n".join(checks))
bad = [c for c in checks if c.startswith("FAIL")]
for c in bad:
    print(f"::{'warning' if 'LINUX' in c else 'error'}::{c}")
sys.exit(not ended.is_set() or any("LINUX" not in c for c in bad))
