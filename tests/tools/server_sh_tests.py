#!/usr/bin/env python3
"""server_sh_tests.py - who may use the server tools/server.sh starts: the network or this machine, with or without a key.
Small stand-ins take the place of the programs, the models and nvidia-smi (no card, no weights; about 20 s).
   python3 -B -I tests/tools/server_sh_tests.py"""
import http.client, json, os, shlex, socket, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STAND_IN = """#!%s -BI
import json, signal, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
o = dict(zip(sys.argv[1:], sys.argv[2:]))
class H(BaseHTTPRequestHandler):
    log_message = lambda *a: None
    def do_GET(self):
        ok = self.path == "/health" or "--api-key" not in o or self.headers.get("Authorization") == "Bearer " + o["--api-key"]
        b = json.dumps({"max_context": 262144, "data": [{"id": "m", "object": "model"}]}).encode()
        self.send_response(200 if ok else 401); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self.do_GET()
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
ThreadingHTTPServer((o["--host"], int(o["--port"])), H).serve_forever()
""" % sys.executable
fails = checks = 0


def expect(ok, what, seen=""):
    global fails, checks
    checks += 1
    fails += not ok
    print(("  ok    " if ok else "  FAIL  ") + what + ("" if ok else ": %s" % (seen,)), flush=True)


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def free_pair():
    while True:
        with socket.socket() as a, socket.socket() as b:
            a.bind(("", 0))
            try:
                b.bind(("", a.getsockname()[1] + 1))
                return a.getsockname()[1]
            except OSError:
                pass


def own_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:      # sends nothing: only the route is looked up
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return None


with tempfile.TemporaryDirectory() as d:
    home, models, port = os.path.join(d, "server"), os.path.join(d, "models"), free_pair()
    conf, key_file = os.path.join(home, "server.conf"), os.path.join(home, "api-key")
    for m in ("qwen4", "flash"):
        write(os.path.join(home, "bin", "nibbler-" + m), STAND_IN, 0o755)
    for m in ("qwen4-nvfp4", "qwen3.8-flash-next-nvfp4"):
        write(os.path.join(models, m, "config.json"), "{}")
    write(os.path.join(d, "bin", "nvidia-smi"), "#!/bin/sh\necho 0\n", 0o755)
    env = dict(os.environ, NIBBLER_SERVER_HOME=home, NIBBLER_MODELS=models, XDG_CONFIG_HOME=os.path.join(d, "config"), PATH=os.path.join(d, "bin") + ":" + os.environ["PATH"])

    def sh(*a):
        p = subprocess.run(["bash", os.path.join(ROOT, "tools", "server.sh"), *a], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        return p.returncode, p.stdout

    def line(*a):
        code, out = sh("print", *a)
        return shlex.split(out) if code == 0 else [out]

    def opt(words, flag):
        return [b for a, b in zip(words, words[1:]) if a == flag]

    def status(host, path, key=None, body=None, **headers):
        c = http.client.HTTPConnection(host, port, timeout=20)
        try:
            h = dict(headers, **({"Authorization": "Bearer " + key} if key else {}), **({"Content-Type": "application/json"} if body else {}))
            c.request("POST" if body else "GET", path, body and json.dumps(body), h)
            return c.getresponse().status
        except OSError:
            return 0
        finally:
            c.close()

    # the command lines
    w = line("flash")
    expect(opt(w, "--host") == ["0.0.0.0"] and "--api-key" not in w, "unless told otherwise: the network, no key", w)
    w = line("qwen4", "--localhost")
    expect(opt(w, "--host") == ["127.0.0.1"] and "--api-key" not in w, "--localhost: this machine only", w)
    w = line("flash", "--lan", "--api-key", "my$Secret'Key")
    expect(opt(w, "--host") == ["0.0.0.0"] and opt(w, "--api-key") == ["my$Secret'Key"], "--lan --api-key: both, signs as they are", w)
    w = line("auto")
    inner = [shlex.split(b.split("=", 1)[1]) for b in opt(w, "--backend")]
    expect(opt(w, "--host") == ["0.0.0.0"] and "--key-file" not in w and all(opt(b, "--host") == ["127.0.0.1"] and "--api-key" not in b for b in inner),
           "auto: the router is open, the models behind it are not", w)
    w = line("auto", "--api-key", "k 1"), line("auto", "--api-key", "--lan"), line("auto", "--api-key"), line("auto", "--api-key", "")
    expect(all("--api-key <key>" in x[0] for x in w), "a key with a space, none, or an option in its place is refused", w)
    expect(not os.path.exists(key_file) and not os.path.exists(conf), "print writes nothing")

    # settings of an older server.sh
    write(conf, "MODEL=flash\nHOST=0.0.0.0\nPORT=%d\n" % port)
    write(key_file, "older", 0o600)
    w = line()
    expect(opt(w, "--api-key") == ["older"], "older settings that were open with a key keep it", w)
    write(conf, "MODEL=flash\nHOST=127.0.0.1\nPORT=%d\n" % port)
    w = line()
    expect(opt(w, "--host") == ["127.0.0.1"] and "--api-key" not in w, "older settings for this machine only stay so", w)

    lan = own_address()
    ask = {"model": "flash", "messages": []}
    try:
        code, out = sh("start", "auto")
        expect(code == 0 and "everybody in the network" in out, "start auto", out)
        expect(status("127.0.0.1", "/v1/models") == 200 and status("127.0.0.1", "/v1/chat/completions", body=ask) == 200, "answers without a key")
        expect(status("127.0.0.1", "/v1/chat/completions", key="any", body=ask) == 200, "and does not mind one")
        expect(status("127.0.0.1", "/v1/chat/completions", body=ask, Host="host.docker.internal:%d" % port) == 200, "a container may call it by Docker's name")
        expect(status("127.0.0.1", "/v1/chat/completions", body=ask, Origin="https://any.example") == 403, "a page of another site is still refused")
        if lan:
            expect(status(lan, "/v1/chat/completions", body=ask) == 200, "answers at the address of the network")

        code, out = sh("start", "auto", "--api-key", "mySecretKey")
        expect(code == 0 and "mySecretKey" not in out, "start auto --api-key; the key is not shown", out)
        seen = status("127.0.0.1", "/v1/models"), status("127.0.0.1", "/v1/chat/completions", key="wrong", body=ask), status("127.0.0.1", "/v1/chat/completions", key="mySecretKey", body=ask), status("127.0.0.1", "/health")
        expect(seen == (401, 401, 200, 200), "without or with a wrong key 401, with it 200, /health without", seen)
        expect(os.stat(key_file).st_mode & 0o777 == 0o600 and "mySecretKey" not in open(conf).read(), "only the owner can read the key, and it is not in server.conf")
        code, out = sh("restart")
        seen = status("127.0.0.1", "/v1/models"), status("127.0.0.1", "/v1/models", key="mySecretKey")
        expect(code == 0 and seen == (401, 200), "restart keeps the key", seen)
        code, out = sh("start", "--no-api-key", "--localhost")
        seen = status("127.0.0.1", "/v1/models"), status(lan, "/v1/models") if lan else 0
        expect(code == 0 and seen == (200, 0), "start --no-api-key --localhost: no key, and nothing at the network's address", seen)
        code, out = sh("status")
        expect(code == 0 and "For this machine only" in out, "status says so", out)
        code, out = sh("start", "flash", "--api-key", "other")
        seen = status("127.0.0.1", "/v1/models"), status("127.0.0.1", "/v1/models", key="other")
        expect(code == 0 and seen == (401, 200), "one model without the router: the key goes to it", seen)
    finally:
        sh("stop")
    expect(status("127.0.0.1", "/health") == 0, "stopped")
print("server_sh_tests: %d checks, %d failed" % (checks, fails))
sys.exit(fails != 0)
