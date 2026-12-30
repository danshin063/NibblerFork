#!/usr/bin/env python3
"""router_tests.py - tools/router.py in front of two small stand-ins for nibbler (no card, no weights; about 20 s).
   python3 -B -I tests/tools/router_tests.py"""
import http.client, json, os, signal, socket, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.abspath(__file__)
ROUTER = os.path.join(os.path.dirname(HERE), "..", "..", "tools", "router.py")


def stand_in(name, port, log, die):
    """Answers with its name; "wait" seconds in a request make it stream one event every 0.1 s for that long."""
    def note(text):
        with open(log, "a") as f:
            f.write("%s %s\n" % (name, text))
    if die:
        sys.exit(3)
    time.sleep(0.7)      # loading

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        log_message = lambda *a: None

        def send(self, q):
            b = json.dumps(q).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.send({"max_context": 1000} if self.path == "/health" else {"data": [{"id": name + "-id", "object": "model", "meta": {"n_ctx": 1000}}]} if self.path == "/v1/models" else {"path": self.path, "by": name})

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            note("begin")
            if q.get("wait"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for i in range(int(q["wait"] * 10)):
                        b = b"data: %d\n\n" % i
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
                        time.sleep(0.1)
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    note("cut")
                    return
            else:
                self.send({"by": name, "size": len(q.get("text", "")), "auth": self.headers.get("Authorization")})
            note("end")
    signal.signal(signal.SIGTERM, lambda *_: (note("stop"), os._exit(0)))
    note("start")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if len(sys.argv) > 1:
    stand_in(sys.argv[1], int(sys.argv[2]), sys.argv[3], len(sys.argv) > 4 and os.path.exists(sys.argv[4]))

fails = checks = 0


def expect(ok, what):
    global fails, checks
    checks += 1
    fails += not ok
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)


def free_pair():
    while True:
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            try:
                b.bind(("127.0.0.1", a.getsockname()[1] + 1))
                return a.getsockname()[1]
            except OSError:
                pass


class Up:
    def __init__(self, d, *more):
        self.port, self.log, self.broken = free_pair(), os.path.join(d, "log%d" % time.time_ns()), os.path.join(d, "broken")
        open(self.log, "w").close()
        cmd = lambda n, *x: "%s=%s -B -I %s %s %d %s %s" % (n, sys.executable, HERE, n, self.port + 1, self.log, " ".join(x))
        env = dict(os.environ, PATH=os.path.join(d, "bin") + ":" + os.environ["PATH"])
        self.p = subprocess.Popen([sys.executable, "-B", "-I", ROUTER, "--port", str(self.port), "--backend-port", str(self.port + 1), "--backend", cmd("qwen4"),
                                   "--backend", cmd("flash", self.broken), "--state", os.path.join(d, "state"), *more], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                if self.call("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise SystemExit("the router did not come up")

    def call(self, method, path, q=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        body = raw if raw is not None else json.dumps(q).encode() if q is not None else None
        c.request(method, path, body, headers or {}, encode_chunked=False)
        r = c.getresponse()
        b = r.read()
        c.close()
        try:
            return r.status, json.loads(b)
        except ValueError:
            return r.status, b

    def ask(self, model=None, **q):
        return self.call("POST", "/v1/chat/completions", dict(q, **({"model": model} if model else {})))

    def notes(self):
        return open(self.log).read().split("\n")[:-1]

    def end(self):
        self.p.send_signal(signal.SIGTERM)
        self.p.wait(20)
        return self.p.stdout.read().decode()


def later(f, *a, **k):
    out = []
    t = threading.Thread(target=lambda: out.append(f(*a, **k)))
    t.start()
    return lambda: (t.join(), out[0])[1]


def alive(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


base = os.path.join(os.path.dirname(HERE), "..", "..", "..", ".work")      # beside the project, else where the system keeps such files
with tempfile.TemporaryDirectory(dir=base if os.path.isdir(base) else None) as d:
    os.mkdir(os.path.join(d, "bin"))
    with open(os.path.join(d, "bin", "nvidia-smi"), "w") as f:
        f.write("#!/bin/sh\ncat %s/used 2>/dev/null || echo 37\n" % d)
    os.chmod(f.name, 0o755)
    u = Up(d, "--alias", "claude-*=flash")
    expect(u.call("GET", "/health")[1]["model"] == "qwen4-35b-a3b-nibbler", "the first model is loaded at the start")
    ids = [(r["id"], r["status"]["value"]) for r in u.call("GET", "/v1/models")[1]["data"]]
    expect([s for _, s in ids] == ["loaded", "unloaded"], "both models are listed, one as loaded")
    expect(u.ask("qwen4")[1]["by"] == "qwen4" and u.ask()[1]["by"] == "qwen4", "its short name and no name reach it")
    expect(u.ask("gpt-4")[0] == 404 and u.ask("gpt-4")[1]["error"]["code"] == "model_not_found", "an unknown name is an error")
    expect(u.notes() == ["qwen4 start"] + ["qwen4 begin", "qwen4 end"] * 2, "and changes nothing")

    long = later(u.ask, "qwen4", wait=1.5)
    time.sleep(0.4)
    other = later(u.ask, "Qwen3.8-Flash-Next-Nibbler")
    time.sleep(0.2)
    behind = later(u.ask, "qwen4")
    time.sleep(0.2)
    also = later(u.ask, "claude-sonnet")
    status, text = long()
    expect(status == 200 and text.count(b"data:") == 15, "an answer under way is not cut when another model is asked for")
    expect(other()[1]["by"] == "flash" and also()[1]["by"] == "flash" and behind()[1]["by"] == "qwen4", "every request gets its model, aliases too")
    n = u.notes()
    expect([x for x in n if x.endswith(("start", "stop"))] == ["qwen4 start", "qwen4 stop", "flash start", "flash stop", "qwen4 start"], "two changes, not three: requests for a model go together")
    expect(n.index("qwen4 stop") > max(i for i, x in enumerate(n[:n.index("flash start")]) if x == "qwen4 end"), "the change waits for the answer's end")

    c = socket.create_connection(("127.0.0.1", u.port))
    b = b'{"model":"qwen4","wait":5}'
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n%s" % (len(b), b))
    first = c.recv(100)
    c.close()
    time.sleep(0.6)
    expect(first.startswith(b"HTTP/1.1 200") and u.notes()[-1] == "qwen4 cut" and u.call("GET", "/health")[1]["active"] == 0, "a client that leaves ends its answer at the model")
    c = socket.create_connection(("127.0.0.1", u.port))
    b = b'{"model":"qwen4","text":"hello"}'
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n%s\r\n%x\r\n%s\r\n0\r\n\r\n" % (b[:5], len(b) - 5, b[5:]))
    got = b""
    while x := c.recv(1000):
        got += x
    expect(b'"size": 5' in got, "a body in chunks")
    expect(u.ask("qwen4", text="x" * 30_000_000)[1]["size"] == 30_000_000, "a body of 30 MB")
    post = lambda h: u.call("POST", "/v1/chat/completions", {"model": "flash"}, dict({"Content-Type": "application/json"}, **h))[0]
    before = u.notes()
    expect(post({"Origin": "https://evil.example"}) == 403 and post({"Host": "evil.example"}) == 403 and post({"Origin": "null"}) == 403 and
           post({"Origin": "http://localhost:3000", "Content-Type": "text/plain"}) == 415 and u.notes() == before, "a strange web page changes no model")
    raw = lambda t: (lambda s: (s.sendall(t), s.recv(50))[1])(socket.create_connection(("127.0.0.1", u.port)))
    expect(all(b" 400 " in raw(b"POST /v1/chat/completions HTTP/1.1\r\n" + h + b"\r\n\r\n") for h in
               (b"Content-Length: 5\r\nTransfer-Encoding: chunked", b"Content-Length: 5\r\nContent-Length: 6", b"Content-Length: +5", b"Bad Name: 1")), "ambiguous requests are refused")
    expect(u.call("GET", "/slots")[1]["by"] == "qwen4", "other paths go to the loaded model")
    expect(u.call("POST", "/v1/chat/completions", raw=b"{broken", headers={"Content-Type": "application/json"})[0] in (400, 502), "broken JSON is left to the server")

    open(u.broken, "w").close()
    s, q = u.ask("flash")
    expect(s == 503 and "did not start" in q["error"]["message"], "a model that does not start: an error, not a wait without end")
    expect(u.ask("qwen4")[1]["by"] == "qwen4", "and the other one comes back")
    os.unlink(u.broken)
    with open(os.path.join(d, "used"), "w") as f:
        f.write("9000\n")
    s, q = u.ask("flash")
    expect(s == 503 and "card is in use" in q["error"]["message"], "a card in use by another program is named")
    os.unlink(f.name)
    waits = later(u.ask, "flash")
    expect(waits()[1]["by"] == "flash", "later it loads")
    u.end()
    expect(not alive(u.port) and not alive(u.port + 1), "stopping the router stops the model")
    u = Up(d)
    expect(u.call("GET", "/health")[1]["model"] == "qwen3.8-flash-next-nibbler", "a new start loads the model that ran last")
    u.p.kill()
    u.p.wait()
    time.sleep(0.5)
    expect(not alive(u.port + 1), "a killed router leaves no model behind")
    key = os.path.join(d, "key")
    with open(key, "w") as f:
        f.write("secret\n")
    u = Up(d, "--key-file", key)
    before = u.notes()
    no = u.ask("qwen4")[0], u.call("GET", "/v1/models")[0], u.call("POST", "/v1/messages", {"model": "qwen4"}, {"x-api-key": "wrong"})[0]
    expect(no == (401, 401, 401) and u.notes() == before, "without the key: 401, and no model is changed")
    s, q = u.call("POST", "/v1/chat/completions", {"model": "flash"}, {"Authorization": "Bearer secret", "Origin": "https://any.example"})
    expect(s == 200 and q["auth"] == "Bearer secret" and u.call("GET", "/v1/models", headers={"x-api-key": "secret"})[0] == 200, "with it all goes through")
    out = u.end()
    expect("error in a request" not in out and "Traceback" not in out and "secret" not in out, "nothing went wrong unseen, and the key is not in the log")
print("router_tests: %d checks, %d failed" % (checks, fails))
sys.exit(fails != 0)
