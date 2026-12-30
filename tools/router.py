#!/usr/bin/env python3
"""router.py - one address for several models on one card: loads the model a request names, one at a time.

Started by `tools/server.sh start auto`; only Python's own library. It listens where the server would, reads the "model" of a request,
and passes the bytes on to a nibbler on 127.0.0.1 that has this model. Another model is loaded once the answers under way have ended;
requests wait for it in the order they came, those for the model just loaded together. Without "model": the loaded one.
A name no model has is an error (404), unless --alias names a model for it. Keys and the checks of Host and Origin are the server's
own (src/server/server.cpp), made here before a model is changed for a request.

  router.py --port 8086 --backend-port 8087 --backend 'qwen4=<command line>' --backend 'flash=<command line>'
            [--host 127.0.0.1] [--key-file FILE] [--alias 'claude-*=flash'] [--state FILE]
"""
import argparse, fnmatch, hmac, ipaddress, json, os, re, select, shlex, shutil, signal, socket, subprocess, sys, threading, time, urllib.request

IDS = {"qwen4": "qwen4-35b-a3b-nibbler", "flash": "qwen3.8-flash-next-nibbler"}      # src/server/server.h model_id
BY_MODEL = {"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
            "/apply-template", "/tokenize", "/detokenize"}
MAX_HEAD, MAX_BODY, MAX_CLIENTS = 32 * 1024, 256 << 20, 256
LOAD_S, STOP_S, CARD_MIB = 1200, 45, 1500


def say(text):
    print("router: " + text, flush=True)


class Refused(Exception):
    def __init__(self, status, message, code=None, kind="invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.code, self.kind = status, message, code, kind


class Gone(Exception):
    """The client has left."""


class Model:
    def __init__(self, name, command):
        self.name, self.command = name, shlex.split(command)
        self.id = self.option("--alias") or IDS.get(name, name)
        self.row = None      # its line of /v1/models, once it has been loaded

    def option(self, flag):
        values = [b for a, b in zip(self.command, self.command[1:]) if a == flag]
        return values[-1] if values else None

    def options(self, flag):
        return [b for a, b in zip(self.command, self.command[1:]) if a == flag]


class Loaded:
    def __init__(self, model, process):
        self.model, self.process, self.active, self.since, self.context = model, process, 0, time.time(), None


class Ticket:
    def __init__(self, model):
        self.model, self.loaded, self.error = model, None, None


class Router:
    def __init__(self, a, models):
        self.a, self.models, self.first_done = a, models, False
        self.cond = threading.Condition()
        self.waiting, self.now, self.loading, self.want = [], None, None, None      # now: a Loaded that answers; want: load it although nobody asks
        self.stop = False
        self.key = open(a.key_file, encoding="ascii").read().strip().encode() if a.key_file else b""
        if a.key_file and not self.key:
            sys.exit("%s is empty" % a.key_file)
        self.aliases = [x.rsplit("=", 1) for x in a.alias]
        for x in self.aliases:
            if len(x) != 2 or x[1] not in models:
                sys.exit("--alias %s: <name or pattern>=<%s>" % ("=".join(x), "|".join(models)))
        host = socket.gethostname().lower()
        self.hosts = {"localhost", a.host, host, host.split(".")[0], host.split(".")[0] + ".local"}
        self.origins = set()
        for m in models.values():
            self.hosts |= {x.lower() for v in m.options("--allowed-host") for x in v.split(",")}
            self.origins |= {x.lower() for v in m.options("--trusted-origin") for x in v.split(",")}

    # ---- which model
    def find(self, name):
        n = name.strip().lower()
        for m in self.models.values():
            if n in (m.id.lower(), m.name):
                return m
        for pattern, m in self.aliases:
            if fnmatch.fnmatchcase(n, pattern.lower()):
                return self.models[m]
        raise Refused(404, "model '%s' is not served here; there are: %s" % (name[:100], ", ".join(m.id for m in self.models.values())), "model_not_found")

    # ---- the queue (all under self.cond)
    def admit(self, batch=False):
        """Lets requests through to the loaded model: from the head of the queue up to the first for another one; batch: all for it."""
        if not self.now:
            return
        for t in list(self.waiting):
            if t.model is self.now.model:
                t.loaded = self.now
                self.now.active += 1
                self.waiting.remove(t)
            elif not batch:
                break
        self.cond.notify_all()

    def enter(self, model, gone):
        t = Ticket(model)
        with self.cond:
            if t.model is None:
                t.model = self.now.model if self.now else self.loading or next(iter(self.models.values()))
            self.waiting.append(t)
            self.admit()
            self.cond.notify_all()
            while not t.loaded:
                if t.error:
                    raise Refused(503, t.error, "model_not_loaded", "server_error")
                if gone():
                    if t in self.waiting:
                        self.waiting.remove(t)
                    self.admit()
                    raise Gone()
                self.cond.wait(1)
        return t.loaded

    def leave(self, loaded):
        with self.cond:
            loaded.active -= 1
            self.cond.notify_all()

    # ---- the model's process: only the main thread starts and ends it (the death signal below belongs to the thread that starts it)
    def run(self, first):
        self.want = first
        while not self.stop:
            with self.cond:
                if self.now and self.now.process.poll() is not None:
                    say("%s ended by itself (exit %s)" % (self.now.model.id, self.now.process.returncode))
                    if time.time() - self.now.since > 60:      # not one that falls over again and again
                        self.want = self.now.model
                    self.now = None
                self.admit()
                target = self.waiting[0].model if self.waiting else self.want
                if not target or (self.now and (self.now.model is target or self.now.active)):
                    if self.now and target is self.now.model:
                        self.want = None
                    self.cond.wait(0.5)
                    continue
                old, self.now, self.loading, self.want = self.now, None, target, None
            if old:
                self.end(old.process)
            try:
                new, error = self.load(target), None
            except Refused as e:
                new, error = None, e.message
            with self.cond:
                self.now, self.loading = new, None
                if new:
                    self.first_done = True
                    self.admit(batch=True)
                else:
                    say("%s was not loaded: %s" % (target.id, error))
                    for t in [t for t in self.waiting if t.model is target]:
                        t.error = error
                        self.waiting.remove(t)
                self.cond.notify_all()
            if not new and not self.first_done:
                return 0 if self.stop else 1
        if self.now:
            self.end(self.now.process)
        return 0

    def end(self, process):
        process.terminate()
        try:
            process.wait(STOP_S)
        except subprocess.TimeoutExpired:
            say("process %d did not end within %d s: killed" % (process.pid, STOP_S))
            process.kill()
            process.wait()

    def ask(self, path):
        q = urllib.request.Request("http://127.0.0.1:%d%s" % (self.a.backend_port, path))
        if self.key:
            q.add_header("Authorization", "Bearer " + self.key.decode())
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=5) as r:
            return json.load(r)

    def load(self, m):
        used = 0
        for _ in range(15):      # the memory of the model before comes back within seconds
            try:
                used = int(re.search(r"\d+", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                                                            text=True, timeout=20).stdout).group())
            except (OSError, subprocess.SubprocessError, AttributeError):
                used = 0
            if used <= CARD_MIB or self.stop:
                break
            time.sleep(1)
        if used > CARD_MIB:
            raise Refused(503, "the card is in use by another program (%d MiB)" % used)
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", self.a.backend_port))
            except OSError:
                raise Refused(503, "port %d is in use by another program" % self.a.backend_port)
        t0 = time.time()
        say("loading " + m.id)
        guard = ["setpriv", "--pdeathsig", "TERM", "--"] if shutil.which("setpriv") else []      # it ends with the router, however that ends
        try:
            p = subprocess.Popen(guard + m.command, stdin=subprocess.DEVNULL)
        except OSError as e:
            raise Refused(503, "%s: %s" % (m.command[0], e.strerror))
        why = "%s did not start; the server's log says why" % m.id
        while not self.stop and p.poll() is None and time.time() - t0 < LOAD_S:
            try:
                health = self.ask("/health")
                row = self.ask("/v1/models")["data"][0]
            except (OSError, ValueError, LookupError):
                time.sleep(0.5)
                continue
            new = Loaded(m, p)
            new.context, m.row = health.get("max_context"), row
            if self.a.state:
                try:
                    with open(self.a.state, "w", encoding="ascii") as f:
                        f.write(m.name + "\n")
                except OSError as e:
                    say("%s: %s" % (self.a.state, e.strerror))
            say("%s is ready after %.0f s" % (m.id, time.time() - t0))
            return new
        if p.poll() is None:
            self.end(p)
        raise Refused(503, why)

    # ---- what the router answers itself
    def health(self):
        with self.cond:
            now, loading = self.now, self.loading or (None if self.first_done else self.want)
            q = {"status": "ok" if now else "loading" if loading else "idle", "service": "nibbler", "router": True,
                 "model": now.model.id if now else None, "loaded": bool(now), "loading": bool(loading), "loading_model": loading.id if loading else None,
                 "max_context": now.context if now else None, "active": now.active if now else 0, "waiting": len(self.waiting), "api_key": bool(self.key)}
            return 200 if self.first_done else 503, q

    def rows(self):
        with self.cond:
            now, loading = self.now and self.now.model, self.loading
        rows = []
        for m in self.models.values():
            row = dict(m.row or {"id": m.id, "object": "model", "created": 0, "owned_by": "nibbler", "asleep": False,
                                 "meta": {"n_ctx": int(m.option("--ctx") or 0)}, "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}})
            row["status"] = {"value": "loaded" if m is now else "loading" if m is loading else "unloaded"}
            rows.append(row)
        return rows

    # ---- the server's own checks
    def check(self, method, path, h):
        if self.key:
            auth, x = h.get("authorization", ""), h.get("x-api-key", "")
            sent = [auth[7:]] if auth[:7] in ("Bearer ", "bearer ") else []
            if path not in ("/health", "/api/health", "/", "/dashboard") and not any(hmac.compare_digest(s.encode("latin-1"), self.key) for s in sent + [x]):
                raise Refused(401, "missing or wrong API key", kind="authentication_error")
            return
        host = h.get("host", "")
        if host and not self.known(host):
            raise Refused(403, "Host '%s' is not allowed: use an IP address or localhost, or a key (a guard against DNS rebinding)" % host[:100], kind="forbidden")
        origin = h.get("origin", "").lower()
        if method != "POST" or not origin or not (path.startswith("/v1/") or path in BY_MODEL):
            return
        scheme, _, authority = origin.partition("://")
        authority = authority.split("/")[0]
        if not (origin in self.origins or "*" in self.origins or (authority and scheme not in ("http", "https")) or
                (authority and (authority == host.lower() or self.known(authority, ip=False)))):
            raise Refused(403, "Origin '%s' is not allowed: a key or --trusted-origin serves web pages" % origin[:100], kind="forbidden")
        if not h.get("content-type", "").lower().startswith("application/json"):
            raise Refused(415, "send application/json")

    def known(self, authority, ip=True):
        name = authority.lower()
        name = name[1:].split("]")[0] if name.startswith("[") else name.rsplit(":", 1)[0] if name.count(":") == 1 else name
        try:
            ipaddress.ip_address(name)
            return ip      # as the origin of a page never: any page can name one
        except ValueError:
            return name.rstrip(".") in self.hosts or name.endswith(".localhost")

    # ---- one connection, one request
    def serve(self, c):
        try:
            c.settimeout(30)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                self.request(c)
            except Refused as e:
                self.reply(c, e.status, {"error": {"message": e.message, "type": e.kind, "code": e.code, "param": "model" if e.code == "model_not_found" else None}})
        except (Gone, OSError):
            pass
        except Exception as e:      # a request must not take the router down, nor go unseen
            say("error in a request: %r" % e)
        finally:
            c.close()

    def reply(self, c, status, q):
        body = json.dumps(q, ensure_ascii=False).encode()
        words = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 411: "Length Required", 413: "Content Too Large",
                 415: "Unsupported Media Type", 431: "Request Header Fields Too Large", 502: "Bad Gateway", 503: "Service Unavailable"}
        extra = "Retry-After: 5\r\n" if status == 503 else ""
        c.sendall(("HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n%sConnection: close\r\n\r\n" % (status, words[status], len(body), extra)).encode() + body)
        # what the client is still sending is read for a moment: closing on unread bytes would throw the answer away
        c.shutdown(socket.SHUT_WR)
        c.settimeout(1)
        until = time.time() + 5
        while time.time() < until and c.recv(65536):
            pass

    def request(self, c):
        buf = b""
        while b"\r\n\r\n" not in buf:
            if len(buf) > MAX_HEAD:
                raise Refused(431, "the request's head is too long")
            got = c.recv(65536)
            if not got:
                raise Gone()
            buf += got
        head, _, buf = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        first = re.fullmatch(r"([A-Z]+) (\S+) HTTP/1\.[01]", lines[0])
        if not first or len(head) > MAX_HEAD:
            raise Refused(400, "not an HTTP/1.1 request")
        method, target = first.groups()
        h, keep = {}, []
        for l in lines[1:]:
            m = re.fullmatch(r"([!#$%&'*+.^_`|~0-9A-Za-z-]+):[ \t]*(.*?)[ \t]*", l)
            if not m or "\n" in l or "\r" in l or "\0" in l:
                raise Refused(400, "a broken header line")
            name = m[1].lower()
            if name in h and name in ("host", "content-length", "transfer-encoding", "authorization", "x-api-key", "origin", "content-type"):
                raise Refused(400, "the header %s is there twice" % name)
            h[name] = m[2]
            if name not in ("connection", "keep-alive", "proxy-connection", "te", "trailer", "upgrade", "expect", "content-length", "transfer-encoding"):
                keep.append(l)
        path = target.split("?")[0]
        while len(path) > 1 and path.endswith("/"):
            path = path[:-1]
        if path.startswith("/v1/v1/"):
            path = path[3:]
        self.check(method, path, h)

        if method in ("GET", "HEAD"):
            if path in ("/health", "/api/health"):
                return self.reply(c, *self.health())
            if path in ("/v1/models", "/models"):
                rows = self.rows()
                return self.reply(c, 200, {"object": "list", "data": rows, "models": rows})
            if path.startswith("/v1/models/"):
                m = self.find(path[11:])
                return self.reply(c, 200, next(r for m2, r in zip(self.models.values(), self.rows()) if m2 is m))
        body = self.body(c, h, buf)
        gone = lambda: self.gone(c)
        if method == "POST" and path in BY_MODEL:
            model = None
            try:
                sent = json.loads(body)
                name = sent.get("model") if isinstance(sent, dict) else None
            except (ValueError, RecursionError):
                name = None      # the server says what is wrong with it
            if isinstance(name, str) and name.strip():
                model = self.find(name)
            loaded = self.enter(model, gone)
            try:
                return self.relay(c, method, target, keep, body)
            finally:
                self.leave(loaded)
        with self.cond:
            if not self.now:
                raise Refused(503, "no model is loaded at the moment", "model_not_loaded", "server_error")
        self.relay(c, method, target, keep, body)

    def body(self, c, h, buf):
        chunked, length = h.get("transfer-encoding"), h.get("content-length")
        if chunked is not None and (chunked.lower() != "chunked" or length is not None):
            raise Refused(400, "Transfer-Encoding: only chunked, and without Content-Length")
        if length is not None and not re.fullmatch(r"[0-9]{1,18}", length):
            raise Refused(400, "a broken Content-Length")
        if length and int(length) > MAX_BODY:
            raise Refused(413, "the request is larger than %d MiB" % (MAX_BODY >> 20))
        if h.get("expect", "").lower() == "100-continue":
            c.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
        c.settimeout(120)
        data = bytearray(buf)

        def more():
            got = c.recv(1 << 20)
            if not got:
                raise Gone()
            data.extend(got)

        if chunked is None:
            n = int(length or 0)
            while len(data) < n:
                more()
            return bytes(data[:n])
        out = bytearray()

        def line():
            while b"\r\n" not in data:
                if len(data) > 8192:
                    raise Refused(400, "a broken chunk")
                more()
            l, _, _ = data.partition(b"\r\n")
            del data[:len(l) + 2]
            return bytes(l)

        while True:
            size = re.fullmatch(rb"([0-9A-Fa-f]{1,15})[ \t]*(;.*)?", line())
            if not size:
                raise Refused(400, "a broken chunk")
            n = int(size[1], 16)
            if len(out) + n > MAX_BODY:
                raise Refused(413, "the request is larger than %d MiB" % (MAX_BODY >> 20))
            if n == 0:
                for _ in range(100):      # trailers are left out
                    if not line():
                        return bytes(out)
                raise Refused(400, "too many trailers")
            while len(data) < n + 2:
                more()
            if data[n:n + 2] != b"\r\n":
                raise Refused(400, "a broken chunk")
            out += data[:n]
            del data[:n + 2]

    @staticmethod
    def gone(c):
        try:
            return bool(select.select([c], [], [], 0)[0]) and c.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def relay(self, c, method, target, keep, body):
        head = "\r\n".join(["%s %s HTTP/1.1" % (method, target)] + keep + ["Content-Length: %d" % len(body)] * (method == "POST" or bool(body)) + ["Connection: close", "", ""])
        begun = False
        try:
            with socket.create_connection(("127.0.0.1", self.a.backend_port), 10) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(120)
                s.sendall(head.encode("latin-1") + body)
                watch = [s, c]
                while True:
                    ready = select.select(watch, [], [])[0]
                    if s in ready:
                        got = s.recv(65536)
                        if not got:
                            break
                        begun = True
                        try:
                            c.sendall(got)
                        except OSError:
                            raise Gone()
                    elif c in ready:
                        if self.gone(c):
                            raise Gone()      # closing the connection to the server ends the answer there
                        watch = [s]      # bytes of a next request, which this connection does not take
        except OSError:
            if begun:
                raise Gone()
        if not begun:
            raise Refused(502, "the model's server ended before it answered", "backend_lost", "server_error")

    def listen(self):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.a.host, self.a.port))
        s.listen(128)
        room = threading.BoundedSemaphore(MAX_CLIENTS)

        def one(c):
            try:
                self.serve(c)
            finally:
                room.release()

        def loop():
            while True:
                room.acquire()
                try:
                    c, _ = s.accept()
                    threading.Thread(target=one, args=(c,), daemon=True).start()
                except (OSError, RuntimeError) as e:      # out of files or threads: later again
                    room.release()
                    say("a connection was not taken: %s" % e)
                    time.sleep(0.5)

        threading.Thread(target=loop, daemon=True).start()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8086)
    p.add_argument("--backend-port", type=int, default=8087)
    p.add_argument("--backend", action="append", required=True, metavar="NAME=COMMAND")
    p.add_argument("--alias", action="append", default=[], metavar="PATTERN=NAME")
    p.add_argument("--key-file")
    p.add_argument("--state", help="remembers the model loaded last, which the next start loads first")
    a = p.parse_args()
    models = {}
    for b in a.backend:
        name, _, command = b.partition("=")
        if not command:
            p.error("--backend %s: NAME=COMMAND" % b)
        models[name] = Model(name, command)
    if a.host not in ("127.0.0.1", "localhost") and not a.key_file:
        p.error("--host %s: other machines need a key (--key-file)" % a.host)
    r = Router(a, models)

    def stop(*_):
        r.stop = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    first = None
    if a.state and os.path.exists(a.state):
        first = models.get(open(a.state, encoding="ascii", errors="replace").read().strip())
    try:
        r.listen()
    except OSError as e:
        sys.exit("%s:%d: %s" % (a.host, a.port, e.strerror))
    code = r.run(first or next(iter(models.values())))
    sys.stdout.flush()
    os._exit(code)      # connections still open belong to threads that wait


if __name__ == "__main__":
    main()
