#!/usr/bin/env python3
"""watch.py - the flight recorder of tools/cmp170hx.sh check: what the machine did up to the moment it hung.

  watch.py <log folder> <pid of the check>    runs beside the check and ends with it
  watch.py --kernel-log <boot> [lines]        the kernel's messages of a boot (0: this one, -1: the one before)

Every line is on the disk itself before the next one is written, so a reset loses the last two seconds at most:
  watch.log    every 2 s: the step, free RAM, swap, how long everything stalled for want of memory, load, the CPU's temperature, which
               sources the compilers are at and the largest programs; every 10 s the card
  kernel.log   the kernel's messages as they come
The running step's own log is forced onto the disk as well.
When the kernel reports damaged memory, a hardware error or a hang, or the RAM runs out, the step is stopped before the machine goes:
the reason goes to stop-now and summary.txt, and the check does not start another step."""
import glob
import os
import re
import signal
import subprocess
import sys
import threading
import time

EVERY = 2.0
LEAST, STALL, TIMES = 2.0, 70.0, 5       # GiB; %; samples in a row
# The kernel is damaged, or the hardware says so. NVRM lines are left out: the card's changed driver writes many at every start.
FATAL = re.compile(r"Bad page (map|state)|Bad rss-counter|Corrupted page table|BUG: |kernel BUG at|Oops: |\[Hardware Error\]|Machine check|"
                   r"general protection fault, (probably|maybe) |soft lockup|hard LOCKUP|rcu.*detected.* stall|EXT4-fs error|"
                   r"I/O error, dev |Out of memory: Killed|oom-kill:")
# A program crashed. Compilers do not as a rule: several different ones point to the RAM.
CRASH = re.compile(r"segfault at |traps: |general protection|invalid opcode|NVRM: Xid")
COMPILERS = {"cc1plus", "cc1", "cicc", "ptxas", "nvlink", "fatbinary", "cudafe++", "ld", "ld.bfd", "lto1", "as"}


def journal(extra):
    """The command that may read the kernel's messages here, or None"""
    base = ["journalctl", "-k", "-q", "--no-pager", "-o", "short-iso"]
    ways = [base, ["sudo", "-n"] + base]
    if not os.environ.get("SUDO_UID"):
        ways.insert(1, ["sg", "systemd-journal", "-c", " ".join(base)])   # a member of the group since the last login
    for w in ways:
        test = w[:-1] + [w[-1] + " -n 1"] if w[0] == "sg" else w + ["-n", "1"]
        try:
            r = subprocess.run(test, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return w[:-1] + [w[-1] + " " + " ".join(extra)] if w[0] == "sg" else w + extra
    return None


def text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def processes():
    """[(pid, parent, name, GiB, arguments)]"""
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            s = text("/proc/%s/stat" % d)
            m = re.match(r"\d+ \((.*)\) \S (\d+) ", s, re.S)
            if m:
                rss = int(s[m.end():].split()[19]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
                out.append((int(d), int(m[2]), m[1], rss, text("/proc/%s/cmdline" % d).split("\0")))
    return out


def source(args):
    """What a compiler works on: a source file if it names one, else the last intermediate file or object"""
    for kind in (r"[^/]\.(cu|cpp|cc|c)$", r"[^/]\.(ptx|ii|cubin|o|s|gpu)$"):
        for a in reversed(args):
            if not a.startswith("-") and re.search(kind, a):
                return os.path.basename(a)
    return "?"


class Watch:
    def __init__(self, logs, parent):
        self.logs, self.parent, self.lock, self.stopped = logs, parent, threading.Lock(), False
        self.out = open(os.path.join(logs, "watch.log"), "a")
        self.temps = [p for h in glob.glob("/sys/class/hwmon/hwmon*") if text(h + "/name").strip() == "coretemp"
                      for p in glob.glob(h + "/temp*_input")]
        self.card = "not asked yet"

    def write(self, line, f=None):
        f = f or self.out
        with self.lock:
            f.write(time.strftime("%H:%M:%S  ") + line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def step(self):
        s = text(os.path.join(self.logs, ".step")).split()
        return (s[0], int(s[1])) if len(s) == 2 else ("-", 0)

    def stop(self, why):
        if self.stopped:
            return
        self.stopped = True
        name, pid = self.step()
        self.write("STOP  in step %s: %s" % (name, why))
        for n in ("stop-now", "summary.txt"):
            with open(os.path.join(self.logs, n), "a") as f:
                self.write("STOPPED in step %s: %s" % (name, why), f)
        if not pid:
            return
        below = {pid}                                  # the step and everything it started
        table = processes()
        for _ in range(12):
            below |= {p[0] for p in table if p[1] in below}
        births = {p: text("/proc/%d/stat" % p).rsplit(")", 1)[-1].split()[19:20] for p in below}
        self.kill([pid], signal.SIGTERM)
        for _ in range(30):                            # compare.py ends its servers itself
            time.sleep(1)
            if self.step()[1] != pid:
                break
        self.kill([p for p in below if births[p] and births[p] == text("/proc/%d/stat" % p).rsplit(")", 1)[-1].split()[19:20]], signal.SIGKILL)

    @staticmethod
    def kill(pids, sig):
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass

    def kernel(self):
        cmd = journal(["-f", "-n", "0"])
        if not cmd:
            self.write("NOTE  the kernel's messages may not be read here: sudo usermod -aG systemd-journal %s" % "$USER")
            print("NOTE: the kernel's messages are not recorded. Allow it once with: sudo usermod -aG systemd-journal $USER", flush=True)
            return
        self.write("the kernel's messages: kernel.log")
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
        self.reader = p
        with open(os.path.join(self.logs, "kernel.log"), "a") as f:
            for line in p.stdout:
                self.write(line.rstrip(), f)
                if CRASH.search(line):
                    self.write("CRASH " + line.strip())
                if "NVRM" not in line and FATAL.search(line):
                    threading.Thread(target=self.stop, args=("the kernel reports: " + line.strip()[:300],)).start()

    def ask_card(self):
        while True:
            if self.step()[0] != "compare":            # compare.py writes the card's state itself (health.log)
                try:
                    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw,power.limit", "--format=csv,noheader"],
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
                    self.card = r.stdout.strip() or "no answer"
                except (OSError, subprocess.TimeoutExpired):
                    self.card = "nvidia-smi does not answer"
                self.write("      card: " + self.card)
            time.sleep(10)

    def sample(self):
        info = {k: int(v) / 2 ** 20 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text("/proc/meminfo"), re.M)}
        free = info.get("MemAvailable", 0)
        m = re.search(r"full avg10=([\d.]+)", text("/proc/pressure/memory"))
        stall = float(m[1]) if m else 0.0
        temps = [int(t) // 1000 for t in (text(p).strip() for p in self.temps) if t.isdigit()]
        name, pid = self.step()
        line = "%-20s RAM free %6.1f GiB, swap used %4.1f, stalled %3.0f %%, load %s, CPU %s C" % (
            name, free, info.get("SwapTotal", 0) - info.get("SwapFree", 0), stall, text("/proc/loadavg").split(" ")[0], max(temps, default="?"))
        if name != "compare" or free < 20:             # the measurement is not disturbed without need
            table = processes()
            work = ["%s %s %.1f" % (p[2], source(p[4]), p[3]) for p in table if p[2] in COMPILERS]
            if work:
                line += "\n            compiling (GiB): " + "; ".join(sorted(work))
            line += "\n            largest (GiB): " + "; ".join("%s %.1f" % (p[2], p[3]) for p in sorted(table, key=lambda p: -p[3])[:4])
        self.write(line)
        if pid:
            try:
                fd = os.open(os.path.join(self.logs, name + ".log"), os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
            except OSError:
                pass
        return free, stall

    def run(self):
        self.reader = None
        threading.Thread(target=self.kernel, daemon=True).start()
        threading.Thread(target=self.ask_card, daemon=True).start()
        bad = 0
        while os.path.exists("/proc/%d" % self.parent) and not os.path.exists(os.path.join(self.logs, ".watch-end")):
            free, stall = self.sample()
            bad = bad + 1 if free < LEAST or stall > STALL else 0
            if bad == TIMES:
                self.stop("the RAM ran out: %.1f GiB free, stalled %.0f %% of the time" % (free, stall))
            time.sleep(EVERY)
        self.write("end")
        if self.reader:
            self.reader.terminate()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--kernel-log":
        c = journal(["-b", str(int(sys.argv[2])), "-n", str(int(sys.argv[3])) if len(sys.argv) > 3 else "2000"])
        sys.exit(subprocess.run(c).returncode if c else "The kernel's messages may not be read here: sudo usermod -aG systemd-journal $USER")
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C is for the check; this ends with it
    Watch(sys.argv[1], int(sys.argv[2])).run()
