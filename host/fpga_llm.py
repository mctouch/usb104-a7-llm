#!/usr/bin/env python3
"""Talk to the LLM running on the USB104 A7 (PicoRV32 + MAC IP, stories260K).

  fpga_llm.py                         interactive: type a story opening, Enter = generate
  fpga_llm.py -p "Once upon a time"   one-shot
  fpga_llm.py --verify                self-test + fixed-seed generations, compared byte-for-byte
                                      against the host golden model (build/golden)
Options: --temp 0.8  --minp 0.05  --seed N  --len N  --port /dev/cu.usbserial-...
"""
import argparse, glob, math, os, re, subprocess, sys, time
import serial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLK_HZ = 50e6
EOT = b"\x04"


def find_port():
    c = sorted(glob.glob("/dev/cu.usbserial-210398*1"))  # FT2232 channel B = USB-UART
    if not c:
        sys.exit("USB104 A7 UART not found (expected /dev/cu.usbserial-210398*1)")
    return c[0]


class Board:
    def __init__(self, port):
        self.s = serial.Serial(port, 115200, timeout=0.05)

    def read_until_eot(self, timeout, echo=False):
        buf = bytearray()
        shown = 0
        t_end = time.time() + timeout
        while time.time() < t_end:
            d = self.s.read(256)
            if not d:
                continue
            i = d.find(EOT)
            chunk = d if i < 0 else d[:i]
            buf += chunk
            if echo:  # stream the story, but hold back the trailing "[tok=...]" stats line
                cut = buf.find(b"\n[tok=")
                end = cut if cut >= 0 else max(shown, len(buf) - 6)
                if end > shown:
                    sys.stdout.write(buf[shown:end].decode("utf8", "replace")); sys.stdout.flush()
                    shown = end
            if i >= 0:
                return bytes(buf)
        raise TimeoutError("no EOT from board; got %r" % bytes(buf[-200:]))

    def sync(self):
        """Abort anything in flight and wait for a clean prompt."""
        self.s.reset_input_buffer()
        for _ in range(4):
            self.s.write(b"\n")
            try:
                self.read_until_eot(3.0)
                time.sleep(0.1)
                if not self.s.in_waiting:
                    return
            except TimeoutError:
                pass
        raise TimeoutError("board not responding on UART")

    def cmd(self, line, timeout=10.0, echo=False):
        self.s.write(line.encode() + b"\n")
        out = self.read_until_eot(timeout, echo)
        return out[:-1] if out.endswith(b">") else out  # strip the next prompt char

    def setup(self, temp, minp, seed, length):
        self.cmd("/temp %d" % round(temp * 100))
        self.cmd("/ycut %d" % (round(-math.log2(minp) * 256) if minp > 0 else 100000))
        self.cmd("/len %d" % length)
        if seed is not None:
            self.cmd("/seed %d" % seed)

    def generate(self, prompt, echo=True):
        t0 = time.time()
        out = self.cmd(prompt if prompt else "/go", timeout=180, echo=echo)
        wall = time.time() - t0
        m = re.search(rb"\n\[tok=(\d+) prompt=(\d+) cyc=0x([0-9a-f]+)\]\n$", out)
        text = out[:m.start()].decode("utf8", "replace") if m else out.decode("utf8", "replace")
        st = None
        if m:
            tok, cyc = int(m.group(1)), int(m.group(3), 16)
            st = dict(tokens=tok, prompt_tokens=int(m.group(2)), cycles=cyc, fpga_s=cyc / CLK_HZ,
                      tok_s=tok / (cyc / CLK_HZ) if cyc else 0.0, wall_s=wall)
        return text, st


def golden(cmds):
    out = subprocess.run([os.path.join(ROOT, "build", "golden")], input=("\n".join(cmds) + "\n").encode(),
                         cwd=ROOT, capture_output=True, check=True).stdout
    return [seg.lstrip(b">") for seg in out.split(EOT)]


def verify(b):
    ok = True
    st = b.cmd("/test", timeout=30).decode().strip().splitlines()[0]
    g = golden(["/test"])
    gst = [l for l in g[0].decode().splitlines() if l.startswith("ST ")][0]
    print("self-test  fpga:", st)
    print("         golden:", gst)
    print("  ->", "MATCH" if st == gst else "MISMATCH")
    ok &= st == gst
    cases = [(0.0, 1, "Once upon a time"), (0.8, 7, "Once upon a time"), (0.8, 99, "The little dog"),
             (1.0, 12345, ""), (0.8, 2026, "Lily and Tim went to the")]
    tot_tok = tot_cyc = 0
    for temp, seed, prompt in cases:
        cmds = ["/temp %d" % round(temp * 100), "/ycut 1106", "/len 512", "/seed %d" % seed, prompt if prompt else "/go"]
        for c in cmds[:-1]:
            b.cmd(c)
        text, s = b.generate(prompt, echo=False)
        gtext = golden(cmds)[len(cmds)].decode("utf8", "replace")
        gtext = re.sub(r"\n\[tok=[^\]]*\]\n>?$", "", gtext)
        same = text == gtext
        ok &= same
        tot_tok += s["tokens"]; tot_cyc += s["cycles"]
        print("temp=%.1f seed=%-5d prompt=%-26r %3d tok  %6.1f tok/s  %s" % (temp, seed, prompt, s["tokens"], s["tok_s"],
              "BIT-EXACT vs golden" if same else "MISMATCH"))
        if not same:
            print("   fpga  :", text[:200].replace("\n", "\\n")); print("   golden:", gtext[:200].replace("\n", "\\n"))
    print("total %d tokens, %.1f tok/s average (hardware cycle counter @ %d MHz)" % (tot_tok, tot_tok / (tot_cyc / CLK_HZ), CLK_HZ / 1e6))
    print("VERIFY", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--prompt"); ap.add_argument("--port"); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--temp", type=float, default=0.8); ap.add_argument("--minp", type=float, default=0.05)
    ap.add_argument("--seed", type=int); ap.add_argument("--len", type=int, default=512)
    a = ap.parse_args()
    b = Board(a.port or find_port())
    b.sync()
    if a.verify:
        sys.exit(0 if verify(b) else 1)
    b.setup(a.temp, a.minp, a.seed if a.seed is not None else int(time.time() * 1000) & 0x7fffffff, a.len)

    def run(prompt):
        text, st = b.generate(prompt)
        if st:
            print("\n[%d tokens, %.1f tok/s on the FPGA, %.2f s]" % (st["tokens"], st["tok_s"], st["fpga_s"]))

    if a.prompt is not None:
        run(a.prompt)
        return
    print("USB104 A7 LLM - type the start of a story (empty line = let it choose, Ctrl-D to quit)")
    while True:
        try:
            p = input("\n> ")
        except EOFError:
            break
        run(p)


if __name__ == "__main__":
    main()
