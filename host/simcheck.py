"""RTL (Verilator, real firmware) vs host golden model: outputs must be byte-identical."""
import os, re, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cmds = sys.argv[1] if len(sys.argv) > 1 else "/seed 42\n/len 24\nOnce upon a time\n/temp 0\nOnce upon a time\n/go\n"
sim = subprocess.run([os.path.join(ROOT, "build/vl/Vsoc"), cmds], cwd=ROOT, capture_output=True, check=True)
gold = subprocess.run([os.path.join(ROOT, "build/golden")], input=cmds.encode(), cwd=ROOT, capture_output=True, check=True).stdout.replace(b"\x04", b"")
strip = lambda b: re.sub(rb"cyc=0x[0-9a-f]+", b"cyc=X", b)
print(sim.stdout.decode("utf8", "replace")); print(sim.stderr.decode().strip())
for m in re.finditer(rb"tok=(\d+) prompt=(\d+) cyc=0x([0-9a-f]+)", sim.stdout):
    t, c = int(m.group(1)), int(m.group(3), 16)
    print("  %d tokens, %d cycles -> %.0f cycles/token -> %.1f tok/s @ 50 MHz" % (t, c, c / t, 50e6 * t / c))
ok = strip(sim.stdout) == strip(gold)
print("RTL vs golden:", "IDENTICAL" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
