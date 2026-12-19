"""Open every USB104 serial port, program the bitstream over JTAG, print what arrives."""
import glob, subprocess, sys, time, serial
ports = [p for p in sorted(glob.glob("/dev/cu.usbserial-21*")) if not p.endswith("E0")]
ss = {}
for p in ports:
    try:
        ss[p] = serial.Serial(p, int(sys.argv[3]) if len(sys.argv) > 3 else 115200, timeout=0)
    except Exception as e:
        print("cannot open", p, e)
r = subprocess.run(["openFPGALoader", "-c", "digilent", "--fpga-part", "xc7a100tcsg324", sys.argv[1]], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
buf = {p: b"" for p in ss}; t0 = time.time()
while time.time() - t0 < float(sys.argv[2]) and not any(b"\x04" in b for b in buf.values()):
    for p, s in ss.items():
        buf[p] += s.read(256)
    time.sleep(0.01)
for p in ss:
    print("%s: %d bytes %r" % (p, len(buf[p]), buf[p][:400]))
