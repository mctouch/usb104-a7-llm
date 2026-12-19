import glob, subprocess, sys, time, serial
port = sorted(glob.glob("/dev/cu.usbserial-210398*1"))[0]
s = serial.Serial(port, 115200, timeout=0)
r = subprocess.run(["openFPGALoader", "-c", "digilent", "--fpga-part", "xc7a100tcsg324", sys.argv[1]], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1])
time.sleep(0.3); s.reset_input_buffer()
s.write(b"U" * 64); s.flush()
buf = b""; t0 = time.time()
while time.time() - t0 < 3: buf += s.read(256); time.sleep(0.01)
print(port, repr(buf))
