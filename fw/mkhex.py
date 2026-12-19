"""firmware.bin -> four byte-lane $readmemh images (one 8-bit RAM per lane, so the
FPGA build needs no byte-write-enable BRAM primitives)."""
import sys
data = open(sys.argv[1], "rb").read()
words = int(sys.argv[3])
assert len(data) <= words * 4, "firmware larger than RAM"
data += b"\0" * (words * 4 - len(data))
for lane in range(4):
    with open("%s%d.hex" % (sys.argv[2], lane), "w") as f:
        f.write("\n".join("%02x" % data[4 * i + lane] for i in range(words)) + "\n")
print("firmware %d bytes of %d" % (len(sys.argv) and len(open(sys.argv[1], 'rb').read()), words * 4))
