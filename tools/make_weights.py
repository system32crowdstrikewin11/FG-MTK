#!/usr/bin/env python3
import argparse
import math
import os
import random
import struct


def float32_to_fp16_bits(val: float) -> int:
    packed = struct.pack(">f", float(val))
    bits = struct.unpack(">I", packed)[0]
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xFF) - 127 + 15
    frac = bits & 0x007FFFFF
    if exp <= 0:
        if exp < -10:
            return sign
        mant = (frac | 0x00800000) >> (1 - exp + 13)
        return sign | mant
    if exp >= 31:
        return sign | 0x7C00
    return sign | (exp << 10) | (frac >> 13)


def pack_fp16_list(vals) -> bytes:
    return b"".join(struct.pack("<H", float32_to_fp16_bits(v)) for v in vals)


def make_layer(c_out: int, c_in: int, k: int, stride: int, fuse: int, pad: int, idx: int, total: int, seed: int):
    rng = random.Random(seed + idx * 97)
    is_final = (idx == total - 1)
    weights = [0.0] * (c_out * c_in * k * k)
    biases = [0.0] * c_out
    gauss_3x3 = [
        [0.0625, 0.125, 0.0625],
        [0.1250, 0.250, 0.1250],
        [0.0625, 0.125, 0.0625],
    ]
    if not is_final:
        scale = 0.18 / math.sqrt(max(1, c_in * k * k))
        for oc in range(c_out):
            for ic in range(c_in):
                for ky in range(k):
                    for kx in range(k):
                        pos = (((oc * c_in + ic) * k + ky) * k + kx)
                        v = rng.gauss(0.0, scale)
                        if k == 3 and kx < 3 and ky < 3 and oc % 3 == 0:
                            v += 0.25 * gauss_3x3[ky][kx] / max(1, c_in)
                        weights[pos] = max(-1.5, min(1.5, v))
            biases[oc] = rng.uniform(-0.02, 0.02)
    else:
        w_scale = 0.08 / math.sqrt(max(1, c_in * k * k))
        for oc in range(c_out):
            for ic in range(c_in):
                for ky in range(k):
                    for kx in range(k):
                        pos = (((oc * c_in + ic) * k + ky) * k + kx)
                        v = rng.gauss(0.0, w_scale)
                        if oc < 4 and k == 3 and kx < 3 and ky < 3:
                            v += 0.12 * gauss_3x3[ky][kx] / max(1, c_in)
                        weights[pos] = max(-0.5, min(0.5, v))

    # FgLayerDesc order: [cOut, cIn, k, stride, fuse, pad]
    desc_bytes = struct.pack("<6I", c_out, c_in, k, stride, fuse, pad)
    return desc_bytes + pack_fp16_list(weights) + pack_fp16_list(biases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/ifnet_lite_480x270.fgbin")
    ap.add_argument("--in-w", type=int, default=480)
    ap.add_argument("--in-h", type=int, default=270)
    ap.add_argument("--in-c", type=int, default=8)
    ap.add_argument("--out-c", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Tuple order: (c_out, c_in, k, stride, fuse, pad)
    arch = [
        (32, args.in_c, 3, 2, 1, 1),
        (48, 32,        3, 1, 1, 1),
        (48, 48,        3, 1, 1, 1),
        (32, 48,        3, 1, 1, 1),
        (24, 32,        3, 1, 1, 1),
        (args.out_c, 24, 3, 1, 0, 1),
    ]
    blob = bytearray()
    for idx, (co, ci, k, st, fu, pd) in enumerate(arch):
        blob.extend(make_layer(co, ci, k, st, fu, pd, idx, len(arch), args.seed))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # FgBinHeader (32 bytes): magic[4]="FGM1", version=1, inW, inH, inC, outC, numLayers, reserved=0
    header = struct.pack("<4s7I", b"FGM1", 1, args.in_w, args.in_h, args.in_c, args.out_c, len(arch), 0)
    with open(args.out, "wb") as f:
        f.write(header)
        f.write(blob)
    print(f"Wrote {args.out} ({len(header) + len(blob)} bytes, {len(arch)} FGM1 layers)")


if __name__ == "__main__":
    main()
