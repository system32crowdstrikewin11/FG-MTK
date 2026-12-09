#!/usr/bin/env python3
import argparse, math, os, random, struct

def float_to_fp16_bits(val: float) -> int:
    return struct.unpack('<H', struct.pack('<e', max(-65504.0, min(65504.0, val))))[0]

def export_fgbin(out_path: str, in_w: int = 480, in_h: int = 270, seed: int = 42):
    rng = random.Random(seed)
    # 6-layer IFNet-lite topology:
    # [1, 270, 480, 8] -> [1, 135, 240, 24] -> [1, 68, 120, 48] -> 48 -> 48 -> 24 -> [1, 68, 120, 8]
    arch = [
        (24, 8,  3, 2, 1, 1),
        (48, 24, 3, 2, 1, 1),
        (48, 48, 3, 1, 1, 1),
        (48, 48, 3, 1, 1, 1),
        (24, 48, 3, 1, 1, 1),
        (8,  24, 3, 1, 0, 1),
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(struct.pack('<4sIIIIIII', b'FGM1', 1, in_w, in_h, 8, 8, len(arch), 0))

        for l_idx, (c_out, c_in, k, stride, fuse, pad) in enumerate(arch):
            f.write(struct.pack('<IIIIII', c_out, c_in, k, stride, fuse, pad))
            fan_in = c_in * k * k
            std = math.sqrt(2.0 / fan_in) if fuse == 1 else 0.02

            # Filter layout: [cOut, k, k, cIn]
            weights = [0.0] * (c_out * k * k * c_in)
            biases = [0.0] * c_out

            if l_idx == 0:
                # Seed spatio-temporal Sobel + frame-difference detectors on T0 (ch 0..2) & T1 (ch 4..6)
                gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
                gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
                for co in range(c_out):
                    for ky in range(k):
                        for kx in range(k):
                            for ci in range(c_in):
                                idx = ((co * k + ky) * k + kx) * c_in + ci
                                if co < 6 and ci in (0, 1, 2, 4, 5, 6):
                                    sign = -1.0 if ci < 4 else 1.0
                                    kern = gx[ky][kx] if (co % 2 == 0) else gy[ky][kx]
                                    weights[idx] = sign * kern * 0.15
                                else:
                                    weights[idx] = rng.gauss(0.0, std * 0.5)
            elif l_idx == len(arch) - 1:
                # Zero-drift output head (zero flow, mask=0.5) until real RIFE weights are exported
                pass
            else:
                for i in range(len(weights)):
                    weights[i] = rng.gauss(0.0, std)

            f.write(struct.pack(f'<{len(weights)}H', *(float_to_fp16_bits(w) for w in weights)))
            f.write(struct.pack(f'<{c_out}H', *(float_to_fp16_bits(b) for b in biases)))

    print(f"Wrote {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB, {len(arch)} FP16 Conv2D layers)")

def gen_test_ppm(path: str, w: int, h: int, box_x: int, box_y: int):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = f"P6\n{w} {h}\n255\n".encode('ascii')
    buf = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            off = (y * w + x) * 3
            if box_x <= x < box_x + 180 and box_y <= y < box_y + 180:
                buf[off] = 240; buf[off + 1] = 80; buf[off + 2] = 40
            else:
                buf[off] = (x * 255) // w
                buf[off + 1] = (y * 255) // h
                buf[off + 2] = 90
    with open(path, 'wb') as f:
        f.write(header)
        f.write(buf)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/ifnet_lite_480x270.fgbin')
    ap.add_argument('--gen-frames', default='')
    args = ap.parse_args()
    export_fgbin(args.out)
    if args.gen_frames:
        gen_test_ppm(os.path.join(args.gen_frames, 'f0.ppm'), 1920, 1080, 400, 350)
        gen_test_ppm(os.path.join(args.gen_frames, 'f1.ppm'), 1920, 1080, 460, 365)
        print(f"Generated synthetic test pair f0.ppm & f1.ppm in {args.gen_frames}")
