#!/usr/bin/env python3
import argparse, os, struct

def f16_to_f32(h):
    s, e, m = (h >> 15) & 1, (h >> 10) & 31, h & 1023
    v = (m / 1024.0) * (2.0 ** -14) if e == 0 else (65504.0 if e == 31 else (1.0 + m / 1024.0) * (2.0 ** (e - 15)))
    return -v if s else v

def f32_to_f16(v):
    v = max(-65504.0, min(65504.0, float(v)))
    b = struct.unpack(">I", struct.pack(">f", v))[0]
    s, e, f = (b >> 16) & 0x8000, ((b >> 23) & 0xFF) - 112, b & 0x7FFFFF
    if e <= 0: return s if e < -10 else s | ((f | 0x800000) >> (14 - e))
    return s | 0x7C00 if e >= 31 else s | (e << 10) | (f >> 13)

def pack16(vals): return b"".join(struct.pack("<H", f32_to_f16(v)) for v in vals)

def read_conv(bf, cnt, has_b, no):
    tag = struct.unpack("<I", bf.read(4))[0]
    w = [f16_to_f32(x) for x in struct.unpack(f"<{cnt}H", bf.read(cnt * 2))] if tag == 0x01306B47 else list(struct.unpack(f"<{cnt}f", bf.read(cnt * 4)))
    b = list(struct.unpack(f"<{no}f", bf.read(no * 4))) if has_b else [0.0] * no
    return tag, w, b

def oihw_to_ohwi(w, co, ci_s, ci_d, k):
    out, off, kk = bytearray(co * k * k * ci_d * 2), 0, k * k
    for oc in range(co):
        ob = oc * ci_s * kk
        for ky in range(k):
            for kx in range(k):
                ko = ky * k + kx
                for ic in range(ci_d):
                    struct.pack_into("<H", out, off, f32_to_f16(w[ob + ic * kk + ko] if ic < ci_s else 0.0))
                    off += 2
    return bytes(out)

def fold_head(wd, bd, ci=192):
    scales = [2.0, 2.0, -2.0, -2.0, -1.0, 0.0, 0.0, 0.0]
    m_idx = [(3, 1, -1), (-1, 2, 0)]
    wo, bo = bytearray(128 * 9 * ci * 2), bytearray(128 * 2)
    for r in range(2):
        for pr in range(2):
            R = r * 2 + pr
            for c in range(2):
                for pc in range(2):
                    C = c * 2 + pc
                    for ch in range(6):
                        sc = scales[ch]
                        if sc == 0.0: continue
                        oc, cd = (R * 4 + C) * 8 + ch, ch * 4 + pr * 2 + pc
                        struct.pack_into("<H", bo, oc * 2, f32_to_f16(bd[cd] * sc))
                        cb = cd * ci * 16
                        for oy in range(3):
                            ky = m_idx[r][oy]
                            if ky < 0: continue
                            for ox in range(3):
                                kx = m_idx[c][ox]
                                if kx < 0: continue
                                ko, db = ky * 4 + kx, ((oc * 3 + oy) * 3 + ox) * ci * 2
                                for ic in range(ci):
                                    struct.pack_into("<H", wo, db + ic * 2, f32_to_f16(wd[cb + ic * 16 + ko] * sc))
    return bytes(wo), bytes(bo)

ap = argparse.ArgumentParser()
ap.add_argument("--param", default="models/rife_src/flownet.param")
ap.add_argument("--bin", default="models/rife_src/flownet.bin")
ap.add_argument("--out", default="models/ifnet_lite_480x270.fgbin")
ap.add_argument("--in-w", type=int, default=256)
ap.add_argument("--in-h", type=int, default=144)
a = ap.parse_args()

wanted = ["convrelu_0", "convrelu_1"] + [f"conv_{i}" for i in range(22, 30)] + ["deconv_60"]
ex = {}
with open(a.param) as pf, open(a.bin, "rb") as bf:
    for line in [l.strip() for l in pf if l.strip()][2:]:
        p = line.split()
        if p[0] not in ("Convolution", "Deconvolution"): continue
        kv = dict(t.split("=", 1) for t in p[4:] if "=" in t)
        tag, w, b = read_conv(bf, int(kv["6"]), int(kv.get("5", "0")) == 1, int(kv["0"]))
        if p[1] in wanted:
            ex[p[1]] = (w, b, tag)
            if len(ex) == len(wanted): break

W, H = a.in_w, a.in_h
W2, H2, W4, H4 = W // 2, H // 2, W // 4, H // 4
ops, lrelu = [], lambda c: struct.pack("<H", f32_to_f16(0.2)) * c
def add(ot, i0, i1, ow, oh, oc, p0=0, p1=0, p2=0, p3=0, wb=b"", bb=b""):
    ops.append((ot, i0, i1, ow, oh, oc, p0, p1, p2, p3, len(wb)//2, len(bb)//2, wb, bb))
    return len(ops)

w0, b0, tag0 = ex["convrelu_0"]
t = add(1, 0, 0, W2, H2, 96, 3, 2, 1, 0, oihw_to_ohwi(w0, 96, 7, 8, 3), pack16(b0))
t = add(2, t, 0, W2, H2, 96, wb=lrelu(96))
w1, b1, _ = ex["convrelu_1"]
t = add(1, t, 0, W4, H4, 192, 3, 2, 1, 0, oihw_to_ohwi(w1, 192, 96, 96, 3), pack16(b1))
t = add(2, t, 0, W4, H4, 192, wb=lrelu(192))
for i in range(22, 30):
    wi, bi, _ = ex[f"conv_{i}"]
    sk = t
    c = add(1, sk, 0, W4, H4, 192, 3, 1, 1, 0, oihw_to_ohwi(wi, 192, 192, 192, 3), pack16(bi))
    t = add(2, add(3, c, sk, W4, H4, 192), 0, W4, H4, 192, wb=lrelu(192))
wd, bd, _ = ex["deconv_60"]
wf, bf = fold_head(wd, bd, 192)
t = add(4, add(1, t, 0, W4, H4, 128, 3, 1, 1, 0, wf, bf), 0, W, H, 8, p0=4)

with open(a.out, "wb") as f:
    f.write(struct.pack("<4s9I", b"FGM2", 2, W, H, 8, W, H, 8, len(ops), 0))
    for op in ops: f.write(struct.pack("<12I", *op[:12]) + op[12] + op[13])
print(f"Exported FGM2 RIFE v4.6 (tag=0x{tag0:08x}): {os.path.getsize(a.out)/1e6:.2f} MB, {len(ops)} ops, {W}x{H}x8")
