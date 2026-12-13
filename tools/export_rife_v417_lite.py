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
    if tag == 0x01306B47:
        w = [f16_to_f32(x) for x in struct.unpack(f"<{cnt}H", bf.read(cnt * 2))]
    elif tag == 0x00000000:
        w = list(struct.unpack(f"<{cnt}f", bf.read(cnt * 4)))
    else:
        raise RuntimeError(f"Bad NCNN conv tag 0x{tag:08x} at offset {bf.tell()-4}")
    b = list(struct.unpack(f"<{no}f", bf.read(no * 4))) if has_b else [0.0] * no
    return tag, w, b

def oihw_to_ohwi(w, co, ci_s, ci_d, k, beta=None, ch_map=None):
    out, off, kk = bytearray(co * k * k * ci_d * 2), 0, k * k
    for oc in range(co):
        ob, sc = oc * ci_s * kk, (beta[oc] if beta else 1.0)
        for ky in range(k):
            for kx in range(k):
                ko = ky * k + kx
                for ic in range(ci_d):
                    src_ic = ch_map.get(ic, -1) if ch_map is not None else (ic if ic < ci_s else -1)
                    v = (w[ob + src_ic * kk + ko] * sc) if (0 <= src_ic < ci_s) else 0.0
                    struct.pack_into("<H", out, off, f32_to_f16(v))
                    off += 2
    return bytes(out)

def block_diag_ohwi(wA, wB, co_half, ci_half, ci_d, inA_off, inB_off, k=3):
    co, kk = co_half * 2, k * k
    out, off = bytearray(co * kk * ci_d * 2), 0
    for oc in range(co):
        isB = (oc >= co_half)
        w, ob = (wB, (oc - co_half) * ci_half * kk) if isB else (wA, oc * ci_half * kk)
        i_off = inB_off if isB else inA_off
        for ky in range(k):
            for kx in range(k):
                ko = ky * k + kx
                for ic in range(ci_d):
                    si = ic - i_off
                    v = w[ob + si * kk + ko] if (0 <= si < ci_half) else 0.0
                    struct.pack_into("<H", out, off, f32_to_f16(v))
                    off += 2
    return bytes(out)

def fold_head_deconv2x_dual(wdA, bdA, wdB, bdB, ci_half=16):
    # Dual-frame Deconv(16->4, k=4, s=2, p=1) -> Conv2D(32->32, k=3, s=1) + D2S(blk=2 -> 8ch)
    m_idx = [(3, 1, -1), (-1, 2, 0)]
    ci = ci_half * 2
    wo, bo = bytearray(32 * 9 * ci * 2), bytearray(32 * 2)
    for r in range(2):
        for c in range(2):
            for ch in range(8):
                isB = (ch >= 4)
                cd = ch - 4 if isB else ch
                wd, bd, i_off = (wdB, bdB, ci_half) if isB else (wdA, bdA, 0)
                oc = (r * 2 + c) * 8 + ch
                struct.pack_into("<H", bo, oc * 2, f32_to_f16(bd[cd]))
                cb = cd * ci_half * 16
                for oy in range(3):
                    ky = m_idx[r][oy]
                    if ky < 0: continue
                    for ox in range(3):
                        kx = m_idx[c][ox]
                        if kx < 0: continue
                        ko, db = ky * 4 + kx, ((oc * 3 + oy) * 3 + ox) * ci * 2
                        for ic in range(ci_half):
                            struct.pack_into("<H", wo, db + (i_off + ic) * 2, f32_to_f16(wd[cb + ic * 16 + ko]))
    return bytes(wo), bytes(bo)

def fold_flow_head(wd, bd, ci=128):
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
ap.add_argument("--param", default="models/rife_src/rife-v4.17_lite/flownet.param")
ap.add_argument("--bin", default="models/rife_src/rife-v4.17_lite/flownet.bin")
ap.add_argument("--out", default="models/ifnet_lite_480x270.fgbin")
ap.add_argument("--in-w", type=int, default=256)
ap.add_argument("--in-h", type=int, default=144)
a = ap.parse_args()

mem_data, convs = {}, {}
wanted = {"Conv_17","Conv_19","Conv_21","ConvTranspose_23","Conv_29","Conv_31","Conv_33","ConvTranspose_35",
          "Conv_49","Conv_51","Conv_53","Conv_57","Conv_61","Conv_65","Conv_69","Conv_73","Conv_77","Conv_81","ConvTranspose_85"}

with open(a.param) as pf, open(a.bin, "rb") as bf:
    for line in [l.strip() for l in pf if l.strip()][2:]:
        p = line.split()
        op, nm = p[0], p[1]
        kv = dict(t.split("=", 1) for t in p[4:] if "=" in t)
        if op == "MemoryData":
            cnt = int(kv.get("0","1")) * int(kv.get("1","1")) * int(kv.get("2","1"))
            mem_data[nm] = list(struct.unpack(f"<{cnt}f", bf.read(cnt * 4)))
        elif op in ("Convolution", "Deconvolution"):
            tag, w, b = read_conv(bf, int(kv["6"]), int(kv.get("5","0")) == 1, int(kv["0"]))
            if nm in wanted:
                convs[nm] = (w, b, tag)
                if len(convs) == len(wanted): break

assert len(convs) == len(wanted), f"Missing convs: {wanted - set(convs)}"
W, H = a.in_w, a.in_h
W2, H2, W4, H4 = W // 2, H // 2, W // 4, H // 4
ops, lrelu = [], lambda c: struct.pack("<H", f32_to_f16(0.2)) * c
def add(ot, i0, i1, ow, oh, oc, p0=0, p1=0, p2=0, p3=0, wb=b"", bb=b""):
    ops.append((ot, i0, i1, ow, oh, oc, p0, p1, p2, p3, len(wb)//2, len(bb)//2, wb, bb))
    return len(ops)

# Fused dual-frame Head: [R0,G0,B0,R1,G1,B1,t,0] -> [f0(4), f1(4)]
t = add(1, 0, 0, W2, H2, 32, 3, 2, 1, 0,
        block_diag_ohwi(convs["Conv_17"][0], convs["Conv_29"][0], 16, 3, 8, 0, 3),
        pack16(convs["Conv_17"][1] + convs["Conv_29"][1]))
t = add(2, t, 0, W2, H2, 32, wb=lrelu(32))
t = add(1, t, 0, W2, H2, 32, 3, 1, 1, 0,
        block_diag_ohwi(convs["Conv_19"][0], convs["Conv_31"][0], 16, 16, 32, 0, 16),
        pack16(convs["Conv_19"][1] + convs["Conv_31"][1]))
t = add(2, t, 0, W2, H2, 32, wb=lrelu(32))
t = add(1, t, 0, W2, H2, 32, 3, 1, 1, 0,
        block_diag_ohwi(convs["Conv_21"][0], convs["Conv_33"][0], 16, 16, 32, 0, 16),
        pack16(convs["Conv_21"][1] + convs["Conv_33"][1]))
t = add(2, t, 0, W2, H2, 32, wb=lrelu(32))
wh, bh = fold_head_deconv2x_dual(convs["ConvTranspose_23"][0], convs["ConvTranspose_23"][1],
                                 convs["ConvTranspose_35"][0], convs["ConvTranspose_35"][1], 16)
t = add(4, add(1, t, 0, W2, H2, 32, 3, 1, 1, 0, wh, bh), 0, W, H, 8, p0=2)

# Concat input(8) + Head features(8) -> 16ch, then Conv_49 with exact channel permutation
t = add(5, 0, t, W, H, 16, p0=3)
ch_map_49 = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:14, 8:6, 9:7, 10:8, 11:9, 12:10, 13:11, 14:12, 15:13}
w49, b49, tag0 = convs["Conv_49"]
t = add(1, t, 0, W2, H2, 64, 3, 2, 1, 0, oihw_to_ohwi(w49, 64, 15, 16, 3, ch_map=ch_map_49), pack16(b49))
t = add(2, t, 0, W2, H2, 64, wb=lrelu(64))
w51, b51, _ = convs["Conv_51"]
t = add(1, t, 0, W4, H4, 128, 3, 2, 1, 0, oihw_to_ohwi(w51, 128, 64, 64, 3), pack16(b51))
t = add(2, t, 0, W4, H4, 128, wb=lrelu(128))

# 8 beta-folded 128-ch residual blocks
res_names = ["Conv_53","Conv_57","Conv_61","Conv_65","Conv_69","Conv_73","Conv_77","Conv_81"]
for idx, rnm in enumerate(res_names):
    wi, bi, _ = convs[rnm]
    beta = mem_data[f"block0.convblock.{idx}.beta"]
    sk = t
    c = add(1, sk, 0, W4, H4, 128, 3, 1, 1, 0,
            oihw_to_ohwi(wi, 128, 128, 128, 3, beta=beta),
            pack16([bi[k] * beta[k] for k in range(128)]))
    t = add(2, add(3, c, sk, W4, H4, 128), 0, W4, H4, 128, wb=lrelu(128))

# Folded ConvTranspose_85 + DepthToSpace_86 -> [W, H, 8]
wd, bd, _ = convs["ConvTranspose_85"]
wf, bf = fold_flow_head(wd, bd, 128)
t = add(4, add(1, t, 0, W4, H4, 128, 3, 1, 1, 0, wf, bf), 0, W, H, 8, p0=4)

with open(a.out, "wb") as f:
    f.write(struct.pack("<4s9I", b"FGM2", 2, W, H, 8, W, H, 8, len(ops), 0))
    for op in ops: f.write(struct.pack("<12I", *op[:12]) + op[12] + op[13])
print(f"Exported RIFE v4.17_lite FGM2 (tag=0x{tag0:08x}): {os.path.getsize(a.out)/1e6:.2f} MB, {len(ops)} ops, {W}x{H}x8")
