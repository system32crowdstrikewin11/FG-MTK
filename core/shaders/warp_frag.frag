#version 450
precision mediump float;

layout(location = 0) in highp vec2 vUv;
layout(location = 0) out mediump vec4 outColor;

layout(push_constant) uniform Params {
    uint inW;
    uint inH;
    uint outW;
    uint outH;
    uint flowW;
    uint flowH;
    highp float sharpness; // 0.0..1.0
    uint flags;            // bit 0: T1 passthrough, bit 1: split wipe, bit 2: NPU RIFE, bits 3..4: upscaler (0=Off, 1=SGSR1, 2=FSR1), bit 6: out sRGB
    highp float interpT;   // 0.5 for 2x; 0.3333 & 0.6667 for 3x
} pc;

layout(binding = 0) uniform mediump sampler2D tex0;
layout(binding = 1) uniform mediump sampler2D tex1;
layout(binding = 2) uniform mediump sampler2D flowMvTex;
layout(binding = 3) uniform mediump sampler2D flowMaskTex;

float luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 srgbToLinear(vec3 c) {
    vec3 lo = c * 0.07739938;
    vec3 hi = pow(max((c + vec3(0.055)) * 0.9478673, vec3(0.0)), vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), c));
}

vec3 sampleSrc(highp vec2 uv, vec2 off0, vec2 off1, float mask, float t, bool passthrough) {
    if (passthrough) {
        return texture(tex1, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
    }

    // Scale RIFE half-step offsets (off0: 0.5->0, -off1: 0.5->1) cleanly to arbitrary t in (0, 1)
    highp float s0 = 2.0 * t;
    highp float s1 = 2.0 * (1.0 - t);
    highp vec2 o0 = off0;
    highp vec2 o1 = off1;
    highp vec2 u0 = clamp(uv + o0 * s0, vec2(0.0), vec2(1.0));
    highp vec2 u1 = clamp(uv - o1 * s1, vec2(0.0), vec2(1.0));
    vec3 c0 = texture(tex0, u0).rgb;
    vec3 c1 = texture(tex1, u1).rgb;

    // Logit-shifted occlusion blend (exact identity at t=0.5, preserves disocclusion mask at t=1/3, 2/3)
    float w0 = (1.0 - t) * (1.0 - mask);
    float w1 = t * mask;
    float blendT = w1 / max(w0 + w1, 1e-3);
    vec3 warped = mix(c0, c1, blendT);

    bool isNpuRife = (pc.flags & 4u) != 0u;
    float warpDiff = dot(abs(c0 - c1), vec3(0.3333));

    if (isNpuRife) {
        if (warpDiff > 0.075) {
            highp vec2 uClamp = clamp(uv, vec2(0.0), vec2(1.0));
            vec3 r0 = texture(tex0, uClamp).rgb;
            vec3 r1 = texture(tex1, uClamp).rgb;
            float staticDiff = dot(abs(r0 - r1), vec3(0.3333));
            vec3 closerRaw = (t < 0.5) ? r0 : r1;
            if (staticDiff < warpDiff * 0.65 && staticDiff < 0.06) {
                // Static HUD / UI or foreground locked over moving background (zero 60fps smooth-surface break)
                float w = smoothstep(0.075, 0.18, warpDiff);
                warped = mix(warped, closerRaw, w);
            } else if (warpDiff > 0.14) {
                // Revealed disocclusion: prefer temporally closer warped sample to kill silhouette halos
                vec3 closerWarp = (t < 0.5) ? c0 : c1;
                float w = smoothstep(0.14, 0.30, warpDiff) * 0.80;
                warped = mix(warped, closerWarp, w);
            }
        }
    } else if (warpDiff > 0.065) {
        highp vec2 uClamp = clamp(uv, vec2(0.0), vec2(1.0));
        vec3 r0 = texture(tex0, uClamp).rgb;
        vec3 r1 = texture(tex1, uClamp).rgb;
        float staticDiff = dot(abs(r0 - r1), vec3(0.3333));
        if (staticDiff < warpDiff * 0.90) {
            float w = smoothstep(0.065, 0.16, warpDiff);
            warped = mix(warped, (t < 0.5) ? r0 : r1, w);
        } else {
            float w = smoothstep(0.08, 0.24, warpDiff);
            warped = mix(warped, (t < 0.5) ? c0 : c1, w * 0.78);
        }
    }
    return warped;
}

// Fast mobile 5-tap SGSR v1 edge-directed reconstruction + fused RCAS (FP16)
vec3 sgsr1Fast(highp vec2 uv, vec2 off0, vec2 off1, float mask, float t, bool passthrough) {
    highp vec2 stepUv = vec2(1.0) / vec2(float(max(pc.inW, 1u)), float(max(pc.inH, 1u)));
    vec3 c = sampleSrc(uv, off0, off1, mask, t, passthrough);
    vec3 n = sampleSrc(uv + vec2(0.0, -stepUv.y), off0, off1, mask, t, passthrough);
    vec3 s = sampleSrc(uv + vec2(0.0,  stepUv.y), off0, off1, mask, t, passthrough);
    vec3 e = sampleSrc(uv + vec2( stepUv.x, 0.0), off0, off1, mask, t, passthrough);
    vec3 w = sampleSrc(uv + vec2(-stepUv.x, 0.0), off0, off1, mask, t, passthrough);

    float lC = luma(c), lN = luma(n), lS = luma(s), lE = luma(e), lW = luma(w);
    float gH = abs(lW - lE);
    float gV = abs(lN - lS);
    float dir = clamp((gV - gH) / max(gH + gV, 1e-3), -1.0, 1.0);
    float wH = 1.0 + 0.35 * dir;
    float wV = 1.0 - 0.35 * dir;

    float mn4 = min(min(lN, lS), min(lE, lW));
    float mx4 = max(max(lN, lS), max(lE, lW));
    float hitMin = min(mn4, lC) / max(4.0 * mx4, 1e-3);
    float hitMax = (1.0 - max(mx4, lC)) / min(4.0 * mn4 - 4.0, -1e-3);
    float sharp = clamp(pc.sharpness, 0.0, 1.0);
    float k = clamp(max(-hitMin, hitMax), -0.18, 0.0) * sharp;

    vec3 neigh = (n + s) * wV + (e + w) * wH;
    float denom = max(1.0 + 2.0 * (wV + wH) * k, 0.25);
    vec3 outC = (c + neigh * k) / denom;

    vec3 minRGB = min(c, min(min(n, s), min(e, w)));
    vec3 maxRGB = max(c, max(max(n, s), max(e, w)));
    return clamp(outC, minRGB * 0.94, maxRGB * 1.06);
}

void easuSet(inout vec2 dir, inout float len, vec2 pp, bool biS, bool biT, bool biU, bool biV,
             float lA, float lB, float lC, float lD, float lE) {
    float w = 0.0;
    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
    if (biT) w =        pp.x  * (1.0 - pp.y);
    if (biU) w = (1.0 - pp.x) *        pp.y;
    if (biV) w =        pp.x  *        pp.y;

    float dc = lD - lC, cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = (lenX > 1e-3) ? (1.0 / lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
    len += (lenX * lenX) * w;

    float ec = lE - lC, ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-3) ? (1.0 / lenY) : 0.0;
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = clamp(abs(dirY) * lenY, 0.0, 1.0);
    len += (lenY * lenY) * w;
}

void easuTap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len2, float lob, float clp, vec3 c) {
    vec2 v = vec2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len2;
    float d2 = min(dot(v, v), clp);
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB = 1.5625 * (wB * wB) - 0.5625;
    float w = wB * (wA * wA);
    aC += c * w;
    aW += w;
}

vec3 fsr1EasuFused(highp vec2 uv, vec2 off0, vec2 off1, float mask, float t, bool passthrough) {
    highp vec2 inSize = vec2(float(max(pc.inW, 1u)), float(max(pc.inH, 1u)));
    highp vec2 invIn = vec2(1.0) / inSize;
    highp vec2 pp = uv * inSize - vec2(0.5);
    highp vec2 fp = floor(pp);
    vec2 f = vec2(pp - fp);
    highp vec2 p0 = (fp + vec2(0.5)) * invIn;

    vec3 b  = sampleSrc(p0 + vec2( 0.0, -1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 c  = sampleSrc(p0 + vec2( 1.0, -1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 e  = sampleSrc(p0 + vec2(-1.0,  0.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 fC = sampleSrc(p0 + vec2( 0.0,  0.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 g  = sampleSrc(p0 + vec2( 1.0,  0.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 h  = sampleSrc(p0 + vec2( 2.0,  0.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 i  = sampleSrc(p0 + vec2(-1.0,  1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 j  = sampleSrc(p0 + vec2( 0.0,  1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 k  = sampleSrc(p0 + vec2( 1.0,  1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 l  = sampleSrc(p0 + vec2( 2.0,  1.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 n  = sampleSrc(p0 + vec2( 0.0,  2.0) * invIn, off0, off1, mask, t, passthrough);
    vec3 o  = sampleSrc(p0 + vec2( 1.0,  2.0) * invIn, off0, off1, mask, t, passthrough);

    float lb = luma(b), lc = luma(c), le = luma(e), lf = luma(fC);
    float lg = luma(g), lh = luma(h), li = luma(i), lj = luma(j);
    float lk = luma(k), ll = luma(l), ln = luma(n), lo = luma(o);

    vec2 dir = vec2(0.0);
    float len = 0.0;
    easuSet(dir, len, f, true,  false, false, false, lb, le, lf, lg, lj);
    easuSet(dir, len, f, false, true,  false, false, lc, lf, lg, lh, lk);
    easuSet(dir, len, f, false, false, true,  false, lf, li, lj, lk, ln);
    easuSet(dir, len, f, false, false, false, true,  lg, lj, lk, ll, lo);

    float dirR = dot(dir, dir);
    dir = (dirR < 1e-4) ? vec2(1.0, 0.0) : (dir * inversesqrt(dirR));
    len *= 0.5; len *= len;
    float stretch = 1.0 / max(abs(dir.x), abs(dir.y));
    vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((0.25 - 0.04) - 0.5) * len;
    float clp = 1.0 / lob;

    vec3 min4 = min(min(fC, g), min(j, k));
    vec3 max4 = max(max(fC, g), max(j, k));

    vec3 aC = vec3(0.0);
    float aW = 0.0;
    easuTap(aC, aW, vec2( 0.0, -1.0) - f, dir, len2, lob, clp, b);
    easuTap(aC, aW, vec2( 1.0, -1.0) - f, dir, len2, lob, clp, c);
    easuTap(aC, aW, vec2(-1.0,  0.0) - f, dir, len2, lob, clp, e);
    easuTap(aC, aW, vec2( 0.0,  0.0) - f, dir, len2, lob, clp, fC);
    easuTap(aC, aW, vec2( 1.0,  0.0) - f, dir, len2, lob, clp, g);
    easuTap(aC, aW, vec2( 2.0,  0.0) - f, dir, len2, lob, clp, h);
    easuTap(aC, aW, vec2(-1.0,  1.0) - f, dir, len2, lob, clp, i);
    easuTap(aC, aW, vec2( 0.0,  1.0) - f, dir, len2, lob, clp, j);
    easuTap(aC, aW, vec2( 1.0,  1.0) - f, dir, len2, lob, clp, k);
    easuTap(aC, aW, vec2( 2.0,  1.0) - f, dir, len2, lob, clp, l);
    easuTap(aC, aW, vec2( 0.0,  2.0) - f, dir, len2, lob, clp, n);
    easuTap(aC, aW, vec2( 1.0,  2.0) - f, dir, len2, lob, clp, o);

    vec3 easu = clamp(aC / max(aW, 1e-3), min4, max4);

    if (pc.sharpness > 0.005) {
        vec3 avg4 = 0.25 * (fC + g + j + k);
        float mnL = min(min(lf, lg), min(lj, lk));
        float mxL = max(max(lf, lg), max(lj, lk));
        float amp = clamp(min(mnL, 1.0 - mxL) / max(mxL, 1e-3), 0.0, 1.0);
        float boost = clamp(pc.sharpness, 0.0, 1.0) * 0.55 * sqrt(amp);
        easu = clamp(easu + (easu - avg4) * boost, min4 * 0.94, max4 * 1.06);
    }
    return easu;
}

void main() {
    bool passthrough = (pc.flags & 1u) != 0u;
    bool splitPreview = (pc.flags & 2u) != 0u;
    uint upscaleMode = (pc.flags >> 3u) & 3u;
    float t = (pc.interpT > 0.02 && pc.interpT < 0.98) ? float(pc.interpT) : 0.5;

    vec2 off0 = vec2(0.0);
    vec2 off1 = vec2(0.0);
    float mask = 0.5;

    if (!passthrough) {
        vec4 offs = texture(flowMvTex, vUv);
        off0 = offs.xy;
        off1 = offs.zw;
        mask = texture(flowMaskTex, vUv).r;
    }

    vec3 color;
    if (splitPreview && vUv.x < 0.5) {
        highp vec2 uvC = clamp(vUv, vec2(0.0), vec2(1.0));
        color = passthrough ? texture(tex1, uvC).rgb : texture(tex0, uvC).rgb;
    } else if (upscaleMode == 1u) {
        color = sgsr1Fast(vUv, off0, off1, mask, t, passthrough);
    } else if (upscaleMode == 2u) {
        color = fsr1EasuFused(vUv, off0, off1, mask, t, passthrough);
    } else {
        color = sampleSrc(vUv, off0, off1, mask, t, passthrough);
    }

    if (splitPreview && abs(float(vUv.x) - 0.5) < 0.0018) {
        color = vec3(0.22, 0.74, 0.97);
    }

    if ((pc.flags & 64u) != 0u) {
        color = srgbToLinear(color);
    }

    outColor = vec4(color, 1.0);
}
