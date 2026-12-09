#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform Params {
    uint inW;
    uint inH;
    uint outW;
    uint outH;
    uint flowW;
    uint flowH;
    float sharpness;   // 0.0..1.0
    uint flags;        // bit 0: T1 passthrough, bit 1: split wipe, bits 3..4: upscaler (0=Off, 1=SGSR1, 2=FSR1)
} pc;

layout(binding = 0) uniform sampler2D tex0;
layout(binding = 1) uniform sampler2D tex1;
layout(std430, binding = 2) readonly buffer FlowTensor { uint flowFp16[]; };

struct FlowSample {
    vec2 mv0;
    vec2 mv1;
    float maskLogit;
};

FlowSample readFlow(ivec2 p) {
    ivec2 cp = clamp(p, ivec2(0), ivec2(int(pc.flowW) - 1, int(pc.flowH) - 1));
    uint idx = (uint(cp.y) * pc.flowW + uint(cp.x)) * 4u;
    vec2 mv0 = unpackHalf2x16(flowFp16[idx + 0u]);
    vec2 mv1 = unpackHalf2x16(flowFp16[idx + 1u]);
    vec2 mc  = unpackHalf2x16(flowFp16[idx + 2u]);
    return FlowSample(mv0, mv1, mc.x);
}

float luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 sampleSrc(vec2 uv, vec2 off0, vec2 off1, float mask, bool passthrough) {
    if (passthrough) {
        return texture(tex1, clamp(uv, vec2(0.0), vec2(1.0))).rgb;
    }
    vec2 u0 = clamp(uv + off0, vec2(0.0), vec2(1.0));
    vec2 u1 = clamp(uv - off1, vec2(0.0), vec2(1.0));
    vec3 c0 = texture(tex0, u0).rgb;
    vec3 c1 = texture(tex1, u1).rgb;
    vec3 warped = mix(c0, c1, mask);

    // Full-res photometric disocclusion & bad-vector guard:
    // Eliminates halo/tearing artifacts around silhouettes & glowing effects
    float warpDiff = dot(abs(c0 - c1), vec3(0.3333));
    if (warpDiff > 0.065) {
        vec2 uClamp = clamp(uv, vec2(0.0), vec2(1.0));
        vec3 r0 = texture(tex0, uClamp).rgb;
        vec3 r1 = texture(tex1, uClamp).rgb;
        float staticDiff = dot(abs(r0 - r1), vec3(0.3333));
        if (staticDiff < warpDiff * 0.92) {
            float t = smoothstep(0.065, 0.16, warpDiff);
            warped = mix(warped, mix(r0, r1, 0.5), t);
        } else {
            float t = smoothstep(0.08, 0.24, warpDiff);
            warped = mix(warped, c1, t * 0.78);
        }
    }
    return warped;
}

// Fast mobile 5-tap SGSR v1 edge-directed reconstruction + fused RCAS (ultra-low latency)
vec3 sgsr1Fast(vec2 uv, vec2 off0, vec2 off1, float mask, bool passthrough) {
    vec2 stepUv = 1.0 / vec2(max(pc.inW, 1u), max(pc.inH, 1u));
    vec3 c = sampleSrc(uv, off0, off1, mask, passthrough);
    vec3 n = sampleSrc(uv + vec2(0.0, -stepUv.y), off0, off1, mask, passthrough);
    vec3 s = sampleSrc(uv + vec2(0.0,  stepUv.y), off0, off1, mask, passthrough);
    vec3 e = sampleSrc(uv + vec2( stepUv.x, 0.0), off0, off1, mask, passthrough);
    vec3 w = sampleSrc(uv + vec2(-stepUv.x, 0.0), off0, off1, mask, passthrough);

    float lC = luma(c), lN = luma(n), lS = luma(s), lE = luma(e), lW = luma(w);
    float gH = abs(lW - lE);
    float gV = abs(lN - lS);
    float dir = clamp((gV - gH) / max(gH + gV, 1e-4), -1.0, 1.0);
    float wH = 1.0 + 0.35 * dir;
    float wV = 1.0 - 0.35 * dir;

    // Fused directional contrast-adaptive sharpening
    float mn4 = min(min(lN, lS), min(lE, lW));
    float mx4 = max(max(lN, lS), max(lE, lW));
    float hitMin = min(mn4, lC) / max(4.0 * mx4, 1e-4);
    float hitMax = (1.0 - max(mx4, lC)) / max(4.0 * mn4 - 4.0, -1e-4);
    float k = clamp(max(-hitMin, hitMax), -0.18, 0.0) * clamp(pc.sharpness, 0.0, 1.0);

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
    lenX = (lenX > 1e-4) ? (1.0 / lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = clamp(abs(dirX) * lenX, 0.0, 1.0);
    len += (lenX * lenX) * w;

    float ec = lE - lC, ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-4) ? (1.0 / lenY) : 0.0;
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

// 12-tap AMD FSR 1 EASU with zero-extra-tap fused RCAS sharpening
vec3 fsr1EasuFused(vec2 uv, vec2 off0, vec2 off1, float mask, bool passthrough) {
    vec2 inSize = vec2(max(pc.inW, 1u), max(pc.inH, 1u));
    vec2 invIn = 1.0 / inSize;
    vec2 pp = uv * inSize - 0.5;
    vec2 fp = floor(pp);
    vec2 f = pp - fp;
    vec2 p0 = (fp + 0.5) * invIn;

    vec3 b  = sampleSrc(p0 + vec2( 0.0, -1.0) * invIn, off0, off1, mask, passthrough);
    vec3 c  = sampleSrc(p0 + vec2( 1.0, -1.0) * invIn, off0, off1, mask, passthrough);
    vec3 e  = sampleSrc(p0 + vec2(-1.0,  0.0) * invIn, off0, off1, mask, passthrough);
    vec3 fC = sampleSrc(p0 + vec2( 0.0,  0.0) * invIn, off0, off1, mask, passthrough);
    vec3 g  = sampleSrc(p0 + vec2( 1.0,  0.0) * invIn, off0, off1, mask, passthrough);
    vec3 h  = sampleSrc(p0 + vec2( 2.0,  0.0) * invIn, off0, off1, mask, passthrough);
    vec3 i  = sampleSrc(p0 + vec2(-1.0,  1.0) * invIn, off0, off1, mask, passthrough);
    vec3 j  = sampleSrc(p0 + vec2( 0.0,  1.0) * invIn, off0, off1, mask, passthrough);
    vec3 k  = sampleSrc(p0 + vec2( 1.0,  1.0) * invIn, off0, off1, mask, passthrough);
    vec3 l  = sampleSrc(p0 + vec2( 2.0,  1.0) * invIn, off0, off1, mask, passthrough);
    vec3 n  = sampleSrc(p0 + vec2( 0.0,  2.0) * invIn, off0, off1, mask, passthrough);
    vec3 o  = sampleSrc(p0 + vec2( 1.0,  2.0) * invIn, off0, off1, mask, passthrough);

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
    dir = (dirR < 1e-5) ? vec2(1.0, 0.0) : (dir * inversesqrt(dirR));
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

    vec3 easu = clamp(aC / max(aW, 1e-4), min4, max4);

    // Zero-extra-fetch RCAS using the already-loaded 4 center taps (fC, g, j, k)
    if (pc.sharpness > 0.005) {
        vec3 avg4 = 0.25 * (fC + g + j + k);
        float cL = luma(easu);
        float mnL = min(min(lf, lg), min(lj, lk));
        float mxL = max(max(lf, lg), max(lj, lk));
        float amp = clamp(min(mnL, 1.0 - mxL) / max(mxL, 1e-4), 0.0, 1.0);
        float boost = clamp(pc.sharpness, 0.0, 1.0) * 0.55 * sqrt(amp);
        easu = clamp(easu + (easu - avg4) * boost, min4 * 0.94, max4 * 1.06);
    }
    return easu;
}

void main() {
    bool passthrough = (pc.flags & 1u) != 0u;
    bool splitPreview = (pc.flags & 2u) != 0u;
    uint upscaleMode = (pc.flags >> 3u) & 3u; // 0 = Off, 1 = SGSR v1, 2 = FSR 1 EASU

    vec2 off0 = vec2(0.0);
    vec2 off1 = vec2(0.0);
    float mask = 1.0;

    if (!passthrough) {
        vec2 fpos = vUv * vec2(pc.flowW, pc.flowH) - 0.5;
        ivec2 fp0 = ivec2(floor(fpos));
        vec2 ff = fract(max(fpos, vec2(0.0)));

        FlowSample f00 = readFlow(fp0);
        FlowSample f10 = readFlow(fp0 + ivec2(1, 0));
        FlowSample f01 = readFlow(fp0 + ivec2(0, 1));
        FlowSample f11 = readFlow(fp0 + ivec2(1, 1));

        vec2 mv0 = clamp(mix(mix(f00.mv0, f10.mv0, ff.x), mix(f01.mv0, f11.mv0, ff.x), ff.y), vec2(-18.0), vec2(18.0));
        vec2 mv1 = clamp(mix(mix(f00.mv1, f10.mv1, ff.x), mix(f01.mv1, f11.mv1, ff.x), ff.y), vec2(-18.0), vec2(18.0));
        float logit = mix(mix(f00.maskLogit, f10.maskLogit, ff.x), mix(f01.maskLogit, f11.maskLogit, ff.x), ff.y);
        mask = 1.0 / (1.0 + exp(-clamp(logit, -6.0, 6.0)));

        vec2 uvScale = 0.5 / vec2(pc.flowW, pc.flowH);
        off0 = mv0 * uvScale;
        off1 = mv1 * uvScale;
    }

    bool enableUp = (!splitPreview) || (vUv.x >= 0.5);
    vec3 color;
    if (enableUp && upscaleMode == 1u) {
        color = sgsr1Fast(vUv, off0, off1, mask, passthrough);
    } else if (enableUp && upscaleMode == 2u) {
        color = fsr1EasuFused(vUv, off0, off1, mask, passthrough);
    } else {
        color = sampleSrc(vUv, off0, off1, mask, passthrough);
    }

    if (splitPreview && abs(vUv.x - 0.5) < 0.0014) {
        color = vec3(0.22, 0.74, 0.97);
    }

    outColor = vec4(color, 1.0);
}
