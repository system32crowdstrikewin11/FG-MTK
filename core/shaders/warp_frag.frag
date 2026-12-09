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
    float sharpness;   // 0.0 = pure warp, 0.1..0.8 = SGSR1/FSR1 edge-adaptive upscale + RCAS
    uint sceneCut;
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

vec3 sampleWarped(vec2 uv, vec2 off0, vec2 off1, float mask) {
    vec3 c0 = texture(tex0, clamp(uv + off0, vec2(0.0), vec2(1.0))).rgb;
    vec3 c1 = texture(tex1, clamp(uv - off1, vec2(0.0), vec2(1.0))).rgb;
    return mix(c0, c1, mask);
}

float luma(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

// Mobile-tuned SGSR v1 / FSR1-style directional edge reconstruction + RCAS
vec3 sgsrFsr1Pass(vec2 uv, vec2 off0, vec2 off1, float mask, vec3 center) {
    vec2 texel = 1.0 / vec2(pc.inW, pc.inH);
    vec3 n = sampleWarped(uv + vec2(0.0, -texel.y), off0, off1, mask);
    vec3 s = sampleWarped(uv + vec2(0.0,  texel.y), off0, off1, mask);
    vec3 e = sampleWarped(uv + vec2( texel.x, 0.0), off0, off1, mask);
    vec3 w = sampleWarped(uv + vec2(-texel.x, 0.0), off0, off1, mask);

    // Directional edge weight (suppresses ringing across diagonal/step edges)
    float lN = luma(n), lS = luma(s), lE = luma(e), lW = luma(w), lC = luma(center);
    float gradH = abs(lW - lE);
    float gradV = abs(lN - lS);
    float edgeDir = clamp((gradH - gradV) / max(gradH + gradV, 1e-4), -1.0, 1.0);
    float wH = 1.0 - 0.35 * max(edgeDir, 0.0);
    float wV = 1.0 + 0.35 * min(edgeDir, 0.0);

    vec3 minRGB = min(center, min(min(n, s), min(e, w)));
    vec3 maxRGB = max(center, max(max(n, s), max(e, w)));
    vec3 amp = clamp(min(minRGB, 1.0 - maxRGB) / max(maxRGB, vec3(1e-4)), 0.0, 1.0);
    float peak = -pc.sharpness * 0.28 * luma(sqrt(amp));

    vec3 neigh = (n + s) * wV + (e + w) * wH;
    float normW = 1.0 + 2.0 * (wV + wH) * peak;
    vec3 sharp = (center + neigh * peak) / max(normW, 1e-3);
    // Deranging clamp to local neighborhood to prevent haloing
    return clamp(sharp, minRGB * 0.92, maxRGB * 1.08);
}

void main() {
    if (pc.sceneCut != 0u) {
        vec3 base = texture(tex0, vUv).rgb;
        if (pc.sharpness > 0.001) {
            base = sgsrFsr1Pass(vUv, vec2(0.0), vec2(0.0), 0.0, base);
        }
        outColor = vec4(base, 1.0);
        return;
    }

    vec2 fpos = vUv * vec2(pc.flowW, pc.flowH) - 0.5;
    ivec2 fp0 = ivec2(floor(fpos));
    vec2 ff = fract(max(fpos, vec2(0.0)));

    FlowSample f00 = readFlow(fp0);
    FlowSample f10 = readFlow(fp0 + ivec2(1, 0));
    FlowSample f01 = readFlow(fp0 + ivec2(0, 1));
    FlowSample f11 = readFlow(fp0 + ivec2(1, 1));

    vec2 mv0 = mix(mix(f00.mv0, f10.mv0, ff.x), mix(f01.mv0, f11.mv0, ff.x), ff.y);
    vec2 mv1 = mix(mix(f00.mv1, f10.mv1, ff.x), mix(f01.mv1, f11.mv1, ff.x), ff.y);
    float logit = mix(mix(f00.maskLogit, f10.maskLogit, ff.x), mix(f01.maskLogit, f11.maskLogit, ff.x), ff.y);
    float mask = 1.0 / (1.0 + exp(-clamp(logit, -8.0, 8.0)));

    vec2 uvScale = 1.0 / vec2(pc.flowW, pc.flowH);
    vec2 off0 = mv0 * uvScale;
    vec2 off1 = mv1 * uvScale;

    vec3 center = sampleWarped(vUv, off0, off1, mask);
    if (pc.sharpness > 0.001) {
        center = sgsrFsr1Pass(vUv, off0, off1, mask, center);
    }

    outColor = vec4(center, 1.0);
}
