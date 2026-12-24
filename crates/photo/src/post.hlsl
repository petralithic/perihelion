// Photo mode's post pass (perihelion-photo, GPL-3.0-or-later). Drawn as a full-screen
// triangle over the finished frame, only while photo mode is open. The constants are
// frame::constants: see that function for each slot.

Texture2D src : register(t0);
SamplerState smp : register(s0);
[[vk::push_constant]] cbuffer Photo { float4 k[8]; };

#define EXPOSURE  k[3].x
#define CONTRAST  k[3].y
#define VIGNETTE  k[3].z
#define GRAIN     k[3].w
#define ABERR     k[4].x
#define SHARPEN   k[4].y
#define MODES     k[4].z
#define FOCUS_AT  k[4].w
#define FOCUS_W   k[5].x
#define GRID      k[5].y
#define BORDER    k[6].z
#define FRAME     k[6].w
#define ASPECT    k[7].x
#define GAMMA     k[7].y
#define STAMP     k[7].z
#define BLUR      k[7].w

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 tap(float2 p) { return src.SampleLevel(smp, p, 0.0).rgb; }

float hash(float2 p) {
    float3 q = frac(p.xyx * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}

// How out of focus a pixel is, 0 sharp to 1 fully blurred.
float defocus(float2 p, float focus) {
    if (focus < 0.5) return 0.0;
    float d = focus < 1.5
        ? abs(p.y - FOCUS_AT)
        : max(length((p - 0.5) * float2(ASPECT, 1.0)) - FOCUS_AT * 0.5, 0.0);
    return smoothstep(FOCUS_W * 0.5, FOCUS_W * 0.5 + 0.25, d) * BLUR;
}

// `?:` works both sides out in HLSL, so whatever costs taps sits behind an `if`.
float3 lens(float2 p) {
    if (ABERR <= 0.0) return tap(p);
    float2 off = (p - 0.5) * ABERR * 0.012;
    return float3(tap(p + off).r, tap(p).g, tap(p - off).b);
}

// The mean of a 24-tap spiral disc, `r` in picture heights (the same blur at any resolution).
float3 disc(float2 p, float r) {
    float3 acc = lens(p);
    float2 d = float2(1.0, 0.0);                             // turned by the golden angle each tap
    for (int i = 0; i < 24; i++) {
        float rr = r * sqrt((float(i) + 0.5) / 24.0);
        acc += lens(p + float2(d.x / ASPECT, d.y) * rr);
        d = float2(d.x * -0.7373689 - d.y * 0.6754903, d.x * 0.6754903 + d.y * -0.7373689);
    }
    return acc / 25.0;
}

// The border's inner box in crop space, 0..1 across the crop.
void border_box(float2 span, out float2 lo, out float2 hi) {
    float side = 0.0, top = 0.0, bottom = 0.0;
    if (BORDER < 0.5) { }
    else if (BORDER < 1.5) { side = top = bottom = 0.008; }
    else if (BORDER < 2.5) { side = top = 0.04; bottom = 0.14; }
    else if (BORDER < 3.5) { side = top = bottom = 0.035; }
    else if (BORDER < 4.5) { top = bottom = 0.09; }
    else { side = top = bottom = 0.08; }
    // Sizes are fractions of the crop's height; `span.x / span.y` is its shape.
    side *= span.y / max(span.x, 1e-3);
    lo = float2(side, top);
    hi = float2(1.0 - side, 1.0 - bottom);
}

float3 border_colour(float2 q, float2 lo, float2 hi, float2 span) {
    if (BORDER < 1.5) return float3(1.0, 1.0, 1.0);
    if (BORDER < 2.5) return float3(0.96, 0.95, 0.92);
    if (BORDER < 3.5) return float3(0.02, 0.02, 0.02);
    if (BORDER < 4.5) {
        float v = q.y < 0.5 ? q.y / lo.y : (1.0 - q.y) / (1.0 - hi.y);
        float u = frac(q.x * span.x / span.y * 14.0);
        bool hole = u > 0.25 && u < 0.7 && v > 0.25 && v < 0.75;
        return hole ? float3(0.85, 0.82, 0.74) : float3(0.03, 0.03, 0.03);
    }
    return float3(0.93, 0.92, 0.88);
}

// The stamp's 3x5 glyphs, a row per three bits from the top: 0-9, '-', then APHELION's letters.
static const uint GLYPH[19] = {
    0x7B6F, 0x2C97, 0x73E7, 0x73CF, 0x5BC9, 0x79CF, 0x79EF, 0x7249, 0x7BEF, 0x7BCF,
    0x01C0, 0x2BED, 0x7BE4, 0x5BED, 0x79A7, 0x4927, 0x7497, 0x7B6F, 0x6B6D };

uint glyph_at(uint i, uint date) {
    // APHELION, a space, then 20YY-MM-DD.
    static const uint word_[8] = { 11, 12, 13, 14, 15, 16, 17, 18 };
    if (i < 8) return GLYPH[word_[i]];
    if (i == 8) return 0;
    static const uint div_[10] = { 0, 0, 100000, 10000, 0, 1000, 100, 0, 10, 1 };
    uint d = i - 9;
    if (d == 0) return GLYPH[2];
    if (d == 1) return GLYPH[0];
    if (d == 4 || d == 7) return GLYPH[10];
    return GLYPH[(date / div_[d]) % 10];
}

// The stamp's coverage at `q` (picture space, 0..1); corner 1..4: top left, top right,
// bottom left, bottom right.
float stamp(float2 q, float2 span) {
    if (STAMP < 0.5) return 0.0;
    uint v = uint(STAMP + 0.5);
    uint corner = v / 1000000, date = v % 1000000;
    float shape = span.x / span.y;
    float cell = min(0.022 / 5.0, shape * 0.9 / 76.0);      // one dot, in picture heights
    float2 size = float2(75.0, 5.0) * cell;
    float2 at = float2(q.x * shape, q.y);
    float2 org = float2((corner == 2 || corner == 4) ? shape - size.x - 0.025 : 0.025,
                        corner >= 3 ? 1.0 - size.y - 0.025 : 0.025);
    float2 c = (at - org) / cell;
    if (c.x < 0.0 || c.y < 0.0 || c.x >= 75.0 || c.y >= 5.0) return 0.0;
    uint col = uint(c.x) % 4;
    if (col == 3) return 0.0;
    uint bit = 14 - (uint(c.y) * 3 + col);
    return float((glyph_at(uint(c.x) / 4, date) >> bit) & 1);
}

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
    float2 texel = float2(ddx(uv.x), ddy(uv.y));
    float2 clo = float2(k[5].z, k[5].w), chi = float2(k[6].x, k[6].y);
    if (uv.x < clo.x || uv.y < clo.y || uv.x > chi.x || uv.y > chi.y)
        return float4(tap(uv) * 0.15, 1.0);                  // outside the crop: dimmed
    float2 ext = chi - clo;
    float2 span = ext * float2(ASPECT, 1.0);
    float2 q = (uv - clo) / ext;
    float2 lo, hi;
    border_box(span, lo, hi);
    if (q.x < lo.x || q.y < lo.y || q.x > hi.x || q.y > hi.y)
        return float4(border_colour(q, lo, hi, span), 1.0);
    // The crop's middle, scaled to cover the inside of the border without stretching.
    float2 inside = hi - lo;
    float2 p = clo + (0.5 + (q - 0.5 * (lo + hi)) / max(inside.x, inside.y)) * ext;
    float2 pq = (q - lo) / inside;                           // 0..1 across the picture
    float2 pspan = inside * span;

    float effect = floor(MODES / 4.0 + 0.01);                // Look::effect
    float focus = MODES - effect * 4.0;
    if (effect > 2.5) {                                      // chunky pixels, 240 rows
        float2 px = float2(1.0 / (240.0 * ASPECT), 1.0 / 240.0);
        p = (floor(p / px) + 0.5) * px;
    }
    float dof = defocus(p, focus);
    float3 c;
    if (dof > 0.01) c = disc(p, dof * 0.018);
    else c = lens(p);
    if (SHARPEN > 0.0) {
        float3 n = tap(p + float2(texel.x, 0.0)) + tap(p - float2(texel.x, 0.0))
                 + tap(p + float2(0.0, texel.y)) + tap(p - float2(0.0, texel.y));
        c += (tap(p) - n * 0.25) * SHARPEN * 1.5 * (1.0 - dof);
    }
    if (effect > 0.5 && effect < 1.5) {                      // soft glow
        float3 g = disc(p, 0.03);
        c = max(c, 0.0);
        c = lerp(c, 1.0 - (1.0 - saturate(c)) * (1.0 - saturate(g)), 0.55);
    }
    float ink = 0.0;
    if (effect > 1.5 && effect < 2.5) {                      // ink lines, flat colour below
        float2 e = max(texel, float2(1.0 / (1080.0 * ASPECT), 1.0 / 1080.0)) * 1.2;
        float l = dot(tap(p - float2(e.x, 0.0)), LUMA), r = dot(tap(p + float2(e.x, 0.0)), LUMA);
        float t = dot(tap(p - float2(0.0, e.y)), LUMA), b = dot(tap(p + float2(0.0, e.y)), LUMA);
        ink = smoothstep(0.08, 0.25, length(float2(r - l, b - t)));
    }
    c = max(c, 0.0) * EXPOSURE;
    float4 c1 = float4(c, 1.0);
    c = float3(dot(k[0], c1), dot(k[1], c1), dot(k[2], c1));
    c = (c - 0.5) * CONTRAST + 0.5;
    if (effect > 1.5) c = floor(saturate(c) * (effect < 2.5 ? 6.0 : 12.0) + 0.5) / (effect < 2.5 ? 6.0 : 12.0);
    c *= 1.0 - ink;
    if (VIGNETTE > 0.0) {
        float2 v = (pq - 0.5) * 2.0;
        c *= 1.0 - VIGNETTE * smoothstep(0.4, 1.9, dot(v, v));
    }
    if (GAMMA != 1.0) c = pow(max(c, 1e-6), GAMMA);
    if (GRAIN > 0.0) c += (hash(floor(uv / texel) + FRAME * 17.0) - 0.5) * GRAIN * 0.2;
    if (GRID > 0.5) {
        float2 t = abs(frac(pq * 3.0 + 0.5) - 0.5) / (3.0 * texel / (ext * inside));
        bool edge = pq.x < 0.1 || pq.x > 0.9;
        bool top = pq.y < 0.1 || pq.y > 0.9;
        float lx = edge ? 0.0 : saturate(1.5 - t.x), ly = top ? 0.0 : saturate(1.5 - t.y);
        c = lerp(c, float3(1.0, 1.0, 1.0), max(lx, ly) * 0.35);
    }
    if (STAMP > 0.5) {
        float ds = 0.0022;
        c = lerp(c, float3(0.0, 0.0, 0.0), stamp(pq - float2(ds * pspan.y / pspan.x, ds), pspan) * 0.6);
        c = lerp(c, float3(1.0, 0.97, 0.9), stamp(pq, pspan));
    }
    return float4(saturate(c), 1.0);
}
