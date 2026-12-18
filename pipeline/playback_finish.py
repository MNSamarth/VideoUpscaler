"""Small SDR finishing passes for GPU playback."""

from pipeline.postprocess import VIVID_POINTS


def finish_shader(vivid: bool, clarity: float) -> str:
    if not vivid and clarity == 0:
        return ""
    points = ", ".join(f"vec2({x:.6f}, {y:.6f})" for x, y in VIVID_POINTS)
    return f"""//!DESC Playback SDR color and local clarity
//!HOOK MAIN
//!BIND HOOKED

const vec3 luma_weights = vec3(0.2126, 0.7152, 0.0722);
const vec2 tone_points[{len(VIVID_POINTS)}] = vec2[]({points});

float vivid_curve(float luma) {{
    for (int index = 1; index < {len(VIVID_POINTS)}; ++index) {{
        vec2 low = tone_points[index - 1];
        vec2 high = tone_points[index];
        if (luma <= high.x) return mix(low.y, high.y, (luma - low.x) / (high.x - low.x));
    }}
    return 1.0;
}}

vec4 hook() {{
    vec4 pixel = HOOKED_texOff(vec2(0.0));
    vec3 rgb = clamp(pixel.rgb, 0.0, 1.0);
    float luma = dot(rgb, luma_weights);
    float black = min(rgb.r, min(rgb.g, rgb.b));
    float white = max(rgb.r, max(rgb.g, rgb.b));
    if ({clarity:.8f} > 0.0) {{
        float a = dot(HOOKED_texOff(vec2(-1.0, 0.0)).rgb, luma_weights);
        float b = dot(HOOKED_texOff(vec2(1.0, 0.0)).rgb, luma_weights);
        float c = dot(HOOKED_texOff(vec2(0.0, -1.0)).rgb, luma_weights);
        float d = dot(HOOKED_texOff(vec2(0.0, 1.0)).rgb, luma_weights);
        float low = min(luma, min(min(a, b), min(c, d)));
        float high = max(luma, max(max(a, b), max(c, d)));
        float band = luma - 0.25 * (a + b + c + d);
        float detail = sign(band) * clamp(abs(band) - 0.005, 0.0, 0.025);
        float guard = smoothstep(0.018, 0.065, high - low);
        float delta = clamp({clarity:.8f} * detail * guard, max(low - luma, -black), min(high - luma, 1.0 - white));
        rgb += delta;
        luma += delta;
        black += delta;
        white += delta;
    }}
    if ({str(vivid).lower()}) {{
        float graded = vivid_curve(luma);
        float span = white - black;
        float midtones = clamp((luma - 0.06) / 0.20, 0.0, 1.0) * clamp((0.94 - luma) / 0.22, 0.0, 1.0);
        float color = clamp((span - 0.015) / 0.060, 0.0, 1.0) * clamp((0.75 - span) / 0.56, 0.0, 1.0);
        float gain = min(1.0 + 0.32 * midtones * color, graded / max(luma - black, 1e-6));
        gain = min(gain, (1.0 - graded) / max(white - luma, 1e-6));
        rgb = clamp(graded + gain * (rgb - luma), 0.0, 1.0);
    }}
    return vec4(rgb, pixel.a);
}}
"""
