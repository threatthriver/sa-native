// Metal shader source, compiled at runtime (no Xcode "metal" tool needed).
R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VIn {
  float3 pos [[attribute(0)]];
  float3 nrm [[attribute(1)]];
  float2 uv  [[attribute(2)]];
  float4 col [[attribute(3)]];
};

struct Frame {
  float4x4 viewProj;
  float4 camPos;
  float4 fogColor;
  float4 sunDir;      // xyz towards the sun
  float4 fogRange;    // x start, y end, z time (s), w hour
  float4 skyTop;
  float4 skyHorizon;
  float4 lightScale;  // rgb tint, w daylight 0..1
  float4 waterCol;
  float4 camFwd;
  float4 camRight;    // pre-scaled by tan(fov/2)*aspect
  float4 camUp;       // pre-scaled by tan(fov/2)
  float4x4 lightViewProj;  // sun shadow map (orthographic, 0..1 depth)
  float4 shadowParams;     // x strength (0 = off), y texel size in uv
};

struct Draw {
  float4x4 model;
  float4 matColor;
  uint4 flags;       // x prelit, y alpha test, z 1 vehicle paint, w 1 emissive lamp / 2 glow sprite
};

struct VOut {
  float4 pos [[position]];
  float3 world;
  float3 nrm;
  float2 uv;
  float4 col;
};

vertex VOut vmain(VIn in [[stage_in]], constant Frame& f [[buffer(1)]], constant Draw& d [[buffer(2)]]) {
  VOut o;
  float4 w = d.model * float4(in.pos, 1.0);
  o.pos = f.viewProj * w;
  o.world = w.xyz;
  o.nrm = (d.model * float4(in.nrm, 0.0)).xyz;
  o.uv = in.uv;
  o.col = in.col;
  return o;
}

float3 skyGradient(float3 dir, constant Frame& f) {
  return mix(f.skyHorizon.rgb, f.skyTop.rgb, smoothstep(0.0, 0.55, dir.z));
}

float3 applyFog(float3 rgb, float3 world, constant Frame& f) {
  float dist = distance(world, f.camPos.xyz);
  float fog = saturate((dist - f.fogRange.x) / (f.fogRange.y - f.fogRange.x));
  return mix(rgb, f.fogColor.rgb, fog);
}

// Fraction of the sun hidden at this point: 0 lit .. 1 in shadow (3x3 PCF on the sun shadow map).
float sunShadow(float3 world, constant Frame& f, depth2d<float> sm) {
  if (f.shadowParams.x <= 0.0) return 0.0;
  float4 p = f.lightViewProj * float4(world, 1.0);
  float2 uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  if (any(uv < 0.0) || any(uv > 1.0) || p.z >= 1.0) return 0.0;
  constexpr sampler cs(coord::normalized, filter::linear, address::clamp_to_edge, compare_func::less);
  float lit = 0.0, t = f.shadowParams.y;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) lit += sm.sample_compare(cs, uv + float2(x, y) * t, p.z - 0.0015);
  float2 e = smoothstep(0.0, 0.08, uv) * smoothstep(0.0, 0.08, 1.0 - uv);  // fade out at the map's edge
  return (1.0 - lit / 9.0) * e.x * e.y;
}

struct SCOut { float4 pos [[position]]; float2 uv; };
vertex SCOut vshadowcast(VIn in [[stage_in]], constant float4x4& lvp [[buffer(1)]], constant Draw& d [[buffer(2)]]) {
  SCOut o;
  o.pos = lvp * (d.model * float4(in.pos, 1.0));
  o.uv = in.uv;
  return o;
}
// Cut-out materials (leaves, fences) cast their alpha shape instead of a solid quad.
fragment void fshadowcast(SCOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler smp [[sampler(0)]]) {
  if (tex.sample(smp, in.uv).a < 0.45) discard_fragment();
}

// Colour plus linear camera distance; the second target stays in tile memory and
// lets the water read what lies under it (shoreline fade) without a depth copy.
struct MainOut {
  float4 c [[color(0)]];
  float dist [[color(1)]];
};
fragment MainOut fmain(VOut in [[stage_in]], constant Frame& f [[buffer(1)]], constant Draw& d [[buffer(2)]],
                      texture2d<float> tex [[texture(0)]], sampler smp [[sampler(0)]],
                      depth2d<float> shadowMap [[texture(1)]]) {
  float4 t = tex.sample(smp, in.uv);
  float4 c = t * d.matColor;
  if (d.flags.y != 0 && c.a < 0.45) discard_fragment();
  float3 tint = f.lightScale.rgb;
  float3 light;
  if (d.flags.x != 0) {
    light = saturate(in.col.rgb * 1.15 + 0.12) * tint;
  } else {
    float3 L = f.sunDir.z >= 0.0 ? f.sunDir.xyz : -f.sunDir.xyz;  // moonlight comes from the opposite side
    float3 n = normalize(in.nrm);
    light = tint * (0.5 + 0.6 * abs(dot(n, L)));
  }
  light *= 1.0 - f.shadowParams.x * sunShadow(in.world, f, shadowMap);
  float3 rgb = c.rgb * light;
  if (d.flags.z == 1) {
    // Vehicle paint: sky reflection by Fresnel plus a sun highlight.
    float3 n = normalize(in.nrm);
    float3 v = normalize(f.camPos.xyz - in.world);
    if (dot(n, v) < 0.0) n = -n;
    float fres = 0.06 + 0.5 * pow(1.0 - saturate(dot(n, v)), 4.0);
    float3 refl = skyGradient(reflect(-v, n), f) * f.lightScale.rgb;
    float3 h = normalize(f.sunDir.xyz + v);
    float spec = pow(saturate(dot(n, h)), 90.0) * f.lightScale.w * smoothstep(0.0, 0.1, f.sunDir.z);
    rgb = mix(rgb, refl, fres) + spec * float3(1.0, 0.95, 0.85) * 0.8;
  }
  if (d.flags.w == 1) {
    rgb = c.rgb;  // lit vehicle lamp: emissive, no sun, shadow or tint
  } else if (d.flags.w == 2) {
    rgb = c.rgb * in.col.rgb;  // lamp glow sprite: colour and strength from the vertex
    c.a *= in.col.a;
  }
  rgb = applyFog(rgb, in.world, f);
  MainOut o;
  o.c = float4(rgb, d.flags.y != 0 ? 1.0 : c.a);
  o.dist = distance(in.world, f.camPos.xyz);
  return o;
}

// ---- water: analytic waves, sky reflection, sun glint ----


fragment float4 fwater(VOut in [[stage_in]], constant Frame& f [[buffer(1)]], constant Draw& d [[buffer(2)]],
                       float sceneDist [[color(1)]]) {
  float2 p = in.world.xy;
  float t = f.fogRange.z;
  float dist = distance(in.world, f.camPos.xyz);
  float fade = 1.0 / (1.0 + dist * 0.012);
  float2 g = float2(0.0);
  const float2 dirs[4] = {float2(0.8, 0.6), float2(-0.5, 0.86), float2(0.2, -0.98), float2(-0.9, -0.3)};
  const float freq[4] = {0.11, 0.23, 0.47, 0.93};
  const float spd[4] = {0.9, 1.3, 1.9, 2.7};
  const float amp[4] = {0.9, 0.5, 0.25, 0.12};
  for (int i = 0; i < 4; i++) {
    float ph = dot(dirs[i], p) * freq[i] + t * spd[i];
    g += dirs[i] * freq[i] * amp[i] * cos(ph);
  }
  float3 n = normalize(float3(-g.x * fade, -g.y * fade, 1.0));
  float3 v = normalize(f.camPos.xyz - in.world);
  float fres = 0.04 + 0.96 * pow(1.0 - saturate(dot(n, v)), 5.0);
  float3 refl = skyGradient(reflect(-v, n), f);
  float3 base = f.waterCol.rgb * f.lightScale.rgb;
  float3 L = f.sunDir.xyz;
  float3 h = normalize(L + v);
  float spec = pow(saturate(dot(n, h)), 300.0) * f.lightScale.w * smoothstep(0.0, 0.1, L.z);
  float3 rgb = mix(base, refl, fres) + spec * float3(1.0, 0.93, 0.78) * 1.5;
  // Shoreline: how deep the bottom is under this point, from the distance the
  // opaque pass stored. Shallow water turns clear and gets a thin foam band.
  float thick = max(sceneDist - dist, 0.0);
  float depth = thick * max(abs(v.z), 0.08);
  float shore = smoothstep(0.0, 1.6, depth);
  float foamWave = 0.5 + 0.5 * sin(t * 1.7 + dot(p, float2(0.31, 0.27)));
  float foam = (1.0 - smoothstep(0.05, 0.35 + 0.25 * foamWave, depth)) * smoothstep(0.0, 0.04, depth);
  rgb = mix(rgb, float3(0.92, 0.95, 0.96) * f.lightScale.rgb, foam * 0.55 * fade);
  rgb = applyFog(rgb, in.world, f);
  float a = f.waterCol.a * 0.92 + fres * 0.08;
  a = mix(a * shore, 1.0, foam * 0.55 * fade);
  return float4(rgb, a);
}

// ---- soft blob shadow under characters ----
fragment float4 fshadow(VOut in [[stage_in]], constant Draw& d [[buffer(2)]]) {
  float r = length(in.uv - 0.5) * 2.0;
  float a = (1.0 - smoothstep(0.15, 1.0, r)) * d.matColor.a;
  return float4(0.0, 0.0, 0.0, a);
}

// ---- HUD ----
struct HV { float2 pos; float2 uv; float4 col; };
struct HOut { float4 pos [[position]]; float2 uv; float4 col; };

vertex HOut vhud(uint vid [[vertex_id]], const device HV* v [[buffer(0)]]) {
  HOut o;
  o.pos = float4(v[vid].pos, 0.0, 1.0);
  o.uv = v[vid].uv;
  o.col = v[vid].col;
  return o;
}

fragment float4 fhud(HOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
  return float4(in.col.rgb, in.col.a * tex.sample(s, in.uv).a);
}

fragment float4 fplain(HOut in [[stage_in]]) { return in.col; }

fragment float4 fhudimg(HOut in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler s [[sampler(0)]]) {
  return tex.sample(s, in.uv) * in.col;
}

struct MapU { float4 centerRadius; float4 dirs; };  // world x, y, metres radius; fwd.xy, right.xy

fragment float4 fmap(HOut in [[stage_in]], constant MapU& m [[buffer(1)]], texture2d<float> atlas [[texture(0)]],
                     sampler s [[sampler(0)]]) {
  float2 o = (in.uv - 0.5) * 2.0;
  o.y = -o.y;
  float r = length(o);
  if (r > 1.0) discard_fragment();
  float2 w = m.centerRadius.xy + (m.dirs.zw * o.x + m.dirs.xy * o.y) * m.centerRadius.z;
  float2 tuv = float2((w.x + 3000.0) / 6000.0, (3000.0 - w.y) / 6000.0);
  float3 c = atlas.sample(s, clamp(tuv, 0.0, 1.0)).rgb;
  float edge = smoothstep(0.94, 1.0, r);
  return float4(mix(c, float3(0.04), edge), 1.0);
}

// ---- sky: gradient, sun, moon, stars, clouds ----

struct SkyOut { float4 pos [[position]]; float2 ndc; };

vertex SkyOut vsky(uint vid [[vertex_id]]) {
  float2 p = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
  SkyOut o; o.pos = float4(p, 0.0, 1.0); o.ndc = p; return o;
}

float hash21(float2 p) { return fract(sin(dot(p, float2(127.1, 311.7))) * 43758.5453); }

float vnoise(float2 p) {
  float2 i = floor(p), fr = fract(p);
  float2 u = fr * fr * (3.0 - 2.0 * fr);
  return mix(mix(hash21(i), hash21(i + float2(1, 0)), u.x), mix(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}

float fbm(float2 p) {
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = p * 2.03 + 17.0; a *= 0.5; }
  return s;
}

fragment float4 fsky(SkyOut in [[stage_in]], constant Frame& f [[buffer(1)]]) {
  float3 d = normalize(f.camFwd.xyz + f.camRight.xyz * in.ndc.x + f.camUp.xyz * in.ndc.y);
  float e = d.z;
  float day = f.lightScale.w;
  float3 col = skyGradient(d, f);
  float above = smoothstep(-0.02, 0.04, e);

  // Stars.
  float night = 1.0 - smoothstep(0.0, 0.2, day);
  if (night > 0.01 && e > 0.0) {
    float2 sp = d.xy / (e + 0.3) * 90.0;
    float h = hash21(floor(sp));
    float star = step(0.985, h) * smoothstep(0.0, 0.3, e) * (0.5 + 0.5 * hash21(floor(sp) + 3.0));
    col += float3(star) * night * 0.9;
  }

  // Sun with glow, moon opposite.
  float3 S = f.sunDir.xyz;
  float sd = max(dot(d, S), 0.0);
  float sunVis = smoothstep(-0.1, 0.05, S.z);
  col += float3(1.0, 0.82, 0.55) * pow(sd, 18.0) * 0.30 * sunVis;
  col += float3(1.0, 0.95, 0.8) * (smoothstep(0.9993, 0.9998, sd) * 4.0) * sunVis * above;
  float md = max(dot(d, -S), 0.0);
  float moonVis = smoothstep(0.0, 0.2, -S.z);
  col = mix(col, float3(0.85, 0.88, 0.95), smoothstep(0.9996, 0.9998, md) * moonVis * above);
  col += float3(0.4, 0.45, 0.6) * pow(md, 40.0) * 0.12 * moonVis;

  // Clouds on a flat layer.
  if (e > 0.01) {
    float2 cp = d.xy / (e + 0.12) * 0.9 + float2(f.fogRange.z * 0.004, 0.0);
    float n = fbm(cp);
    float cover = smoothstep(0.50, 0.78, n) * smoothstep(0.01, 0.18, e);
    float3 cc = mix(float3(0.62, 0.64, 0.70), float3(1.0), saturate(n * 1.3)) * f.lightScale.rgb;
    cc += float3(1.0, 0.7, 0.45) * pow(sd, 8.0) * 0.35 * sunVis;
    col = mix(col, cc, cover * 0.85);
  }
  return float4(col, 1.0);
}
)MSL"
