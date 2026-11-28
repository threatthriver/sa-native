#include "collision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sa {

static inline V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 mul(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

template <typename T>
static T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
static V3 closestOnTri(V3 p, V3 a, V3 b, V3 c) {
  V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;
  V3 bp = sub(p, b);
  float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, mul(ab, d1 / (d1 - d3)));
  V3 cp = sub(p, c);
  float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, mul(ac, d2 / (d2 - d6)));
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
    return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
  float den = 1.0f / (va + vb + vc);
  return add(a, add(mul(ab, vb * den), mul(ac, vc * den)));
}

void ColModel::buildGrid() {
  float ex = mx.x - mn.x, ey = mx.y - mn.y;
  cell = std::max(4.0f, std::max(ex, ey) / 24.0f);
  gw = std::max(1, (int)std::ceil(ex / cell));
  gh = std::max(1, (int)std::ceil(ey / cell));
  grid.assign((size_t)gw * gh, {});
  for (uint32_t t = 0; t < tris.size() / 3; t++) {
    const V3 &a = verts[tris[t * 3]], &b = verts[tris[t * 3 + 1]], &c = verts[tris[t * 3 + 2]];
    float x0 = std::min({a.x, b.x, c.x}), x1 = std::max({a.x, b.x, c.x});
    float y0 = std::min({a.y, b.y, c.y}), y1 = std::max({a.y, b.y, c.y});
    int i0 = std::clamp((int)((x0 - mn.x) / cell), 0, gw - 1), i1 = std::clamp((int)((x1 - mn.x) / cell), 0, gw - 1);
    int j0 = std::clamp((int)((y0 - mn.y) / cell), 0, gh - 1), j1 = std::clamp((int)((y1 - mn.y) / cell), 0, gh - 1);
    for (int i = i0; i <= i1; i++)
      for (int j = j0; j <= j1; j++) grid[(size_t)j * gw + i].push_back(t);
  }
}

// Parses one .col archive (a sequence of COL2/COL3/COL4 entries).
static void parseColArchive(Span s, std::unordered_map<std::string, std::unique_ptr<ColModel>>& out) {
  size_t p = 0;
  while (p + 120 <= s.size) {
    const uint8_t* e = s.data + p;
    if (std::memcmp(e, "COL", 3) != 0) break;
    uint32_t size = rd<uint32_t>(e + 4);
    size_t end = p + 8 + size;
    if (end > s.size || size < 112) break;
    char ver = (char)e[3];
    if (ver == '2' || ver == '3' || ver == '4') {
      char nm[23] = {0};
      std::memcpy(nm, e + 8, 22);
      auto m = std::make_unique<ColModel>();
      m->mn = {rd<float>(e + 32), rd<float>(e + 36), rd<float>(e + 40)};
      m->mx = {rd<float>(e + 44), rd<float>(e + 48), rd<float>(e + 52)};
      uint16_t ns = rd<uint16_t>(e + 72), nb = rd<uint16_t>(e + 74), nf = rd<uint16_t>(e + 76);
      uint32_t flags = rd<uint32_t>(e + 80);
      uint32_t offS = rd<uint32_t>(e + 84), offB = rd<uint32_t>(e + 88), offV = rd<uint32_t>(e + 96),
               offF = rd<uint32_t>(e + 100);
      auto inside = [&](uint32_t off, size_t bytes) { return off + 4 + bytes <= 8 + (size_t)size; };
      if (flags & 2) {
        if (ns && inside(offS, (size_t)ns * 20))
          for (int i = 0; i < ns; i++) {
            const uint8_t* q = e + offS + 4 + i * 20;
            m->spheres.push_back({{rd<float>(q), rd<float>(q + 4), rd<float>(q + 8)}, rd<float>(q + 12)});
          }
        if (nb && inside(offB, (size_t)nb * 28))
          for (int i = 0; i < nb; i++) {
            const uint8_t* q = e + offB + 4 + i * 28;
            m->boxes.push_back({{rd<float>(q), rd<float>(q + 4), rd<float>(q + 8)},
                                {rd<float>(q + 12), rd<float>(q + 16), rd<float>(q + 20)}});
          }
        if (nf && inside(offF, (size_t)nf * 8)) {
          uint32_t maxIdx = 0;
          for (int i = 0; i < nf; i++) {
            const uint8_t* q = e + offF + 4 + i * 8;
            for (int k = 0; k < 3; k++) {
              uint16_t v = rd<uint16_t>(q + k * 2);
              m->tris.push_back(v);
              maxIdx = std::max<uint32_t>(maxIdx, v);
            }
            m->triMat.push_back(q[6]);
          }
          if (inside(offV, (size_t)(maxIdx + 1) * 6)) {
            for (uint32_t i = 0; i <= maxIdx; i++) {
              const uint8_t* q = e + offV + 4 + i * 6;
              m->verts.push_back({rd<int16_t>(q) / 128.f, rd<int16_t>(q + 2) / 128.f, rd<int16_t>(q + 4) / 128.f});
            }
          } else {
            m->tris.clear();
            m->triMat.clear();
          }
        }
      }
      if (!m->tris.empty() || !m->boxes.empty() || !m->spheres.empty()) {
        m->buildGrid();
        out[lower(nm)] = std::move(m);
      }
    }
    p = end;
  }
}

void CollisionWorld::build(const World& w) {
  for (auto& n : w.img.allNames()) {
    if (n.size() < 4 || n.compare(n.size() - 4, 4, ".col") != 0) continue;
    Span s;
    if (w.img.find(n, s)) parseColArchive(s, models_);
  }
  cells_.assign((size_t)kDim * kDim, {});
  for (auto& in : w.instances) {
    if (in.isLod) continue;
    auto d = w.defs.find(in.defId);
    if (d == w.defs.end()) continue;
    auto m = models_.find(d->second.model);
    if (m == models_.end()) continue;
    Inst ci;
    ci.m = m->second.get();
    std::copy(in.pos, in.pos + 3, ci.pos);
    std::copy(in.rot, in.rot + 9, ci.rot);
    ci.wmn = {1e30f, 1e30f, 1e30f};
    ci.wmx = {-1e30f, -1e30f, -1e30f};
    for (int k = 0; k < 8; k++) {
      V3 l = {(k & 1) ? ci.m->mx.x : ci.m->mn.x, (k & 2) ? ci.m->mx.y : ci.m->mn.y, (k & 4) ? ci.m->mx.z : ci.m->mn.z};
      V3 wp = {ci.pos[0] + ci.rot[0] * l.x + ci.rot[3] * l.y + ci.rot[6] * l.z,
               ci.pos[1] + ci.rot[1] * l.x + ci.rot[4] * l.y + ci.rot[7] * l.z,
               ci.pos[2] + ci.rot[2] * l.x + ci.rot[5] * l.y + ci.rot[8] * l.z};
      ci.wmn = {std::min(ci.wmn.x, wp.x), std::min(ci.wmn.y, wp.y), std::min(ci.wmn.z, wp.z)};
      ci.wmx = {std::max(ci.wmx.x, wp.x), std::max(ci.wmx.y, wp.y), std::max(ci.wmx.z, wp.z)};
    }
    uint32_t idx = (uint32_t)insts_.size();
    insts_.push_back(ci);
    int i0 = std::clamp((int)((ci.wmn.x - kOrigin) / kCell), 0, kDim - 1);
    int i1 = std::clamp((int)((ci.wmx.x - kOrigin) / kCell), 0, kDim - 1);
    int j0 = std::clamp((int)((ci.wmn.y - kOrigin) / kCell), 0, kDim - 1);
    int j1 = std::clamp((int)((ci.wmx.y - kOrigin) / kCell), 0, kDim - 1);
    for (int i = i0; i <= i1; i++)
      for (int j = j0; j <= j1; j++) cells_[(size_t)j * kDim + i].push_back(idx);
  }
  std::fprintf(stderr, "collision: %zu models, %zu placed\n", models_.size(), insts_.size());
}

template <typename F>
void CollisionWorld::forNearby(V3 mn, V3 mx, F&& f) const {
  int i0 = std::clamp((int)((mn.x - kOrigin) / kCell), 0, kDim - 1);
  int i1 = std::clamp((int)((mx.x - kOrigin) / kCell), 0, kDim - 1);
  int j0 = std::clamp((int)((mn.y - kOrigin) / kCell), 0, kDim - 1);
  int j1 = std::clamp((int)((mx.y - kOrigin) / kCell), 0, kDim - 1);
  static thread_local std::vector<uint32_t> seen;
  seen.clear();
  for (int i = i0; i <= i1; i++)
    for (int j = j0; j <= j1; j++)
      for (uint32_t idx : cells_[(size_t)j * kDim + i]) {
        const Inst& in = insts_[idx];
        if (in.wmx.x < mn.x || in.wmn.x > mx.x || in.wmx.y < mn.y || in.wmn.y > mx.y || in.wmx.z < mn.z ||
            in.wmn.z > mx.z)
          continue;
        if (i1 > i0 || j1 > j0) {
          if (std::find(seen.begin(), seen.end(), idx) != seen.end()) continue;
          seen.push_back(idx);
        }
        f(in);
      }
}

static inline V3 toLocal(const float* pos, const float* r, V3 w) {
  V3 d = {w.x - pos[0], w.y - pos[1], w.z - pos[2]};
  return {r[0] * d.x + r[1] * d.y + r[2] * d.z, r[3] * d.x + r[4] * d.y + r[5] * d.z,
          r[6] * d.x + r[7] * d.y + r[8] * d.z};
}
static inline V3 dirToWorld(const float* r, V3 l) {
  return {r[0] * l.x + r[3] * l.y + r[6] * l.z, r[1] * l.x + r[4] * l.y + r[7] * l.z,
          r[2] * l.x + r[5] * l.y + r[8] * l.z};
}

bool CollisionWorld::resolveSphere(V3& c, float r, V3& push, float& bestUpZ) const {
  bool any = false;
  V3 start = c;
  forNearby({c.x - r, c.y - r, c.z - r}, {c.x + r, c.y + r, c.z + r}, [&](const Inst& in) {
    const ColModel& m = *in.m;
    V3 l = toLocal(in.pos, in.rot, c);
    if (l.x < m.mn.x - r || l.x > m.mx.x + r || l.y < m.mn.y - r || l.y > m.mx.y + r || l.z < m.mn.z - r ||
        l.z > m.mx.z + r)
      return;
    bool moved = false;
    auto pushOut = [&](V3 q) {
      V3 d = sub(l, q);
      float dist2 = dot(d, d);
      if (dist2 >= r * r || dist2 < 1e-12f) return;
      float dist = std::sqrt(dist2);
      V3 n = mul(d, 1.0f / dist);
      l = add(l, mul(n, r - dist));
      bestUpZ = std::max(bestUpZ, dirToWorld(in.rot, n).z);
      moved = true;
    };
    for (auto& s : m.spheres) {
      V3 d = sub(l, s.c);
      float dist = std::sqrt(dot(d, d));
      if (dist < s.r + r && dist > 1e-6f) {
        V3 n = mul(d, 1.0f / dist);
        l = add(l, mul(n, s.r + r - dist));
        bestUpZ = std::max(bestUpZ, dirToWorld(in.rot, n).z);
        moved = true;
      }
    }
    for (auto& b : m.boxes) {
      V3 q = {std::clamp(l.x, b.mn.x, b.mx.x), std::clamp(l.y, b.mn.y, b.mx.y), std::clamp(l.z, b.mn.z, b.mx.z)};
      if (q.x == l.x && q.y == l.y && q.z == l.z) {
        // Centre inside the box: leave through the nearest face.
        float best = 1e30f;
        V3 n;
        float dx0 = l.x - b.mn.x, dx1 = b.mx.x - l.x, dy0 = l.y - b.mn.y, dy1 = b.mx.y - l.y, dz0 = l.z - b.mn.z,
              dz1 = b.mx.z - l.z;
        struct C {
          float d;
          V3 n;
        } cs[6] = {{dx0, {-1, 0, 0}}, {dx1, {1, 0, 0}}, {dy0, {0, -1, 0}},
                   {dy1, {0, 1, 0}},  {dz0, {0, 0, -1}}, {dz1, {0, 0, 1}}};
        for (auto& k : cs)
          if (k.d < best) best = k.d, n = k.n;
        l = add(l, mul(n, best + r));
        bestUpZ = std::max(bestUpZ, dirToWorld(in.rot, n).z);
        moved = true;
      } else {
        pushOut(q);
      }
    }
    if (!m.tris.empty()) {
      int i0 = std::clamp((int)((l.x - r - m.mn.x) / m.cell), 0, m.gw - 1);
      int i1 = std::clamp((int)((l.x + r - m.mn.x) / m.cell), 0, m.gw - 1);
      int j0 = std::clamp((int)((l.y - r - m.mn.y) / m.cell), 0, m.gh - 1);
      int j1 = std::clamp((int)((l.y + r - m.mn.y) / m.cell), 0, m.gh - 1);
      for (int i = i0; i <= i1; i++)
        for (int j = j0; j <= j1; j++)
          for (uint32_t t : m.grid[(size_t)j * m.gw + i]) {
            const V3 &a = m.verts[m.tris[t * 3]], &b = m.verts[m.tris[t * 3 + 1]], &cc = m.verts[m.tris[t * 3 + 2]];
            if (std::min({a.z, b.z, cc.z}) > l.z + r || std::max({a.z, b.z, cc.z}) < l.z - r) continue;
            pushOut(closestOnTri(l, a, b, cc));
          }
    }
    if (moved) {
      V3 w = dirToWorld(in.rot, l);
      c = {in.pos[0] + w.x, in.pos[1] + w.y, in.pos[2] + w.z};
      any = true;
    }
  });
  push = sub(c, start);
  return any;
}

Hit CollisionWorld::raycast(V3 a, V3 b) const {
  Hit h;
  V3 mn = {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
  V3 mx = {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
  forNearby(mn, mx, [&](const Inst& in) {
    const ColModel& m = *in.m;
    V3 la = toLocal(in.pos, in.rot, a), lb = toLocal(in.pos, in.rot, b);
    V3 d = sub(lb, la);
    auto test = [&](V3 p0, V3 p1, V3 p2, uint8_t mat) {
      V3 e1 = sub(p1, p0), e2 = sub(p2, p0), pv = cross(d, e2);
      float det = dot(e1, pv);
      if (std::fabs(det) < 1e-9f) return;
      float inv = 1 / det;
      V3 tv = sub(la, p0);
      float u = dot(tv, pv) * inv;
      if (u < 0 || u > 1) return;
      V3 qv = cross(tv, e1);
      float v = dot(d, qv) * inv;
      if (v < 0 || u + v > 1) return;
      float t = dot(e2, qv) * inv;
      if (t >= 0 && t < h.t) {
        h.hit = true;
        h.t = t;
        h.material = mat;
        V3 n = cross(e1, e2);
        float l = std::sqrt(dot(n, n));
        n = l > 0 ? mul(n, 1 / l) : V3{0, 0, 1};
        if (dot(n, d) > 0) n = mul(n, -1);
        h.normal = dirToWorld(in.rot, n);
      }
    };
    if (!m.tris.empty()) {
      float x0 = std::min(la.x, lb.x), x1 = std::max(la.x, lb.x), y0 = std::min(la.y, lb.y), y1 = std::max(la.y, lb.y);
      if (x1 < m.mn.x || x0 > m.mx.x || y1 < m.mn.y || y0 > m.mx.y) return;
      int i0 = std::clamp((int)((x0 - m.mn.x) / m.cell), 0, m.gw - 1);
      int i1 = std::clamp((int)((x1 - m.mn.x) / m.cell), 0, m.gw - 1);
      int j0 = std::clamp((int)((y0 - m.mn.y) / m.cell), 0, m.gh - 1);
      int j1 = std::clamp((int)((y1 - m.mn.y) / m.cell), 0, m.gh - 1);
      for (int i = i0; i <= i1; i++)
        for (int j = j0; j <= j1; j++)
          for (uint32_t t : m.grid[(size_t)j * m.gw + i])
            test(m.verts[m.tris[t * 3]], m.verts[m.tris[t * 3 + 1]], m.verts[m.tris[t * 3 + 2]], m.triMat[t]);
    }
    for (auto& bx : m.boxes) {
      // Slab test.
      float t0 = 0, t1 = h.t;
      V3 n0;
      bool ok = true;
      const float o[3] = {la.x, la.y, la.z}, dd[3] = {d.x, d.y, d.z}, lo[3] = {bx.mn.x, bx.mn.y, bx.mn.z},
                  hi[3] = {bx.mx.x, bx.mx.y, bx.mx.z};
      for (int k = 0; k < 3 && ok; k++) {
        if (std::fabs(dd[k]) < 1e-9f) {
          if (o[k] < lo[k] || o[k] > hi[k]) ok = false;
          continue;
        }
        float ta = (lo[k] - o[k]) / dd[k], tb = (hi[k] - o[k]) / dd[k];
        float sgn = -1;
        if (ta > tb) std::swap(ta, tb), sgn = 1;
        if (ta > t0) {
          t0 = ta;
          n0 = {0, 0, 0};
          (&n0.x)[k] = sgn;
        }
        t1 = std::min(t1, tb);
        if (t0 > t1) ok = false;
      }
      if (ok && t0 > 0 && t0 < h.t) {
        h.hit = true;
        h.t = t0;
        h.material = 0;
        h.normal = dirToWorld(in.rot, n0);
      }
    }
  });
  return h;
}

}  // namespace sa
