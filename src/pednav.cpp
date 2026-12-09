#include "pednav.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
namespace sa {
float segDistance2D(float px, float py, float ax, float ay, float bx, float by, float& t) {
  float dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
  t = l2 > 1e-6f ? std::clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.f, 1.f) : 0.f;
  float cx = ax + dx * t - px, cy = ay + dy * t - py;
  return std::sqrt(cx * cx + cy * cy);
}
void PedNav::Grid::build(const std::vector<float>& boxes, size_t n) {
  const size_t cells = (size_t)kDim * kDim;
  start.assign(cells + 1, 0);
  auto cellRange = [&](size_t i, int& x0, int& y0, int& x1, int& y1) {
    const float* b = &boxes[i * 4];
    x0 = std::clamp((int)((b[0] - kOrigin) / kCell), 0, kDim - 1);
    y0 = std::clamp((int)((b[1] - kOrigin) / kCell), 0, kDim - 1);
    x1 = std::clamp((int)((b[2] - kOrigin) / kCell), 0, kDim - 1);
    y1 = std::clamp((int)((b[3] - kOrigin) / kCell), 0, kDim - 1);
  };
  for (size_t i = 0; i < n; i++) {
    int x0, y0, x1, y1;
    cellRange(i, x0, y0, x1, y1);
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) start[(size_t)y * kDim + x + 1]++;
  }
  for (size_t c = 0; c < cells; c++) start[c + 1] += start[c];
  items.assign(start[cells], 0);
  std::vector<uint32_t> fill(start.begin(), start.end() - 1);
  for (size_t i = 0; i < n; i++) {
    int x0, y0, x1, y1;
    cellRange(i, x0, y0, x1, y1);
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) items[fill[(size_t)y * kDim + x]++] = (uint32_t)i;
  }
}
template <typename F>
void PedNav::Grid::query(float x0, float y0, float x1, float y1, F&& f) const {
  if (start.empty()) return;
  int i0 = std::clamp((int)((x0 - kOrigin) / kCell), 0, kDim - 1), i1 = std::clamp((int)((x1 - kOrigin) / kCell), 0, kDim - 1);
  int j0 = std::clamp((int)((y0 - kOrigin) / kCell), 0, kDim - 1), j1 = std::clamp((int)((y1 - kOrigin) / kCell), 0, kDim - 1);
  for (int j = j0; j <= j1; j++)
    for (int i = i0; i <= i1; i++) {
      size_t c = (size_t)j * kDim + i;
      for (uint32_t k = start[c]; k < start[c + 1]; k++) f(items[k]);
    }
}
void PedNav::build(const RoadPaths& rp) {
  auto t0 = std::chrono::steady_clock::now();
  rp_ = &rp;
  segs_.clear();
  roads_.clear();
  // Crossing flags from the files (road crossing, ped light). About 600 ped links that cut a car
  // path line carry no flag (alley mouths, side roads): those get the road-crossing bit below.
  for (int a = 0; a < 64; a++) {
    const PathArea& ar = rp.area(a);
    cross_[a].assign(ar.links.size(), 0);
    for (size_t i = 0; i < ar.links.size() && i < ar.crossing.size(); i++) cross_[a][i] = ar.crossing[i] & 3;
  }
  for (int a = 0; a < 64; a++) {
    const PathArea& ar = rp.area(a);
    for (size_t pi = 0; pi < ar.pedNodes.size(); pi++) {
      const PathNode& n = ar.pedNodes[pi];
      uint16_t id = (uint16_t)(ar.vehNodes.size() + pi);
      for (int k = 0; k < n.linkCount; k++) {
        size_t L = (size_t)n.linkId + k;
        if (L >= ar.links.size()) break;
        PathLink l = ar.links[L];
        if (!rp.validPedNode(l.area, l.node)) continue;
        if (l.area < a || (l.area == a && l.node <= id)) continue;  // each link once
        const PathNode& m = rp.getPedNode(l.area, l.node);
        PedSeg s;
        s.a = {(uint16_t)a, id};
        s.b = {l.area, l.node};
        s.linkA = (uint32_t)L;
        s.cross = cross_[a][L];
        const PathArea& br = rp.area(l.area);
        for (int j = 0; j < m.linkCount; j++) {
          size_t L2 = (size_t)m.linkId + j;
          if (L2 < br.links.size() && br.links[L2].area == a && br.links[L2].node == id) {
            s.linkB = (uint32_t)L2;
            s.cross |= cross_[l.area][L2];
          }
        }
        s.len = std::hypot(m.x - n.x, m.y - n.y);
        s.spawn = std::min((n.flags >> kNodeSpawnShift) & 15, (m.flags >> kNodeSpawnShift) & 15) / 15.f;
        if (s.len > 0.05f) segs_.push_back(s);
      }
    }
    // Car path lines (no boat paths), for the distance-to-road test statistic.
    for (size_t vi = 0; vi < ar.vehNodes.size(); vi++) {
      const PathNode& n = ar.vehNodes[vi];
      if (n.flags & kNodeBoats) continue;
      for (int k = 0; k < n.linkCount; k++) {
        size_t L = (size_t)n.linkId + k;
        if (L >= ar.links.size()) break;
        PathLink l = ar.links[L];
        if (!rp.validVehNode(l.area, l.node)) continue;
        if (l.area < a || (l.area == a && l.node <= vi)) continue;
        const PathNode& m = rp.getVehNode(l.area, l.node);
        if (m.flags & kNodeBoats) continue;
        roads_.push_back({n.x, n.y, n.z, m.x, m.y, m.z});
      }
    }
  }
  std::vector<float> boxes(segs_.size() * 4);
  for (size_t i = 0; i < segs_.size(); i++) {
    const PathNode &p = node(segs_[i].a), &q = node(segs_[i].b);
    boxes[i * 4 + 0] = std::min(p.x, q.x), boxes[i * 4 + 1] = std::min(p.y, q.y);
    boxes[i * 4 + 2] = std::max(p.x, q.x), boxes[i * 4 + 3] = std::max(p.y, q.y);
  }
  segGrid_.build(boxes, segs_.size());
  boxes.assign(roads_.size() * 4, 0);
  for (size_t i = 0; i < roads_.size(); i++) {
    const RoadSeg& r = roads_[i];
    boxes[i * 4 + 0] = std::min(r.ax, r.bx), boxes[i * 4 + 1] = std::min(r.ay, r.by);
    boxes[i * 4 + 2] = std::max(r.ax, r.bx), boxes[i * 4 + 3] = std::max(r.ay, r.by);
  }
  roadGrid_.build(boxes, roads_.size());
  size_t crossings = 0, lit = 0, unflagged = 0;
  for (PedSeg& sg : segs_) {
    bool flagged = sg.cross & kPedCrossRoad;
    const PathNode &p = node(sg.a), &q = node(sg.b);
    auto orient = [](float ax, float ay, float bx, float by, float cx, float cy) {
      return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    };
    roadGrid_.query(std::min(p.x, q.x), std::min(p.y, q.y), std::max(p.x, q.x), std::max(p.y, q.y), [&](uint32_t i) {
      const RoadSeg& r = roads_[i];
      float o1 = orient(p.x, p.y, q.x, q.y, r.ax, r.ay), o2 = orient(p.x, p.y, q.x, q.y, r.bx, r.by);
      float o3 = orient(r.ax, r.ay, r.bx, r.by, p.x, p.y), o4 = orient(r.ax, r.ay, r.bx, r.by, q.x, q.y);
      if ((o1 > 0) == (o2 > 0) || (o3 > 0) == (o4 > 0)) return;
      float t = o3 / (o3 - o4), u = o1 / (o1 - o2);  // along the ped link, along the road
      if (std::fabs(p.z + (q.z - p.z) * t - (r.az + (r.bz - r.az) * u)) > 3.f) return;  // bridge over or under
      sg.cross |= kPedCrossRoad;
    });
    if (!flagged && (sg.cross & kPedCrossRoad)) unflagged++;
    if (sg.cross & kPedCrossRoad) crossings++;
    if (sg.cross & kPedCrossLight) lit++;
    cross_[sg.a.area][sg.linkA] = sg.cross;
    if (sg.linkB != UINT32_MAX) cross_[sg.b.area][sg.linkB] = sg.cross;
  }
  // Dead-end stubs: peel leaves off repeatedly, as long as the peeled chain stays under 30 m.
  std::vector<uint8_t> deg[64];
  std::vector<float> chain[64];
  std::vector<PedNodeRef> queue;
  for (int a = 0; a < 64; a++) {
    const PathArea& ar = rp.area(a);
    stub_[a].assign(ar.pedNodes.size(), 0);
    deg[a].assign(ar.pedNodes.size(), 0);
    chain[a].assign(ar.pedNodes.size(), 0.f);
    for (size_t pi = 0; pi < ar.pedNodes.size(); pi++) {
      PedNodeRef r{(uint16_t)a, (uint16_t)(ar.vehNodes.size() + pi)};
      PedNeighbour nb[16];
      deg[a][pi] = (uint8_t)neighbours(r, nb, 16);
      if (deg[a][pi] == 1) queue.push_back(r);
    }
  }
  size_t stubs = 0;
  while (!queue.empty()) {
    PedNodeRef r = queue.back();
    queue.pop_back();
    size_t pi = r.node - rp.area(r.area).vehNodes.size();
    if (stub_[r.area][pi]) continue;
    stub_[r.area][pi] = 1;
    stubs++;
    PedNeighbour nb[16];
    int c = neighbours(r, nb, 16);
    const PathNode& n = node(r);
    for (int k = 0; k < c; k++) {
      size_t pj = nb[k].n.node - rp.area(nb[k].n.area).vehNodes.size();
      if (stub_[nb[k].n.area][pj]) continue;
      const PathNode& m = node(nb[k].n);
      float len = chain[r.area][pi] + std::hypot(m.x - n.x, m.y - n.y);
      chain[nb[k].n.area][pj] = std::max(chain[nb[k].n.area][pj], len);
      if (deg[nb[k].n.area][pj] > 0) deg[nb[k].n.area][pj]--;
      if (deg[nb[k].n.area][pj] == 1 && len < 30.f) queue.push_back(nb[k].n);
    }
  }
  std::fprintf(stderr,
               "pednav: %zu ped segments (%zu cross a road: %zu at ped lights, %zu found from the geometry), %zu car path "
               "lines, %zu dead-end stub nodes (%.1f ms)\n",
               segs_.size(), crossings, lit, unflagged, roads_.size(), stubs,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
int PedNav::neighbours(PedNodeRef r, PedNeighbour* out, int max) const {
  if (!rp_ || !rp_->validPedNode(r.area, r.node)) return 0;
  const PathArea& ar = rp_->area(r.area);
  const PathNode& n = node(r);
  int c = 0;
  for (int k = 0; k < n.linkCount && c < max; k++) {
    size_t L = (size_t)n.linkId + k;
    if (L >= ar.links.size()) break;
    PathLink l = ar.links[L];
    if (!rp_->validPedNode(l.area, l.node)) continue;
    PedNodeRef m{l.area, l.node};
    bool dup = m == r;
    for (int j = 0; j < c && !dup; j++) dup = out[j].n == m;
    if (dup) continue;
    out[c].n = m;
    out[c].cross = L < cross_[r.area].size() ? cross_[r.area][L] : 0;
    c++;
  }
  return c;
}
bool PedNav::isStub(PedNodeRef r) const {
  if (!rp_ || !rp_->validPedNode(r.area, r.node)) return false;
  return stub_[r.area][r.node - rp_->area(r.area).vehNodes.size()] != 0;
}
int PedNav::nearestSegment(float x, float y, float z, float maxDist, float zTol, bool skipCrossings, float& t,
                           float& dist) const {
  int best = -1;
  dist = maxDist;
  segGrid_.query(x - maxDist, y - maxDist, x + maxDist, y + maxDist, [&](uint32_t i) {
    const PedSeg& s = segs_[i];
    if (skipCrossings && (s.cross & kPedCrossRoad)) return;
    const PathNode &p = node(s.a), &q = node(s.b);
    float tt, d = segDistance2D(x, y, p.x, p.y, q.x, q.y, tt);
    if (d >= dist) return;
    if (std::fabs(p.z + (q.z - p.z) * tt - z) > zTol) return;
    dist = d, t = tt, best = (int)i;
  });
  return best;
}
void PedNav::segmentsNear(float x, float y, float r, std::vector<int>& out) const {
  out.clear();
  segGrid_.query(x - r, y - r, x + r, y + r, [&](uint32_t i) { out.push_back((int)i); });
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
}
float PedNav::roadDistance(float x, float y, float z, float maxDist) const {
  float best = maxDist;
  roadGrid_.query(x - maxDist, y - maxDist, x + maxDist, y + maxDist, [&](uint32_t i) {
    const RoadSeg& r = roads_[i];
    float t, d = segDistance2D(x, y, r.ax, r.ay, r.bx, r.by, t);
    if (d < best && std::fabs(r.az + (r.bz - r.az) * t - z) < 4.f) best = d;
  });
  return best;
}
}  // namespace sa
