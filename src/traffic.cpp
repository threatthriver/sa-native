#include "traffic.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iterator>
namespace sa {
namespace {
// Lane width. Measured with sideways collision rays at every navi node: the kerbs of 1+1 lane roads
// sit 5.25 m (median) either side of the node line, 2-lane one-way roads are ~10.5 m wide and
// centred on it, so lanes are ~5 m wide; roads with a navi width get a median of about 0.75*width.
constexpr float kLane = 5.0f;
constexpr float kTwoPi = 6.2831853f;
constexpr float kMaxSteer = 0.61f;  // ~35 degrees of front-wheel angle
constexpr float kSteerRate = 1.3f;  // rad/s
constexpr float kComfortBrake = 3.0f;
constexpr float kEmergencyBrake = 8.0f;
constexpr float kAmberStop = 4.5f;  // stop on amber when this deceleration is enough
constexpr float kLevelProb[4] = {1.0f, 0.7f, 0.45f, 0.25f};  // node traffic level 0 full .. 3 low
inline float sq(float v) { return v * v; }
inline float pow4(float v) { return sq(sq(v)); }
inline float wrapPi(float a) { return std::remainder(a, kTwoPi); }
inline uint32_t nodeKey(uint16_t a, uint16_t n) { return (uint32_t)a << 16 | n; }
inline float U01(std::mt19937& r) { return std::uniform_real_distribution<float>(0.f, 1.f)(r); }
// Signed gap between two car footprints (negative = overlapping).
struct Box {
  float x, y, hw, hl, ang;
};
void corners(const Box& b, float c[4][2]) {
  float fx = -std::sin(b.ang), fy = std::cos(b.ang), rx = fy, ry = -fx;
  for (int i = 0; i < 4; i++) {
    float sf = (i & 1) ? 1.f : -1.f, sr = (i & 2) ? 1.f : -1.f;
    if (i >= 2) sf = -sf;  // keep the corners in order around the box
    c[i][0] = b.x + fx * b.hl * sf + rx * b.hw * sr;
    c[i][1] = b.y + fy * b.hl * sf + ry * b.hw * sr;
  }
}
float boxGap(const Box& a, const Box& b) {
  float ca[4][2], cb[4][2];
  corners(a, ca), corners(b, cb);
  // Separating axes.
  bool separated = false;
  const Box* bs[2] = {&a, &b};
  for (int k = 0; k < 4 && !separated; k++) {
    float ang = bs[k / 2]->ang;
    float ax = (k & 1) ? std::cos(ang) : -std::sin(ang), ay = (k & 1) ? std::sin(ang) : std::cos(ang);
    float a0 = 1e30f, a1 = -1e30f, b0 = 1e30f, b1 = -1e30f;
    for (int i = 0; i < 4; i++) {
      float pa = ca[i][0] * ax + ca[i][1] * ay, pb = cb[i][0] * ax + cb[i][1] * ay;
      a0 = std::min(a0, pa), a1 = std::max(a1, pa), b0 = std::min(b0, pb), b1 = std::max(b1, pb);
    }
    if (a1 < b0 || b1 < a0) separated = true;
  }
  if (!separated) return -1.f;
  auto ptSeg = [](float px, float py, const float* p, const float* q) {
    float dx = q[0] - p[0], dy = q[1] - p[1], l2 = dx * dx + dy * dy;
    float t = l2 > 1e-8f ? std::clamp(((px - p[0]) * dx + (py - p[1]) * dy) / l2, 0.f, 1.f) : 0.f;
    return std::hypot(p[0] + dx * t - px, p[1] + dy * t - py);
  };
  float best = 1e30f;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) {
      best = std::min(best, ptSeg(ca[i][0], ca[i][1], cb[j], cb[(j + 1) & 3]));
      best = std::min(best, ptSeg(cb[i][0], cb[i][1], ca[j], ca[(j + 1) & 3]));
    }
  return best;
}
}  // namespace

void TrafficSim::init(const RoadPaths* paths, std::function<int(float, float)> cityAt) {
  paths_ = paths;
  cityAt_ = std::move(cityAt);
}

bool TrafficSim::visible(const TrafficView& v, float x, float y, float z, float radius) const {
  float dx = x - v.cx, dy = y - v.cy, dz = z - v.cz;
  float d = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (d < radius + 6.f) return true;
  return dx * v.fx + dy * v.fy + dz * v.fz > d * v.cosHalf - radius;
}

bool TrafficSim::drivable(const PathNode& n) const {
  return n.floodFill == 1 && !(n.flags & (kNodeBoats | kNodeEmergencyOnly));
}

// Lanes, width and signal of the road from node A to node B, as seen driving from A to B.
bool TrafficSim::segment(uint16_t aA, uint16_t aN, uint16_t bA, uint16_t bN, SegInfo& si) const {
  if (!paths_->validVehNode(aA, aN) || !paths_->validVehNode(bA, bN)) return false;
  const PathArea& ar = paths_->area(aA);
  const PathNode& A = ar.vehNodes[aN];
  const PathNode& B = paths_->getVehNode(bA, bN);
  int li = -1;
  for (int k = 0; k < A.linkCount; k++) {
    uint32_t idx = (uint32_t)A.linkId + k;
    if (idx >= ar.links.size()) break;
    if (ar.links[idx].area == bA && ar.links[idx].node == bN) {
      li = (int)idx;
      break;
    }
  }
  if (li < 0) return false;
  si = SegInfo();
  si.toward = si.against = 1;
  si.width = A.width;
  si.highway = (A.flags & kNodeHighway) && (B.flags & kNodeHighway);
  if (const NaviNode* nv = paths_->naviForLink(aA, (uint32_t)li)) {
    // Navi lanes: "right" lanes drive along the navi direction, "left" lanes against it. Its
    // traffic light sits at the target node end when lightSameDir is set, else at the other end
    // (checked against the junction ends of all 1689 signalled navis).
    bool along = nv->dirX * (B.x - A.x) + nv->dirY * (B.y - A.y) >= 0;
    si.toward = along ? nv->rightLanes : nv->leftLanes;
    si.against = along ? nv->leftLanes : nv->rightLanes;
    si.width = nv->width;
    bool lightAtB = along ? nv->lightSameDir : !nv->lightSameDir;
    if (nv->lightPhase && lightAtB) si.light = nv->lightPhase;
  }
  return true;
}

float TrafficSim::halfRoad(const SegInfo& si) const {
  if (si.toward > 0 && si.against > 0) return std::max(si.toward, si.against) * kLane + 0.75f * si.width;
  return std::max(si.toward, si.against) * kLane * 0.5f + 0.5f * si.width;
}

uint32_t TrafficSim::clusterOf(uint16_t area, uint16_t node) {
  uint32_t k0 = nodeKey(area, node);
  auto it = clusterCache_.find(k0);
  if (it != clusterCache_.end()) return it->second;
  const PathNode& n0 = paths_->getVehNode(area, node);
  if (n0.linkCount <= 2) return clusterCache_[k0] = 0;
  // Junction nodes linked by short segments (divided roads crossing) form one junction.
  std::vector<uint32_t> members{k0}, stack{k0};
  while (!stack.empty() && members.size() < 12) {
    uint32_t k = stack.back();
    stack.pop_back();
    uint16_t a = (uint16_t)(k >> 16), nn = (uint16_t)(k & 0xFFFF);
    const PathArea& ar = paths_->area(a);
    const PathNode& n = ar.vehNodes[nn];
    for (int l = 0; l < n.linkCount; l++) {
      uint32_t idx = (uint32_t)n.linkId + l;
      if (idx >= ar.links.size()) break;
      PathLink lk = ar.links[idx];
      if (!paths_->validVehNode(lk.area, lk.node)) continue;
      const PathNode& m = paths_->getVehNode(lk.area, lk.node);
      if (m.linkCount <= 2 || std::hypot(m.x - n.x, m.y - n.y) > 16.f) continue;
      uint32_t km = nodeKey(lk.area, lk.node);
      if (std::find(members.begin(), members.end(), km) != members.end()) continue;
      members.push_back(km);
      stack.push_back(km);
    }
  }
  uint32_t id = *std::min_element(members.begin(), members.end()) + 1;
  for (uint32_t m : members) clusterCache_[m] = id;
  return id;
}

// Half width of the road crossing our way at junction node j (travel direction ux, uy).
float TrafficSim::crossHalf(const TrafficNode& j, float ux, float uy, const TrafficNode* skipA, const TrafficNode* skipB) const {
  const PathArea& ar = paths_->area(j.area);
  const PathNode& n = ar.vehNodes[j.node];
  float perp = 0, any = 0;
  for (int l = 0; l < n.linkCount; l++) {
    uint32_t idx = (uint32_t)n.linkId + l;
    if (idx >= ar.links.size()) break;
    PathLink lk = ar.links[idx];
    if (skipA && skipA->real && lk.area == skipA->area && lk.node == skipA->node) continue;
    if (skipB && skipB->real && lk.area == skipB->area && lk.node == skipB->node) continue;
    if (!paths_->validVehNode(lk.area, lk.node)) continue;
    const PathNode& m = paths_->getVehNode(lk.area, lk.node);
    float dx = m.x - n.x, dy = m.y - n.y, L = std::hypot(dx, dy);
    if (L < 0.5f) continue;
    SegInfo si;
    if (!segment(j.area, j.node, lk.area, lk.node, si)) continue;
    float h = halfRoad(si);
    if (std::fabs((dx * ux + dy * uy) / L) < 0.75f) perp = std::max(perp, h);
    any = std::max(any, h);
  }
  return perp > 0 ? perp : (any > 0 ? any : 4.f);
}

void TrafficSim::setSegment(TrafficNode& from, const SegInfo& si, int lane) {
  from.lanes = std::max<uint8_t>(1, si.toward);
  from.oppLanes = si.against;
  from.width = si.width;
  from.light = si.light;
  from.lane = (uint8_t)std::clamp(lane, 0, from.lanes - 1);
  // Right-hand traffic: on two-way roads our lanes start at the centre line (plus the median),
  // one-way roads are centred on the node line.
  if (si.against > 0) from.laneOff = 0.75f * si.width + (from.lane + 0.5f) * kLane;
  else from.laneOff = (from.lane - 0.5f * (from.lanes - 1)) * kLane;
  if (si.highway) from.cruise = 26.f;
  else if (cityAt_ && cityAt_(from.x, from.y) > 0) from.cruise = from.lanes >= 2 ? 15.5f : 13.5f;
  else from.cruise = 19.f;
}

TrafficNode TrafficSim::makeNode(uint16_t area, uint16_t node) {
  TrafficNode n;
  const PathNode& p = paths_->getVehNode(area, node);
  n.area = area, n.node = node;
  n.x = p.x, n.y = p.y, n.z = p.z;
  n.links = p.linkCount;
  n.cluster = clusterOf(area, node);
  return n;
}

// Appends the next node: never back the way we came, never against one-way lanes, prefers
// going straight on. A node with no way on becomes a dead end.
bool TrafficSim::extendRoute(TrafficAgent& a) {
  if (a.route.empty() || a.route.back().deadEnd) return false;
  size_t li = a.route.size() - 1;
  const TrafficNode before = li >= 1 ? a.route[li - 1] : a.prev;
  TrafficNode& last = a.route[li];
  float inx = last.x - before.x, iny = last.y - before.y, inl = std::hypot(inx, iny);
  if (inl < 0.01f) inx = 0, iny = 1, inl = 1;
  inx /= inl, iny /= inl;
  const PathArea& ar = paths_->area(last.area);
  const PathNode& n = ar.vehNodes[last.node];
  struct Cand {
    PathLink lk;
    SegInfo si;
    float w, turn;
  } cands[16];
  int nc = 0;
  float wsum = 0;
  for (int l = 0; l < n.linkCount && nc < 16; l++) {
    uint32_t idx = (uint32_t)n.linkId + l;
    if (idx >= ar.links.size()) break;
    PathLink lk = ar.links[idx];
    if (!paths_->validVehNode(lk.area, lk.node)) continue;  // ped nodes too
    if (before.real && lk.area == before.area && lk.node == before.node) continue;
    const PathNode& m = paths_->getVehNode(lk.area, lk.node);
    if (!drivable(m)) continue;
    SegInfo si;
    if (!segment(last.area, last.node, lk.area, lk.node, si) || si.toward == 0) continue;
    float ox = m.x - n.x, oy = m.y - n.y, ol = std::hypot(ox, oy);
    if (ol < 0.3f) continue;
    ox /= ol, oy /= ol;
    float c = inx * ox + iny * oy;
    if (c < -0.6f) continue;  // a hairpin back: not a turn a car takes at a junction
    float w = c > 0.85f ? 3.f : 1.f;
    cands[nc++] = {lk, si, w, inx * oy - iny * ox};
    wsum += w;
  }
  if (nc == 0) {
    last.deadEnd = true;
    return false;
  }
  float r = U01(rng_) * wsum;
  int pick = 0;
  for (; pick < nc - 1; pick++) {
    r -= cands[pick].w;
    if (r <= 0) break;
  }
  const Cand& c = cands[pick];
  // Lane: turn into the nearest lane, keep the lane when going straight.
  int lane = c.turn > 0.5f ? 0 : (c.turn < -0.5f ? c.si.toward - 1 : std::min<int>(before.lane, c.si.toward - 1));
  setSegment(last, c.si, lane);
  TrafficNode nn = makeNode(c.lk.area, c.lk.node);
  a.route.push_back(nn);
  return true;
}

void TrafficSim::ensureRoute(TrafficAgent& a) {
  if (a.route.size() < 2) return;
  float need = std::max(80.f, a.speed * a.speed / (2 * 1.5f) + 45.f);
  float have = std::hypot(a.route[1].x - a.x, a.route[1].y - a.y);
  for (size_t i = 1; i + 1 < a.route.size(); i++)
    have += std::hypot(a.route[i + 1].x - a.route[i].x, a.route[i + 1].y - a.route[i].y);
  bool changed = false;
  while (have < need && a.route.size() < 32) {
    size_t k = a.route.size() - 1;
    if (!extendRoute(a)) break;
    have += std::hypot(a.route[k + 1].x - a.route[k].x, a.route[k + 1].y - a.route[k].y);
    changed = true;
  }
  if (changed || a.path.empty()) {
    buildPath(a);
    project(a, true);
  }
}

// Lane centre line along the route: straight lane lines joined at each node by a circular arc
// whose size keeps the arc within ~2.4 m (right turns) / ~3.8 m (left turns) of the lanes'
// corner point, and within half of each neighbouring straight. Lane-count changes become short
// diagonal shifts. The path starts at the middle of segment 0.
void TrafficSim::buildPath(TrafficAgent& a) {
  const int K = (int)a.route.size();
  a.path.clear();
  a.crossings.clear();
  a.apexS.assign(K, 0.f), a.tinS.assign(K, 0.f), a.toutS.assign(K, 0.f);
  if (K < 2) return;
  auto N = [&](int i) -> const TrafficNode& { return i < 0 ? a.prev : a.route[i]; };
  // Segment j (node j -> node j+1) for j = -1..K-2, stored at j + 1.
  std::vector<float> ux(K), uy(K), len(K), off(K);
  for (int j = -1; j <= K - 2; j++) {
    const TrafficNode &p = N(j), &q = N(j + 1);
    float dx = q.x - p.x, dy = q.y - p.y, L = std::hypot(dx, dy);
    if (L < 0.05f) {
      dx = j >= 0 ? ux[j] : 0.f, dy = j >= 0 ? uy[j] : 1.f, L = 0.05f;
      ux[j + 1] = dx, uy[j + 1] = dy;
    } else {
      ux[j + 1] = dx / L, uy[j + 1] = dy / L;
    }
    len[j + 1] = L;
    off[j + 1] = p.laneOff;
  }
  struct Corner {
    float ein[2], eout[2];  // where the curve is measured from on the incoming / outgoing lane line
    float t = 0, th = 0, cr = 0;
    bool shift = false;
  };
  std::vector<Corner> C(K);
  for (int i = 0; i < K; i++) {
    const TrafficNode& n = N(i);
    float u1x = ux[i], u1y = uy[i];
    float p1x = n.x + u1y * off[i], p1y = n.y - u1x * off[i];
    Corner& c = C[i];
    if (i == K - 1) {
      c.ein[0] = c.eout[0] = p1x, c.ein[1] = c.eout[1] = p1y;
      continue;
    }
    float u2x = ux[i + 1], u2y = uy[i + 1];
    float p2x = n.x + u2y * off[i + 1], p2y = n.y - u2x * off[i + 1];
    float cr = u1x * u2y - u1y * u2x, dt = u1x * u2x + u1y * u2y;
    float th = std::atan2(std::fabs(cr), dt);
    bool arc = std::fabs(cr) > 0.02f && dt > -0.95f;
    float cx = 0, cy = 0;
    if (arc) {
      float along = ((p2x - p1x) * u2y - (p2y - p1y) * u2x) / cr;
      cx = p1x + along * u1x, cy = p1y + along * u1y;
      if (std::hypot(cx - n.x, cy - n.y) > 14.f) arc = false;
    }
    if (arc) {
      float emax = th > 0.6f ? (cr > 0 ? 3.8f : 2.4f) : 2.0f;
      float R = emax / (1.f / std::cos(th * 0.5f) - 1.f);
      c.t = R * std::tan(th * 0.5f);
      c.th = th, c.cr = cr;
      c.ein[0] = c.eout[0] = cx, c.ein[1] = c.eout[1] = cy;
    } else {
      float d = std::hypot(p2x - p1x, p2y - p1y);
      c.shift = d > 0.1f;
      c.t = c.shift ? std::clamp(d * 4.f, 3.f, 12.f) : 0.f;
      c.ein[0] = p1x, c.ein[1] = p1y, c.eout[0] = p2x, c.eout[1] = p2y;
    }
  }
  // Neighbouring curves share each straight.
  for (int i = 0; i < K; i++) {
    float din = i == 0 ? len[0] : (C[i].ein[0] - C[i - 1].eout[0]) * ux[i] + (C[i].ein[1] - C[i - 1].eout[1]) * uy[i];
    float dout = i == K - 1 ? 1e9f : (C[i + 1].ein[0] - C[i].eout[0]) * ux[i + 1] + (C[i + 1].ein[1] - C[i].eout[1]) * uy[i + 1];
    C[i].t = std::max(0.f, std::min({C[i].t, 0.5f * din, 0.5f * dout}));
  }
  auto tin = [&](int i, float& x, float& y) {
    x = C[i].ein[0] - C[i].t * ux[i], y = C[i].ein[1] - C[i].t * uy[i];
  };
  auto tout = [&](int i, float& x, float& y) {
    if (i == K - 1) x = C[i].eout[0], y = C[i].eout[1];
    else x = C[i].eout[0] + C[i].t * ux[i + 1], y = C[i].eout[1] + C[i].t * uy[i + 1];
  };
  auto zOn = [&](int j, float x, float y) {  // z interpolated along segment j's chord
    const TrafficNode &p = N(j), &q = N(j + 1);
    float f = std::clamp(((x - p.x) * ux[j + 1] + (y - p.y) * uy[j + 1]) / std::max(len[j + 1], 0.05f), 0.f, 1.f);
    return p.z + (q.z - p.z) * f;
  };
  float ox, oy, ix, iy;
  tout(0, ox, oy);
  tin(1, ix, iy);
  float sx = 0.5f * (ox + ix), sy = 0.5f * (oy + iy), s = 0;
  float startHalf = std::hypot(sx - ox, sy - oy);
  a.path.push_back({sx, sy, zOn(0, sx, sy), 0.f, 0.f, 0});
  auto straightTo = [&](float x, float y, int seg) {
    TrafficPathPt last = a.path.back();
    float dx = x - last.x, dy = y - last.y, L = std::hypot(dx, dy);
    if (L < 0.05f) return;  // no zero-length pieces: they have no direction
    int n = std::max(1, (int)std::ceil(L / 2.0f));
    for (int k = 1; k <= n; k++) {
      float f = (float)k / n, px = last.x + dx * f, py = last.y + dy * f;
      a.path.push_back({px, py, zOn(seg, px, py), last.s + L * f, 0.f, (int16_t)seg});
    }
    s = a.path.back().s;
  };
  float arcLen0 = C[0].shift ? 2 * C[0].t : (C[0].th > 0.02f && C[0].t > 0.05f ? C[0].t / std::tan(C[0].th * 0.5f) * C[0].th : 0.f);
  a.toutS[0] = -startHalf;
  a.tinS[0] = -startHalf - arcLen0;
  a.apexS[0] = -startHalf - 0.5f * arcLen0;
  for (int i = 1; i < K; i++) {
    tin(i, ix, iy);
    straightTo(ix, iy, i - 1);
    a.tinS[i] = s;
    const Corner& c = C[i];
    if (i < K - 1 && !c.shift && c.th > 0.02f && c.t > 0.05f) {
      float R = c.t / std::tan(c.th * 0.5f);
      float sg = c.cr > 0 ? 1.f : -1.f;  // + left turn
      float nx = -uy[i] * sg, ny = ux[i] * sg;  // towards the arc centre
      float ccx = ix + nx * R, ccy = iy + ny * R;
      float phi0 = std::atan2(iy - ccy, ix - ccx);
      int steps = std::max(2, (int)std::ceil(c.th / 0.12f));
      float z = N(i).z;
      for (int k = 1; k <= steps; k++) {
        float phi = phi0 + sg * c.th * k / steps;
        a.path.push_back({ccx + R * std::cos(phi), ccy + R * std::sin(phi), z, s + R * c.th * k / steps, 1.f / R, (int16_t)i});
      }
      a.apexS[i] = s + 0.5f * R * c.th;
      s = a.path.back().s;
    } else if (i < K - 1 && c.shift && c.t > 0.05f) {
      tout(i, ox, oy);
      straightTo(ox, oy, i);
      a.apexS[i] = 0.5f * (a.tinS[i] + s);
    } else {
      a.apexS[i] = s;
    }
    a.toutS[i] = s;
  }
  a.popS = K >= 3 ? 0.5f * (a.toutS[1] + a.tinS[2]) : 1e9f;
  // Junctions on the way.
  for (int i = 0; i < K; i++) {
    uint32_t cl = a.route[i].cluster;
    if (!cl) continue;
    if (!a.crossings.empty() && a.crossings.back().cluster == cl && a.crossings.back().last == i - 1) {
      a.crossings.back().last = i;
      continue;
    }
    TrafficCrossing cr;
    cr.cluster = cl, cr.first = cr.last = i;
    a.crossings.push_back(cr);
  }
  for (TrafficCrossing& cr : a.crossings) {
    int f = cr.first, l = cr.last;
    const TrafficNode& nf = a.route[f];
    cr.light = N(f - 1).light;
    if (!cr.light && f - 2 >= -1 && std::hypot(N(f - 1).x - nf.x, N(f - 1).y - nf.y) < 12.f) cr.light = N(f - 2).light;
    // Stop line: clear of the crossing road; at signals also clear of the pedestrian crossing
    // (seen ~5-9 m from the node on 1+1 lane streets downtown).
    float sd = std::clamp(crossHalf(nf, ux[f], uy[f], &N(f - 1), f + 1 < K ? &a.route[f + 1] : nullptr) + (cr.light ? 4.0f : 1.5f), 3.5f, 16.f);
    float tx, ty;
    tin(f, tx, ty);
    cr.stopS = a.tinS[f] + (nf.x - tx) * ux[f] + (nf.y - ty) * uy[f] - sd;
    const TrafficNode& nl = a.route[l];
    float eux = l + 1 < K ? ux[l + 1] : ux[l], euy = l + 1 < K ? uy[l + 1] : uy[l];
    float ed = crossHalf(nl, eux, euy, l + 1 < K ? &a.route[l + 1] : nullptr, &N(l - 1)) + 0.5f;
    tout(l, tx, ty);
    cr.exitS = a.toutS[l] + ed - ((tx - nl.x) * eux + (ty - nl.y) * euy);
  }
}

void TrafficSim::project(TrafficAgent& a, bool full) {
  int n = (int)a.path.size();
  if (n < 2) {
    a.pathS = 0, a.latErr = 0, a.headErr = 0, a.pathIdx = 0;
    return;
  }
  int i0 = full ? 0 : std::max(0, a.pathIdx - 4), i1 = full ? n - 2 : std::min(n - 2, a.pathIdx + 24);
  float best = 1e30f, bt = 0;
  int bi = i0;
  for (int i = i0; i <= i1; i++) {
    const TrafficPathPt &p = a.path[i], &q = a.path[i + 1];
    float dx = q.x - p.x, dy = q.y - p.y, l2 = dx * dx + dy * dy;
    float t = l2 > 1e-6f ? std::clamp(((a.x - p.x) * dx + (a.y - p.y) * dy) / l2, 0.f, 1.f) : 0.f;
    float d2 = sq(p.x + dx * t - a.x) + sq(p.y + dy * t - a.y);
    if (d2 < best) best = d2, bi = i, bt = t;
  }
  if (!full && best > 25.f) {
    project(a, true);
    return;
  }
  a.pathIdx = bi;
  const TrafficPathPt &p = a.path[bi], &q = a.path[bi + 1];
  float dx = q.x - p.x, dy = q.y - p.y, l = std::max(1e-4f, std::hypot(dx, dy));
  a.pathS = p.s + (q.s - p.s) * bt;
  float tx = dx / l, ty = dy / l;
  a.latErr = tx * (a.y - p.y) - ty * (a.x - p.x);  // + = left of the lane line
  a.headErr = wrapPi(a.angle - std::atan2(-tx, ty));
}

void TrafficSim::pointAt(const TrafficAgent& a, float s, float& x, float& y, float& z, float& tx, float& ty) const {
  const auto& P = a.path;
  int n = (int)P.size();
  if (n < 2) {
    x = a.x, y = a.y, z = a.groundZ, tx = -std::sin(a.angle), ty = std::cos(a.angle);
    return;
  }
  int lo = 0, hi = n - 1;
  if (s >= P[n - 1].s) lo = n - 2;
  else
    while (hi - lo > 1) {
      int mid = (lo + hi) / 2;
      if (P[mid].s <= s) lo = mid;
      else hi = mid;
    }
  const TrafficPathPt &p = P[lo], &q = P[lo + 1];
  float L = q.s - p.s, t = L > 1e-4f ? (s - p.s) / L : 0.f;
  x = p.x + (q.x - p.x) * t, y = p.y + (q.y - p.y) * t, z = p.z + (q.z - p.z) * std::clamp(t, 0.f, 1.f);
  float dx = q.x - p.x, dy = q.y - p.y, l = std::max(1e-4f, std::hypot(dx, dy));
  tx = dx / l, ty = dy / l;
}

// Nearest point of the path ahead (from the car's own position up to sMax) to (bx, by): path s,
// signed distance (+ = left), the tangent there and the path's height.
bool TrafficSim::projectOn(const TrafficAgent& a, float bx, float by, float sMax, float& sB, float& lat, float& tx, float& ty,
                           float& pz) const {
  int n = (int)a.path.size();
  float best = 1e30f, bt = 0;
  int bi = -1;
  for (int i = std::max(0, a.pathIdx); i < n - 1 && a.path[i].s < sMax; i++) {
    const TrafficPathPt &p = a.path[i], &q = a.path[i + 1];
    float ex = q.x - p.x, ey = q.y - p.y, l2 = ex * ex + ey * ey;
    float t = l2 > 1e-6f ? std::clamp(((bx - p.x) * ex + (by - p.y) * ey) / l2, 0.f, 1.f) : 0.f;
    float d2 = sq(p.x + ex * t - bx) + sq(p.y + ey * t - by);
    if (d2 < best) best = d2, bi = i, bt = t;
  }
  if (bi < 0) return false;
  const TrafficPathPt &p = a.path[bi], &q = a.path[bi + 1];
  float ex = q.x - p.x, ey = q.y - p.y, l = std::max(1e-4f, std::hypot(ex, ey));
  tx = ex / l, ty = ey / l;
  lat = std::copysign(std::sqrt(best), (bx - p.x) * -ty + (by - p.y) * tx);  // to the nearest point, not the line extended
  sB = p.s + (q.s - p.s) * bt;
  pz = p.z + (q.z - p.z) * bt;
  return true;
}

// Sideways shift (+ = left) of the way we drive at path s while going round something.
float TrafficSim::passOffAt(const TrafficAgent& a, float s) const {
  if (a.passOff == 0.f) return 0.f;
  auto sm = [](float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3 - 2 * x);
  };
  return a.passOff * sm((s - a.passS0) / a.passUp) * (1.f - sm((s - (a.passS1 - 7.f)) / 7.f));
}

// Looks along the planned path (not just straight ahead) for the nearest car, person or obstacle
// whose footprint reaches into our lane.
bool TrafficSim::leader(const TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst,
                        float range, TrafficLead& ld) const {
  float fx = -std::sin(a.angle), fy = std::cos(a.angle);
  ld = TrafficLead();
  bool found = false;
  int n = (int)a.path.size();
  // Path heights come from the nodes; correct them by how far our own ground is off.
  float zBias = n ? a.groundZ - a.path[std::min(a.pathIdx, n - 1)].z : 0.f;
  auto test = [&](float bx, float by, float bz, float bhw, float bhl, float bang, float bvx, float bvy, float margin, float standGap,
                  uint32_t buid, int bkind, bool still) {
    float dx = bx - a.x, dy = by - a.y;
    float reach = range + a.halfL + bhl + 2.f;
    if (dx * dx + dy * dy > reach * reach) return;
    if (dx * fx + dy * fy < -a.halfL - bhl) return;
    float sB, lat, tx, ty, pz;
    if (!projectOn(a, bx, by, a.pathS + range + bhl, sB, lat, tx, ty, pz)) return;
    // On a bridge above our road or a road below it (steep hills are fine: compared with our
    // path's height there, not with ours).
    if (std::fabs(bz - (pz + zBias)) > 3.5f) return;
    if (sB < a.pathS - 0.05f) return;  // level with or behind our centre: not in front of us
    if (buid && sB < a.pathS + 0.05f && buid > a.uid) return;
    float nx = -ty, ny = tx;
    float bfx = -std::sin(bang), bfy = std::cos(bang), brx = bfy, bry = -bfx;
    float eLong = std::fabs(bhl * (bfx * tx + bfy * ty)) + std::fabs(bhw * (brx * tx + bry * ty));
    float eLat = std::fabs(bhl * (bfx * nx + bfy * ny)) + std::fabs(bhw * (brx * nx + bry * ny));
    float g = sB - a.pathS - a.halfL - eLong;
    float latEff = std::fabs(lat - passOffAt(a, sB));
    if (latEff > a.halfW + eLat + (g < 0 ? 0.2f : margin)) return;  // beside us it only needs to clear our side
    if (g < ld.gap) {
      ld.gap = g, ld.vl = std::max(0.f, bvx * tx + bvy * ty), ld.s0 = still ? 7.f : standGap, ld.rearS = sB - eLong;
      ld.kind = bkind, ld.still = still, ld.sB = sB, ld.lat = lat, ld.eLat = eLat, ld.eLong = eLong;
      found = true;
    }
  };
  for (TrafficAgent* b : cars)
    if (b != &a)
      test(b->x, b->y, b->groundZ, b->halfW, b->halfL, b->angle, -std::sin(b->angle) * b->speed, std::cos(b->angle) * b->speed, 0.45f, 2.5f,
           b->uid, 0, b->lost);
  for (const TrafficObstacle& o : obst) {
    bool still = o.kind == 0 || (o.kind == 1 && o.vx * o.vx + o.vy * o.vy < 0.09f);  // parked, or the player's car left standing
    test(o.x, o.y, o.z, o.halfW, o.halfL, o.angle, o.vx, o.vy, o.kind == 2 ? 0.7f : (o.kind == 0 ? 0.2f : 0.5f), 2.5f, 0, 1 + o.kind, still);
    if (o.kind == 2 && o.vx * o.vx + o.vy * o.vy > 0.25f)  // where a walking person will be in a moment
      test(o.x + o.vx * 0.8f, o.y + o.vy * 0.8f, o.z, o.halfW, o.halfL, o.angle, 0, 0, 0.5f, 2.5f, 0, 3, false);
  }
  return found;
}

// Starts driving round a car parked or abandoned in our lane, through the lane to our left,
// if the road is wide enough, no junction is near and that lane is free for the whole move
// (oncoming cars included).
void TrafficSim::tryPass(TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst,
                         const TrafficLead& ld, const TrafficNode& seg) {
  float off = ld.lat + ld.eLat + a.halfW + 0.8f;
  float room;
  if (seg.oppLanes > 0 && seg.width < 0.5f) room = seg.laneOff + seg.oppLanes * kLane - a.halfW - 0.5f;  // into the oncoming lane
  else if (seg.oppLanes > 0) room = seg.lane * kLane + 0.5f * kLane - a.halfW - 0.3f;  // stay this side of the median
  else room = seg.laneOff + 0.5f * seg.lanes * kLane - a.halfW - 0.3f;                 // one-way road
  if (off < 0.5f || off > room) return;
  float s0 = a.pathS - 1.f, s1 = ld.sB + ld.eLong + 2 * a.halfL + 11.f;
  if (a.path.empty() || s1 > a.path.back().s - 5.f) return;
  for (const TrafficCrossing& c : a.crossings)
    if (c.stopS < s1 + 10.f && c.exitS > a.pathS - a.halfL) return;
  float T = (s1 - a.pathS) / 5.f + 2.f;
  int n = (int)a.path.size();
  float zBias = a.groundZ - a.path[std::min(a.pathIdx, n - 1)].z;
  auto blocked = [&](float bx, float by, float bz, float bhw, float bhl, float bang, float closing, float margin) {
    float sB, lat, tx, ty, pz;
    if (!projectOn(a, bx, by, s1 + 10.f + closing * T, sB, lat, tx, ty, pz) || std::fabs(bz - (pz + zBias)) > 3.5f) return false;
    if (std::fabs(sB - ld.sB) < 0.3f && std::fabs(lat - ld.lat) < 0.3f) return false;  // the one we go round
    if (sB < a.pathS + 0.5f) {  // beside or behind us: measure in the car's own frame
      float fx = -std::sin(a.angle), fy = std::cos(a.angle);
      sB = a.pathS + (bx - a.x) * fx + (by - a.y) * fy;
      lat = (bx - a.x) * -fy + (by - a.y) * fx;
    }
    float bfx = -std::sin(bang), bfy = std::cos(bang), brx = bfy, bry = -bfx;
    float eLat = std::fabs(bhl * (bfx * -ty + bfy * tx)) + std::fabs(bhw * (brx * -ty + bry * tx));
    if (std::fabs(lat - off) > a.halfW + eLat + margin) return false;
    return sB > a.pathS - 15.f && sB < s1 + 5.f + closing * T;
  };
  for (const TrafficAgent* b : cars) {
    if (b == &a) continue;
    float bfx = -std::sin(b->angle), bfy = std::cos(b->angle);
    float c = bfx * -std::sin(a.angle) + bfy * std::cos(a.angle);
    if (blocked(b->x, b->y, b->groundZ, b->halfW, b->halfL, b->angle, c < -0.3f ? b->speed + 0.5f : 0.f, 1.0f)) return;
  }
  for (const TrafficObstacle& o : obst)
    if (blocked(o.x, o.y, o.z, o.halfW, o.halfL, o.angle, 0.f, o.kind == 2 ? 0.8f : 0.4f)) return;
  a.passOff = off, a.passS0 = s0, a.passS1 = s1, a.passUp = std::clamp(ld.gap + a.halfL, 5.f, 10.f);
  stats.passes++;
  if (logOn)
    std::fprintf(stderr, "traffic pass: car %u at %.1f %.1f round kind %d (gap %.1f lat %.2f), shift %.2f m over s %.1f..%.1f (car at %.1f)\n", a.uid, a.x,
                 a.y, ld.kind, ld.gap, ld.lat, off, s0, s1, a.pathS);
}

// Do two cars' ways through the same junction come within touching distance?
bool TrafficSim::zoneConflict(const TrafficAgent& a, const TrafficCrossing& ca, const TrafficAgent& h) const {
  const TrafficCrossing* ch = nullptr;
  for (const TrafficCrossing& c : h.crossings)
    if (c.cluster == ca.cluster) {
      ch = &c;
      break;
    }
  float h0 = h.pathS - h.halfL - 0.5f, h1 = h.pathS + h.halfL + 0.5f;
  if (ch) h0 = std::max(ch->stopS - 0.5f, h0), h1 = std::max(h1, ch->exitS + 2 * h.halfL);
  float a0 = ca.stopS - 0.5f, a1 = ca.exitS + 2 * a.halfL;
  float lim = sq(a.halfW + h.halfW + 0.7f);
  for (const TrafficPathPt& p : a.path) {
    if (p.s < a0) continue;
    if (p.s > a1) break;
    for (const TrafficPathPt& q : h.path) {
      if (q.s < h0) continue;
      if (q.s > h1) break;
      if (sq(p.x - q.x) + sq(p.y - q.y) < lim) return true;
    }
  }
  return false;
}

bool TrafficSim::canClaim(const TrafficAgent& a, const TrafficCrossing& cr) {
  const TrafficNode& appr = cr.first >= 1 ? a.route[cr.first - 1] : a.prev;
  // Cars ahead of us in the same lane are simply followed.
  auto sameLane = [&](const TrafficAgent& h) {
    for (const TrafficCrossing& c : h.crossings)
      if (c.cluster == cr.cluster) {
        const TrafficNode& ha = c.first >= 1 ? h.route[c.first - 1] : h.prev;
        return ha.real && appr.real && ha.area == appr.area && ha.node == appr.node && ha.lane == appr.lane;
      }
    return false;
  };
  auto hit = holders_.find(cr.cluster);
  if (hit != holders_.end())
    for (uint32_t u : hit->second) {
      if (u == a.uid) continue;
      auto f = byUid_.find(u);
      if (f == byUid_.end()) continue;
      if (!sameLane(*f->second) && zoneConflict(a, cr, *f->second)) return false;
    }
  // First come, first served: earlier waiters with a crossing way go first.
  auto wit = waiters_.find(cr.cluster);
  if (wit != waiters_.end())
    for (const Waiter& w : wit->second) {
      if (w.uid == a.uid) break;
      if (frame_ - w.frame > 1) continue;
      auto f = byUid_.find(w.uid);
      if (f == byUid_.end()) continue;
      if (!sameLane(*f->second) && zoneConflict(a, cr, *f->second)) return false;
    }
  return true;
}

bool TrafficSim::hasClaim(const TrafficAgent& a, uint32_t cluster) const {
  return cluster && (a.claims[0] == cluster || a.claims[1] == cluster);
}

void TrafficSim::addClaim(TrafficAgent& a, uint32_t cluster) {
  if (hasClaim(a, cluster)) return;
  if (a.claims[0] && a.claims[1]) releaseClaim(a, a.claims[0], false);
  a.claims[a.claims[0] ? 1 : 0] = cluster;
  auto& v = holders_[cluster];
  if (std::find(v.begin(), v.end(), a.uid) == v.end()) v.push_back(a.uid);
  a.claimIdleT = 0;
  dropWaiter(cluster, a.uid);
}

void TrafficSim::releaseClaim(TrafficAgent& a, uint32_t cluster, bool passed) {
  if (!hasClaim(a, cluster)) return;
  auto it = holders_.find(cluster);
  if (it != holders_.end()) {
    auto& v = it->second;
    v.erase(std::remove(v.begin(), v.end(), a.uid), v.end());
    if (v.empty()) holders_.erase(it);
  }
  if (passed) stats.junctions++;
  for (uint32_t& c : a.claims)
    if (c == cluster) c = 0;
}

void TrafficSim::releaseAll(TrafficAgent& a) {
  for (uint32_t c : {a.claims[0], a.claims[1]})
    if (c) releaseClaim(a, c, false);
}

void TrafficSim::touchWaiter(uint32_t cluster, uint32_t uid) {
  auto& v = waiters_[cluster];
  for (Waiter& w : v)
    if (w.uid == uid) {
      w.frame = frame_;
      return;
    }
  v.push_back({uid, frame_});
}

void TrafficSim::dropWaiter(uint32_t cluster, uint32_t uid) {
  auto it = waiters_.find(cluster);
  if (it == waiters_.end()) return;
  auto& v = it->second;
  v.erase(std::remove_if(v.begin(), v.end(), [&](const Waiter& w) { return w.uid == uid; }), v.end());
  if (v.empty()) waiters_.erase(it);
}

void TrafficSim::forget(TrafficAgent& a) {
  releaseAll(a);
  for (auto it = waiters_.begin(); it != waiters_.end();) {
    auto& v = it->second;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Waiter& w) { return w.uid == a.uid; }), v.end());
    it = v.empty() ? waiters_.erase(it) : std::next(it);
  }
}

int TrafficSim::targetCount(float hours, float px, float py) {
  if (std::hypot(px - densityX_, py - densityY_) > 25.f) {
    densityX_ = px, densityY_ = py, densityRoad_ = 0;
    int ax0 = RoadPaths::areaAt(px - 150, py - 150), ax1 = RoadPaths::areaAt(px + 150, py + 150);
    for (int iy = ax0 / 8; iy <= ax1 / 8; iy++)
      for (int ix = ax0 % 8; ix <= ax1 % 8; ix++) {
        const PathArea& ar = paths_->area(iy * 8 + ix);
        for (const PathNode& n : ar.vehNodes) {
          if (!drivable(n) || sq(n.x - px) + sq(n.y - py) > 150.f * 150.f) continue;
          for (int l = 0; l < n.linkCount && (size_t)n.linkId + l < ar.links.size(); l++) {  // half of each road from here
            PathLink lk = ar.links[n.linkId + l];
            if (!paths_->validVehNode(lk.area, lk.node)) continue;
            const PathNode& m = paths_->getVehNode(lk.area, lk.node);
            if (drivable(m)) densityRoad_ += 0.5f * std::hypot(m.x - n.x, m.y - n.y);
          }
        }
      }
  }
  // Busy in the rush hours, quiet at night.
  static const float kByHour[25] = {0.45f, 0.4f, 0.35f, 0.3f, 0.3f, 0.35f, 0.55f, 0.85f, 1.0f, 0.9f, 0.85f, 0.85f, 0.85f,
                                    0.85f, 0.85f, 0.9f, 0.95f, 1.0f, 1.0f, 0.9f, 0.75f, 0.65f, 0.6f, 0.5f, 0.45f};
  float h = std::fmod(std::max(0.f, hours), 24.f);
  int hi = (int)h;
  float byHour = kByHour[hi] + (kByHour[hi + 1] - kByHour[hi]) * (h - hi);
  float local = std::clamp(densityRoad_ / 1500.f, 0.3f, 1.1f);  // Grove Street: ~1500 m of road
  int n = (int)std::lround(18.f * byHour * local);
  if (logOn && frame_ % 600 == 1) std::fprintf(stderr, "traffic density: %.0f m of road within 150 m, hour %.1f, target %d cars\n", densityRoad_, h, n);
  return n;
}

bool TrafficSim::trySpawn(const TrafficView& view, bool initial, const std::vector<TrafficAgent*>& cars,
                          const std::vector<TrafficObstacle>& obst, double t, TrafficAgent& out) {
  float px = view.px, py = view.py;
  float rMin = initial ? 18.f : 45.f, rMax = 150.f;
  float ang = U01(rng_) * kTwoPi, r = rMin + U01(rng_) * (rMax - rMin);
  int ai = RoadPaths::areaAt(px + std::cos(ang) * r, py + std::sin(ang) * r);
  const PathArea& ar = paths_->area(ai);
  if (ar.vehNodes.empty()) return false;
  for (int tries = 0; tries < 16; tries++) {
    uint16_t ni = (uint16_t)(rng_() % ar.vehNodes.size());
    const PathNode& n = ar.vehNodes[ni];
    if (!drivable(n) || n.linkCount == 0) continue;
    float d = std::hypot(n.x - px, n.y - py);
    if (d < rMin || d > rMax) continue;
    float prob = ((n.flags >> kNodeSpawnShift) & 15) / 15.f * kLevelProb[(n.flags >> kNodeTrafficShift) & 3];
    if (U01(rng_) > prob) continue;
    int l0 = (int)(rng_() % n.linkCount);
    for (int k = 0; k < n.linkCount; k++) {
      uint32_t idx = (uint32_t)n.linkId + (uint32_t)((l0 + k) % n.linkCount);
      if (idx >= ar.links.size()) continue;
      PathLink lk = ar.links[idx];
      if (!paths_->validVehNode(lk.area, lk.node)) continue;
      const PathNode& m = paths_->getVehNode(lk.area, lk.node);
      if (!drivable(m)) continue;
      SegInfo si;
      if (!segment((uint16_t)ai, ni, lk.area, lk.node, si) || si.toward == 0) continue;
      float ux = m.x - n.x, uy = m.y - n.y, L = std::hypot(ux, uy);
      if (L < 8.f) continue;
      ux /= L, uy /= L;
      TrafficAgent a;
      a.route.push_back(makeNode((uint16_t)ai, ni));
      setSegment(a.route[0], si, (int)(rng_() % std::max<uint8_t>(1, si.toward)));
      // The node we came from: a neighbour leading into this one, roughly in line.
      bool havePrev = false;
      for (int q = 0; q < n.linkCount && !havePrev; q++) {
        uint32_t pidx = (uint32_t)n.linkId + q;
        if (pidx >= ar.links.size()) break;
        PathLink pl = ar.links[pidx];
        if (pl.area == lk.area && pl.node == lk.node) continue;
        if (!paths_->validVehNode(pl.area, pl.node)) continue;
        const PathNode& pn = paths_->getVehNode(pl.area, pl.node);
        if (!drivable(pn)) continue;
        SegInfo ps;
        if (!segment(pl.area, pl.node, (uint16_t)ai, ni, ps) || ps.toward == 0) continue;
        float vx = n.x - pn.x, vy = n.y - pn.y, vl = std::hypot(vx, vy);
        if (vl < 0.5f || (vx * ux + vy * uy) / vl < 0.3f) continue;
        a.prev = makeNode(pl.area, pl.node);
        setSegment(a.prev, ps, std::min<int>(a.route[0].lane, ps.toward - 1));
        havePrev = true;
      }
      if (!havePrev) {
        a.prev = a.route[0];
        a.prev.real = false;
        a.prev.cluster = 0;
        a.prev.light = 0;
        a.prev.x = n.x - ux * 15.f, a.prev.y = n.y - uy * 15.f;
      }
      a.route.push_back(makeNode(lk.area, lk.node));
      a.speedFactor = 0.88f + 0.24f * U01(rng_);
      a.latAccel = 3.0f + U01(rng_);
      a.gapTime = 1.3f + 0.6f * U01(rng_);
      a.maxAccel = 2.0f + U01(rng_);
      a.x = n.x, a.y = n.y;
      ensureRoute(a);
      if (a.path.size() < 2 || a.route.size() < 2) continue;
      float s0 = U01(rng_) * std::max(0.f, a.tinS[1] - 2.f);
      float x, y, z, tx, ty;
      pointAt(a, s0, x, y, z, tx, ty);
      float dd = std::hypot(x - px, y - py);
      if (initial ? dd < 15.f : (dd < 125.f && visible(view, x, y, z + 1.f, 3.f))) continue;
      bool clear = true;
      for (const TrafficAgent* c : cars)
        if (sq(c->x - x) + sq(c->y - y) < sq(12.f) && std::fabs(c->groundZ - z) < 4.f + 0.6f * std::hypot(c->x - x, c->y - y)) {
          clear = false;
          break;
        }
      for (const TrafficObstacle& o : obst) {
        float lim = o.kind == 2 ? 4.f : (o.kind == 1 ? 18.f : 6.5f);
        if (clear && sq(o.x - x) + sq(o.y - y) < lim * lim && std::fabs(o.z - z) < 4.f + 0.6f * std::hypot(o.x - x, o.y - y)) clear = false;
      }
      if (!clear) continue;
      a.x = x, a.y = y, a.angle = std::atan2(-tx, ty), a.groundZ = z, a.groundKnown = false;
      a.pathIdx = 0;
      project(a, true);
      if (std::fabs(a.headErr) > 0.3f || std::fabs(a.latErr) > 0.5f) continue;
      // Start at a speed it can keep: its cruise speed, less with something close ahead, a curve
      // or a signal that is not green.
      float v0 = a.route[0].cruise * a.speedFactor * (0.75f + 0.15f * U01(rng_));
      TrafficLead ld;
      if (leader(a, cars, obst, 70.f, ld))  // no harder than gentle braking for it
        while (v0 > 0 && ld.s0 + v0 * a.gapTime + v0 * (v0 - ld.vl) / (2 * std::sqrt(a.maxAccel * kComfortBrake)) > 0.8f * ld.gap) v0 -= 0.5f;
      v0 = std::max(v0, 0.f);
      // Nor in front of a car that would have to brake hard for us.
      bool cutIn = false;
      for (const TrafficAgent* c : cars) {
        float rx = c->x - a.x, ry = c->y - a.y, fx = -std::sin(a.angle), fy = std::cos(a.angle);
        float along = rx * fx + ry * fy, lat = rx * fy - ry * fx;
        if (along > 0 || along < -60.f || std::fabs(lat) > 3.f || std::cos(c->angle - a.angle) < 0.5f) continue;
        float g = -along - a.halfL - c->halfL;
        if (g < c->speed * 1.6f + 6.f || c->speed > v0 + 3.f) cutIn = true;
      }
      if (cutIn) continue;
      bool inJunction = false;
      for (const TrafficCrossing& cr : a.crossings) {
        float dStop = cr.stopS - (a.pathS + a.halfL);
        if (a.pathS - a.halfL > cr.exitS) continue;
        if (dStop < 1.f) {  // never start inside a junction
          inJunction = true;
          break;
        }
        // Arrive slowly enough to stop there: the way may not be free.
        v0 = std::min(v0, std::sqrt(2 * 2.f * std::max(0.f, dStop - 2)));
        break;
      }
      if (inJunction) continue;
      for (const TrafficPathPt& p : a.path)
        if (p.s > a.pathS && p.s < a.pathS + 40.f && p.curv > 1e-4f)
          v0 = std::min(v0, std::sqrt(sq(std::sqrt(a.latAccel / p.curv)) + 2 * 2.f * (p.s - a.pathS)));
      a.speed = v0;
      out = std::move(a);
      return true;
    }
  }
  return false;
}

bool TrafficSim::shouldDespawn(const TrafficAgent& a, const TrafficView& v) {
  float d = std::hypot(a.x - v.px, a.y - v.py);
  bool vis = visible(v, a.x, a.y, a.groundZ + 1.f, 3.f);
  bool go = d > 330.f || (d > 155.f && !vis) || ((a.lost || a.atDeadEnd || a.stillT > 60.f) && !vis && d > 25.f);
  if (go) {
    stats.despawns++;
    if (vis) stats.despawnsInView++, stats.viewDespawnMinDist = std::min(stats.viewDespawnMinDist, d);
  }
  return go;
}

void TrafficSim::stepCar(TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst, double t,
                         float dt, const TrafficGroundFn& ground) {
  a.life += dt;
  ensureRoute(a);
  if (a.path.size() < 2) return;
  project(a, false);
  for (int guard = 0; guard < 4 && a.route.size() >= 3 && a.pathS > a.popS; guard++) {
    float shift = a.popS;  // the new path starts here
    a.prev = a.route[0];
    a.route.erase(a.route.begin());
    buildPath(a);
    a.passS0 -= shift, a.passS1 -= shift;
    ensureRoute(a);
    project(a, true);
  }
  if (!a.lost && (std::fabs(a.latErr) > 8.f || std::fabs(a.headErr) > 1.9f)) {
    a.lost = true;
    releaseAll(a);
    stats.lostCars++;
    if (logOn) {
      std::fprintf(stderr, "traffic lost: car %u at %.1f %.1f ang %.2f v %.1f lat %.2f head %.2f pathS %.1f idx %d/%zu life %.1f route:", a.uid, a.x, a.y,
                   a.angle, a.speed, a.latErr, a.headErr, a.pathS, a.pathIdx, a.path.size(), a.life);
      for (auto& n : a.route) std::fprintf(stderr, " %d:%d(%.0f,%.0f l%d off%.1f)", n.area, n.node, n.x, n.y, n.lanes, n.laneOff);
      std::fprintf(stderr, "\n");
      for (size_t i = 0; i < a.path.size() && i < 400; i += 4) std::fprintf(stderr, "   path %zu: %.1f %.1f s %.1f k %.3f seg %d\n", i, a.path[i].x, a.path[i].y, a.path[i].s, a.path[i].curv, a.path[i].seg);
    }
  }
  const int K = (int)a.route.size();
  float v = a.speed;
  float hb = 0.5f * a.wheelbase;
  float fx = -std::sin(a.angle), fy = std::cos(a.angle);
  float rx = a.x - fx * hb, ry = a.y - fy * hb;

  // Steering: pure pursuit of a point ahead on the lane line, from the rear axle.
  float Ld = std::clamp(3.0f + 0.5f * v, 4.5f, 20.f);
  float lx, ly, lz, ltx, lty;
  pointAt(a, a.pathS - hb + Ld, lx, ly, lz, ltx, lty);
  if (float po = passOffAt(a, a.pathS - hb + Ld)) lx -= lty * po, ly += ltx * po;  // going round something
  float dx = lx - rx, dy = ly - ry, d2 = std::max(1.f, dx * dx + dy * dy);
  float left = -(dx * std::cos(a.angle) + dy * std::sin(a.angle));
  float want = std::atan(2.f * a.wheelbase * left / d2);
  float lim = kMaxSteer;
  if (v > 1.f) lim = std::min(lim, std::atan(7.f * a.wheelbase / (v * v)));
  want = std::clamp(want, -lim, lim);
  if (a.lost) want = 0;
  a.steer += std::clamp(want - a.steer, -kSteerRate * dt, kSteerRate * dt);

  // Speed: cruise for this road, slower for curves and slower roads ahead.
  auto segNode = [&](int sg) -> const TrafficNode& { return sg < 0 ? a.prev : a.route[std::min(sg, K - 2)]; };
  const TrafficPathPt& here = a.path[a.pathIdx];
  float vc = segNode(here.seg).cruise * a.speedFactor;
  float aCmd = a.maxAccel * (1.f - pow4(v / vc));
  aCmd = std::max(aCmd, -2.5f);
  a.why = 0;
  {
    float preview = v * v / (2 * 1.5f) + 20.f;
    int n = (int)a.path.size();
    for (int i = a.pathIdx; i < n && a.path[i].s - a.pathS < preview; i++) {
      const TrafficPathPt& p = a.path[i];
      float vlim = p.curv > 1e-4f ? std::sqrt(a.latAccel / p.curv) : 1e9f;
      vlim = std::min(vlim, segNode(p.seg).cruise * a.speedFactor);
      if (v <= vlim) continue;
      float d = p.s - a.pathS;
      if (d < 1.f) {
        float b = -std::min(4.f, 1.5f * (v - vlim) + 0.5f);
        if (b < aCmd) aCmd = b, a.why = 1;
        continue;
      }
      float req = (v * v - vlim * vlim) / (2 * d);
      if (req > 1.5f && -req < aCmd) aCmd = -req, a.why = 1;
      else if (req > 0.7f) aCmd = std::min(aCmd, 0.f);
    }
  }
  // Following: keep a time gap to whatever is in our lane ahead (intelligent-driver model).
  float range = std::max(25.f, v * a.gapTime * 1.5f + v * v / (2 * kComfortBrake) + 10.f);
  TrafficLead ld;
  bool haveLeader = leader(a, cars, obst, range, ld);
  float gap = ld.gap, vl = ld.vl, s0 = ld.s0, leaderRear = ld.rearS;
  int leadKind = ld.kind;
  if (haveLeader) {
    float sStar = s0 + std::max(0.f, v * a.gapTime + v * (v - vl) / (2 * std::sqrt(a.maxAccel * kComfortBrake)));
    float aI = a.maxAccel * (1.f - pow4(v / vc) - sq(sStar / std::max(gap, 0.2f)));
    // Someone pulled in ahead but isn't slower: ease off instead of stamping on the brakes.
    if (v - vl < 1.f && gap > s0 + 2.f) aI = std::max(aI, -2.f);
    // No harder than it takes to stop behind it (plus a margin): the model over-brakes when the
    // gap is far below its wish.
    if (gap > s0 + 0.5f) aI = std::max(aI, -std::max(kComfortBrake, 1.5f * sq(std::max(0.f, v - vl)) / (2 * (gap - s0)) + 0.5f));
    if (aI < aCmd) aCmd = aI, a.why = 2;
    if (logOn && leadKind == 2) {  // the player's car is in our way
      stats.playerYieldFrames += aI < 0;
      stats.playerMinGap = std::min(stats.playerMinGap, gap);
    }
  }
  // Drive round a parked, abandoned or wrecked car in our lane once it is clear it won't move.
  if (a.passOff == 0.f) {
    a.passWait = haveLeader && ld.still && ld.gap < 30.f && !a.lost ? a.passWait + dt : 0.f;
    if (a.passWait > 1.5f && ld.gap > 4.5f) tryPass(a, cars, obst, ld, segNode(here.seg));
  } else if (a.pathS - a.halfL > a.passS1) {
    a.passOff = 0.f;
  }
  if (a.passOff != 0.f && (6.f - v) * 1.5f < aCmd) aCmd = (6.f - v) * 1.5f;  // slowly past it
  // Junctions: traffic lights, then first come first served for ways that cross. The next two
  // junctions are handled, so one right after another is claimed before reaching it.
  float front = a.pathS + a.halfL;
  float stopAt = 1e9f;
  for (uint32_t c : {a.claims[0], a.claims[1]}) {  // drop claims of junctions we have left
    if (!c) continue;
    bool ahead = false;
    for (const TrafficCrossing& x : a.crossings) ahead |= x.cluster == c && a.pathS - a.halfL <= x.exitS;
    if (!ahead) releaseClaim(a, c, true);
  }
  uint32_t seenCl[2] = {0, 0};
  float seenD[2] = {1e9f, 1e9f};
  int handled = 0;
  for (const TrafficCrossing& c : a.crossings) {
    if (a.lost || handled == 2) break;
    if (a.pathS - a.halfL > c.exitS) continue;
    float dStop = c.stopS - front;
    int sig = c.light ? RoadPaths::lightFor(c.light, t) : RoadPaths::kGreen;
    bool canStop = v < 0.5f || v * v / (2 * std::max(dStop, 0.05f)) < kAmberStop;
    for (int k = 0; k < 2; k++)
      if (a.lineCluster[k] == c.cluster && a.lineDist[k] > 0 && dStop <= 0 && c.light && sig == RoadPaths::kRed) stats.redViolations++;
    seenCl[handled] = c.cluster, seenD[handled] = dStop;
    bool first = handled++ == 0;
    bool may = false;
    if (dStop < 0) {
      addClaim(a, c.cluster);  // already in: let the others know
      may = true;
    } else {
      bool signalOk = sig == RoadPaths::kGreen || (sig == RoadPaths::kAmber && !canStop);
      if (hasClaim(a, c.cluster)) {
        if (!signalOk) releaseClaim(a, c.cluster, false);
        else if (v < 0.5f && dStop > 2.5f && (a.claimIdleT += dt) > 1.0f) releaseClaim(a, c.cluster, false);
        else if (v >= 0.5f) a.claimIdleT = 0;
        may = hasClaim(a, c.cluster);
      } else if (signalOk && dStop < v * v / (2 * 2.5f) + 12.f) {
        // Don't drive in while the way out is backed up.
        bool exitBlocked = haveLeader && vl < 2.f && leaderRear > c.stopS && leaderRear < c.exitS + 2 * a.halfL + 2.f;
        if (!exitBlocked && canClaim(a, c)) {
          addClaim(a, c.cluster);
          may = true;
        } else {
          touchWaiter(c.cluster, a.uid);
        }
      }
    }
    if (first && !may && sig == RoadPaths::kRed && v < 0.3f && dStop < 4.f && !a.redStopCounted) stats.redStops++, a.redStopCounted = true;
    if (first && may) a.redStopCounted = false;
    if (!may) {
      stopAt = c.stopS;
      break;
    }
  }
  for (int k = 0; k < 2; k++) a.lineCluster[k] = seenCl[k], a.lineDist[k] = seenD[k];
  if (a.route.back().deadEnd) {
    float end = a.path.back().s - 1.f;
    stopAt = std::min(stopAt, end);
    if (v < 0.2f && front > end - 4.f && !a.atDeadEnd) a.atDeadEnd = true, stats.deadEnds++;
  }
  if (stopAt < 1e8f) {
    float d = stopAt - front - 0.3f, b;
    if (d <= 0.05f) b = v > 1.5f ? -kEmergencyBrake : (v > 0.05f ? -3.f : 0.f);
    else {
      float vcap = std::sqrt(2 * 1.8f * d);
      b = v > vcap ? -std::min(kEmergencyBrake, v * v / (2 * d)) : (vcap - v) * 1.5f;
    }
    if (b < aCmd) aCmd = b, a.why = 3;
  }
  if (a.lost) aCmd = std::min(aCmd, -4.f), a.why = 4;
  if (logOn && aCmd < -5.f && a.accel >= -5.f && v > 1.5f)
    std::fprintf(stderr, "traffic hard brake: car %u at %.1f %.1f v %.1f a %.1f why %d (gap %.1f vl %.1f kind %d, stop %.1f, life %.1f)\n", a.uid, a.x, a.y, v,
                 aCmd, a.why, gap, vl, leadKind, stopAt < 1e8f ? stopAt - front : -1.f, a.life);
  // Smooth pedals: limited jerk except for emergency stops.
  aCmd = std::clamp(aCmd, -kEmergencyBrake, a.maxAccel);
  if (aCmd >= a.accel) a.accel = std::min(aCmd, a.accel + 4.f * dt);
  else a.accel = aCmd < -4.f ? aCmd : std::max(aCmd, a.accel - 12.f * dt);
  float vNew = v + a.accel * dt;
  if (vNew <= 0) {
    vNew = 0;
    a.accel = std::max(a.accel, 0.f);
  }
  a.speed = vNew;
  a.stillT = vNew < 0.1f ? a.stillT + dt : 0.f;
  if (logOn && a.stillT >= 30.f && a.stillT - dt < 30.f) {
    stats.stuck30++;
    std::fprintf(stderr, "traffic stuck 30 s: car %u at %.1f %.1f why %d (lead kind %d gap %.1f, stop %.1f), claims %u %u\n", a.uid, a.x, a.y, a.why,
                 leadKind, gap, stopAt < 1e8f ? stopAt - front : -1.f, a.claims[0], a.claims[1]);
  }

  // Kinematic bicycle: the rear axle follows the heading, yaw rate = v / wheelbase * tan(steer).
  float vm = 0.5f * (v + vNew);
  float yawRate = vm / a.wheelbase * std::tan(a.steer);
  float mid = a.angle + 0.5f * yawRate * dt;
  rx += -std::sin(mid) * vm * dt, ry += std::cos(mid) * vm * dt;
  a.angle = wrapPi(a.angle + yawRate * dt);
  a.x = rx - std::sin(a.angle) * hb, a.y = ry + std::cos(a.angle) * hb;

  // Ground: average of the two axles, smoothed.
  float px, py, pz, ptx, pty;
  pointAt(a, a.pathS, px, py, pz, ptx, pty);
  float ref = a.groundKnown ? a.groundZ : pz, gsum = 0;
  int ng = 0;
  for (float sgn : {1.f, -1.f}) {
    float gz;
    if (ground(a.x - std::sin(a.angle) * hb * sgn, a.y + std::cos(a.angle) * hb * sgn, ref + 2.5f, ref - 4.f, gz)) gsum += gz, ng++;
  }
  float target = ng ? gsum / ng : pz;
  if (!a.groundKnown) a.groundZ = target, a.groundKnown = true;
  else a.groundZ += (target - a.groundZ) * std::min(1.f, 10.f * dt);

  if (logOn) {
    if (!a.lost && vNew > 1.f && a.passOff == 0.f) {
      float e = std::fabs(a.latErr);
      stats.latSum += e, stats.latN++, stats.latMax = std::max(stats.latMax, e);
      bool straight = here.curv == 0 && (a.pathIdx + 3 >= (int)a.path.size() || a.path[a.pathIdx + 3].curv == 0) &&
                      (a.pathIdx < 3 || a.path[a.pathIdx - 3].curv == 0);
      if (straight) stats.latStraightSum += e, stats.latStraightN++;
    }
    if (vNew > 0.5f) stats.speedSum += vNew, stats.speedN++;
    stats.speedMax = std::max(stats.speedMax, vNew);
    stats.maxLatAcc = std::max(stats.maxLatAcc, std::fabs(vm * yawRate));
    stats.maxDecel = std::max(stats.maxDecel, -a.accel);
    if (a.accel < -5.f) stats.hardBrakeFrames++;
  }
}

void TrafficSim::collectStats(const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst) {
  stats.frames++;
  stats.carFrames += (long)cars.size();
  stats.maxCars = std::max(stats.maxCars, (int)cars.size());
  for (size_t i = 0; i < cars.size(); i++) {
    const TrafficAgent& a = *cars[i];
    Box ba{a.x, a.y, a.halfW, a.halfL, a.angle};
    for (size_t j = i + 1; j < cars.size(); j++) {
      const TrafficAgent& b = *cars[j];
      if (sq(a.x - b.x) + sq(a.y - b.y) > 144.f || std::fabs(a.groundZ - b.groundZ) > 3.5f) continue;
      float g = boxGap(ba, {b.x, b.y, b.halfW, b.halfL, b.angle});
      stats.minGap = std::min(stats.minGap, std::max(g, 0.f));
      if (g < 0) {
        stats.overlapFrames++;
        auto pr = std::make_pair(std::min(a.uid, b.uid), std::max(a.uid, b.uid));
        if (std::find(overlapSeen_.begin(), overlapSeen_.end(), pr) == overlapSeen_.end()) {
          overlapSeen_.push_back(pr);
          stats.overlapPairs++;
          std::fprintf(stderr, "traffic overlap: cars %u and %u at %.1f %.1f (speeds %.1f %.1f, lost %d %d)\n", a.uid, b.uid, a.x, a.y,
                       a.speed, b.speed, a.lost, b.lost);
        }
      }
    }
    for (const TrafficObstacle& o : obst) {
      if (o.kind == 2 || sq(a.x - o.x) + sq(a.y - o.y) > 144.f || std::fabs(a.groundZ - o.z) > 3.5f) continue;
      if (boxGap(ba, {o.x, o.y, o.halfW, o.halfL, o.angle}) < 0) (o.kind == 1 ? stats.playerOverlapFrames : stats.parkedOverlapFrames)++;
    }
  }
}

void TrafficSim::step(std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst, double t, float dt,
                      const TrafficGroundFn& ground) {
  if (!paths_) return;
  frame_++;
  byUid_.clear();
  for (TrafficAgent* c : cars) byUid_[c->uid] = c;
  for (auto it = holders_.begin(); it != holders_.end();) {
    auto& v = it->second;
    v.erase(std::remove_if(v.begin(), v.end(), [&](uint32_t u) { return !byUid_.count(u); }), v.end());
    it = v.empty() ? holders_.erase(it) : std::next(it);
  }
  for (TrafficAgent* c : cars) stepCar(*c, cars, obst, t, dt, ground);
  for (auto it = waiters_.begin(); it != waiters_.end();) {
    auto& v = it->second;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Waiter& w) { return frame_ - w.frame > 2 || !byUid_.count(w.uid); }), v.end());
    it = v.empty() ? waiters_.erase(it) : std::next(it);
  }
  if (logOn) collectStats(cars, obst);
  if (trace)
    for (const TrafficAgent* c : cars)
      std::fprintf(trace, "%ld,%u,%.2f,%.2f,%.2f,%.3f,%.2f,%.3f,%d,%u,%.2f,%.2f\n", frame_, c->uid, c->x, c->y, c->groundZ, c->angle, c->speed,
                   c->steer, c->why, c->claims[0], c->latErr, c->accel);
}

void TrafficSim::report() const {
  const TrafficStats& s = stats;
  double fr = std::max<long>(1, s.frames);
  std::fprintf(stderr, "trafficlog: %ld frames, cars avg %.1f max %d; spawns %d, despawns %d (%d inside the view cone, nearest %.0f m), lost %d, dead ends %d\n",
               s.frames, s.carFrames / fr, s.maxCars, s.spawns, s.despawns, s.despawnsInView, s.despawnsInView ? s.viewDespawnMinDist : 0.f,
               s.lostCars, s.deadEnds);
  std::fprintf(stderr, "trafficlog lanes: lateral error from the lane line mean %.2f m (straights %.2f m), max %.2f m\n",
               s.latN ? s.latSum / s.latN : 0.0, s.latStraightN ? s.latStraightSum / s.latStraightN : 0.0, s.latMax);
  std::fprintf(stderr, "trafficlog gaps: min bumper gap %.2f m, overlaps %ld car-frames (%d pairs); with the player's car %ld, with parked cars %ld\n",
               s.minGap > 1e8f ? -1.f : s.minGap, s.overlapFrames, s.overlapPairs, s.playerOverlapFrames, s.parkedOverlapFrames);
  std::fprintf(stderr, "trafficlog player car: in a car's way %ld car-frames (braking for it), closest bumper gap %.2f m\n", s.playerYieldFrames,
               s.playerMinGap > 1e8f ? -1.f : s.playerMinGap);
  std::fprintf(stderr, "trafficlog passing: %d times drove round a car parked or left in the lane\n", s.passes);
  std::fprintf(stderr, "trafficlog stuck: %d cars stood still for 30 s or more (a red light is at most ~17 s)\n", s.stuck30);
  std::fprintf(stderr, "trafficlog junctions: %d passed, red-light violations %d, stops at red %d\n", s.junctions, s.redViolations, s.redStops);
  std::fprintf(stderr, "trafficlog speeds: mean %.1f m/s (%.0f km/h) while moving, max %.1f m/s; max lateral accel %.2f m/s2, max braking %.2f m/s2, hard-brake car-frames %ld\n",
               s.speedN ? s.speedSum / s.speedN : 0.0, s.speedN ? s.speedSum / s.speedN * 3.6 : 0.0, s.speedMax, s.maxLatAcc, s.maxDecel,
               s.hardBrakeFrames);
  std::fprintf(stderr, "trafficlog cost: updateTraffic avg %.3f ms, max %.3f ms, %ld of %ld frames over 0.5 ms\n", s.costFrames ? s.msSum / s.costFrames : 0.0,
               s.msMax, s.slowFrames, s.costFrames);
}

}  // namespace sa
