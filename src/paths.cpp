#include "paths.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "formats.hpp"

namespace sa {

template <typename T>
static T rdp(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

int RoadPaths::areaAt(float x, float y) {
  int ix = std::clamp((int)((x + 3000.f) / 750.f), 0, 7);
  int iy = std::clamp((int)((y + 3000.f) / 750.f), 0, 7);
  return iy * 8 + ix;
}

int RoadPaths::lightFor(int phase, double seconds) {
  if (phase != 1 && phase != 2) return kGreen;
  double t = seconds - kLightCycle * std::floor(seconds / kLightCycle);
  double g0 = phase == 1 ? 0 : 11;
  if (t >= g0 && t < g0 + 9) return kGreen;
  if (t >= g0 + 9 && t < g0 + 11) return kAmber;
  return kRed;
}

bool RoadPaths::pedsMayCross(double seconds) {
  double t = seconds - kLightCycle * std::floor(seconds / kLightCycle);
  return t >= 22;
}

bool RoadPaths::validVehNode(uint16_t area, uint16_t node) const {
  return area < 64 && node < areas_[area].vehNodes.size();
}

bool RoadPaths::validPedNode(uint16_t area, uint16_t nodeId) const {
  if (area >= 64) return false;
  const PathArea& a = areas_[area];
  return nodeId >= a.vehNodes.size() && nodeId - a.vehNodes.size() < a.pedNodes.size();
}

const NaviNode* RoadPaths::naviForLink(uint16_t area, uint32_t linkIndex) const {
  if (area >= 64 || linkIndex >= areas_[area].naviLinks.size()) return nullptr;
  uint16_t v = areas_[area].naviLinks[linkIndex];
  uint16_t na = v >> 10, ni = v & 0x3FF;
  if (na >= 64 || ni >= areas_[na].navi.size()) return nullptr;
  return &areas_[na].navi[ni];
}

// Layout: 20-byte header {nodes, vehicle nodes, ped nodes, navi nodes, links}, nodes (28 bytes),
// navi nodes (14), links (4), 768 filler bytes, navi links (2), link lengths (1), 192 unknown
// bytes, crossing flags (1), 192 unknown bytes.
bool RoadPaths::load(const std::string& gameRoot) {
  totalVeh_ = totalPed_ = totalNavi_ = 0;
  int loadedAreas = 0;
  for (int a = 0; a < 64; a++) {
    char rel[64];
    std::snprintf(rel, sizeof rel, "data/Paths/NODES%d.DAT", a);
    std::string path = resolvePath(gameRoot, rel);
    if (path.empty()) continue;
    std::string data;
    if (!readFile(path, data) || data.size() < 20) continue;
    const uint8_t* b = (const uint8_t*)data.data();
    uint32_t nNodes = rdp<uint32_t>(b + 0);
    uint32_t nVeh = rdp<uint32_t>(b + 4);
    uint32_t nPed = rdp<uint32_t>(b + 8);
    uint32_t nNavi = rdp<uint32_t>(b + 12);
    uint32_t nLinks = rdp<uint32_t>(b + 16);
    size_t nodesOff = 20;
    size_t naviOff = nodesOff + (size_t)nNodes * 28;
    size_t linksOff = naviOff + (size_t)nNavi * 14;
    size_t naviLinksOff = linksOff + (size_t)nLinks * 4 + 768;
    size_t lenOff = naviLinksOff + (size_t)nLinks * 2;
    // 192 unknown bytes sit between the link lengths and the crossing flags: with them skipped
    // the flags are symmetric and 96% of the flagged ped links cut a car path (6% without).
    size_t crossOff = lenOff + nLinks + 192;
    if (linksOff + (size_t)nLinks * 4 > data.size()) continue;
    nVeh = std::min(nVeh, nNodes);
    nPed = std::min(nPed, nNodes - nVeh);
    PathArea& ar = areas_[a];
    auto readNode = [&](uint32_t i, PathNode& nd) {
      const uint8_t* p = b + nodesOff + (size_t)i * 28;
      nd.x = rdp<int16_t>(p + 8) / 8.0f;
      nd.y = rdp<int16_t>(p + 10) / 8.0f;
      nd.z = rdp<int16_t>(p + 12) / 8.0f;
      nd.linkId = rdp<uint16_t>(p + 16);
      nd.width = p[22] / 8.0f;
      nd.floodFill = p[23];
      nd.flags = rdp<uint32_t>(p + 24);
      nd.linkCount = (uint8_t)(nd.flags & kNodeLinkCountMask);
    };
    ar.vehNodes.resize(nVeh);
    for (uint32_t i = 0; i < nVeh; i++) readNode(i, ar.vehNodes[i]);
    ar.pedNodes.resize(nPed);
    for (uint32_t i = 0; i < nPed; i++) readNode(nVeh + i, ar.pedNodes[i]);
    ar.navi.resize(nNavi);
    for (uint32_t i = 0; i < nNavi; i++) {
      const uint8_t* p = b + naviOff + (size_t)i * 14;
      NaviNode& nv = ar.navi[i];
      nv.x = rdp<int16_t>(p + 0) / 8.0f;
      nv.y = rdp<int16_t>(p + 2) / 8.0f;
      nv.area = rdp<uint16_t>(p + 4);
      nv.node = rdp<uint16_t>(p + 6);
      nv.dirX = (int8_t)p[8] / 100.0f;
      nv.dirY = (int8_t)p[9] / 100.0f;
      uint32_t f = rdp<uint32_t>(p + 10);
      nv.width = (f & 0xFF) / 8.0f;
      nv.leftLanes = (uint8_t)((f >> 8) & 7);
      nv.rightLanes = (uint8_t)((f >> 11) & 7);
      nv.lightSameDir = (f >> 14) & 1;
      nv.lightPhase = (uint8_t)((f >> 16) & 3);
      nv.trainCrossing = (f >> 18) & 1;
    }
    ar.links.resize(nLinks);
    for (uint32_t i = 0; i < nLinks; i++) {
      const uint8_t* p = b + linksOff + (size_t)i * 4;
      ar.links[i].area = rdp<uint16_t>(p + 0);
      ar.links[i].node = rdp<uint16_t>(p + 2);
    }
    ar.naviLinks.assign(nLinks, 0xFFFF);
    ar.linkLength.assign(nLinks, 0);
    ar.crossing.assign(nLinks, 0);
    if (crossOff + nLinks <= data.size()) {
      for (uint32_t i = 0; i < nLinks; i++) {
        ar.naviLinks[i] = rdp<uint16_t>(b + naviLinksOff + (size_t)i * 2);
        ar.linkLength[i] = b[lenOff + i];
        ar.crossing[i] = b[crossOff + i];
      }
    }
    totalVeh_ += nVeh;
    totalPed_ += nPed;
    totalNavi_ += nNavi;
    loadedAreas++;
  }
  std::fprintf(stderr, "paths: %d areas, %zu vehicle nodes, %zu ped nodes, %zu navi nodes\n", loadedAreas, totalVeh_, totalPed_,
               totalNavi_);
  return loadedAreas > 0;
}

}  // namespace sa
