#include "paths.hpp"

#include <algorithm>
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

bool RoadPaths::validVehNode(uint16_t area, uint16_t node) const {
  return area < 64 && node < areas_[area].vehNodes.size();
}

bool RoadPaths::load(const std::string& gameRoot) {
  totalVeh_ = 0;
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
    uint32_t nNavi = rdp<uint32_t>(b + 12);
    uint32_t nLinks = rdp<uint32_t>(b + 16);
    size_t nodesOff = 20;
    size_t naviOff = nodesOff + (size_t)nNodes * 28;
    size_t linksOff = naviOff + (size_t)nNavi * 14;
    if (linksOff + (size_t)nLinks * 4 > data.size()) continue;
    nVeh = std::min(nVeh, nNodes);
    PathArea& ar = areas_[a];
    ar.vehNodes.resize(nVeh);
    for (uint32_t i = 0; i < nVeh; i++) {
      const uint8_t* p = b + nodesOff + (size_t)i * 28;
      PathNode& nd = ar.vehNodes[i];
      nd.x = rdp<int16_t>(p + 8) / 8.0f;
      nd.y = rdp<int16_t>(p + 10) / 8.0f;
      nd.z = rdp<int16_t>(p + 12) / 8.0f;
      nd.linkId = rdp<uint16_t>(p + 16);
      nd.width = p[22] / 8.0f;
      nd.flags = rdp<uint32_t>(p + 24);
      nd.linkCount = (uint8_t)(nd.flags & 0xF);
    }
    ar.links.resize(nLinks);
    for (uint32_t i = 0; i < nLinks; i++) {
      const uint8_t* p = b + linksOff + (size_t)i * 4;
      ar.links[i].area = rdp<uint16_t>(p + 0);
      ar.links[i].node = rdp<uint16_t>(p + 2);
    }
    totalVeh_ += nVeh;
    loadedAreas++;
  }
  std::fprintf(stderr, "paths: %d areas, %zu vehicle nodes\n", loadedAreas, totalVeh_);
  return loadedAreas > 0;
}

}  // namespace sa
