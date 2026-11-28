// Loads GTA San Andreas road network (data/Paths/NODES0.DAT .. NODES63.DAT) for traffic.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace sa {

struct PathNode {
  float x = 0, y = 0, z = 0;
  uint16_t linkId = 0;
  uint8_t linkCount = 0;
  float width = 0;
  uint32_t flags = 0;
};

struct PathLink {
  uint16_t area = 0;
  uint16_t node = 0;
};

struct PathArea {
  std::vector<PathNode> vehNodes;
  std::vector<PathLink> links;
};

class RoadPaths {
 public:
  bool load(const std::string& gameRoot);
  const PathArea& area(int a) const { return areas_[a]; }
  // Returns true if (area, node) is a valid vehicle node.
  bool validVehNode(uint16_t area, uint16_t node) const;
  const PathNode& getVehNode(uint16_t area, uint16_t node) const { return areas_[area].vehNodes[node]; }
  size_t totalVehNodes() const { return totalVeh_; }

  // Maps world (x, y) to area index 0..63 (8x8 grid over -3000..+3000).
  static int areaAt(float x, float y);

 private:
  PathArea areas_[64];
  size_t totalVeh_ = 0;
};

}  // namespace sa
