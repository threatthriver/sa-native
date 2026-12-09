// GTA San Andreas path network (data/Paths/NODES0.DAT .. NODES63.DAT): vehicle nodes, ped nodes,
// links, navi nodes (lanes, direction, traffic lights), link lengths and road-crossing flags.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace sa {
// Node flag bits (PathNode::flags).
enum : uint32_t {
  kNodeLinkCountMask = 0xF,
  kNodeTrafficShift = 4,           // 2 bits: 0 full .. 3 low traffic
  kNodeRoadBlock = 1u << 6,
  kNodeBoats = 1u << 7,
  kNodeEmergencyOnly = 1u << 8,
  kNodeNotHighway = 1u << 12,
  kNodeHighway = 1u << 13,
  kNodeSpawnShift = 16,            // 4 bits: spawn probability 0..15
  kNodeParking = 1u << 21,
};
struct PathNode {
  float x = 0, y = 0, z = 0;
  uint16_t linkId = 0;   // first entry in PathArea::links (and the parallel per-link arrays)
  uint8_t linkCount = 0;
  float width = 0;       // extra path width (m)
  uint8_t floodFill = 0; // 1 = normal road network, 2 = boats, higher = separate segments
  uint32_t flags = 0;
};
struct PathLink {
  uint16_t area = 0;
  uint16_t node = 0;  // node id in that area's file: < vehicle count = vehicle node, else ped node
};
// Extra data for one road segment, placed between two vehicle nodes.
struct NaviNode {
  float x = 0, y = 0;
  uint16_t area = 0, node = 0;  // the segment's target vehicle node (the lower-id end)
  float dirX = 0, dirY = 0;     // unit direction towards that node
  float width = 0;
  uint8_t leftLanes = 0, rightLanes = 0;  // right = along dir, left = against it
  bool lightSameDir = false;  // traffic light faces along dir
  uint8_t lightPhase = 0;     // 0 none, 1 north-south cycle, 2 west-east cycle
  bool trainCrossing = false;
};
struct PathArea {
  std::vector<PathNode> vehNodes;
  std::vector<PathNode> pedNodes;  // node id = vehNodes.size() + index
  std::vector<PathLink> links;
  std::vector<uint16_t> naviLinks;   // per link: navi area << 10 | navi index (vehicle links only)
  std::vector<uint8_t> linkLength;   // per link, metres
  std::vector<uint8_t> crossing;     // per link: bit 0 road crossing, bit 1 ped traffic light
  std::vector<NaviNode> navi;
};
class RoadPaths {
 public:
  bool load(const std::string& gameRoot);
  const PathArea& area(int a) const { return areas_[a]; }
  // Vehicle nodes (ids below the area's vehicle count).
  bool validVehNode(uint16_t area, uint16_t node) const;
  const PathNode& getVehNode(uint16_t area, uint16_t node) const { return areas_[area].vehNodes[node]; }
  // Ped nodes, addressed by the node id used in links (vehicle count + index).
  bool validPedNode(uint16_t area, uint16_t nodeId) const;
  const PathNode& getPedNode(uint16_t area, uint16_t nodeId) const {
    return areas_[area].pedNodes[nodeId - areas_[area].vehNodes.size()];
  }
  bool isPedNodeId(uint16_t area, uint16_t nodeId) const { return area < 64 && nodeId >= areas_[area].vehNodes.size(); }
  // Navi node of a vehicle link (index into the area's links), or nullptr.
  const NaviNode* naviForLink(uint16_t area, uint32_t linkIndex) const;
  size_t totalVehNodes() const { return totalVeh_; }
  size_t totalPedNodes() const { return totalPed_; }
  size_t totalNaviNodes() const { return totalNavi_; }
  // Maps world (x, y) to area index 0..63 (8x8 grid over -3000..+3000).
  static int areaAt(float x, float y);
  // Shared traffic-light cycle (28 s), by game-independent seconds: navi light phase 1
  // (north-south) is green 0-9 s, amber 9-11; phase 2 (west-east) green 11-20, amber 20-22;
  // 22-28 all red, when pedestrians cross.
  enum Light { kGreen = 0, kAmber = 1, kRed = 2 };
  static constexpr float kLightCycle = 28.f;
  static int lightFor(int phase, double seconds);
  static bool pedsMayCross(double seconds);

 private:
  PathArea areas_[64];
  size_t totalVeh_ = 0, totalPed_ = 0, totalNavi_ = 0;
};
}  // namespace sa
