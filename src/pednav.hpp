// Pedestrian path network queries on top of RoadPaths: ped-node neighbours with crossing flags,
// a spatial grid of ped segments (nearest segment, segments near a point) and of car path lines
// (distance to the nearest road, used by tests), and dead-end stubs (paths leading to doors).
#pragma once
#include <climits>
#include <cstdint>
#include <vector>
#include "paths.hpp"
namespace sa {
struct PedNodeRef {
  uint16_t area = 0xFFFF, node = 0;  // node = link id (vehicle count + ped index)
  bool valid() const { return area < 64; }
  bool operator==(const PedNodeRef& o) const { return area == o.area && node == o.node; }
  bool operator!=(const PedNodeRef& o) const { return !(*this == o); }
};
// Crossing flags of a ped link: bit 0 crosses a road (file flag, or the link cuts a car path
// line), bit 1 ped traffic light (file flag).
enum : uint8_t { kPedCrossRoad = 1, kPedCrossLight = 2 };
struct PedSeg {
  PedNodeRef a, b;
  uint8_t cross = 0;
  float len = 0;
  float spawn = 1;  // 0..1 spawn weight per metre, from the node flags
  uint32_t linkA = UINT32_MAX, linkB = UINT32_MAX;  // the link's index from a's and from b's side
};
struct PedNeighbour {
  PedNodeRef n;
  uint8_t cross = 0;
};
class PedNav {
 public:
  void build(const RoadPaths& rp);
  bool ready() const { return rp_ != nullptr && !segs_.empty(); }
  const PathNode& node(PedNodeRef r) const { return rp_->getPedNode(r.area, r.node); }
  // Ped-node neighbours of `n` (at most `max`) with the crossing flags of each link.
  int neighbours(PedNodeRef n, PedNeighbour* out, int max) const;
  // True when `n` lies on a dead-end branch (a stub leading to a door or a dead end).
  bool isStub(PedNodeRef n) const;
  // Nearest ped segment within maxDist of (x, y) whose height is within zTol of z; -1 if none.
  // t = position along the segment (0 at a, 1 at b), dist = horizontal distance.
  int nearestSegment(float x, float y, float z, float maxDist, float zTol, bool skipCrossings, float& t,
                     float& dist) const;
  // Indices of segments touching the grid cells within r of (x, y) (may contain farther ones).
  void segmentsNear(float x, float y, float r, std::vector<int>& out) const;
  const PedSeg& seg(int i) const { return segs_[i]; }
  size_t segmentCount() const { return segs_.size(); }
  // Horizontal distance from (x, y) to the nearest car path line within maxDist (else maxDist).
  float roadDistance(float x, float y, float z, float maxDist) const;
 private:
  struct Grid {
    std::vector<uint32_t> start, items;
    void build(const std::vector<float>& boxes, size_t n);  // 4 floats per item: x0 y0 x1 y1
    template <typename F>
    void query(float x0, float y0, float x1, float y1, F&& f) const;
  };
  struct RoadSeg {
    float ax, ay, az, bx, by, bz;
  };
  static constexpr float kCell = 16.f, kOrigin = -3000.f;
  static constexpr int kDim = 375;  // 6000 m / 16 m
  const RoadPaths* rp_ = nullptr;
  std::vector<PedSeg> segs_;
  std::vector<RoadSeg> roads_;
  Grid segGrid_, roadGrid_;
  std::vector<uint8_t> cross_[64];  // per link of each area: crossing flags of both directions
  std::vector<uint8_t> stub_[64];   // per ped node of each area
};
// Distance from p to segment ab in 2D; t gets the clamped projection parameter.
float segDistance2D(float px, float py, float ax, float ay, float bx, float by, float& t);
}  // namespace sa
