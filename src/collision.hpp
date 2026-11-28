// Collision: parses the game's COL2/COL3 data and answers sphere and ray queries against the placed world.
#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "world.hpp"

namespace sa {

struct V3 {
  float x = 0, y = 0, z = 0;
};

struct ColModel {
  std::vector<V3> verts;
  std::vector<uint32_t> tris;  // 3 indices per triangle
  std::vector<uint8_t> triMat; // surface id per triangle (index into surfinfo.dat)
  struct Sphere {
    V3 c;
    float r;
  };
  struct Box {
    V3 mn, mx;
  };
  std::vector<Sphere> spheres;
  std::vector<Box> boxes;
  V3 mn, mx;
  // 2D grid over the local XY bounds, listing triangles per cell.
  float cell = 8;
  int gw = 1, gh = 1;
  std::vector<std::vector<uint32_t>> grid;
  void buildGrid();
};

struct Hit {
  bool hit = false;
  float t = 1;  // fraction along the ray
  V3 normal;
  uint8_t material = 0;  // surface id of the triangle that was hit
};

class CollisionWorld {
 public:
  // Loads every .col file in the IMG archives and indexes the world's instances.
  void build(const World& w);
  // Pushes a sphere out of all geometry. Returns true if anything was touched; groundNormal gets the most
  // upward-facing contact normal.
  bool resolveSphere(V3& c, float r, V3& push, float& bestUpZ) const;
  Hit raycast(V3 a, V3 b) const;
  size_t modelCount() const { return models_.size(); }
  size_t instanceCount() const { return insts_.size(); }

 private:
  struct Inst {
    const ColModel* m;
    float pos[3];
    float rot[9];
    V3 wmn, wmx;
  };
  std::unordered_map<std::string, std::unique_ptr<ColModel>> models_;
  std::vector<Inst> insts_;
  static constexpr float kCell = 50.f;
  static constexpr float kOrigin = -3600.f;
  static constexpr int kDim = 144;  // covers -3600..+3600
  std::vector<std::vector<uint32_t>> cells_;
  template <typename F>
  void forNearby(V3 mn, V3 mx, F&& f) const;
};

}  // namespace sa
