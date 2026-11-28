// Loads the San Andreas map layout (gta.dat -> IDE definitions + text/binary IPL placements).
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "formats.hpp"

namespace sa {

struct Instance {
  int defId = 0;
  float pos[3];
  float rot[9];  // column-major 3x3 rotation
  float drawDist = 100;
  bool isLod = false;              // referenced as the LOD of another instance
  float lodHideDist = 0;           // LOD hides when the camera is closer than this
  std::vector<int> children;       // HD instances that replace this LOD up close
  int parentLod = -1;              // LOD instance replacing this one when far
};

struct World {
  std::string root;
  ImgSet img;
  std::unordered_map<int, ObjDef> defs;
  std::unordered_map<std::string, std::string> txdParent;
  std::vector<Instance> instances;
  std::vector<WaterPoly> water;
  int hour = 12;

  bool load(const std::string& gameRoot, std::string& err);
  bool timeVisible(const ObjDef& d) const;
};

}  // namespace sa
