// Data for the living world: vehicle and ped definitions, car colours, parked-car generators,
// population groups, map zones and the game's text (GXT) for zone names.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "formats.hpp"

namespace sa {

struct VehicleDef {
  int id = 0;
  std::string model, txd, type, gameName;  // model/txd lowercase, type "car", "bike", "boat"...
  float wheelScaleF = 0.7f, wheelScaleR = 0.7f;
};

struct PedDef {
  int id = 0;
  std::string model, txd, pedType, animGroup;  // lowercase except pedType
};

struct CarGen {
  float pos[3] = {0, 0, 0};
  float angle = 0;  // radians around Z
  int model = -1;   // -1 = pick a car from the local population group
  int col1 = -1, col2 = -1;
};

struct Zone {
  std::string name, label;  // label is the GXT key of the area name
  float mn[3], mx[3];
  int level = 0;  // map.zon: 1 Los Santos, 2 San Fierro, 3 Las Venturas
};

// Text from text/american.gxt (San Andreas format: 8-bit, CRC32 keys). Only the MAIN table is loaded.
class GameText {
 public:
  bool load(const std::string& path);
  std::string get(const std::string& key) const;  // "" when missing
  size_t size() const { return text_.size(); }

 private:
  std::unordered_map<uint32_t, std::string> text_;
};

struct Population {
  std::unordered_map<int, VehicleDef> vehicles;
  std::unordered_map<std::string, int> vehicleByName;
  std::unordered_map<int, PedDef> peds;
  std::unordered_map<std::string, int> pedByName;
  std::vector<std::array<uint8_t, 3>> palette;                            // carcols.dat "col"
  std::unordered_map<std::string, std::vector<std::array<int, 2>>> carColours;  // model -> colour pairs
  std::vector<CarGen> carGens;
  struct Group {
    std::string label;  // the trailing comment, e.g. "POPCYCLE_GROUP_CASUAL_POOR (SF)"
    std::vector<std::string> names;
  };
  std::vector<Group> pedGroups, carGroups;
  std::vector<Zone> navZones, mapZones;  // info.zon (area names) and map.zon (cities)
  GameText text;

  bool load(const std::string& root, const ImgSet& img, std::string& err);
  // Smallest info.zon zone containing the point, or nullptr.
  const Zone* zoneAt(float x, float y, float z) const;
  int cityAt(float x, float y) const;  // 1 LS, 2 SF, 3 LV, 0 countryside
  // Ped or car model names for a group whose label contains `key`, preferring the variant for `city`.
  std::vector<std::string> groupNames(const std::vector<Group>& g, const std::string& key, int city) const;
};

uint32_t gxtKey(const std::string& key);

}  // namespace sa
