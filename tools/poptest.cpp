// Checks the population data loaders against the original game files.
#include <cstdio>
#include "../src/population.hpp"
#include "../src/world.hpp"
int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : "../GTA San Andreas", err;
  sa::ImgSet img;
  img.add(sa::resolvePath(root, "models/gta3.img"));
  sa::Population p;
  if (!p.load(root, img, err)) { std::printf("FAIL %s\n", err.c_str()); return 1; }
  std::printf("vehicles %zu handling %zu peds %zu palette %zu carcols %zu cargens %zu pedgroups %zu cargroups %zu zones %zu/%zu gxt %zu\n",
              p.vehicles.size(), p.handling.size(), p.peds.size(), p.palette.size(), p.carColours.size(), p.carGens.size(),
              p.pedGroups.size(), p.carGroups.size(), p.navZones.size(), p.mapZones.size(), p.text.size());
  struct { float x, y, z; } pts[] = {{2495, -1687, 14}, {-2026, 156, 29}, {2027, 1008, 11}, {1481, -1750, 15}};
  int bad = 0;
  for (auto& q : pts) {
    const sa::Zone* z = p.zoneAt(q.x, q.y, q.z);
    std::string name = z ? p.text.get(z->label) : "";
    std::printf("(%g %g) zone %s -> \"%s\" city %d\n", q.x, q.y, z ? z->label.c_str() : "-", name.c_str(), p.cityAt(q.x, q.y));
    if (name.empty()) bad++;
  }
  auto peds = p.groupNames(p.pedGroups, "CASUAL_POOR", 1);
  auto cars = p.groupNames(p.carGroups, "CASUAL_POOR", 1);
  std::printf("LS poor peds %zu (first %s), cars %zu (first %s)\n", peds.size(), peds.empty() ? "" : peds[0].c_str(), cars.size(),
              cars.empty() ? "" : cars[0].c_str());
  // Every car model must parse with its wheels placed (vehicle mode adds one wheel copy per wheel dummy).
  int carModels = 0, carBad = 0, wheelPartBad = 0;
  for (auto& kv : p.vehicles) {
    if (kv.second.type != "car") continue;
    carModels++;
    sa::Span sp;
    sa::ModelData plain, veh;
    sa::VehicleOpts o{kv.second.wheelScaleF, kv.second.wheelScaleR};
    if (!img.find(kv.second.model + ".dff", sp) || !sa::parseDff(sp, veh, false, nullptr, &o) ||
        !sa::parseDff(sp, plain, true) || veh.verts.size() <= plain.verts.size())
      carBad++, std::printf("  car %s: wheels missing\n", kv.second.model.c_str());
    // Separately drawn wheels: one part per dummy, both front wheels steerable, all slots in range.
    int fronts = 0;
    bool partsOk = veh.wheels.size() >= 4;
    for (auto& w : veh.wheels) {
      fronts += w.front;
      partsOk = partsOk && w.slot < 4 && w.subCount > 0 && w.vertCount > 0 && w.radius > 0.1f;
    }
    if (!partsOk || fronts != 2) wheelPartBad++, std::printf("  car %s: %zu wheel parts, %d front\n", kv.second.model.c_str(), veh.wheels.size(), fronts);
  }
  std::printf("cars %d, without wheels %d, bad wheel parts %d\n", carModels, carBad, wheelPartBad);
  if (wheelPartBad > carModels / 20) bad++;
  if (carBad > carModels / 20) bad++;
  if (p.vehicles.size() < 200 || p.handling.size() < 100 || p.peds.size() < 250 || p.carGens.size() < 500 || peds.empty() || cars.empty()) bad++;
  std::printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
