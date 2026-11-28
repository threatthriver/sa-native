#include "world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace sa {

static std::string baseName(const std::string& path) {
  size_t s = path.find_last_of("/\\");
  std::string b = s == std::string::npos ? path : path.substr(s + 1);
  size_t d = b.find_last_of('.');
  return lower(d == std::string::npos ? b : b.substr(0, d));
}

// IPL quaternions rotate world->object, so the conjugate is applied to place the object.
static void quatToMatrix(const float q[4], float m[9]) {
  float x = -q[0], y = -q[1], z = -q[2], w = q[3];
  float l = std::sqrt(x * x + y * y + z * z + w * w);
  if (l < 1e-8f) l = 1;
  x /= l, y /= l, z /= l, w /= l;
  // column-major: m[col*3 + row]
  m[0] = 1 - 2 * (y * y + z * z);
  m[1] = 2 * (x * y + z * w);
  m[2] = 2 * (x * z - y * w);
  m[3] = 2 * (x * y - z * w);
  m[4] = 1 - 2 * (x * x + z * z);
  m[5] = 2 * (y * z + x * w);
  m[6] = 2 * (x * z + y * w);
  m[7] = 2 * (y * z - x * w);
  m[8] = 1 - 2 * (x * x + y * y);
}

bool World::timeVisible(const ObjDef& d) const {
  if (d.timeOn < 0 || d.timeOn == d.timeOff) return true;
  if (d.timeOn < d.timeOff) return hour >= d.timeOn && hour < d.timeOff;
  return hour >= d.timeOn || hour < d.timeOff;
}

bool World::load(const std::string& gameRoot, std::string& err) {
  root = gameRoot;
  for (const char* p : {"models/gta3.img", "models/gta_int.img"}) {
    std::string path = resolvePath(root, p);
    if (path.empty() || !img.add(path)) {
      err = std::string("cannot open ") + p;
      return false;
    }
  }
  std::string gtadat;
  if (!readFile(resolvePath(root, "data/gta.dat"), gtadat)) {
    err = "cannot read data/gta.dat";
    return false;
  }

  std::vector<std::string> ides = {"data/default.ide"}, ipls;
  {
    size_t a = 0;
    while (a < gtadat.size()) {
      size_t b = gtadat.find('\n', a);
      if (b == std::string::npos) b = gtadat.size();
      std::string line = trim(gtadat.substr(a, b - a));
      a = b + 1;
      if (line.empty() || line[0] == '#') continue;
      size_t sp = line.find_first_of(" \t");
      if (sp == std::string::npos) continue;
      std::string kind = lower(line.substr(0, sp)), arg = trim(line.substr(sp + 1));
      if (kind == "ide") ides.push_back(arg);
      else if (kind == "ipl") ipls.push_back(arg);
      else if (kind == "img") {
        std::string p = resolvePath(root, arg);
        if (!p.empty()) img.add(p);
      }
    }
  }

  for (auto& f : ides) {
    std::string text;
    std::string p = resolvePath(root, f);
    if (p.empty() || !readFile(p, text)) {
      std::fprintf(stderr, "warning: missing IDE %s\n", f.c_str());
      continue;
    }
    parseIde(text, defs, txdParent);
  }

  // Text IPLs; remember where each file's instances start so binary streams can resolve LOD indices.
  std::vector<Placement> all;
  std::unordered_map<std::string, std::pair<size_t, size_t>> textRange;  // base -> [start, count]
  for (auto& f : ipls) {
    std::string text;
    std::string p = resolvePath(root, f);
    if (p.empty() || !readFile(p, text)) {
      std::fprintf(stderr, "warning: missing IPL %s\n", f.c_str());
      continue;
    }
    std::vector<Placement> pl;
    parseTextIpl(text, pl);
    size_t start = all.size();
    for (auto& x : pl) {
      if (x.lod >= 0) x.lod += (int)start;
      all.push_back(x);
    }
    textRange[baseName(f)] = {start, pl.size()};
  }

  // Binary stream IPLs inside the IMG archives: "<base>_stream<N>.ipl".
  std::set<std::string> streamNames;
  for (auto& n : img.allNames())
    if (n.find("_stream") != std::string::npos && n.size() > 4 && n.substr(n.size() - 4) == ".ipl")
      streamNames.insert(n);
  for (auto& n : streamNames) {
    Span s;
    if (!img.find(n, s)) continue;
    std::vector<Placement> pl;
    if (!parseBinaryIpl(s, pl)) continue;
    std::string base = n.substr(0, n.find("_stream"));
    auto it = textRange.find(base);
    for (auto& x : pl) {
      if (x.lod >= 0) {
        if (it != textRange.end() && (size_t)x.lod < it->second.second) x.lod += (int)it->second.first;
        else x.lod = -1;
      }
      all.push_back(x);
    }
  }

  // Build instances for exterior objects with a known definition.
  std::vector<int> remap(all.size(), -1);
  for (size_t i = 0; i < all.size(); i++) {
    const Placement& p = all[i];
    int interior = p.interior & 0xFF;
    if (interior != 0 && interior != 13) continue;
    auto d = defs.find(p.id);
    if (d == defs.end()) continue;
    Instance in;
    in.defId = p.id;
    std::copy(p.pos, p.pos + 3, in.pos);
    quatToMatrix(p.rot, in.rot);
    in.drawDist = std::min(d->second.drawDist, 3000.f);
    remap[i] = (int)instances.size();
    instances.push_back(std::move(in));
  }
  for (size_t i = 0; i < all.size(); i++) {
    int me = remap[i];
    if (me < 0 || all[i].lod < 0 || (size_t)all[i].lod >= all.size()) continue;
    int lod = remap[all[i].lod];
    if (lod < 0 || lod == me) continue;
    instances[me].parentLod = lod;
    Instance& L = instances[lod];
    L.isLod = true;
    L.children.push_back(me);
    L.lodHideDist = std::max(L.lodHideDist, instances[me].drawDist);
  }

  std::string water;
  if (readFile(resolvePath(root, "data/water.dat"), water)) parseWater(water, this->water);

  std::fprintf(stderr, "world: %zu defs, %zu placements, %zu exterior instances, %zu water polys\n", defs.size(),
               all.size(), instances.size(), this->water.size());
  return true;
}

}  // namespace sa
