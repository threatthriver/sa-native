// Parses every map definition, placement, model and texture dictionary and reports failures.
#include <chrono>
#include <cstdio>
#include <set>

#include "../src/world.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: selftest <game dir>\n");
    return 2;
  }
  auto t0 = std::chrono::steady_clock::now();
  sa::World w;
  std::string err;
  if (!w.load(argv[1], err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  std::set<int> used;
  for (auto& in : w.instances) used.insert(in.defId);
  int okM = 0, badM = 0, missM = 0, okT = 0, badT = 0, missT = 0, lods = 0;
  size_t tris = 0, texCount = 0;
  std::set<std::string> txds;
  for (int id : used) {
    auto& d = w.defs[id];
    sa::Span s;
    if (!w.img.find(d.model + ".dff", s)) {
      if (missM++ < 5) std::fprintf(stderr, "missing model %s\n", d.model.c_str());
      continue;
    }
    sa::ModelData m;
    if (sa::parseDff(s, m)) okM++, tris += m.indices.size() / 3;
    else if (badM++ < 10) std::fprintf(stderr, "bad model %s\n", d.model.c_str());
    txds.insert(d.txd);
  }
  for (auto& t : txds) {
    sa::Span s;
    if (!w.img.find(t + ".txd", s)) {
      if (missT++ < 5) std::fprintf(stderr, "missing txd %s\n", t.c_str());
      continue;
    }
    std::vector<sa::TextureData> tex;
    if (sa::parseTxd(s, tex, false) && !tex.empty()) okT++, texCount += tex.size();
    else if (badT++ < 10) std::fprintf(stderr, "bad txd %s\n", t.c_str());
  }
  for (auto& in : w.instances) lods += in.isLod;
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("models ok=%d bad=%d missing=%d (%zu tris)\n", okM, badM, missM, tris);
  std::printf("txds ok=%d bad=%d missing=%d (%zu textures, decoded to RGBA)\n", okT, badT, missT, texCount);
  std::printf("lod instances=%d, total %.1fs\n", lods, sec);
  return badM || badT ? 1 : 0;
}
