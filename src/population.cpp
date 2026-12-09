#include "population.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace sa {

namespace {

template <class T>
T rdv(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}

std::vector<std::string> textLines(const std::string& text, std::vector<std::string>* comments = nullptr) {
  std::vector<std::string> out;
  std::stringstream ss(text);
  std::string l;
  while (std::getline(ss, l)) {
    std::string comment;
    size_t h = l.find('#');
    if (h != std::string::npos) comment = trim(l.substr(h + 1)), l = l.substr(0, h);
    size_t s = l.find("//");
    if (s != std::string::npos) l = l.substr(0, s);
    l = trim(l);
    if (l.empty()) continue;
    out.push_back(l);
    if (comments) comments->push_back(comment);
  }
  return out;
}

bool readText(const std::string& root, const std::string& rel, std::string& out) {
  std::string p = resolvePath(root, rel);
  return !p.empty() && readFile(p, out);
}

}  // namespace

uint32_t gxtKey(const std::string& key) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    init = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  for (char ch : key) {
    uint8_t c = (uint8_t)std::toupper((unsigned char)ch);
    crc = table[(c ^ crc) & 0xFF] ^ (crc >> 8);
  }
  return crc;
}

bool GameText::load(const std::string& path) {
  std::string d;
  if (path.empty() || !readFile(path, d) || d.size() < 12) return false;
  const uint8_t* b = (const uint8_t*)d.data();
  size_t n = d.size();
  if (rdv<uint16_t>(b) != 4 || std::memcmp(b + 4, "TABL", 4) != 0) return false;
  uint32_t tablSize = rdv<uint32_t>(b + 8);
  for (uint32_t e = 0; e + 12 <= tablSize && 12 + e + 12 <= n; e += 12) {
    std::string name((const char*)b + 12 + e, strnlen((const char*)b + 12 + e, 8));
    if (name != "MAIN") continue;
    size_t off = rdv<uint32_t>(b + 12 + e + 8);
    if (off + 8 > n || std::memcmp(b + off, "TKEY", 4) != 0) return false;
    uint32_t keySize = rdv<uint32_t>(b + off + 4);
    size_t keys = off + 8, dat = keys + keySize;
    if (dat + 8 > n || std::memcmp(b + dat, "TDAT", 4) != 0) return false;
    uint32_t datSize = rdv<uint32_t>(b + dat + 4);
    const char* text = (const char*)b + dat + 8;
    if (dat + 8 + datSize > n) return false;
    for (uint32_t k = 0; k + 8 <= keySize; k += 8) {
      uint32_t to = rdv<uint32_t>(b + keys + k), crc = rdv<uint32_t>(b + keys + k + 4);
      if (to >= datSize) continue;
      text_[crc] = std::string(text + to, strnlen(text + to, datSize - to));
    }
    return true;
  }
  return false;
}

std::string GameText::get(const std::string& key) const {
  auto it = text_.find(gxtKey(key));
  return it == text_.end() ? "" : it->second;
}

bool Population::load(const std::string& root, const ImgSet& img, std::string& err) {
  std::string t;
  // vehicles.ide: id, model, txd, type, handling, game name, anims, class, freq, flags, comprules, wheel id,
  // wheel scale front, wheel scale rear, upgrade class.
  if (!readText(root, "data/vehicles.ide", t)) {
    err = "cannot read data/vehicles.ide";
    return false;
  }
  {
    bool cars = false;
    for (auto& l : textLines(t)) {
      std::string ll = lower(l);
      if (ll == "cars") cars = true;
      else if (ll == "end") cars = false;
      else if (cars) {
        auto f = splitFields(l);
        if (f.size() < 14) continue;
        VehicleDef v;
        v.id = std::atoi(f[0].c_str());
        v.model = lower(f[1]);
        v.txd = lower(f[2]);
        v.type = lower(f[3]);
        v.handlingId = lower(f[4]);
        v.gameName = f[5];
        v.wheelScaleF = (float)std::atof(f[12].c_str());
        v.wheelScaleR = (float)std::atof(f[13].c_str());
        vehicleByName[v.model] = v.id;
        vehicles[v.id] = v;
      }
    }
  }
  // handling.cfg: vehicle handling parameters.
  if (readText(root, "data/handling.cfg", t)) {
    std::stringstream ss(t);
    std::string l;
    while (std::getline(ss, l)) {
      size_t semi = l.find(';');
      if (semi != std::string::npos) l = l.substr(0, semi);
      l = trim(l);
      if (l.empty() || !std::isalnum((unsigned char)l[0])) continue;
      auto f = splitFields(l);
      // Car lines have 36 columns (A..aj; the header's column E is not in the data). Lines
      // starting with '!' (bikes), '$' (flying) and '%' (boats) are skipped by the isalnum test.
      if (f.size() < 36) continue;
      auto F = [&](int i) { return (float)std::atof(f[(size_t)i].c_str()); };
      auto I = [&](int i) { return std::atoi(f[(size_t)i].c_str()); };
      auto C = [&](int i, char d) { return f[(size_t)i].empty() ? d : (char)std::toupper((unsigned char)f[(size_t)i][0]); };
      HandlingData h;
      h.id = lower(f[0]);
      h.mass = std::max(1.f, F(1));
      h.turnMass = std::max(1.f, F(2));
      h.dragMult = std::max(0.f, F(3));
      h.com[0] = F(4), h.com[1] = F(5), h.com[2] = F(6);
      h.percentSubmerged = I(7);
      h.tractionMult = F(8);
      h.tractionLoss = F(9);
      h.tractionBias = F(10);
      h.gears = std::clamp(I(11), 1, 6);
      h.maxVelocity = std::max(5.f, F(12));
      h.engineAccel = std::max(0.1f, F(13));
      h.engineInertia = F(14);
      h.driveType = C(15, 'R');
      h.engineType = C(16, 'P');
      h.brakeDecel = std::max(0.1f, F(17));
      h.brakeBias = F(18);
      h.abs = I(19) != 0;
      h.steeringLock = std::clamp(F(20), 5.f, 60.f);
      h.suspForce = F(21);
      h.suspDamping = F(22);
      h.suspHighSpdComDamp = F(23);
      h.suspUpper = F(24);
      h.suspLower = F(25);
      h.suspBias = F(26);
      h.antiDive = F(27);
      h.seatOffset = F(28);
      h.collisionDamageMult = F(29);
      h.monetaryValue = I(30);
      h.modelFlags = (uint32_t)std::strtoul(f[31].c_str(), nullptr, 16);
      h.handlingFlags = (uint32_t)std::strtoul(f[32].c_str(), nullptr, 16);
      h.frontLights = I(33), h.rearLights = I(34), h.animGroup = I(35);
      handling[h.id] = h;
    }
  }
  // peds.ide: id, model, txd, ped type, stats, anim group, ...
  if (readText(root, "data/peds.ide", t)) {
    bool on = false;
    for (auto& l : textLines(t)) {
      std::string ll = lower(l);
      if (ll == "peds") on = true;
      else if (ll == "end") on = false;
      else if (on) {
        auto f = splitFields(l);
        if (f.size() < 6) continue;
        PedDef p;
        p.id = std::atoi(f[0].c_str());
        p.model = lower(f[1]);
        p.txd = lower(f[2]);
        p.pedType = f[3];
        p.animGroup = lower(f[5]);
        pedByName[p.model] = p.id;
        peds[p.id] = p;
      }
    }
  }
  // carcols.dat: "col" palette, then "car" with colour pairs per model.
  if (readText(root, "data/carcols.dat", t)) {
    std::string sec;
    for (auto& l : textLines(t)) {
      std::string ll = lower(l);
      if (sec.empty()) {
        sec = ll;
        continue;
      }
      if (ll == "end") {
        sec.clear();
        continue;
      }
      auto f = splitFields(l);
      if (sec == "col" && f.size() >= 3) {
        palette.push_back({(uint8_t)std::atoi(f[0].c_str()), (uint8_t)std::atoi(f[1].c_str()),
                           (uint8_t)std::atoi(f[2].c_str())});
      } else if ((sec == "car" || sec == "car4") && f.size() >= 3) {
        auto& v = carColours[lower(f[0])];
        size_t step = sec == "car" ? 2 : 4;
        for (size_t i = 1; i + 1 < f.size(); i += step) v.push_back({std::atoi(f[i].c_str()), std::atoi(f[i + 1].c_str())});
      }
    }
  }
  // Population groups (one per line, label in the comment).
  for (auto [file, out] : {std::pair{"data/pedgrp.dat", &pedGroups}, std::pair{"data/cargrp.dat", &carGroups}}) {
    if (!readText(root, file, t)) continue;
    std::vector<std::string> comments;
    auto ls = textLines(t, &comments);
    for (size_t i = 0; i < ls.size(); i++) {
      Group g;
      g.label = comments[i];
      for (auto& n : splitFields(ls[i])) g.names.push_back(lower(n));
      out->push_back(g);
    }
  }
  // Zones: name, type, x1 y1 z1 x2 y2 z2, level, label.
  for (auto [file, out] : {std::pair{"data/info.zon", &navZones}, std::pair{"data/map.zon", &mapZones}}) {
    if (!readText(root, file, t)) continue;
    for (auto& l : textLines(t)) {
      auto f = splitFields(l);
      if (f.size() < 10) continue;
      Zone z;
      z.name = f[0];
      for (int k = 0; k < 3; k++) {
        float a = (float)std::atof(f[2 + k].c_str()), b = (float)std::atof(f[5 + k].c_str());
        z.mn[k] = std::min(a, b), z.mx[k] = std::max(a, b);
      }
      z.level = std::atoi(f[8].c_str());
      z.label = f[9];
      out->push_back(z);
    }
  }
  text.load(resolvePath(root, "text/american.gxt"));
  // Parked-car generators from the binary stream IPLs. Header: counts at 4 (instances) and 20 (cars),
  // car block offset at 60. Each car: pos[3], angle, model, colour 1, colour 2, flags... (48 bytes).
  for (auto& n : img.allNames()) {
    if (n.size() < 4 || n.compare(n.size() - 4, 4, ".ipl") != 0) continue;
    Span s;
    if (!img.find(n, s) || s.size < 76 || std::memcmp(s.data, "bnry", 4) != 0) continue;
    int32_t count = rdv<int32_t>(s.data + 20), off = rdv<int32_t>(s.data + 60);
    if (count <= 0 || off < 0 || (size_t)off + (size_t)count * 48 > s.size) continue;
    for (int32_t i = 0; i < count; i++) {
      const uint8_t* p = s.data + off + (size_t)i * 48;
      CarGen g;
      for (int k = 0; k < 3; k++) g.pos[k] = rdv<float>(p + k * 4);
      g.angle = rdv<float>(p + 12);
      g.model = rdv<int32_t>(p + 16);
      g.col1 = rdv<int32_t>(p + 20);
      g.col2 = rdv<int32_t>(p + 24);
      carGens.push_back(g);
    }
  }
  return true;
}

const Zone* Population::zoneAt(float x, float y, float z) const {
  const Zone* best = nullptr;
  float bestArea = 1e30f;
  for (auto& zn : navZones) {
    if (x < zn.mn[0] || x > zn.mx[0] || y < zn.mn[1] || y > zn.mx[1] || z < zn.mn[2] || z > zn.mx[2]) continue;
    float a = (zn.mx[0] - zn.mn[0]) * (zn.mx[1] - zn.mn[1]);
    if (a < bestArea) bestArea = a, best = &zn;
  }
  return best;
}

int Population::cityAt(float x, float y) const {
  for (auto& z : mapZones)
    if (x >= z.mn[0] && x <= z.mx[0] && y >= z.mn[1] && y <= z.mx[1] && z.level >= 1 && z.level <= 3)
      return z.level;
  // map.zon only lists SF and LV boxes; everything south-east of them is Los Santos.
  return (x > 44.f && y < -768.f) ? 1 : 0;
}

std::vector<std::string> Population::groupNames(const std::vector<Group>& g, const std::string& key, int city) const {
  const char* tag = city == 2 ? "(SF)" : city == 3 ? "(VEGAS)" : "";
  const Group* fallback = nullptr;
  for (auto& gr : g) {
    if (gr.label.find(key) == std::string::npos) continue;
    bool sf = gr.label.find("(SF)") != std::string::npos, lv = gr.label.find("(VEGAS)") != std::string::npos;
    if (*tag ? gr.label.find(tag) != std::string::npos : (!sf && !lv)) return gr.names;
    if (!fallback) fallback = &gr;
  }
  return fallback ? fallback->names : std::vector<std::string>{};
}

}  // namespace sa
