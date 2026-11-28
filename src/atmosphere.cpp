#include "atmosphere.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "formats.hpp"

namespace sa {

static const float kHours[9] = {0, 5, 6, 7, 12, 19, 20, 22, 24};
// Lighting tint at the same keyframes (our own curve: cold at night, warm at dawn and dusk).
static const float kTint[9][3] = {{0.23f, 0.27f, 0.43f}, {0.26f, 0.30f, 0.46f}, {0.70f, 0.57f, 0.55f},
                                  {0.92f, 0.85f, 0.80f}, {1.00f, 0.99f, 0.96f}, {0.95f, 0.85f, 0.75f},
                                  {0.60f, 0.45f, 0.42f}, {0.30f, 0.32f, 0.46f}, {0.23f, 0.27f, 0.43f}};

bool Atmosphere::load(const std::string& path) {
  std::string text;
  if (!readFile(path, text)) return false;
  size_t a = 0;
  int row = 0;
  while (a < text.size() && row < 8) {
    size_t b = text.find('\n', a);
    if (b == std::string::npos) b = text.size();
    std::string line = trim(text.substr(a, b - a));
    a = b + 1;
    if (line.empty() || line[0] == '/' || line[0] == '#') continue;
    auto f = splitFields(line);
    if (f.size() < 40) continue;
    auto v = [&](int i) { return (float)std::atof(f[i].c_str()) / 255.f; };
    Key& k = keys_[row++];
    for (int c = 0; c < 3; c++) k.top[c] = v(9 + c), k.bot[c] = v(12 + c);
    for (int c = 0; c < 4; c++) k.water[c] = v(36 + c);
  }
  keys_[8] = keys_[0];
  return row == 8;
}

static float smooth(float a, float b, float x) {
  float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
  return t * t * (3 - 2 * t);
}

void Atmosphere::evaluate(float hour, Atmos& o) const {
  hour = std::fmod(std::fmod(hour, 24.f) + 24.f, 24.f);
  int i = 0;
  while (i < 7 && hour >= kHours[i + 1]) i++;
  float t = (hour - kHours[i]) / (kHours[i + 1] - kHours[i]);
  const Key &A = keys_[i], &B = keys_[i + 1];
  auto lerp = [&](float x, float y) { return x + (y - x) * t; };
  float bot[3];
  for (int c = 0; c < 3; c++) {
    o.skyTop[c] = lerp(A.top[c], B.top[c]);
    bot[c] = lerp(A.bot[c], B.bot[c]);
    o.lightScale[c] = lerp(kTint[i][c], kTint[i + 1][c]);
  }
  for (int c = 0; c < 4; c++) o.water[c] = lerp(A.water[c], B.water[c]);
  float lum = 0.3f * o.lightScale[0] + 0.59f * o.lightScale[1] + 0.11f * o.lightScale[2];
  const float haze[3] = {0.74f, 0.80f, 0.88f};
  for (int c = 0; c < 3; c++) o.horizon[c] = bot[c] * 0.5f + haze[c] * lum * 0.5f;

  float ang = (hour - 5.5f) / 14.5f * 3.14159265f;  // rises east (+X) about 5:30, sets west about 20:00
  float x = std::cos(ang), y = -0.3f, z = std::sin(ang);
  float l = std::sqrt(x * x + y * y + z * z);
  o.sunDir[0] = x / l, o.sunDir[1] = y / l, o.sunDir[2] = z / l;
  o.day = smooth(-0.05f, 0.25f, o.sunDir[2]);
}

}  // namespace sa
