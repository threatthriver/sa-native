// Game clock to sky and light colours. Sky and water colours come from data/timecyc.dat (first weather type,
// eight keyframes); the lighting tint curve is our own.
#pragma once
#include <string>

namespace sa {

struct Atmos {
  float skyTop[3], horizon[3], water[4];
  float lightScale[3];
  float day;         // 0 night .. 1 full day
  float sunDir[3];   // unit vector towards the sun (may point below the horizon)
};

class Atmosphere {
 public:
  bool load(const std::string& timecycPath);
  void evaluate(float hour, Atmos& out) const;

 private:
  struct Key {
    float top[3] = {0.27f, 0.46f, 0.82f}, bot[3] = {0.14f, 0.46f, 0.78f}, water[4] = {0.35f, 0.66f, 0.66f, 0.94f};
  };
  Key keys_[9];
};

}  // namespace sa
