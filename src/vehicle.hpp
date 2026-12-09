// Vehicle physics controller using handling.cfg parameters and 4-point ground + sphere collision.
#pragma once
#include "collision.hpp"
#include "population.hpp"

namespace sa {

struct VehicleInput {
  float throttle = 0;   // -1 (brake/reverse) .. +1 (accelerate)
  float steer = 0;      // -1 (right) .. +1 (left)
  bool handbrake = false;
};

struct VehicleState {
  int defId = 0;
  V3 pos{0, 0, 0};
  V3 vel{0, 0, 0};
  float angle = 0;      // yaw in radians (local +Y faces (-sin(angle), cos(angle)))
  float pitch = 0;      // terrain + accel/brake pitch
  float roll = 0;       // terrain + cornering roll
  float steerAngle = 0; // current front wheel angle (radians)
  float minZ = 0;       // model's lowest local Z (ground offset)
  float halfW = 0.9f;   // half-width (local X)
  float halfL = 2.0f;   // half-length (local Y)
  float col[2][4] = {{0.8f, 0.8f, 0.8f, 1.f}, {0.8f, 0.8f, 0.8f, 1.f}};
  bool grounded = false;
  float speed = 0;      // signed forward speed (m/s)
  // Per wheel, 0 front-left, 1 front-right, 2 rear-left, 3 rear-right (for drawing).
  float wheelSpin[4] = {0, 0, 0, 0};    // rolling angle (radians), grows when driving forward
  float wheelOffset[4] = {0, 0, 0, 0};  // suspension travel from the rest position (m, + = up)

  void update(const CollisionWorld& cw, const HandlingData& hd, const VehicleInput& in, float dt);
  // Builds a column-major 4x4 model matrix for rendering.
  void modelMatrix(float out[16]) const;
};

}  // namespace sa
