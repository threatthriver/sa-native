// On-foot character controller: three stacked spheres pushed out of the game's collision mesh.
#pragma once
#include "collision.hpp"

namespace sa {

struct PlayerInput {
  float forward = 0, strafe = 0;  // -1..1, relative to the camera
  float camYaw = 0;
  bool sprint = false, walk = false, jump = false;
};

struct Player {
  V3 pos{2495.f, -1687.f, 14.f};  // feet
  V3 vel;
  float heading = 1.5708f;  // world yaw the body faces
  bool grounded = false;
  float speed2d = 0;

  void update(const CollisionWorld& cw, const PlayerInput& in, float dt);

 private:
  float acc_ = 0;
  void step(const CollisionWorld& cw, const PlayerInput& in, float h);
};

}  // namespace sa
