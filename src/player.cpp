#include "player.hpp"

#include <algorithm>
#include <cmath>

namespace sa {

static constexpr float kRadius = 0.35f;
static constexpr float kOffsets[3] = {0.35f, 0.9f, 1.45f};
static constexpr float kStep = 1.0f / 120.0f;

void Player::update(const CollisionWorld& cw, const PlayerInput& in, float dt) {
  acc_ += std::min(dt, 0.25f);
  while (acc_ >= kStep) {
    step(cw, in, kStep);
    acc_ -= kStep;
  }
}

void Player::step(const CollisionWorld& cw, const PlayerInput& in, float h) {
  // Desired horizontal velocity from input, relative to the camera's yaw.
  float fx = std::cos(in.camYaw), fy = std::sin(in.camYaw);
  float rx = fy, ry = -fx;
  float dx = fx * in.forward + rx * in.strafe, dy = fy * in.forward + ry * in.strafe;
  float len = std::sqrt(dx * dx + dy * dy);
  // Match each gait's target speed to its clip's own root-bone ground speed (measured from
  // anim/ped.ifp: walk_player 1.556, run_player 5.706, sprint_civi 9.562 m/s) so feet don't
  // slide against the ground; see the matching speed/naturalSpeed scaling in main.mm.
  float target = in.walk ? (in.walkSpeedOverride > 0 ? in.walkSpeedOverride : 1.556f)
                : in.sprint ? 9.562f : (in.runSpeedOverride > 0 ? in.runSpeedOverride : 5.706f);
  float tvx = 0, tvy = 0;
  if (len > 1e-3f) {
    dx /= len, dy /= len;
    tvx = dx * target, tvy = dy * target;
    float want = std::atan2(dy, dx);
    float diff = std::remainder(want - heading, 6.2831853f);
    heading += std::clamp(diff, -12.0f * h, 12.0f * h);
  }
  float accel = grounded ? 40.0f : 8.0f;
  auto approach = [&](float v, float t) {
    float d = t - v, m = accel * h;
    return v + std::clamp(d, -m, m);
  };
  vel.x = approach(vel.x, tvx);
  vel.y = approach(vel.y, tvy);
  if (grounded && in.jump) vel.z = 5.2f, grounded = false;
  vel.z -= 19.6f * h;
  vel.z = std::max(vel.z, -60.0f);

  pos.x += vel.x * h, pos.y += vel.y * h, pos.z += vel.z * h;

  // Push the body spheres out of the world, bottom first.
  bool wasGrounded = grounded;
  grounded = false;
  for (int iter = 0; iter < 2; iter++) {
    for (int s = 0; s < 3; s++) {
      V3 c{pos.x, pos.y, pos.z + kOffsets[s]};
      V3 push;
      float upZ = -1;
      if (!cw.resolveSphere(c, kRadius, push, upZ)) continue;
      if (s == 0 && upZ > 0.55f) {
        // Standing on walkable ground: only lift, never slide sideways down slopes.
        pos.z += push.z;
        grounded = true;
        if (vel.z < 0) vel.z = 0;
      } else {
        pos.x += push.x, pos.y += push.y, pos.z += push.z;
        float pl = std::sqrt(push.x * push.x + push.y * push.y + push.z * push.z);
        if (pl > 1e-6f) {
          V3 n{push.x / pl, push.y / pl, push.z / pl};
          float vn = vel.x * n.x + vel.y * n.y + vel.z * n.z;
          if (vn < 0) vel.x -= n.x * vn, vel.y -= n.y * vn, vel.z -= n.z * vn;
        }
      }
    }
  }
  // Stick to the ground when walking down slopes and steps.
  if (!grounded && wasGrounded && vel.z <= 0) {
    Hit g = cw.raycast({pos.x, pos.y, pos.z + 0.4f}, {pos.x, pos.y, pos.z - 0.45f});
    if (g.hit && g.normal.z > 0.55f) {
      pos.z = pos.z + 0.4f - g.t * 0.85f;
      grounded = true;
      vel.z = 0;
    }
  }
  speed2d = std::sqrt(vel.x * vel.x + vel.y * vel.y);
}

}  // namespace sa
