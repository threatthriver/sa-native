#include "vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace sa {

static constexpr float kVehStep = 1.0f / 60.0f;

static float probeGround(const CollisionWorld& cw, float x, float y, float z, bool& hit) {
  Hit h = cw.raycast({x, y, z + 1.8f}, {x, y, z - 3.5f});
  hit = h.hit;
  return h.hit ? (z + 1.8f - h.t * 5.3f) : z - 3.5f;
}

void VehicleState::update(const CollisionWorld& cw, const HandlingData& hd, const VehicleInput& in, float dt) {
  float acc = std::min(dt, 0.1f);
  int steps = std::max(1, (int)std::ceil(acc / kVehStep));
  float h = acc / steps;
  for (int s = 0; s < steps; s++) {
    // Forward (+Y local) and right (+X local) unit vectors in XY.
    float c = std::cos(angle), sn = std::sin(angle);
    float fx = -sn, fy = c;
    float rx = c, ry = sn;

    float vf = vel.x * fx + vel.y * fy;
    float vr = vel.x * rx + vel.y * ry;

    // Steering angle.
    float maxSteer = hd.steeringLock * 3.14159265f / 180.f;
    float speedFactor = 1.0f / (1.0f + std::fabs(vf) * 0.045f);
    float targetSteer = in.steer * maxSteer * speedFactor;
    float steerRate = 5.5f * h;
    steerAngle += std::clamp(targetSteer - steerAngle, -steerRate, steerRate);

    if (grounded) {
      float maxV = hd.maxVelocity / 3.6f;
      float accel = hd.engineAccel * 0.55f;
      float brake = hd.brakeDecel * 2.2f;

      if (in.handbrake) {
        float dec = brake * 1.15f * h;
        if (std::fabs(vf) <= dec) vf = 0;
        else vf -= std::copysign(dec, vf);
      } else if (in.throttle > 0.05f) {
        if (vf < -0.5f) {
          vf += brake * h;
        } else {
          float ratio = std::clamp(1.0f - vf / maxV, 0.05f, 1.0f);
          vf += in.throttle * accel * ratio * h;
          vf = std::min(vf, maxV);
        }
      } else if (in.throttle < -0.05f) {
        if (vf > 0.5f) {
          vf -= brake * h;
        } else {
          float maxRev = maxV * 0.35f;
          vf += in.throttle * accel * 0.7f * h;
          vf = std::max(vf, -maxRev);
        }
      } else {
        // Coasting rolling resistance.
        float rollDec = 2.2f * h;
        if (std::fabs(vf) <= rollDec) vf = 0;
        else vf -= std::copysign(rollDec, vf);
      }

      // Aerodynamic drag.
      vf -= vf * std::fabs(vf) * hd.dragMult * 0.0008f * h;

      // Lateral tire grip (reduced when handbraking for drifts).
      float grip = hd.tractionMult * hd.tractionLoss * (in.handbrake ? 2.5f : 8.5f);
      vr *= std::exp(-grip * h);

      // Bicycle-model yaw rate.
      float wheelbase = std::max(1.8f, halfL * 1.3f);
      float yawRate = (vf / wheelbase) * std::tan(steerAngle);
      if (in.handbrake && std::fabs(vf) > 2.0f) yawRate *= 1.35f;
      angle = std::remainder(angle + yawRate * h, 6.2831853f);

      // Recompute basis after yaw update.
      c = std::cos(angle), sn = std::sin(angle);
      fx = -sn, fy = c;
      rx = c, ry = sn;
      vel.x = fx * vf + rx * vr;
      vel.y = fy * vf + ry * vr;
    } else {
      // Airborne: slight air drag.
      vel.x *= std::exp(-0.15f * h);
      vel.y *= std::exp(-0.15f * h);
    }

    vel.z = std::max(vel.z - 19.6f * h, -50.f);
    pos.x += vel.x * h;
    pos.y += vel.y * h;
    pos.z += vel.z * h;

    // 4-wheel ground probe for suspension height, pitch, and roll.
    float wx = std::max(0.5f, halfW * 0.78f);
    float wy = std::max(0.9f, halfL * 0.68f);
    float baseZ = pos.z + minZ;
    bool hFL, hFR, hRL, hRR;
    float zFL = probeGround(cw, pos.x - rx * wx + fx * wy, pos.y - ry * wx + fy * wy, baseZ, hFL);
    float zFR = probeGround(cw, pos.x + rx * wx + fx * wy, pos.y + ry * wx + fy * wy, baseZ, hFR);
    float zRL = probeGround(cw, pos.x - rx * wx - fx * wy, pos.y - ry * wx - fy * wy, baseZ, hRL);
    float zRR = probeGround(cw, pos.x + rx * wx - fx * wy, pos.y + ry * wx - fy * wy, baseZ, hRR);

    int hits = (int)hFL + (int)hFR + (int)hRL + (int)hRR;
    if (hits >= 2) {
      float avgZ = 0;
      if (hFL) avgZ += zFL;
      if (hFR) avgZ += zFR;
      if (hRL) avgZ += zRL;
      if (hRR) avgZ += zRR;
      avgZ /= (float)hits;
      float targetZ = avgZ - minZ;
      if (pos.z <= targetZ + 0.25f) {
        pos.z = targetZ;
        if (vel.z < 0) vel.z = 0;
        grounded = true;
      } else {
        grounded = false;
      }
      if (hits == 4) {
        float frontZ = 0.5f * (zFL + zFR), rearZ = 0.5f * (zRL + zRR);
        float leftZ = 0.5f * (zFL + zRL), rightZ = 0.5f * (zFR + zRR);
        float targetPitch = std::clamp(std::atan2(frontZ - rearZ, 2.0f * wy), -0.45f, 0.45f);
        float targetRoll = std::clamp(std::atan2(leftZ - rightZ, 2.0f * wx), -0.45f, 0.45f);
        pitch += (targetPitch - pitch) * std::min(1.0f, 10.f * h);
        roll += (targetRoll - roll) * std::min(1.0f, 10.f * h);
      }
    } else {
      grounded = false;
      pitch *= std::exp(-2.0f * h);
      roll *= std::exp(-2.0f * h);
    }

    // Horizontal wall/building collision using spheres along the car's centerline.
    float sphereR = std::clamp(halfW * 0.85f, 0.65f, 1.15f);
    float offsets[3] = {-halfL * 0.55f, 0.0f, halfL * 0.55f};
    float midZ = pos.z + minZ + sphereR + 0.25f;
    for (int iter = 0; iter < 2; iter++) {
      for (float oy : offsets) {
        V3 sc{pos.x + fx * oy, pos.y + fy * oy, midZ};
        V3 push;
        float upZ = -1;
        if (!cw.resolveSphere(sc, sphereR, push, upZ)) continue;
        if (upZ > 0.65f) continue;  // ignore walkable ground contacts handled by wheel probes
        pos.x += push.x;
        pos.y += push.y;
        float pl = std::hypot(push.x, push.y);
        if (pl > 1e-5f) {
          float nx = push.x / pl, ny = push.y / pl;
          float vn = vel.x * nx + vel.y * ny;
          if (vn < 0) {
            // Bounce slightly and slide along wall.
            vel.x -= 1.15f * vn * nx;
            vel.y -= 1.15f * vn * ny;
          }
        }
      }
    }
    speed = vel.x * fx + vel.y * fy;
  }
}

void VehicleState::modelMatrix(float out[16]) const {
  // Rz(angle) * Rx(pitch) * Ry(roll)
  float cy = std::cos(angle), sy = std::sin(angle);
  float cp = std::cos(pitch), sp = std::sin(pitch);
  float cr = std::cos(roll), sr = std::sin(roll);

  // Local X = (cr, 0, -sr) -> Rx -> (cr, sp*sr, -cp*sr)
  float lx0 = cr, lx1 = sp * sr, lx2 = -cp * sr;
  // Local Y = (0, cp, sp)
  float ly0 = 0, ly1 = cp, ly2 = sp;
  // Local Z = (sr, -sp*cr, cp*cr)
  float lz0 = sr, lz1 = -sp * cr, lz2 = cp * cr;

  // Rotate by Rz(angle): [cy -sy 0; sy cy 0; 0 0 1]
  out[0] = cy * lx0 - sy * lx1;
  out[1] = sy * lx0 + cy * lx1;
  out[2] = lx2;
  out[3] = 0;

  out[4] = cy * ly0 - sy * ly1;
  out[5] = sy * ly0 + cy * ly1;
  out[6] = ly2;
  out[7] = 0;

  out[8] = cy * lz0 - sy * lz1;
  out[9] = sy * lz0 + cy * lz1;
  out[10] = lz2;
  out[11] = 0;

  out[12] = pos.x;
  out[13] = pos.y;
  out[14] = pos.z;
  out[15] = 1;
}

}  // namespace sa
