// Vehicle physics: a rigid body on four raycast suspension struts with a slip-based tyre model,
// an automatic gearbox and body-vs-world / car-vs-car collision, all driven by handling.cfg.
#pragma once
#include "collision.hpp"
#include "population.hpp"

namespace sa {

struct VehicleInput {
  float throttle = 0;   // -1 (brake/reverse) .. +1 (accelerate)
  float steer = 0;      // -1 (right) .. +1 (left)
  bool handbrake = false;
};

// Another car as an oriented box on the ground (yaw only), for car-vs-car collision.
struct CarBox {
  V3 centre;                 // world centre of the box
  float yaw = 0;             // same convention as VehicleState::angle
  float half[3] = {1, 2, 0.7f};  // half extents along local X (width), Y (length), Z (height)
  float mass = 1500;
  float inertia = 3500;      // yaw moment of inertia
  V3 vel;                    // velocity of the centre
  float angVel = 0;          // yaw rate (rad/s, + = counter-clockwise seen from above)
};
// What a car-vs-car contact did to the other car: apply impulse/mass and yawImpulse/inertia to its
// velocity, and move it by push.
struct CarHit {
  bool hit = false;
  V3 normal;        // from this car towards the other one (horizontal)
  V3 point;         // contact point (world)
  float depth = 0;  // overlap before separation (m)
  V3 impulse;       // impulse given to the other car (N s)
  float yawImpulse = 0;  // angular impulse about the other car's centre (N m s, around +Z)
  V3 push;          // positional correction for the other car
};

struct VehicleState {
  int defId = 0;
  V3 pos{0, 0, 0};      // model origin in the world
  V3 vel{0, 0, 0};      // velocity of the centre of mass
  float angle = 0;      // yaw in radians (local +Y faces (-sin(angle), cos(angle)))
  float pitch = 0;      // nose up (+) from the simulated body orientation
  float roll = 0;       // body roll from the simulated orientation
  float steerAngle = 0; // current front wheel angle (radians, + = left)
  float minZ = 0;       // model's lowest local Z (tyre bottoms)
  float halfW = 0.9f;   // half-width (local X)
  float halfL = 2.0f;   // half-length (local Y)
  float col[2][4] = {{0.8f, 0.8f, 0.8f, 1.f}, {0.8f, 0.8f, 0.8f, 1.f}};
  bool grounded = false;  // at least one wheel touches the ground
  float speed = 0;      // signed forward speed (m/s)
  // Per wheel, 0 front-left, 1 front-right, 2 rear-left, 3 rear-right (for drawing).
  float wheelSpin[4] = {0, 0, 0, 0};    // rolling angle (radians), grows when driving forward
  float wheelOffset[4] = {0, 0, 0, 0};  // suspension travel from the rest position (m, + = up)

  // Optional shape data (set when the model is known; otherwise derived from halfW/halfL/minZ).
  float bmin[3] = {0, 0, 0}, bmax[3] = {0, 0, 0};  // model bounds (local)
  float wheelRadius = 0.35f;                       // from vehicles.ide wheel scale (diameter / 2)

  // Simulation state (read-only for callers).
  float q[4] = {0, 0, 0, 1};  // body orientation quaternion (x, y, z, w)
  V3 angVel{0, 0, 0};         // world angular velocity (rad/s)
  int gear = 1;               // 0 = reverse, 1.. = forward gears
  float rpm = 0;              // 0 (idle) .. 1 (limiter), for sound
  float throttleState = 0;    // engine load after the engine's inertia, 0..1
  float steerInput = 0;       // ramped steering input -1..1
  float wheelSlip[4] = {0, 0, 0, 0};  // 0 gripping .. 1 fully sliding (skids, smoke)
  bool wheelContact[4] = {false, false, false, false};
  bool atRest = false;        // parked still: the body is asleep until input or a collision
  float lastImpact = 0;       // largest collision impulse of the last update divided by mass (m/s)

  void update(const CollisionWorld& cw, const HandlingData& hd, const VehicleInput& in, float dt);
  // Builds a column-major 4x4 model matrix for rendering.
  void modelMatrix(float out[16]) const;
  // Resolves an overlap between this car and another car box: separates them, changes this car's
  // velocity and spin, and returns what to apply to the other car.
  CarHit collideBox(const HandlingData& hd, const CarBox& other, float restitution = 0.15f, float friction = 0.35f);
  // This car's own box (for other cars and debugging).
  CarBox box(const HandlingData& hd) const;

  // Internal (vehicle.cpp).
  bool bodyInit = false;
  float shiftTimer = 0, restTimer = 0, timeAcc = 0;
  void initBody(const CollisionWorld& cw);
  void syncPublic();
};

}  // namespace sa
