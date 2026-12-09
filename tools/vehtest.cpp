// Vehicle physics test bench: drives real cars (handling.cfg + model bounds) on real map geometry and
// prints acceleration, top speed, braking, cornering, stability, kerb, slope, wall and car-vs-car results.
//   clang++ -std=c++17 -O2 -Isrc src/formats.cpp src/world.cpp src/collision.cpp src/population.cpp \
//     src/vehicle.cpp tools/vehtest.cpp -o /tmp/vehtest && /tmp/vehtest "../GTA San Andreas"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/collision.hpp"
#include "../src/population.hpp"
#include "../src/vehicle.hpp"
#include "../src/world.hpp"

namespace {

constexpr float kDt = 1.0f / 60.0f;
constexpr float kPi = 3.14159265f;

// The LS airport apron: flat (z 12.55, normal 1.0) and clear of objects along y = -2560 from x 1360
// to 2148 (checked below). Straight runs wrap back to the start of this strip. Cornering runs use
// the clear band x 1450..2100, y -2508..-2442 north of it (runway signs stand at y -2511..-2517 and
// -2575, hangar blocks at y -2531..-2554).
constexpr float kStripY = -2560.f, kStripX0 = 1380.f, kStripX1 = 2120.f;
constexpr float kBandY0 = -2506.f;  // southern edge of the clear band (turn left = north into it)

struct Car {
  std::string name;
  sa::HandlingData hd;
  sa::VehicleState proto;
};

bool finiteState(const sa::VehicleState& s) {
  return std::isfinite(s.pos.x + s.pos.y + s.pos.z + s.vel.x + s.vel.y + s.vel.z + s.angle + s.pitch + s.roll + s.speed +
                       s.angVel.x + s.angVel.y + s.angVel.z + s.steerAngle) &&
         std::isfinite(s.wheelSpin[0] + s.wheelSpin[1] + s.wheelSpin[2] + s.wheelSpin[3] + s.wheelOffset[0] +
                       s.wheelOffset[1] + s.wheelOffset[2] + s.wheelOffset[3]);
}

struct Bench {
  const sa::CollisionWorld& cw;
  int nanCount = 0;
  int bumps = 0;  // updates with a body contact impulse (walls, objects): should stay 0 on open ground
  double updMs = 0, updMax = 0;
  long updN = 0;
  void step(sa::VehicleState& s, const sa::HandlingData& hd, const sa::VehicleInput& in, bool wrap = false) {
    auto t0 = std::chrono::steady_clock::now();
    s.update(cw, hd, in, kDt);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    updMs += ms, updN++, updMax = std::max(updMax, ms);
    if (!finiteState(s)) nanCount++;
    if (s.lastImpact > 0.3f) bumps++;
    if (wrap && s.pos.x > kStripX1) s.pos.x -= (kStripX1 - kStripX0);
    if (wrap && s.pos.x < kStripX0) s.pos.x += (kStripX1 - kStripX0);
  }
};

sa::VehicleState place(const Car& c, float x, float y, float z, float yaw) {
  sa::VehicleState s = c.proto;
  s.pos = {x, y, z};  // ground level; the first update stands the car on its wheels
  s.angle = yaw;
  return s;
}

// Speed-holding throttle for the cornering tests.
float cruise(const sa::VehicleState& s, float want) { return std::clamp((want - s.speed) * 0.6f, -1.f, 1.f); }

}  // namespace

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : "../GTA San Andreas", err;
  sa::World w;
  if (!w.load(root, err)) {
    std::printf("FAIL world: %s\n", err.c_str());
    return 1;
  }
  sa::CollisionWorld cw;
  cw.build(w);
  sa::Population pop;
  if (!pop.load(root, w.img, err)) {
    std::printf("FAIL population: %s\n", err.c_str());
    return 1;
  }
  int fails = 0;

  // Trace mode: vehtest DATA trace MODEL X Y YAW STEPS [THROTTLE STEER]: places a car on the ground at
  // X Y facing YAW (car convention) and prints its state every 10 steps.
  if (argc >= 8 && std::string(argv[2]) == "trace") {
    auto vi = pop.vehicleByName.find(argv[3]);
    if (vi == pop.vehicleByName.end()) return 1;
    const sa::VehicleDef& vd = pop.vehicles[vi->second];
    const sa::HandlingData& hd = pop.handling[vd.handlingId];
    sa::Span sp;
    sa::ModelData md;
    sa::VehicleOpts o{vd.wheelScaleF, vd.wheelScaleR};
    if (!w.img.find(vd.model + ".dff", sp) || !sa::parseDff(sp, md, false, nullptr, &o)) return 1;
    sa::VehicleState s;
    s.minZ = md.mn[2];
    s.halfW = 0.5f * (md.mx[0] - md.mn[0]), s.halfL = 0.5f * (md.mx[1] - md.mn[1]);
    std::copy(md.mn, md.mn + 3, s.bmin);
    std::copy(md.mx, md.mx + 3, s.bmax);
    s.wheelRadius = std::max(0.25f, 0.5f * vd.wheelScaleR);
    float x = std::atof(argv[4]), y = std::atof(argv[5]);
    sa::Hit h = cw.raycast({x, y, 1200}, {x, y, -100});
    s.pos = {x, y, 1200 - h.t * 1300};
    s.angle = std::atof(argv[6]);
    int steps = std::atoi(argv[7]);
    sa::VehicleInput in;
    in.throttle = argc > 8 ? std::atof(argv[8]) : 1.f;
    in.steer = argc > 9 ? std::atof(argv[9]) : 0.f;
    std::printf("%s: minZ %.2f box %.2f..%.2f x %.2f..%.2f x %.2f..%.2f wheel r %.2f\n", argv[3], s.minZ, s.bmin[0], s.bmax[0], s.bmin[1],
                s.bmax[1], s.bmin[2], s.bmax[2], s.wheelRadius);
    for (int i = 0; i < steps; i++) {
      s.update(cw, hd, in, kDt);
      if (i % 10 == 0 || i == steps - 1)
        std::printf("%4d pos %.2f %.2f %.2f v %.2f %.2f %.2f speed %.2f yaw %.2f pitch %.2f roll %.2f gear %d thr %.2f contact %d%d%d%d "
                    "off %.2f %.2f %.2f %.2f spin %.2f %.2f %.2f %.2f steer %.3f rest %d impact %.2f\n",
                    i, s.pos.x, s.pos.y, s.pos.z, s.vel.x, s.vel.y, s.vel.z, s.speed, s.angle, s.pitch, s.roll, s.gear, s.throttleState,
                    s.wheelContact[0], s.wheelContact[1], s.wheelContact[2], s.wheelContact[3], s.wheelOffset[0], s.wheelOffset[1],
                    s.wheelOffset[2], s.wheelOffset[3], s.wheelSpin[0], s.wheelSpin[1], s.wheelSpin[2], s.wheelSpin[3], s.steerAngle,
                    s.atRest, s.lastImpact);
    }
    return 0;
  }

  // Verify the test strip.
  {
    int bad = 0;
    for (float x = kStripX0 - 5; x <= kStripX1 + 5; x += 2) {
      for (float dy : {-3.f, 0.f, 3.f}) {
        sa::Hit h = cw.raycast({x, kStripY + dy, 40}, {x, kStripY + dy, 0});
        float z = 40 - h.t * 40;
        if (!h.hit || std::fabs(z - 12.55f) > 0.03f || h.normal.z < 0.999f) {
          if (bad < 8) std::printf("  strip sample %.0f %.0f: z %.2f n %.3f\n", x, kStripY + dy, z, h.normal.z);
          bad++;
        }
      }
    }
    std::printf("test strip y %.0f x %.0f..%.0f: %s (%d bad samples)\n", kStripY, kStripX0, kStripX1, bad ? "NOT FLAT" : "flat z 12.55",
                bad);
    if (bad) fails++;
  }

  const char* names[] = {"greenwoo", "infernus", "admiral", "landstal", "linerun", "benson", "bus"};
  std::vector<Car> cars;
  for (const char* n : names) {
    auto vi = pop.vehicleByName.find(n);
    if (vi == pop.vehicleByName.end()) {
      std::printf("missing vehicle %s\n", n);
      fails++;
      continue;
    }
    const sa::VehicleDef& vd = pop.vehicles[vi->second];
    auto hi = pop.handling.find(vd.handlingId);
    if (hi == pop.handling.end()) {
      std::printf("missing handling %s\n", vd.handlingId.c_str());
      fails++;
      continue;
    }
    sa::Span sp;
    sa::ModelData md;
    sa::VehicleOpts o{vd.wheelScaleF, vd.wheelScaleR};
    if (!w.img.find(vd.model + ".dff", sp) || !sa::parseDff(sp, md, false, nullptr, &o)) {
      std::printf("cannot parse %s.dff\n", vd.model.c_str());
      fails++;
      continue;
    }
    Car c;
    c.name = n;
    c.hd = hi->second;
    c.proto.defId = vd.id;
    c.proto.minZ = md.mn[2];
    c.proto.halfW = std::max(0.6f, 0.5f * (md.mx[0] - md.mn[0]));
    c.proto.halfL = std::max(1.2f, 0.5f * (md.mx[1] - md.mn[1]));
    std::copy(md.mn, md.mn + 3, c.proto.bmin);
    std::copy(md.mx, md.mx + 3, c.proto.bmax);
    c.proto.wheelRadius = std::max(0.25f, 0.5f * vd.wheelScaleR);
    cars.push_back(c);
  }

  Bench B{cw};
  std::printf("\n%-9s %5s %6s %6s %7s %7s %7s %7s %6s %7s %7s %7s\n", "car", "mass", "vmax", "0-100", "v30s", "v30/max", "brake",
              "latG50", "turnD", "laneChg", "rest10s", "slope10");
  std::printf("%-9s %5s %6s %6s %7s %7s %7s %7s %6s %7s %7s %7s\n", "", "kg", "km/h", "s", "km/h", "", "m", "g", "m", "deg",
              "mm", "mm");
  struct Extra {
    std::string name;
    float rideErr, kerbVz, kerbAir, kerbPitch, wallSide, wallReb, wallYaw, carPen, carDv, otherV, hbYaw, revV;
  };
  std::vector<Extra> extras;
  const float yawX = -kPi / 2;  // facing +X along the strip
  for (const Car& c : cars) {
    const sa::HandlingData& hd = c.hd;
    sa::VehicleInput idle, full, brake;
    full.throttle = 1;
    brake.throttle = -1;

    B.bumps = 0;
    // Rest: settle, then 10 s parked on the flat.
    sa::VehicleState s = place(c, 1500, kStripY, 12.55f, yawX);
    for (int i = 0; i < 120; i++) B.step(s, hd, idle);
    float ride = 0;
    for (float o : s.wheelOffset) ride += std::fabs(o);
    sa::V3 p0 = s.pos;
    for (int i = 0; i < 600; i++) B.step(s, hd, idle);
    float rest = std::hypot(std::hypot(s.pos.x - p0.x, s.pos.y - p0.y), s.pos.z - p0.z) * 1000;

    // 0-100 and speed after 30 s.
    s = place(c, kStripX0 + 20, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    float t100 = -1;
    for (int i = 0; i < 1800; i++) {
      B.step(s, hd, full, true);
      if (t100 < 0 && s.speed >= 100 / 3.6f) t100 = (i + 1) * kDt;
    }
    float v30 = s.speed * 3.6f;

    // Braking from 100 km/h.
    s = place(c, kStripX0 + 20, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    int guard = 0;
    while (s.speed < 100 / 3.6f && guard++ < 3600) B.step(s, hd, full, true);
    float dist = 0;
    guard = 0;
    while (s.speed > 0.6f && guard++ < 1200) {
      sa::V3 a = s.pos;
      B.step(s, hd, brake, true);
      float dx = s.pos.x - a.x;
      if (dx < -100) dx += kStripX1 - kStripX0;
      dist += std::hypot(dx, s.pos.y - a.y);
    }

    // Reverse top speed (full S from rest for 8 s).
    s = place(c, kStripX1 - 40, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    for (int i = 0; i < 480; i++) B.step(s, hd, brake, true);
    float revV = -s.speed * 3.6f;

    // Full-lock turn at 50 km/h: lateral acceleration once the turn has built up.
    s = place(c, 1600, kBandY0 + 2, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    guard = 0;
    while (s.speed < 50 / 3.6f && guard++ < 1200) {
      sa::VehicleInput in;
      in.throttle = 1;
      B.step(s, hd, in);
    }
    float latMax = 0, latSum = 0;
    int latN = 0;
    for (int i = 0; i < 300; i++) {
      sa::VehicleInput in;
      in.throttle = cruise(s, 50 / 3.6f);
      in.steer = 1;
      sa::V3 v0 = s.vel;
      B.step(s, hd, in);
      if (i > 90) {
        float sp = std::hypot(s.vel.x, s.vel.y);
        if (sp < 1) continue;
        float ax = (s.vel.x - v0.x) / kDt, ay = (s.vel.y - v0.y) / kDt;
        float lat = std::fabs(ax * -s.vel.y + ay * s.vel.x) / sp / 9.81f;
        latSum += lat, latN++;
        latMax = std::max(latMax, lat);
      }
    }
    float latG = latN ? latSum / latN : 0;

    // Turning circle at 20 km/h.
    s = place(c, 1900, kBandY0 + 2, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    guard = 0;
    while (s.speed < 20 / 3.6f && guard++ < 1200) B.step(s, hd, full);
    float yawSum = 0;
    int yawN = 0;
    for (int i = 0; i < 360; i++) {
      sa::VehicleInput in;
      in.throttle = cruise(s, 20 / 3.6f);
      in.steer = 1;
      B.step(s, hd, in);
      if (i > 120) yawSum += std::fabs(s.angVel.z), yawN++;
    }
    float turnD = yawN && yawSum > 0 ? 2 * std::fabs(s.speed) / (yawSum / yawN) : -1;

    // Lane change at 100 km/h with digital steering: left 0.5 s, right 0.5 s, straight 3 s.
    s = place(c, kStripX0 + 20, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    guard = 0;
    while (s.speed < 100 / 3.6f && guard++ < 3600) B.step(s, hd, full, true);
    // Same speed and heading, moved into the clear band for the manoeuvre.
    s.pos.x = 1500, s.pos.y = kBandY0 + 30;
    float yaw0 = s.angle, yawPeak = 0;
    for (int i = 0; i < 240; i++) {
      sa::VehicleInput in;
      in.throttle = cruise(s, 100 / 3.6f);
      in.steer = i < 30 ? 1.f : i < 60 ? -1.f : 0.f;
      B.step(s, hd, in);
      yawPeak = std::max(yawPeak, std::fabs(std::remainder(s.angle - yaw0, 2 * kPi)));
    }
    float laneDeg = yawPeak * 57.2958f;
    float laneEnd = std::fabs(s.angVel.z);

    // Handbrake turn at 60 km/h: steer + handbrake for 1 s; yaw change.
    s = place(c, 1750, kBandY0 + 2, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    guard = 0;
    while (s.speed < 60 / 3.6f && guard++ < 2400) B.step(s, hd, full);
    float yawHb0 = s.angle;
    for (int i = 0; i < 60; i++) {
      sa::VehicleInput in;
      in.steer = 1;
      in.handbrake = true;
      B.step(s, hd, in);
    }
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    float hbYaw = std::fabs(std::remainder(s.angle - yawHb0, 2 * kPi)) * 57.2958f;

    int openBumps = B.bumps;
    // Parked on a 12.7 degree slope (1035, -750) for 10 s.
    s = place(c, 1035, -750, 112.88f, 0.3f);
    for (int i = 0; i < 120; i++) B.step(s, hd, idle);
    p0 = s.pos;
    for (int i = 0; i < 600; i++) B.step(s, hd, idle);
    float slope = std::hypot(std::hypot(s.pos.x - p0.x, s.pos.y - p0.y), s.pos.z - p0.z) * 1000;

    // Kerb: Grove Street, y -1673, driving west at 8 m/s up the 0.17 m kerb at x 2469.5.
    s = place(c, 2495, -1673, 12.33f, kPi / 2);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    guard = 0;
    while (s.speed < 8.f && guard++ < 600) B.step(s, hd, full);
    float kerbVz = 0, kerbPitch = 0;
    int air = 0;
    for (int i = 0; i < 300 && s.pos.x - c.proto.halfL > 2465.f; i++) {
      sa::VehicleInput in;
      in.throttle = cruise(s, 8.f);
      B.step(s, hd, in);
      if (s.pos.x < 2469.5f + c.proto.halfL + 1) {
        kerbVz = std::max(kerbVz, s.vel.z);
        kerbPitch = std::max(kerbPitch, std::fabs(s.pitch));
        air += !s.grounded;
      }
    }

    // Wall: straight into the wall south of the strip (y -2640.8) at 50 m/s, and at 30 degrees.
    s = place(c, 1700, -2585, 12.55f, kPi);
    for (int i = 0; i < 30; i++) B.step(s, hd, idle);
    s.atRest = false;
    s.vel = {0, -50, 0};
    float wallSide = 1e9f, rebound = 0;
    for (int i = 0; i < 120; i++) {
      B.step(s, hd, idle);
      wallSide = std::min(wallSide, s.pos.y - c.proto.halfL - (-2640.8f));  // front bumper gap; < -0.5: went in
      rebound = std::max(rebound, s.vel.y);
    }
    s = place(c, 1700, -2600, 12.55f, kPi - 0.5236f);
    for (int i = 0; i < 30; i++) B.step(s, hd, idle);
    s.atRest = false;
    float fx = -std::sin(s.angle), fy = std::cos(s.angle);
    s.vel = {fx * 25, fy * 25, 0};
    float yawW0 = s.angle;
    for (int i = 0; i < 120; i++) B.step(s, hd, idle);
    float wallYaw = std::remainder(s.angle - yawW0, 2 * kPi) * 57.2958f;
    if (s.pos.y < -2640.8f) wallSide = std::min(wallSide, s.pos.y + 2640.8f);
    float wallRebound = rebound;

    // Car vs car: drive at 15 m/s into a parked greenwoo-sized box standing across the strip.
    s = place(c, 1500, kStripY - 30, 12.55f, yawX);
    for (int i = 0; i < 30; i++) B.step(s, hd, idle);
    sa::CarBox other;
    other.centre = {1515, kStripY - 30, 12.55f + 0.7f};
    other.yaw = 0;  // its length along y: hit on its side
    other.half[0] = 0.95f, other.half[1] = 2.4f, other.half[2] = 0.7f;
    other.mass = 1600, other.inertia = 4000;
    s.atRest = false;
    s.vel = {15, 0, 0};
    float pen = 0, dvMax = 0;
    for (int i = 0; i < 120; i++) {
      sa::V3 v0 = s.vel;
      B.step(s, hd, idle);
      sa::CarHit hit = s.collideBox(hd, other);
      if (hit.hit) {
        pen = std::max(pen, hit.depth);
        other.vel.x += hit.impulse.x / other.mass, other.vel.y += hit.impulse.y / other.mass;
        other.angVel += hit.yawImpulse / other.inertia;
        other.centre.x += hit.push.x, other.centre.y += hit.push.y;
      }
      dvMax = std::max(dvMax, std::hypot(s.vel.x - v0.x, s.vel.y - v0.y));
      other.centre.x += other.vel.x * kDt, other.centre.y += other.vel.y * kDt, other.yaw += other.angVel * kDt;
      float ov = std::hypot(other.vel.x, other.vel.y);
      if (ov > 0) {
        float dec = std::min(ov, 6.f * kDt) / ov;
        other.vel.x -= other.vel.x * dec, other.vel.y -= other.vel.y * dec;
      }
      other.angVel *= std::exp(-3.f * kDt);
    }
    // Overlap left after the last step (should be ~0).
    sa::VehicleState probe = s;
    sa::CarHit last = probe.collideBox(hd, other);
    float otherMoved = other.centre.x - 1515;

    // Drop from 2 m: bounce height after the first touchdown, time to settle, deepest sink below rest.
    s = place(c, 1800, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    float restZ = s.pos.z;
    s.atRest = false;
    s.pos.z += 2.f;
    bool touched = false;
    float bounce = 0, sink = 0, settle = -1;
    int calm = 0;
    for (int i = 0; i < 360; i++) {
      B.step(s, hd, idle);
      if (s.grounded) touched = true;
      if (touched) bounce = std::max(bounce, s.pos.z - restZ), sink = std::min(sink, s.pos.z - restZ);
      calm = touched && std::fabs(s.vel.z) < 0.05f ? calm + 1 : 0;
      if (settle < 0 && calm > 30) settle = (i - 30) * kDt;
    }
    // Hard roll: a sideways kick that should tip the car over; it must come to rest (any side up).
    s = place(c, 1950, kStripY, 12.55f, yawX);
    for (int i = 0; i < 60; i++) B.step(s, hd, idle);
    s.atRest = false;
    s.vel.z = 5.f;
    s.angVel = {std::cos(s.angle) * 0.f - std::sin(s.angle) * 7.f, std::cos(s.angle) * 7.f, 0};  // roll about forward
    float maxRoll = 0;
    for (int i = 0; i < 600; i++) {
      B.step(s, hd, idle);
      maxRoll = std::max(maxRoll, std::fabs(s.roll));
    }
    bool flipRest = s.atRest || (std::hypot(s.vel.x, s.vel.y) < 0.2f && std::fabs(s.vel.z) < 0.2f);
    float rideErr = ride / 4 * 1000;
    if (settle < 0 || bounce > 0.5f || sink < -0.45f || !flipRest) fails++;
    std::printf("%-9s drop 2 m: bounce %.2f m, sink %.2f m, settled after %.2f s; roll kick: max roll %.0f deg, end roll %.0f deg, %s\n",
                c.name.c_str(), bounce, sink, settle, maxRoll * 57.2958f, s.roll * 57.2958f, flipRest ? "at rest" : "STILL MOVING");
    std::printf("%-9s %5.0f %6.0f %6.2f %7.1f %7.2f %7.1f %7.2f %6.1f %7.1f %7.1f %7.1f\n", c.name.c_str(), hd.mass, hd.maxVelocity,
                t100, v30, v30 / hd.maxVelocity, dist, latG, turnD, laneDeg, rest, slope);
    extras.push_back({c.name, rideErr, kerbVz, air * kDt, kerbPitch * 57.2958f, wallSide, wallRebound, wallYaw, last.hit ? last.depth : 0.f, dvMax,
                      otherMoved, hbYaw, revV});
    (void)latMax;
    (void)pen;
    (void)laneEnd;
    if (t100 < 0 || v30 / hd.maxVelocity < 0.8f || v30 / hd.maxVelocity > 1.02f) fails++;
    if (rest > 1.0f || slope > 5.0f) fails++;
    if (wallSide < -0.6f) fails++;
    if (laneDeg > 25.f) fails++;
    if (openBumps) std::printf("%-9s WARNING: %d body contacts during the open-ground tests\n", c.name.c_str(), openBumps), fails++;
  }
  std::printf("\n%-9s %7s %8s %8s %8s %8s %8s %8s %8s %8s %8s %7s %7s\n", "car", "ride", "kerbVz", "kerbAir", "kerbPit", "wallGap",
              "wallReb", "wall30", "carPen", "carDv", "otherDx", "hbTurn", "rev");
  std::printf("%-9s %7s %8s %8s %8s %8s %8s %8s %8s %8s %8s %7s %7s\n", "", "mm", "m/s", "s", "deg", "m", "m/s", "deg", "m", "m/s", "m",
              "deg", "km/h");
  for (auto& e : extras) {
    std::printf("%-9s %7.1f %8.2f %8.2f %8.1f %8.2f %8.1f %8.1f %8.3f %8.2f %8.2f %7.0f %7.1f\n", e.name.c_str(), e.rideErr, e.kerbVz,
                e.kerbAir, e.kerbPitch, e.wallSide, e.wallReb, e.wallYaw, e.carPen, e.carDv, e.otherV, e.hbYaw, e.revV);
    if (e.kerbVz > 2.0f || e.kerbAir > 0.25f || e.carPen > 0.05f) fails++;
  }
  std::printf("\nupdate cost: avg %.3f ms, max %.3f ms per 60 Hz frame (%ld frames); NaN states: %d\n", B.updMs / std::max(1L, B.updN),
              B.updMax, B.updN, B.nanCount);
  if (B.nanCount) fails++;
  std::printf("%s (%d failed checks)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
