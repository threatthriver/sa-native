// Car physics. One rigid body (mass, inertia from turnMass, centre of mass from handling.cfg) on four
// raycast struts (spring + damper with travel limits), tyres with a slip-based lateral force and a
// friction circle, an automatic gearbox, brakes with bias, a handbrake that locks the rear wheels,
// and a shell of spheres around the body for walls, kerbs, roofs and landings. Runs in fixed-size
// substeps of at most 1/240 s.
#include "vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace sa {

namespace {

constexpr float kPi = 3.14159265f;
constexpr float kG = 9.81f;
constexpr float kSubStep = 1.0f / 240.0f;

// Tuning that turns handling.cfg numbers into forces.
constexpr float kAccelScale = 0.25f;   // engineAccel -> m/s^2 of drive in first gear
constexpr float kBrakeScale = 1.40f;   // brakeDecel -> m/s^2 of brake force
constexpr float kDragScale = 3.0e-4f;  // dragMult -> drag acceleration per (m/s)^2
constexpr float kPeakSlip = 0.10f;     // tyre slip angle of peak grip (rad)
constexpr float kLatArm = 0.40f;       // share of the centre-of-mass height that lateral tyre forces roll the body with
constexpr float kRollRes = 0.015f;     // rolling resistance (share of the load)

inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3& operator+=(V3& a, V3 b) { return a = a + b; }
inline V3& operator-=(V3& a, V3 b) { return a = a - b; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 norm(V3 a) {
  float l = len(a);
  return l > 1e-9f ? a * (1.0f / l) : V3{0, 0, 0};
}
inline bool finite(V3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

// Rotation matrix, row-major. Columns are the body axes in the world: 0 right (+X), 1 forward (+Y), 2 up (+Z).
struct M3 {
  float m[9];
  V3 col(int c) const { return {m[c], m[3 + c], m[6 + c]}; }
  V3 mul(V3 v) const {
    return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z, m[6] * v.x + m[7] * v.y + m[8] * v.z};
  }
  V3 mulT(V3 v) const {
    return {m[0] * v.x + m[3] * v.y + m[6] * v.z, m[1] * v.x + m[4] * v.y + m[7] * v.z, m[2] * v.x + m[5] * v.y + m[8] * v.z};
  }
};

M3 quatToMat(const float* q) {
  float x = q[0], y = q[1], z = q[2], w = q[3];
  return {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),  //
           2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),  //
           2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
}
void quatMul(const float* a, const float* b, float* o) {
  float r[4] = {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
  std::copy(r, r + 4, o);
}
void quatNormalize(float* q) {
  float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (l < 1e-9f) {
    q[0] = q[1] = q[2] = 0, q[3] = 1;
    return;
  }
  for (int i = 0; i < 4; i++) q[i] /= l;
}
// Rz(yaw) * Rx(pitch) * Ry(roll), the order modelMatrix used before the body was simulated.
void eulerToQuat(float yaw, float pitch, float roll, float* q) {
  float qz[4] = {0, 0, std::sin(yaw * 0.5f), std::cos(yaw * 0.5f)};
  float qx[4] = {std::sin(pitch * 0.5f), 0, 0, std::cos(pitch * 0.5f)};
  float qy[4] = {0, std::sin(roll * 0.5f), 0, std::cos(roll * 0.5f)};
  float t[4];
  quatMul(qz, qx, t);
  quatMul(t, qy, q);
  quatNormalize(q);
}

// Everything derived from the handling line and the model's size, recomputed once per update.
struct Setup {
  float mass, invMass;
  V3 invI;  // inverse principal inertia (local X pitch, Y roll, Z yaw)
  V3 com;   // centre of mass (local)
  V3 wheel[4];  // wheel centre at rest (local)
  float rest[4];  // static load per wheel (N)
  float k[4], c[4];  // spring stiffness (N/m), damping (N s/m)
  float upTravel, droop, radius;
  float mu, muF, muR, loss;
  float wheelbase;
  float bmn[3], bmx[3];  // body box (local)
};

Setup makeSetup(const VehicleState& s, const HandlingData& hd) {
  Setup u;
  u.mass = std::max(50.f, hd.mass);
  u.invMass = 1.0f / u.mass;
  bool haveBox = s.bmax[0] > s.bmin[0] && s.bmax[1] > s.bmin[1];
  for (int i = 0; i < 3; i++) {
    u.bmn[i] = haveBox ? s.bmin[i] : (i == 0 ? -s.halfW : i == 1 ? -s.halfL : s.minZ);
    u.bmx[i] = haveBox ? s.bmax[i] : (i == 0 ? s.halfW : i == 1 ? s.halfL : s.minZ + 1.5f);
  }
  if (u.bmx[2] < s.minZ + 0.8f) u.bmx[2] = s.minZ + 0.8f;
  float hw = 0.5f * (u.bmx[0] - u.bmn[0]), hl = 0.5f * (u.bmx[1] - u.bmn[1]);
  float cy = 0.5f * (u.bmx[1] + u.bmn[1]);
  float W = 2 * hw, L = 2 * hl, H = u.bmx[2] - s.minZ;
  float turn = std::max(hd.turnMass, u.mass * 0.8f);
  float Ix = std::max(turn * 0.95f, u.mass * (L * L + H * H) / 12.f);
  float Iy = std::max(turn * 0.55f, u.mass * (W * W + H * H) / 12.f);
  float Iz = std::max(turn, u.mass * (L * L + W * W) / 14.f);
  u.invI = {1 / Ix, 1 / Iy, 1 / Iz};
  u.com = {std::clamp(hd.com[0], -0.5f, 0.5f), std::clamp(hd.com[1], -hl * 0.5f, hl * 0.5f), std::clamp(hd.com[2], -1.f, 1.f)};

  u.radius = std::clamp(s.wheelRadius, 0.2f, 0.8f);
  float tx = std::max(0.45f, hw * 0.80f);
  float ty = std::max(0.8f, hl * 0.62f);
  float wz = s.minZ + u.radius;
  u.wheel[0] = {-tx, cy + ty, wz}, u.wheel[1] = {tx, cy + ty, wz};
  u.wheel[2] = {-tx, cy - ty, wz}, u.wheel[3] = {tx, cy - ty, wz};
  u.wheelbase = 2 * ty;
  float front = std::clamp((u.com.y - (cy - ty)) / (2 * ty), 0.25f, 0.75f);
  float sideL = std::clamp(0.5f + u.com.x / (2 * tx), 0.3f, 0.7f);  // +x COM loads the right side
  u.rest[0] = u.mass * kG * front * (1 - sideL), u.rest[1] = u.mass * kG * front * sideL;
  u.rest[2] = u.mass * kG * (1 - front) * (1 - sideL), u.rest[3] = u.mass * kG * (1 - front) * sideL;

  // Springs: suspForce sets the natural frequency (1.1 -> ~1.2 Hz, 2.4 -> ~1.8 Hz); the car rests in
  // the model's own pose. suspBias moves stiffness between the axles, damping from suspDamping.
  float f = 1.15f * std::sqrt(std::clamp(hd.suspForce, 0.4f, 3.5f));
  float bias = std::clamp(2 * hd.suspBias, 0.6f, 1.4f);
  float zeta = std::clamp(0.25f + hd.suspDamping * 2.5f, 0.25f, 0.9f);
  for (int i = 0; i < 4; i++) {
    float mi = u.rest[i] / kG;
    u.k[i] = mi * (2 * kPi * f) * (2 * kPi * f) * (i < 2 ? bias : 2 - bias);
    u.c[i] = 2 * zeta * std::sqrt(u.k[i] * mi);
  }
  u.upTravel = std::clamp(hd.suspUpper, 0.10f, 0.25f);
  u.droop = std::clamp(-hd.suspLower, 0.08f, 0.30f);

  u.mu = 0.6f + 0.7f * std::clamp(hd.tractionMult, 0.3f, 2.0f);
  float tb = std::clamp(hd.tractionBias, 0.38f, 0.62f);
  u.muF = u.mu * 2 * tb, u.muR = u.mu * 2 * (1 - tb);
  u.loss = std::clamp(hd.tractionLoss, 0.5f, 1.0f);
  return u;
}

// Spheres covering the body's sides, front, back, roof and underside (local positions).
int bodySpheres(const Setup& u, float minZ, V3* out, int maxN, float& r) {
  float hw = 0.5f * (u.bmx[0] - u.bmn[0]);
  float bottom = minZ + u.radius * 0.85f + 0.05f;  // clear of kerbs; the wheels deal with those
  float top = u.bmx[2];
  float H = std::max(0.3f, top - bottom);
  r = std::clamp(std::min(hw * 0.5f, H * 0.5f), 0.25f, 0.9f);
  int nx = std::max(2, (int)std::ceil((2 * hw - 2 * r) / (1.4f * r)) + 1);
  int ny = std::max(2, (int)std::ceil((u.bmx[1] - u.bmn[1] - 2 * r) / (1.3f * r)) + 1);
  int nz = std::max(1, (int)std::ceil((H - 2 * r) / (1.5f * r)) + 1);
  int n = 0;
  for (int iz = 0; iz < nz; iz++)
    for (int iy = 0; iy < ny; iy++)
      for (int ix = 0; ix < nx; ix++) {
        bool shell = ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1;
        if (!shell || n >= maxN) continue;
        float fx = nx > 1 ? (float)ix / (nx - 1) : 0.5f, fy = (float)iy / (ny - 1), fz = nz > 1 ? (float)iz / (nz - 1) : 0.f;
        out[n++] = {u.bmn[0] + r + fx * (2 * hw - 2 * r), u.bmn[1] + r + fy * (u.bmx[1] - u.bmn[1] - 2 * r),
                    nz > 1 ? bottom + r + fz * (H - 2 * r) : bottom + r};
      }
  return n;
}

}  // namespace

void VehicleState::initBody(const CollisionWorld& cw) {
  eulerToQuat(angle, pitch, roll, q);
  angVel = {0, 0, 0};
  vel = {0, 0, 0};
  gear = 1, rpm = 0, throttleState = 0, shiftTimer = 0, restTimer = 0, timeAcc = 0;
  atRest = false;
  // Stand on the ground under the car in the model's rest pose (callers may give a ground-level origin).
  Hit h = cw.raycast({pos.x, pos.y, pos.z + 1.5f}, {pos.x, pos.y, pos.z + minZ - 2.5f});
  if (h.hit) {
    float gz = pos.z + 1.5f - h.t * (1.5f - minZ + 2.5f);
    if (pos.z + minZ < gz + 0.3f) pos.z = gz - minZ + 0.01f;
  }
  bodyInit = true;
}

void VehicleState::syncPublic() {
  M3 R = quatToMat(q);
  V3 r = R.col(0), f = R.col(1), u = R.col(2);
  angle = std::atan2(-f.x, f.y);
  pitch = std::asin(std::clamp(f.z, -1.f, 1.f));
  roll = std::atan2(-r.z, u.z);
  speed = dot(vel, f);
}

void VehicleState::update(const CollisionWorld& cw, const HandlingData& hd, const VehicleInput& in, float dt) {
  if (!bodyInit) initBody(cw);
  if (!(dt > 0)) return;
  dt = std::min(dt, 0.1f);
  const Setup u = makeSetup(*this, hd);
  V3 sph[160];
  float sr = 0.5f;
  int nsph = bodySpheres(u, minZ, sph, 160, sr);
  int steps = std::max(1, (int)std::ceil(dt / kSubStep - 1e-3f));
  float h = dt / steps;
  lastImpact = 0;

  float thr = std::clamp(in.throttle, -1.f, 1.f);
  float steerIn = std::clamp(in.steer, -1.f, 1.f);
  bool input = std::fabs(thr) > 0.05f;
  if (atRest && (input || len(vel) > 0.02f || len(angVel) > 0.02f)) atRest = false, restTimer = 0;

  const float vTop = std::max(5.f, hd.maxVelocity / 3.6f);
  const int nGears = std::clamp(hd.gears, 1, 6);
  const float engTau = 0.05f + std::clamp(hd.engineInertia, 0.f, 100.f) * 0.006f;
  const bool driven[4] = {hd.driveType != 'R', hd.driveType != 'R', hd.driveType != 'F', hd.driveType != 'F'};
  const int nDriven = hd.driveType == '4' ? 4 : 2;
  const float brakeBias = std::clamp(hd.brakeBias, 0.2f, 0.8f);
  const float brakeTotal = u.mass * std::max(1.f, hd.brakeDecel) * kBrakeScale;

  for (int s = 0; s < steps; s++) {
    M3 R = quatToMat(q);
    V3 right = R.col(0), fwd = R.col(1), up = R.col(2);
    V3 comW = pos + R.mul(u.com);
    float vF = dot(vel, fwd);

    // ---- Steering: ramps in, snaps back to centre, and the lock shrinks with speed so the
    // front tyres ask for a little more than the grip limit at most.
    {
      bool out = steerIn * steerInput >= 0 && std::fabs(steerIn) > std::fabs(steerInput);
      float rate = (out ? 3.2f : 7.0f) * h;
      steerInput += std::clamp(steerIn - steerInput, -rate, rate);
      float lock = hd.steeringLock * kPi / 180.f;
      float v2 = std::max(vF * vF, 1.f);
      float gripLock = std::atan(u.wheelbase * u.muF * kG / v2) + kPeakSlip * 0.5f;
      steerAngle = steerInput * std::min(lock, gripLock);
    }

    if (atRest) {  // asleep: hold still until there is input or something hits the car
      vel = {0, 0, 0}, angVel = {0, 0, 0};
      continue;
    }

    // ---- Engine and gearbox.
    bool braking = (thr < -0.05f && vF > 0.6f) || (thr > 0.05f && vF < -0.6f);
    float driveCmd = 0;  // signed: + forward, - reverse
    float brake = 0;     // 0..1 foot brake
    bool hold = false;   // stopped with no input: keep the brakes on (cars don't roll away)
    if (braking) brake = std::fabs(thr);
    else if (thr > 0.05f) driveCmd = thr;
    else if (thr < -0.05f) driveCmd = thr;
    else if (std::fabs(vF) < 1.0f) hold = true;
    if (driveCmd < 0) gear = 0;
    else if (driveCmd > 0 && gear == 0) gear = 1;
    if (gear >= 1) {
      float gTop = vTop * gear / nGears;
      if (gear < nGears && vF > gTop * 0.96f) gear++, shiftTimer = 0.12f + engTau * 0.3f;
      else if (gear > 1 && vF < vTop * (gear - 1) / nGears * 0.70f) gear--;
    } else if (vF > 1.f && driveCmd >= 0) {
      gear = 1;
    }
    shiftTimer = std::max(0.f, shiftTimer - h);
    float want = std::fabs(driveCmd);
    float tau = want > throttleState ? engTau : engTau * 0.5f;
    throttleState += (want - throttleState) * std::min(1.f, h / tau);
    float driveAcc = 0;
    if (driveCmd > 0) {
      float gm = 1.0f - 0.4f * (gear - 1) / std::max(1, nGears - 1);
      driveAcc = hd.engineAccel * kAccelScale * gm;
      if (gear == nGears) driveAcc *= std::clamp((1.0f - vF / vTop) / 0.12f, 0.f, 1.f);
      if (shiftTimer > 0) driveAcc *= 0.35f;
    } else if (driveCmd < 0) {
      float vRev = 0.25f * vTop;
      driveAcc = -hd.engineAccel * kAccelScale * 0.75f * std::clamp((vRev + vF) / (0.3f * vRev), 0.f, 1.f);
    }
    float driveForce = u.mass * driveAcc * throttleState;  // total along the wheels' forward axis
    float gTopNow = gear >= 1 ? vTop * gear / nGears : 0.25f * vTop;
    float rpmWant = std::clamp(std::fabs(vF) / gTopNow, 0.f, 1.05f);
    if (!grounded) rpmWant = std::max(rpmWant, throttleState);
    rpm += (rpmWant - rpm) * std::min(1.f, h * 8.f);
    // Engine braking off the throttle (driven wheels), stronger at high revs.
    float engineBrake = (want < 0.05f && gear >= 1) ? u.mass * (0.5f + 0.9f * rpm) : 0.f;

    // ---- Wheels: suspension and tyres.
    V3 F{0, 0, -u.mass * kG}, T{0, 0, 0};
    int contacts = 0;
    for (int i = 0; i < 4; i++) {
      bool frontW = i < 2;
      V3 hp = pos + R.mul(u.wheel[i]);             // wheel centre at rest
      V3 start = hp + up * u.upTravel;
      float rayLen = u.upTravel + u.droop + u.radius;
      Hit hit = cw.raycast(start, start - up * rayLen);
      float o = -u.droop, vis = -u.droop;
      wheelContact[i] = false;
      float spinRate = vF / u.radius;  // free-rolling estimate when airborne
      if (hit.hit && hit.normal.z > 0.3f) {
        float d = hit.t * rayLen;
        o = u.upTravel + u.radius - d;
        vis = o;
        V3 P = start - up * d;  // contact point
        V3 rHp = hp - comW;
        float vUp = dot(vel + cross(angVel, rHp), up);
        float Fs = u.rest[i] + u.k[i] * o;
        if (o > u.upTravel) Fs += u.k[i] * 10.f * (o - u.upTravel);  // bump stop
        float Fd = std::clamp(-u.c[i] * vUp, -3.f * u.rest[i], 3.f * u.rest[i]);
        float N = std::max(0.f, Fs + Fd);
        if (N > 0) {
          wheelContact[i] = true;
          contacts++;
          V3 n = hit.normal;
          // Spring along the strut.
          V3 Fsusp = up * N;
          F += Fsusp;
          T += cross(hp - comW, Fsusp);
          // Tyre frame on the ground.
          float delta = frontW ? steerAngle : 0.f;
          V3 wf = right * (-std::sin(delta)) + fwd * std::cos(delta);
          V3 fg = norm(wf - n * dot(wf, n));
          V3 sg = norm(cross(fg, n));
          V3 rP = P - comW;
          V3 vc = vel + cross(angVel, rP);
          float vL = dot(vc, fg), vS = dot(vc, sg);
          float load = N * std::max(0.2f, dot(up, n));
          float maxF = (frontW ? u.muF : u.muR) * load;
          float mw = load / kG;
          float Dcap = mw / h * 0.5f;
          float FL = 0, FS = 0, slip = 0;
          bool locked = in.handbrake && !frontW;
          if (locked) {
            // Handbrake: the rear wheel is locked and slides against its own motion.
            float vt = std::hypot(vL, vS);
            float slide = maxF * u.loss * 0.85f;
            float fmag = std::min(slide, vt * Dcap);
            if (vt > 1e-4f) FL = -fmag * vL / vt, FS = -fmag * vS / vt;
            slip = std::clamp(vt / 3.f, 0.f, 1.f);
            spinRate = 0;
          } else {
            float fb = 0;  // brakes, holding brake, engine braking, rolling resistance: oppose rolling
            float cap = 0;
            if (brake > 0) cap += brakeTotal * brake * (frontW ? brakeBias : 1 - brakeBias) * 0.5f;
            if (hold) cap += brakeTotal * 0.5f * 0.25f;
            if (driven[i]) cap += engineBrake / nDriven;
            cap += kRollRes * load;
            fb = -std::clamp(vL * Dcap, -cap, cap);
            float fd = driven[i] ? driveForce / nDriven : 0.f;
            FL = fd + fb;
            float Calpha = maxF / kPeakSlip;
            float D = std::min(Calpha / std::max(std::fabs(vL), 1.0f), Dcap);
            FS = -vS * D;
            float total = std::hypot(FL, FS);
            spinRate = vL / u.radius;
            if (total > maxF && total > 1e-3f) {
              float over = total / maxF - 1.f;
              // Sliding loses grip (tractionLoss), except a rear tyre that is not spinning: the
              // tail then slides progressively instead of snapping round (keyboard-friendly).
              bool spinning = std::fabs(fd) > maxF * 0.5f;
              float loss = (!frontW && !spinning) ? 1.f : u.loss;
              float keep = 1.f - (1.f - loss) * std::clamp(over, 0.f, 1.f);
              float sc = maxF * keep / total;
              // Wheelspin / lock-up shows on the wheel itself.
              if (std::fabs(fd) > std::fabs(fb) && std::fabs(FL) > maxF * 0.7f)
                spinRate += (fd > 0 ? 1.f : -1.f) * std::min(over, 2.f) * 6.f / u.radius;
              else if (brake > 0 && std::fabs(fb) > maxF * 0.7f)
                spinRate *= std::max(0.f, 1.f - over);
              FL *= sc, FS *= sc;
              slip = std::clamp(over, 0.f, 1.f);
            }
          }
          wheelSlip[i] = slip;
          V3 Ft = fg * FL + sg * FS;
          F += Ft;
          // Tyre forces act at the contact patch, but lateral forces roll the body less than a real
          // car would (arcade stability, like the original). Anti-dive does the same for pitch.
          float hCom = dot(comW - P, up);
          float dive = (brake > 0 || hold) ? std::clamp(hd.antiDive, 0.f, 0.8f) : 0.f;
          V3 PL = P + up * (hCom * (0.35f + 0.5f * dive));
          V3 PS = P + up * (hCom * (1.f - kLatArm));
          T += cross(PL - comW, fg * FL);
          T += cross(PS - comW, sg * FS);
        }
      }
      if (!wheelContact[i]) wheelSlip[i] = 0;
      wheelOffset[i] += (std::clamp(vis, -u.droop, u.upTravel) - wheelOffset[i]) * std::min(1.f, h * 60.f);
      wheelSpin[i] = std::fmod(wheelSpin[i] + spinRate * h, 2 * kPi);
      if (wheelSpin[i] < 0) wheelSpin[i] += 2 * kPi;
    }
    grounded = contacts > 0;

    // ---- Air drag.
    float sp = len(vel);
    F -= vel * (u.mass * kDragScale * std::max(0.f, hd.dragMult) * sp);

    // ---- Integrate (semi-implicit Euler).
    vel += F * (u.invMass * h);
    V3 Tl = R.mulT(T);
    V3 dwl = {Tl.x * u.invI.x, Tl.y * u.invI.y, Tl.z * u.invI.z};
    angVel += R.mul(dwl) * h;
    if (!grounded) angVel = angVel * (1.f - 0.2f * h);
    comW += vel * h;
    float wq[4] = {angVel.x * h * 0.5f, angVel.y * h * 0.5f, angVel.z * h * 0.5f, 0};
    float dq[4];
    quatMul(wq, q, dq);
    for (int k = 0; k < 4; k++) q[k] += dq[k];
    quatNormalize(q);
    R = quatToMat(q);
    pos = comW - R.mul(u.com);

    // ---- Body against the world: a shell of spheres. Each touching sphere is a contact; the
    // body is moved out (translation) and the contacts get sequential impulses with friction,
    // so a glancing hit turns the car and it slides along the wall.
    struct Contact {
      V3 n, p;
      float depth, vn0, ln, lt;
    } cs[24];
    int nc = 0;
    for (int k = 0; k < nsph; k++) {
      V3 c = pos + R.mul(sph[k]);
      V3 cc = c, push{0, 0, 0};
      float upZ = -1;
      if (!cw.resolveSphere(cc, sr, push, upZ)) continue;
      float dpt = len(push);
      if (dpt < 1e-4f) continue;
      Contact ct;
      ct.n = push * (1.f / dpt);
      ct.depth = dpt;
      ct.p = cc - ct.n * sr;
      ct.ln = ct.lt = 0;
      if (nc < 24) cs[nc++] = ct;
      else {
        int m = 0;
        for (int j = 1; j < nc; j++)
          if (cs[j].depth < cs[m].depth) m = j;
        if (cs[m].depth < dpt) cs[m] = ct;
      }
    }
    if (nc > 0) {
      V3 tr{0, 0, 0};
      for (int it = 0; it < 3; it++)
        for (int j = 0; j < nc; j++) {
          float d = cs[j].depth - dot(tr, cs[j].n);
          if (d > 0) tr += cs[j].n * d;
        }
      pos += tr;
      comW += tr;
      auto invIw = [&](V3 t) {
        V3 l = R.mulT(t);
        return R.mul({l.x * u.invI.x, l.y * u.invI.y, l.z * u.invI.z});
      };
      for (int j = 0; j < nc; j++) {
        V3 rr = cs[j].p - comW;
        cs[j].vn0 = dot(vel + cross(angVel, rr), cs[j].n);
      }
      float impulse = 0;
      for (int it = 0; it < 4; it++)
        for (int j = 0; j < nc; j++) {
          Contact& ct = cs[j];
          V3 rr = ct.p - comW;
          V3 vr = vel + cross(angVel, rr);
          float vn = dot(vr, ct.n);
          V3 rn = cross(rr, ct.n);
          float kn = u.invMass + dot(ct.n, cross(invIw(rn), rr));
          float e = ct.vn0 < -2.f ? 0.15f : 0.f;
          float dl = (-e * ct.vn0 - vn) / kn;
          float l0 = ct.ln;
          ct.ln = std::max(0.f, ct.ln + dl);
          dl = ct.ln - l0;
          vel += ct.n * (dl * u.invMass);
          angVel += invIw(rn) * dl;
          // Friction along the surface.
          vr = vel + cross(angVel, rr);
          V3 vt = vr - ct.n * dot(vr, ct.n);
          float vtl = len(vt);
          if (vtl > 1e-4f) {
            V3 t = vt * (1.f / vtl);
            V3 rt = cross(rr, t);
            float kt = u.invMass + dot(t, cross(invIw(rt), rr));
            float mu = ct.n.z > 0.7f ? 0.6f : 0.3f;
            float lt0 = ct.lt;
            ct.lt = std::clamp(ct.lt - vtl / kt, -mu * ct.ln, mu * ct.ln);
            float dt2 = ct.lt - lt0;
            vel += t * (dt2 * u.invMass);
            angVel += invIw(rt) * dt2;
          }
        }
      for (int j = 0; j < nc; j++) impulse = std::max(impulse, cs[j].ln);
      lastImpact = std::max(lastImpact, impulse * u.invMass);
    }

    // ---- Falling asleep when parked still (no jitter at rest on slopes).
    bool still = len(vel) < 0.08f && len(angVel) < 0.08f && !input && (contacts >= 3 || nc > 0);
    restTimer = still ? restTimer + h : 0.f;
    if (restTimer > 0.4f) {
      atRest = true;
      vel = {0, 0, 0}, angVel = {0, 0, 0};
    }

    if (!finite(pos) || !finite(vel) || !finite(angVel) || !std::isfinite(q[0] + q[1] + q[2] + q[3])) {
      // Never let a numerical blow-up escape: reset the body upright where it was last finite.
      vel = {0, 0, 0}, angVel = {0, 0, 0};
      if (!finite(pos)) pos = {0, 0, 100};
      eulerToQuat(std::isfinite(angle) ? angle : 0.f, 0, 0, q);
    }
  }
  syncPublic();
}

void VehicleState::modelMatrix(float out[16]) const {
  if (bodyInit) {
    M3 R = quatToMat(q);
    for (int c = 0; c < 3; c++) {
      V3 a = R.col(c);
      out[c * 4 + 0] = a.x, out[c * 4 + 1] = a.y, out[c * 4 + 2] = a.z, out[c * 4 + 3] = 0;
    }
  } else {
    float tq[4];
    eulerToQuat(angle, pitch, roll, tq);
    M3 R = quatToMat(tq);
    for (int c = 0; c < 3; c++) {
      V3 a = R.col(c);
      out[c * 4 + 0] = a.x, out[c * 4 + 1] = a.y, out[c * 4 + 2] = a.z, out[c * 4 + 3] = 0;
    }
  }
  out[12] = pos.x;
  out[13] = pos.y;
  out[14] = pos.z;
  out[15] = 1;
}

CarBox VehicleState::box(const HandlingData& hd) const {
  CarBox b;
  float mn[3], mx[3];
  bool haveBox = bmax[0] > bmin[0] && bmax[1] > bmin[1];
  for (int i = 0; i < 3; i++) {
    mn[i] = haveBox ? bmin[i] : (i == 0 ? -halfW : i == 1 ? -halfL : minZ);
    mx[i] = haveBox ? bmax[i] : (i == 0 ? halfW : i == 1 ? halfL : minZ + 1.5f);
  }
  float tq[4];
  if (bodyInit) std::copy(q, q + 4, tq);
  else eulerToQuat(angle, pitch, roll, tq);
  M3 R = quatToMat(tq);
  V3 lc{0.5f * (mn[0] + mx[0]), 0.5f * (mn[1] + mx[1]), 0.5f * (mn[2] + mx[2])};
  b.centre = pos + R.mul(lc);
  b.yaw = angle;
  for (int i = 0; i < 3; i++) b.half[i] = 0.5f * (mx[i] - mn[i]);
  b.mass = std::max(50.f, hd.mass);
  b.inertia = std::max(hd.turnMass, b.mass * 0.8f);
  b.vel = vel;
  b.angVel = angVel.z;
  return b;
}

CarHit VehicleState::collideBox(const HandlingData& hd, const CarBox& o, float restitution, float friction) {
  CarHit res;
  CarBox me = box(hd);
  if (me.centre.z + me.half[2] < o.centre.z - o.half[2] || o.centre.z + o.half[2] < me.centre.z - me.half[2]) return res;
  float ca = std::cos(me.yaw), sA = std::sin(me.yaw), cb = std::cos(o.yaw), sb = std::sin(o.yaw);
  float ax[4][2] = {{ca, sA}, {-sA, ca}, {cb, sb}, {-sb, cb}};
  float dx = o.centre.x - me.centre.x, dy = o.centre.y - me.centre.y;
  float best = 1e30f, nx = 0, ny = 0;
  int bestAxis = -1;
  for (int k = 0; k < 4; k++) {
    float x = ax[k][0], y = ax[k][1];
    float rA = std::fabs(ax[0][0] * x + ax[0][1] * y) * me.half[0] + std::fabs(ax[1][0] * x + ax[1][1] * y) * me.half[1];
    float rB = std::fabs(ax[2][0] * x + ax[2][1] * y) * o.half[0] + std::fabs(ax[3][0] * x + ax[3][1] * y) * o.half[1];
    float d = dx * x + dy * y;
    float ov = rA + rB - std::fabs(d);
    if (ov <= 0) return res;
    if (ov < best) best = ov, bestAxis = k, nx = d >= 0 ? x : -x, ny = d >= 0 ? y : -y;
  }
  // Contact point: the deepest corner of the box that does not own the separating face, moved
  // half-way out of the overlap.
  const CarBox& other = bestAxis < 2 ? o : me;
  const float* e0 = bestAxis < 2 ? ax[2] : ax[0];
  const float* e1 = bestAxis < 2 ? ax[3] : ax[1];
  float sgn = bestAxis < 2 ? -1.f : 1.f;  // corners of `other` most along sgn * n
  float bestD = -1e30f, px = 0, py = 0;
  int cnt = 0;
  for (int c = 0; c < 4; c++) {
    float sx = (c & 1) ? 1.f : -1.f, sy = (c & 2) ? 1.f : -1.f;
    float cx = other.centre.x + e0[0] * other.half[0] * sx + e1[0] * other.half[1] * sy;
    float cy = other.centre.y + e0[1] * other.half[0] * sx + e1[1] * other.half[1] * sy;
    float d = sgn * (cx * nx + cy * ny);
    if (d > bestD + 0.02f) bestD = d, px = cx, py = cy, cnt = 1;
    else if (d > bestD - 0.02f) px += cx, py += cy, cnt++, bestD = std::max(bestD, d);
  }
  px /= cnt, py /= cnt;
  px += -sgn * nx * best * 0.5f, py += -sgn * ny * best * 0.5f;

  const Setup u = makeSetup(*this, hd);
  M3 R = quatToMat(q);
  if (!bodyInit) {
    float tq[4];
    eulerToQuat(angle, pitch, roll, tq);
    R = quatToMat(tq);
  }
  V3 comW = pos + R.mul(u.com);
  V3 n{nx, ny, 0};
  V3 P{px, py, comW.z};
  res.hit = true;
  res.normal = n;
  res.point = P;
  res.depth = best;

  // Separate in proportion to the masses.
  float m1 = u.mass, m2 = std::max(50.f, o.mass);
  float corr = std::max(0.f, best - 0.005f);
  float share = m2 / (m1 + m2);
  pos -= n * (corr * share);
  comW -= n * (corr * share);
  res.push = n * (corr * (1 - share));

  auto invIw = [&](V3 t) {
    V3 l = R.mulT(t);
    return R.mul({l.x * u.invI.x, l.y * u.invI.y, l.z * u.invI.z});
  };
  V3 r1 = P - comW;
  V3 r2{P.x - o.centre.x, P.y - o.centre.y, 0};
  auto vOther = [&](V3 vo, float wo) { return V3{vo.x - wo * r2.y, vo.y + wo * r2.x, vo.z}; };
  V3 vrel = vel + cross(angVel, r1) - vOther(o.vel, o.angVel);
  float vn = dot(vrel, n);  // > 0: closing
  if (vn > 0) {
    float c2 = r2.x * n.y - r2.y * n.x;
    float k = 1 / m1 + 1 / m2 + dot(n, cross(invIw(cross(r1, n)), r1)) + c2 * c2 / std::max(1.f, o.inertia);
    float j = (1 + restitution) * vn / k;
    V3 J = n * j;
    V3 vt = vrel - n * vn;
    vt.z = 0;
    float vtl = len(vt);
    if (vtl > 1e-3f) {
      V3 t = vt * (1 / vtl);
      float c2t = r2.x * t.y - r2.y * t.x;
      float kt = 1 / m1 + 1 / m2 + dot(t, cross(invIw(cross(r1, t)), r1)) + c2t * c2t / std::max(1.f, o.inertia);
      J += t * std::min(vtl / kt, friction * j);
    }
    vel -= J * (1 / m1);
    angVel -= invIw(cross(r1, J));
    res.impulse = J;
    res.yawImpulse = r2.x * J.y - r2.y * J.x;
    lastImpact = std::max(lastImpact, j / m1);
  }
  atRest = false, restTimer = 0;
  syncPublic();
  return res;
}

}  // namespace sa
