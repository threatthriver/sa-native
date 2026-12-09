// AI road traffic on the GTA SA path network: lane-keeping routes with smooth curves, a kinematic
// (bicycle) car model, car following, traffic lights, yielding at junctions, spawning out of view.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>
#include "paths.hpp"
namespace sa {

// One node of a car's planned route plus the segment that leaves it towards the next route node.
struct TrafficNode {
  uint16_t area = 0, node = 0;
  float x = 0, y = 0, z = 0;
  bool real = true;      // false: a made-up point behind a spawn that has no node before it
  uint8_t links = 2;
  uint32_t cluster = 0;  // junction cluster (0 = not a junction node)
  // Segment to the next route node:
  uint8_t lanes = 1, oppLanes = 1, lane = 0;
  float width = 0;       // navi path width (wider roads have a median)
  float laneOff = 2.5f;  // our lane's centre, metres to the right of the node line
  uint8_t light = 0;     // traffic-light phase at the far end of the segment (0 = none)
  float cruise = 14.f;   // road speed (m/s) before the driver's own factor
  bool deadEnd = false;  // (last node only) there is no way on
};

struct TrafficPathPt {
  float x, y, z, s, curv;
  int16_t seg;
};

// A junction (cluster of linked junction nodes) on the route ahead.
struct TrafficCrossing {
  uint32_t cluster = 0;
  int first = 0, last = 0;   // route indices of its nodes
  float stopS = 0;           // path s where the front bumper stops
  float exitS = 0;           // path s the rear bumper must pass to have left it
  uint8_t light = 0;         // signal phase controlling our approach (0 = none)
};

struct TrafficAgent {
  // Kinematics, synced with the renderer's car each step (other code may shove the car).
  float x = 0, y = 0, angle = 0, speed = 0, steer = 0, accel = 0;
  float groundZ = 0;
  bool groundKnown = false;
  float halfW = 1.0f, halfL = 2.4f, wheelbase = 2.8f;
  uint32_t uid = 0;
  // Driver.
  float speedFactor = 1, latAccel = 3.5f, gapTime = 1.6f, maxAccel = 2.5f;
  // Route (route[0] = node behind the car, route[1] = next node) and the node before route[0].
  TrafficNode prev;
  std::vector<TrafficNode> route;
  std::vector<TrafficPathPt> path;   // lane centre line from the middle of segment 0 onwards
  std::vector<float> apexS, tinS, toutS;  // per route node: path s of its corner, curve start and end
  std::vector<TrafficCrossing> crossings;
  float popS = 0;                    // path s after which route[0] is dropped
  float pathS = 0, latErr = 0, headErr = 0;
  int pathIdx = 0;
  // Junctions.
  uint32_t claims[2] = {0, 0};       // junction clusters (the next two) this car may drive into
  float waitT = 0, stillT = 0, life = 0, claimIdleT = 0;
  uint32_t lineCluster[2] = {0, 0};  // red-light check: front bumper to stop line last step
  float lineDist[2] = {1e9f, 1e9f};
  bool lost = false;                 // knocked off its route: stops, vanishes out of view
  bool atDeadEnd = false;
  bool redStopCounted = false;
  uint8_t why = 0;  // what limits the speed now: 0 road, 1 curve, 2 car/person ahead, 3 stop line, 4 lost
  // Going round a car parked or left in the lane: sideways shift (+ = left) over path s0..s1.
  float passOff = 0, passS0 = 0, passS1 = 0, passUp = 7, passWait = 0;
};

// The nearest thing in a car's way.
struct TrafficLead {
  float gap = 1e9f, vl = 0, s0 = 2.5f, rearS = 1e9f;  // bumper gap, its speed along our way, standstill gap
  float sB = 0, lat = 0, eLat = 0, eLong = 0;         // where it is on our path, its half extents across / along
  int kind = -1;       // 0 traffic car, 1 parked car, 2 player's car, 3 person
  bool still = false;  // parked, left standing or wrecked: can be driven round
};

struct TrafficObstacle {
  float x, y, z, halfW, halfL, angle;  // footprint (z = ground); angle like the cars: forward = (-sin a, cos a)
  float vx, vy;
  uint8_t kind;                     // 0 parked car, 1 player's car, 2 person
};

struct TrafficView {
  float cx = 0, cy = 0, cz = 0, fx = 1, fy = 0, fz = 0;
  float cosHalf = 0.47f;  // view-cone half angle (generous: wider than the screen)
  float px = 0, py = 0;   // player
};

struct TrafficStats {
  double latSum = 0;
  long latN = 0;
  float latMax = 0;
  double latStraightSum = 0;
  long latStraightN = 0;
  float minGap = 1e9f;          // closest bumper gap between two traffic cars
  long overlapFrames = 0;       // car pairs overlapping, summed over frames
  int overlapPairs = 0;         // distinct pairs that overlapped at least once
  long playerOverlapFrames = 0; // traffic overlapping the player's car / parked cars
  long parkedOverlapFrames = 0;
  int redViolations = 0, redStops = 0, junctions = 0;
  int spawns = 0, despawns = 0, despawnsInView = 0, lostCars = 0, deadEnds = 0;
  float viewDespawnMinDist = 1e9f;
  int stuck30 = 0;  // cars that stood still for 30 s
  int passes = 0;   // drove round a parked / abandoned car
  long playerYieldFrames = 0;  // traffic braking for the player's car
  float playerMinGap = 1e9f;
  double speedSum = 0;
  long speedN = 0;
  float speedMax = 0;
  float maxLatAcc = 0, maxDecel = 0;
  long hardBrakeFrames = 0;
  double msSum = 0;  // updateTraffic cost, filled in by the caller
  float msMax = 0;
  long costFrames = 0, slowFrames = 0;
  long frames = 0, carFrames = 0;
  int maxCars = 0;
};

using TrafficGroundFn = std::function<bool(float x, float y, float zTop, float zBottom, float& gz)>;

class TrafficSim {
 public:
  void init(const RoadPaths* paths, std::function<int(float, float)> cityAt);
  bool ready() const { return paths_ != nullptr; }
  // Inside the camera's (widened) view cone, or right next to it.
  bool visible(const TrafficView& v, float x, float y, float z, float radius) const;
  // How many cars to keep around the player (game hour and local road density).
  int targetCount(float hours, float px, float py);
  // One spawn attempt; fills `out` (route, path, pose, speed) on success. `initial`: first frames,
  // the screen hasn't been seen yet, so spots in view are fine.
  bool trySpawn(const TrafficView& view, bool initial, const std::vector<TrafficAgent*>& cars,
                const std::vector<TrafficObstacle>& obst, double t, TrafficAgent& out);
  // True when the car should be removed now (far away, or out of view and parked for good).
  bool shouldDespawn(const TrafficAgent& a, const TrafficView& view);
  // Advances every car by dt. Cars must have unique uids; claims of cars missing from `cars` are dropped.
  void step(std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst, double t, float dt,
            const TrafficGroundFn& ground);
  void forget(TrafficAgent& a);
  void report() const;
  bool logOn = false;
  std::FILE* trace = nullptr;  // test hook: per-car state every step (CSV)
  TrafficStats stats;
  float lastMs = 0;

 private:
  struct SegInfo {
    uint8_t toward = 0, against = 0, light = 0;
    float width = 0;
    bool highway = false;
  };
  struct Waiter {
    uint32_t uid;
    long frame;
  };
  const RoadPaths* paths_ = nullptr;
  std::function<int(float, float)> cityAt_;
  std::mt19937 rng_{20240607u};
  std::unordered_map<uint32_t, uint32_t> clusterCache_;
  std::unordered_map<uint32_t, std::vector<uint32_t>> holders_;  // junction cluster -> cars inside / allowed in
  std::unordered_map<uint32_t, std::vector<Waiter>> waiters_;    // junction cluster -> cars waiting, in order
  std::unordered_map<uint32_t, TrafficAgent*> byUid_;
  std::vector<std::pair<uint32_t, uint32_t>> overlapSeen_;
  long frame_ = 0;
  float densityX_ = 1e9f, densityY_ = 1e9f;
  float densityRoad_ = 0;  // metres of drivable road within 150 m of the player

  bool drivable(const PathNode& n) const;
  bool segment(uint16_t aA, uint16_t aN, uint16_t bA, uint16_t bN, SegInfo& si) const;
  float halfRoad(const SegInfo& si) const;
  uint32_t clusterOf(uint16_t area, uint16_t node);
  float crossHalf(const TrafficNode& j, float ux, float uy, const TrafficNode* skipA, const TrafficNode* skipB) const;
  void setSegment(TrafficNode& from, const SegInfo& si, int lane);
  TrafficNode makeNode(uint16_t area, uint16_t node);
  bool extendRoute(TrafficAgent& a);
  void ensureRoute(TrafficAgent& a);
  void buildPath(TrafficAgent& a);
  void project(TrafficAgent& a, bool full);
  void pointAt(const TrafficAgent& a, float s, float& x, float& y, float& z, float& tx, float& ty) const;
  // Nearest thing in the car's lane ahead: bumper gap, its speed along the path, standstill gap.
  bool leader(const TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst,
              float range, TrafficLead& ld) const;
  bool projectOn(const TrafficAgent& a, float bx, float by, float sMax, float& sB, float& lat, float& tx, float& ty, float& pz) const;
  float passOffAt(const TrafficAgent& a, float s) const;
  void tryPass(TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst, const TrafficLead& ld,
               const TrafficNode& seg);
  bool zoneConflict(const TrafficAgent& a, const TrafficCrossing& ca, const TrafficAgent& h) const;
  bool canClaim(const TrafficAgent& a, const TrafficCrossing& cr);
  bool hasClaim(const TrafficAgent& a, uint32_t cluster) const;
  void addClaim(TrafficAgent& a, uint32_t cluster);
  void releaseClaim(TrafficAgent& a, uint32_t cluster, bool passed);
  void releaseAll(TrafficAgent& a);
  void touchWaiter(uint32_t cluster, uint32_t uid);
  void dropWaiter(uint32_t cluster, uint32_t uid);
  void stepCar(TrafficAgent& a, const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst, double t,
               float dt, const TrafficGroundFn& ground);
  void collectStats(const std::vector<TrafficAgent*>& cars, const std::vector<TrafficObstacle>& obst);
};

}  // namespace sa
