// Drops the player at Grove Street and runs in several directions, printing where they end up.
#include <chrono>
#include <cmath>
#include <cstdio>

#include "../src/player.hpp"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  sa::World w;
  std::string err;
  if (!w.load(argv[1], err)) return 1;
  auto t0 = std::chrono::steady_clock::now();
  sa::CollisionWorld cw;
  cw.build(w);
  std::printf("collision build %.0f ms\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

  int fails = 0;
  sa::Player p;
  sa::PlayerInput idle;
  for (int i = 0; i < 180; i++) p.update(cw, idle, 1 / 60.f);
  std::printf("spawn: pos %.2f %.2f %.2f grounded=%d\n", p.pos.x, p.pos.y, p.pos.z, p.grounded);
  if (!p.grounded || p.pos.z < 12 || p.pos.z > 15) fails++;

  const char* names[] = {"north", "east", "south", "west"};
  double worst = 0;
  for (int d = 0; d < 4; d++) {
    sa::Player q = p;
    sa::PlayerInput in;
    in.forward = 1;
    in.camYaw = 1.5708f - d * 1.5708f;
    in.sprint = true;
    int airFrames = 0;
    for (int i = 0; i < 300; i++) {
      auto a = std::chrono::steady_clock::now();
      q.update(cw, in, 1 / 60.f);
      worst = std::max(worst, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
      airFrames += !q.grounded;
    }
    float moved = std::hypot(q.pos.x - p.pos.x, q.pos.y - p.pos.y);
    std::printf("sprint %s 5s: pos %.1f %.1f %.1f moved %.1f m, airborne frames %d\n", names[d], q.pos.x, q.pos.y,
                q.pos.z, moved, airFrames);
    if (q.pos.z < 0) fails++;
  }
  sa::Player j = p;
  sa::PlayerInput jin;
  jin.jump = true;
  float peak = j.pos.z;
  for (int i = 0; i < 90; i++) {
    j.update(cw, jin, 1 / 60.f);
    jin.jump = false;
    peak = std::max(peak, j.pos.z);
  }
  std::printf("jump: peak +%.2f m, landed grounded=%d z %.2f\n", peak - p.pos.z, j.grounded, j.pos.z);
  if (!j.grounded || peak - p.pos.z < 0.4f) fails++;
  std::printf("worst physics frame %.2f ms\n", worst);
  return fails ? 1 : 0;
}
