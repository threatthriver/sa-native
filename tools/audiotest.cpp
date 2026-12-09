// Offline checks of the sound code: bank loading, mixing, radio probing and Vorbis decoding.
// Writes /tmp/sanative_audiotest.wav (stereo 48 kHz) so the result can be listened to.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "audio.hpp"

static void writeWav(const char* path, const std::vector<float>& st) {
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  uint32_t n = (uint32_t)(st.size() / 2), bytes = n * 4, rate = sa::Mixer::kRate, br = rate * 4, v32;
  uint16_t v16;
  std::fwrite("RIFF", 1, 4, f), v32 = 36 + bytes, std::fwrite(&v32, 4, 1, f), std::fwrite("WAVEfmt ", 1, 8, f);
  v32 = 16, std::fwrite(&v32, 4, 1, f), v16 = 1, std::fwrite(&v16, 2, 1, f), v16 = 2, std::fwrite(&v16, 2, 1, f);
  std::fwrite(&rate, 4, 1, f), std::fwrite(&br, 4, 1, f), v16 = 4, std::fwrite(&v16, 2, 1, f), v16 = 16, std::fwrite(&v16, 2, 1, f);
  std::fwrite("data", 1, 4, f), std::fwrite(&bytes, 4, 1, f);
  for (float x : st) {
    int16_t s = (int16_t)std::lround(std::max(-1.f, std::min(1.f, x)) * 32767);
    std::fwrite(&s, 2, 1, f);
  }
  std::fclose(f);
}

int main(int argc, char** argv) {
  const char* data = argc > 1 ? argv[1] : "../GTA San Andreas";
  sa::SfxLibrary sfx;
  std::string err;
  if (!sfx.open(data, err)) return std::printf("FAIL sfx: %s\n", err.c_str()), 1;
  std::printf("banks: %d\n", sfx.banks());
  struct Want { int bank, count; const char* what; } want[] = {
      {0, 9, "FEET generic"}, {60, 9, "frontend menu"}, {59, 31, "frontend game"}, {74, 14, "horns"},
      {138, 45, "vehicle general"}, {39, 72, "collisions"}, {82, 8, "loading tune"}, {146, 101, "pain male"}};
  int bad = 0;
  for (auto& w : want) {
    int n = sfx.count(w.bank);
    std::printf("  bank %3d %-16s %3d sounds %s\n", w.bank, w.what, n, n == w.count ? "ok" : "UNEXPECTED");
    bad += n != w.count;
  }
  sa::Mixer mx;
  sa::MusicStream ms;
  sa::Radio radio;
  if (!radio.open(data, ms, err)) return std::printf("FAIL radio: %s\n", err.c_str()), 1;
  mx.music = &ms;
  mx.offlineWait = true;
  // 1 s: menu highlight + select (stereo pairs), a horn, an engine loop sweeping in pitch.
  sa::PlayDesc d;
  d.bus = sa::kBusFrontend;
  d.snd = sfx.get(60, 4), d.pan = -1, mx.play(d);
  d.snd = sfx.get(60, 5), d.pan = 1, mx.play(d);
  std::vector<float> all, blk(800 * 2);
  for (int i = 0; i < 30; i++) mx.render(blk.data(), 800), all.insert(all.end(), blk.begin(), blk.end());
  d.snd = sfx.get(60, 6), d.pan = -1, mx.play(d);
  d.snd = sfx.get(60, 7), d.pan = 1, mx.play(d);
  sa::PlayDesc e;
  e.snd = sfx.get(8, 1), e.loop = true, e.volume = 0.8f;
  int eng = mx.play(e);
  for (int i = 0; i < 120; i++) {
    mx.set(eng, 0.8f, 0.7f + i / 120.f);
    mx.render(blk.data(), 800), all.insert(all.end(), blk.begin(), blk.end());
  }
  mx.stop(eng);
  // Positional footstep passing from left to right.
  float lis[3] = {0, 0, 0}, right[3] = {1, 0, 0};
  mx.setListener(lis, right);
  for (int i = 0; i < 6; i++) {
    sa::PlayDesc f;
    f.snd = sfx.get(0, 1 + i % 5), f.positional = true, f.pos[0] = -6.f + 2.4f * i, f.pos[1] = 2;
    mx.play(f);
    for (int k = 0; k < 20; k++) mx.render(blk.data(), 800), all.insert(all.end(), blk.begin(), blk.end());
  }
  std::printf("mix: %.1f s, voices still active %d\n", all.size() / 2.0 / sa::Mixer::kRate, mx.activeVoices());
  double sum = 0;
  float pk = 0;
  for (float x : all) sum += x * x, pk = std::max(pk, std::fabs(x));
  std::printf("  sfx rms %.3f peak %.3f %s\n", std::sqrt(sum / all.size()), pk, pk > 0.05f && pk <= 1.f ? "ok" : "BAD");
  bad += !(pk > 0.05f && pk <= 1.f);
  // Radio: wait for the probe, then decode 4 s of a station.
  auto t0 = std::chrono::steady_clock::now();
  while (!radio.probed() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30))
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  double probeS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("radio probe: %s in %.2f s, %d real tracks, %d placeholders\n", radio.probed() ? "done" : "TIMEOUT", probeS,
              radio.realTracks(), radio.placeholderTracks());
  for (int st = 1; st <= sa::Radio::kStations; st++) std::printf("  station %2d own music: %s\n", st, radio.hasOwnMusic(st) ? "yes" : "no");
  radio.tune(6);
  size_t before = all.size();
  sum = 0, pk = 0;
  for (int i = 0; i < 240; i++) {
    radio.update();
    mx.render(blk.data(), 800);
    all.insert(all.end(), blk.begin(), blk.end());
  }
  for (size_t i = before; i < all.size(); i++) sum += all[i] * all[i], pk = std::max(pk, std::fabs(all[i]));
  double rrms = std::sqrt(sum / (all.size() - before));
  std::printf("  radio 4 s: rms %.3f peak %.3f, tracks played %d, failures %d %s\n", rrms, pk, ms.tracksPlayed(), ms.failures(),
              rrms > 0.01 ? "ok" : "SILENT");
  bad += rrms <= 0.01;
  writeWav("/tmp/sanative_audiotest.wav", all);
  std::printf("%s\n", bad ? "FAILED" : "all audio checks passed");
  ms.stop();
  return bad ? 1 : 0;
}
