// Sound: SFX banks (audio/SFX + BankLkup.dat), a software mixer on the CoreAudio default output,
// and the radio (encrypted Ogg Vorbis tracks in audio/streams, decoded with the system codec).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace sa {

// One sound effect: mono signed 16-bit PCM.
struct Sound {
  const int16_t* pcm = nullptr;
  uint32_t frames = 0;
  int32_t loop = -1;  // loop start in samples; -1 = the game plays it once
  uint32_t rate = 22050;
};

// The game's sound banks. A bank is read from its package file the first time it is used.
class SfxLibrary {
 public:
  bool open(const std::string& dataDir, std::string& err);
  const Sound* get(int bank, int sound);  // nullptr when out of range or unreadable
  int count(int bank);                    // sounds in the bank (loads it)
  int banks() const { return (int)meta_.size(); }
  size_t bytesLoaded() const { return loadedBytes_; }

 private:
  struct Meta {
    int pak = 0;
    uint32_t offset = 0, size = 0;
  };
  struct Bank {
    bool tried = false;
    std::vector<int16_t> pcm;
    std::vector<Sound> sounds;
  };
  bool load(int bank);
  std::vector<std::string> pakPaths_;
  std::vector<Meta> meta_;
  std::vector<Bank> bank_;
  size_t loadedBytes_ = 0;
};

// A track inside an encrypted stream package.
struct TrackRef {
  int pak = -1;
  uint64_t offset = 0;  // start of the 8068-byte track header in the package
  uint32_t length = 0;  // header + Ogg + padding
};

// Decodes queued tracks on its own thread into a short stereo buffer the mixer drains.
class MusicStream {
 public:
  ~MusicStream() { stop(); }
  void start(const std::vector<std::string>& pakPaths);
  void stop();
  void flush();  // drop the queue, the current track and buffered audio
  void enqueue(const TrackRef& t, float startFraction = 0);
  int pending();  // tracks queued or still playing (including buffered audio)
  // Mixer side: up to `frames` stereo frames; returns how many were written.
  int pull(float* out, int frames, bool waitForData);
  int tracksPlayed() const { return played_; }
  int failures() const { return failures_; }

 private:
  struct Item {
    TrackRef t;
    float start = 0;
  };
  void run();
  bool decode(const Item& it);
  bool push(const float* src, int frames);  // false when flushed or stopping
  std::vector<std::string> paks_;
  std::thread th_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  bool quit_ = false, busy_ = false;
  uint64_t flushGen_ = 0;
  // ring buffer (stereo frames), guarded by ringMu_
  std::mutex ringMu_;
  std::condition_variable ringCv_;
  std::vector<float> ring_;
  size_t rd_ = 0, wr_ = 0, fill_ = 0;
  std::atomic<int> played_{0}, failures_{0};
};

enum Bus { kBusGame = 0, kBusFrontend = 1 };

struct PlayDesc {
  const Sound* snd = nullptr;
  float volume = 1;  // linear gain
  float pitch = 1;   // playback-rate multiplier
  float pan = 0;     // -1 left .. 1 right (non-positional sounds)
  bool loop = false; // keep looping from the sound's loop point (or from the start)
  int bus = kBusGame;
  bool positional = false;
  float pos[3] = {0, 0, 0};
  float refDist = 4, maxDist = 60;  // full volume inside refDist, silent past maxDist
  float startSec = 0;               // start this far into the sound
};

// Software mixer. Voices are addressed by handles; stale handles are ignored.
class Mixer {
 public:
  static constexpr int kRate = 48000;
  ~Mixer() { stopDevice(); }
  bool startDevice();  // CoreAudio default output; without it render() can be driven offline
  void stopDevice();
  int play(const PlayDesc& d);
  void set(int h, float volume, float pitch);
  void setPos(int h, const float pos[3]);
  void stop(int h);  // short fade-out, then free
  bool alive(int h);
  void setListener(const float pos[3], const float right[3]);
  void setBusVolumes(float sfx, float music);
  void setPaused(bool p);  // pauses game-bus voices and the music
  void setMusicGain(float g) { musicGain_ = g; }  // per-situation level (radio in a car, ...)
  MusicStream* music = nullptr;
  bool offlineWait = false;  // offline renders block until the decoder has delivered audio
  void render(float* out, int frames);  // stereo interleaved, adds nothing when silent
  int activeVoices();
  float peak() const { return peak_; }
  double musicSeconds() const { return musicFrames_ / (double)kRate; }  // radio audio actually mixed
  double renderedSeconds() const { return rendered_ / (double)kRate; }

 private:
  struct Voice {
    uint32_t gen = 0;
    bool on = false, stopping = false, loop = false, positional = false;
    const Sound* s = nullptr;
    double pos = 0;
    float vol = 1, pitch = 1, pan = 0, ref = 4, maxd = 60;
    float p[3] = {0, 0, 0};
    int bus = kBusGame;
    float gl = 0, gr = 0;  // gains applied last block (ramped to avoid clicks)
    bool fresh = true;
  };
  static constexpr int kVoices = 96;
  Voice v_[kVoices];
  std::mutex mu_;
  float lis_[3] = {0, 0, 0}, right_[3] = {1, 0, 0};
  float sfxVol_ = 0.8f, musicVol_ = 0.6f, musicGain_ = 1.f;
  float musicCur_ = 0;
  bool paused_ = false;
  float peak_ = 0;
  std::atomic<uint64_t> musicFrames_{0}, rendered_{0};
  std::vector<float> tmp_;
  void* unit_ = nullptr;
};

// Radio stations: probes every track's length once (a few small reads per Ogg page), then
// keeps a station's playlist going in the MusicStream (songs with short pieces between them).
class Radio {
 public:
  static constexpr int kStations = 11;  // 1 Playback FM .. 11 WCTR; 0 = off
  bool open(const std::string& dataDir, MusicStream& ms, std::string& err);
  ~Radio();
  void tune(int station);  // starts mid-track, like tuning into a live station
  int station() const { return station_; }
  void update();  // game thread: keeps the queue fed
  bool probed() const { return probed_; }
  // True when the station's own tracks are real audio. Copies with stripped streams keep a
  // ~1 s placeholder per track; such stations fall back to the full songs in BEATS.
  bool hasOwnMusic(int station) const;
  int realTracks() const { return realTracks_; }
  int placeholderTracks() const { return placeholders_; }
  static int pakForStation(int station);

 private:
  void probeAll();
  std::vector<std::string> pakPaths_;
  std::vector<TrackRef> tracks_;
  std::vector<float> seconds_;  // per track; < 0 until probed
  std::thread probe_;
  std::atomic<bool> probed_{false}, quit_{false};
  MusicStream* ms_ = nullptr;
  int station_ = 0, sinceSong_ = 0, lastSong_ = -1;
  bool needStart_ = false;
  int realTracks_ = 0, placeholders_ = 0;
  std::vector<std::vector<int>> songs_, shorts_;  // per station 0..11 (filled after probing)
  uint32_t rng_ = 12345;
  uint32_t rand();
};

}  // namespace sa
