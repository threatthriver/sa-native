#include "audio.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "formats.hpp"

namespace sa {

// ------------------------------------------------------------------ SFX banks
// PakFiles.dat: 52-byte package names. BankLkup.dat: 12-byte {u8 package, pad[3], u32 header
// offset, u32 PCM size}. A bank header is u16 count, u16 pad, 400 x {u32 PCM offset, i32 loop
// start, u16 sample rate, i16 headroom} = 4804 bytes, followed by the PCM.
static constexpr uint32_t kBankHeader = 4804;

bool SfxLibrary::open(const std::string& dataDir, std::string& err) {
  std::string paks, lk;
  if (!readFile(resolvePath(dataDir, "audio/CONFIG/PakFiles.dat"), paks) ||
      !readFile(resolvePath(dataDir, "audio/CONFIG/BankLkup.dat"), lk)) {
    err = "audio/CONFIG/PakFiles.dat or BankLkup.dat missing";
    return false;
  }
  for (size_t i = 0; i + 52 <= paks.size(); i += 52) {
    std::string n(reinterpret_cast<const char*>(&paks[i]), strnlen(reinterpret_cast<const char*>(&paks[i]), 52));
    pakPaths_.push_back(resolvePath(dataDir, "audio/SFX/" + n));
  }
  for (size_t i = 0; i + 12 <= lk.size(); i += 12) {
    Meta m;
    m.pak = (uint8_t)lk[i];
    std::memcpy(&m.offset, &lk[i + 4], 4);
    std::memcpy(&m.size, &lk[i + 8], 4);
    meta_.push_back(m);
  }
  bank_.resize(meta_.size());
  if (meta_.empty() || pakPaths_.empty()) {
    err = "no sound banks listed";
    return false;
  }
  return true;
}

bool SfxLibrary::load(int b) {
  Bank& bk = bank_[(size_t)b];
  if (bk.tried) return !bk.sounds.empty();
  bk.tried = true;
  const Meta& m = meta_[(size_t)b];
  if (m.pak < 0 || m.pak >= (int)pakPaths_.size()) return false;
  int fd = ::open(pakPaths_[(size_t)m.pak].c_str(), O_RDONLY);
  if (fd < 0) return false;
  std::vector<uint8_t> hdr(kBankHeader);
  bool ok = pread(fd, hdr.data(), kBankHeader, m.offset) == (ssize_t)kBankHeader;
  bk.pcm.resize(m.size / 2 + 1, 0);  // +1: guard sample for interpolation
  if (ok) ok = pread(fd, bk.pcm.data(), m.size, (off_t)m.offset + kBankHeader) == (ssize_t)m.size;
  ::close(fd);
  if (!ok) {
    bk.pcm.clear();
    return false;
  }
  uint16_t n;
  std::memcpy(&n, hdr.data(), 2);
  n = std::min<uint16_t>(n, 400);
  for (uint16_t k = 0; k < n; k++) {
    uint32_t off;
    int32_t loop;
    uint16_t rate;
    std::memcpy(&off, &hdr[4 + 12 * k], 4);
    std::memcpy(&loop, &hdr[8 + 12 * k], 4);
    std::memcpy(&rate, &hdr[12 + 12 * k], 2);
    uint32_t end = m.size;
    if (k + 1 < n) std::memcpy(&end, &hdr[4 + 12 * (k + 1)], 4);
    Sound s;
    if (off < m.size && end > off && end <= m.size) {
      s.pcm = bk.pcm.data() + off / 2;
      s.frames = (end - off) / 2;
    }
    s.loop = loop >= 0 && (uint32_t)loop < s.frames ? loop : -1;
    s.rate = rate ? rate : 22050;
    bk.sounds.push_back(s);
  }
  loadedBytes_ += m.size;
  return true;
}

const Sound* SfxLibrary::get(int b, int s) {
  if (b < 0 || b >= (int)bank_.size() || !load(b)) return nullptr;
  const Bank& bk = bank_[(size_t)b];
  if (s < 0 || s >= (int)bk.sounds.size() || bk.sounds[(size_t)s].frames < 2) return nullptr;
  return &bk.sounds[(size_t)s];
}

int SfxLibrary::count(int b) {
  if (b < 0 || b >= (int)bank_.size() || !load(b)) return 0;
  return (int)bank_[(size_t)b].sounds.size();
}

// ------------------------------------------------------------------ streams
// Stream packages are XOR-encrypted with a 16-byte key indexed by the file offset. Each track
// is an 8068-byte header (beat table, 8 length pairs, 01 00 CD CD) followed by an Ogg Vorbis file.
static const uint8_t kStreamKey[16] = {0xEA, 0x3A, 0xC4, 0xA1, 0x9A, 0xA8, 0x14, 0xF3,
                                       0x48, 0xB0, 0xD7, 0x23, 0x9D, 0xE8, 0xFF, 0xF1};
static constexpr uint32_t kTrackHeader = 8068;

static bool readDecrypted(int fd, uint64_t at, size_t n, uint8_t* out) {
  ssize_t got = pread(fd, out, n, (off_t)at);
  if (got != (ssize_t)n) return false;
  for (size_t i = 0; i < n; i++) out[i] ^= kStreamKey[(at + i) & 15];
  return true;
}

// Ogg length of a track from its header (first length pair that isn't CDCDCDCD padding).
static uint32_t oggLengthFromHeader(const uint8_t* h, uint32_t trackLen) {
  for (int i = 0; i < 8; i++) {
    uint32_t len;
    std::memcpy(&len, h + 8000 + 8 * i, 4);
    if (len != 0xCDCDCDCDu && len > 0 && len + kTrackHeader <= trackLen) return len;
  }
  return trackLen > kTrackHeader ? trackLen - kTrackHeader : 0;
}

// Walks the Ogg pages (27-byte header + segment table each) to the end-of-stream page.
// Returns the duration in seconds and the byte length of the real Ogg data, or -1.
static double probeOgg(int fd, uint64_t start, uint32_t maxLen, uint32_t* usedBytes) {
  uint64_t p = start, end = start + maxLen;
  uint32_t rate = 0;
  int64_t gran = -1;
  uint8_t h[27 + 255];
  for (int pages = 0; pages < 200000 && p + 27 <= end; pages++) {
    size_t n = (size_t)std::min<uint64_t>(sizeof h, end - p);
    if (!readDecrypted(fd, p, n, h) || std::memcmp(h, "OggS", 4) != 0) break;
    int segs = h[26];
    if (27 + segs > (int)n) break;
    uint32_t body = 0;
    for (int i = 0; i < segs; i++) body += h[27 + i];
    if (pages == 0) {
      uint8_t idh[16];
      if (!readDecrypted(fd, p + 27 + segs, sizeof idh, idh) || idh[0] != 1 || std::memcmp(idh + 1, "vorbis", 6) != 0)
        return -1;
      std::memcpy(&rate, idh + 12, 4);
    }
    int64_t g;
    std::memcpy(&g, h + 6, 8);
    if (g >= 0) gran = g;
    p += 27 + segs + body;
    if (h[5] & 4) break;  // end of stream
  }
  if (rate == 0 || gran < 0) return -1;
  if (usedBytes) *usedBytes = (uint32_t)(p - start);
  return (double)gran / rate;
}

struct MemFile {
  const uint8_t* p;
  int64_t n;
};
static OSStatus memRead(void* cd, SInt64 pos, UInt32 req, void* buf, UInt32* actual) {
  auto* m = static_cast<MemFile*>(cd);
  if (pos >= m->n) {
    *actual = 0;
    return noErr;
  }
  UInt32 k = (UInt32)std::min<int64_t>(req, m->n - pos);
  std::memcpy(buf, m->p + pos, k);
  *actual = k;
  return noErr;
}
static SInt64 memSize(void* cd) { return static_cast<MemFile*>(cd)->n; }

void MusicStream::start(const std::vector<std::string>& pakPaths) {
  if (th_.joinable()) return;
  paks_ = pakPaths;
  ring_.assign((size_t)Mixer::kRate * 3 * 2, 0.f);  // 3 s of stereo
  quit_ = false;
  th_ = std::thread([this] { run(); });
}

void MusicStream::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    quit_ = true;
    flushGen_++;
  }
  cv_.notify_all();
  ringCv_.notify_all();
  if (th_.joinable()) th_.join();
}

void MusicStream::flush() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.clear();
    flushGen_++;
  }
  {
    std::lock_guard<std::mutex> lk(ringMu_);
    rd_ = wr_ = fill_ = 0;
  }
  ringCv_.notify_all();
  cv_.notify_all();
}

void MusicStream::enqueue(const TrackRef& t, float startFraction) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back({t, startFraction});
  }
  cv_.notify_all();
}

int MusicStream::pending() {
  size_t fill;
  {
    std::lock_guard<std::mutex> lk(ringMu_);
    fill = fill_;
  }
  std::lock_guard<std::mutex> lk(mu_);
  return (int)queue_.size() + (busy_ ? 1 : 0) + (fill > 0 && !busy_ ? 1 : 0);
}

bool MusicStream::push(const float* src, int frames) {
  uint64_t gen;
  {
    std::lock_guard<std::mutex> lk(mu_);
    gen = flushGen_;
  }
  const size_t cap = ring_.size() / 2;
  while (frames > 0) {
    std::unique_lock<std::mutex> lk(ringMu_);
    ringCv_.wait(lk, [&] {
      std::lock_guard<std::mutex> g(mu_);
      return quit_ || flushGen_ != gen || fill_ < cap;
    });
    {
      std::lock_guard<std::mutex> g(mu_);
      if (quit_ || flushGen_ != gen) return false;
    }
    size_t n = std::min<size_t>((size_t)frames, cap - fill_);
    for (size_t i = 0; i < n; i++) {
      ring_[wr_ * 2] = src[i * 2];
      ring_[wr_ * 2 + 1] = src[i * 2 + 1];
      wr_ = (wr_ + 1) % cap;
    }
    fill_ += n;
    src += n * 2;
    frames -= (int)n;
  }
  return true;
}

int MusicStream::pull(float* out, int frames, bool waitForData) {
  std::unique_lock<std::mutex> lk(ringMu_, std::defer_lock);
  if (waitForData) {
    lk.lock();
    // Offline renders: give the decoder a moment so tests hear what a live run would.
    for (int tries = 0; tries < 50 && fill_ < (size_t)frames; tries++) {
      bool idle;
      {
        std::lock_guard<std::mutex> g(mu_);
        idle = !busy_ && queue_.empty();
      }
      if (idle) break;
      lk.unlock();
      std::this_thread::sleep_for(std::chrono::milliseconds(4));
      lk.lock();
    }
  } else if (!lk.try_lock()) {
    return 0;  // never block the audio thread
  }
  const size_t cap = ring_.size() / 2;
  size_t n = std::min<size_t>((size_t)frames, fill_);
  for (size_t i = 0; i < n; i++) {
    out[i * 2] = ring_[rd_ * 2];
    out[i * 2 + 1] = ring_[rd_ * 2 + 1];
    rd_ = (rd_ + 1) % cap;
  }
  fill_ -= n;
  lk.unlock();
  ringCv_.notify_all();
  return (int)n;
}

void MusicStream::run() {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  for (;;) {
    Item it;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return quit_ || !queue_.empty(); });
      if (quit_) return;
      it = queue_.front();
      queue_.pop_front();
      busy_ = true;
    }
    if (decode(it)) played_++;
    else failures_++;
    std::lock_guard<std::mutex> lk(mu_);
    busy_ = false;
  }
}

bool MusicStream::decode(const Item& it) {
  if (it.t.pak < 0 || it.t.pak >= (int)paks_.size() || it.t.length <= kTrackHeader) return false;
  int fd = ::open(paks_[(size_t)it.t.pak].c_str(), O_RDONLY);
  if (fd < 0) return false;
  std::vector<uint8_t> hdr(kTrackHeader);
  uint32_t oggLen = 0, used = 0;
  bool ok = readDecrypted(fd, it.t.offset, kTrackHeader, hdr.data());
  if (ok) oggLen = oggLengthFromHeader(hdr.data(), it.t.length);
  if (ok && probeOgg(fd, it.t.offset + kTrackHeader, oggLen, &used) < 0) ok = false;
  std::vector<uint8_t> ogg(used);
  if (ok) ok = readDecrypted(fd, it.t.offset + kTrackHeader, used, ogg.data());
  ::close(fd);
  if (!ok) return false;

  MemFile mf{ogg.data(), (int64_t)ogg.size()};
  AudioFileID af = nullptr;
  if (AudioFileOpenWithCallbacks(&mf, memRead, nullptr, memSize, nullptr, 0x4F676766 /* 'Oggf' */, &af) != noErr) return false;
  ExtAudioFileRef ef = nullptr;
  if (ExtAudioFileWrapAudioFileID(af, false, &ef) != noErr) {
    AudioFileClose(af);
    return false;
  }
  AudioStreamBasicDescription cf{};
  cf.mSampleRate = Mixer::kRate;
  cf.mFormatID = kAudioFormatLinearPCM;
  cf.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  cf.mChannelsPerFrame = 2;
  cf.mBitsPerChannel = 32;
  cf.mFramesPerPacket = 1;
  cf.mBytesPerFrame = cf.mBytesPerPacket = 8;
  bool good = ExtAudioFileSetProperty(ef, kExtAudioFileProperty_ClientDataFormat, sizeof cf, &cf) == noErr;
  if (good && it.start > 0) {
    SInt64 len = 0;
    UInt32 sz = sizeof len;
    if (ExtAudioFileGetProperty(ef, kExtAudioFileProperty_FileLengthFrames, &sz, &len) == noErr && len > 0)
      ExtAudioFileSeek(ef, (SInt64)(len * std::clamp(it.start, 0.f, 0.95f)));
  }
  std::vector<float> buf(4096 * 2);
  int64_t total = 0;
  while (good) {
    AudioBufferList abl;
    abl.mNumberBuffers = 1;
    abl.mBuffers[0].mNumberChannels = 2;
    abl.mBuffers[0].mDataByteSize = (UInt32)(buf.size() * sizeof(float));
    abl.mBuffers[0].mData = buf.data();
    UInt32 frames = 4096;
    if (ExtAudioFileRead(ef, &frames, &abl) != noErr) {
      good = false;
      break;
    }
    if (frames == 0) break;
    total += frames;
    if (!push(buf.data(), (int)frames)) break;  // flushed: stop quietly
  }
  ExtAudioFileDispose(ef);
  AudioFileClose(af);
  return good && total > 0;
}

// ------------------------------------------------------------------ mixer
static OSStatus renderCallback(void* ref, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 frames,
                               AudioBufferList* io) {
  auto* m = static_cast<Mixer*>(ref);
  float* out = static_cast<float*>(io->mBuffers[0].mData);
  m->render(out, (int)frames);
  return noErr;
}

bool Mixer::startDevice() {
  if (unit_) return true;
  AudioComponentDescription d{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput, kAudioUnitManufacturer_Apple, 0, 0};
  AudioComponent c = AudioComponentFindNext(nullptr, &d);
  AudioComponentInstance u = nullptr;
  if (!c || AudioComponentInstanceNew(c, &u) != noErr) return false;
  AudioStreamBasicDescription f{};
  f.mSampleRate = kRate;
  f.mFormatID = kAudioFormatLinearPCM;
  f.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  f.mChannelsPerFrame = 2;
  f.mBitsPerChannel = 32;
  f.mFramesPerPacket = 1;
  f.mBytesPerFrame = f.mBytesPerPacket = 8;
  AURenderCallbackStruct cb{renderCallback, this};
  if (AudioUnitSetProperty(u, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &f, sizeof f) != noErr ||
      AudioUnitSetProperty(u, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb) != noErr ||
      AudioUnitInitialize(u) != noErr || AudioOutputUnitStart(u) != noErr) {
    AudioComponentInstanceDispose(u);
    return false;
  }
  unit_ = u;
  return true;
}

void Mixer::stopDevice() {
  if (!unit_) return;
  auto u = static_cast<AudioComponentInstance>(unit_);
  AudioOutputUnitStop(u);
  AudioUnitUninitialize(u);
  AudioComponentInstanceDispose(u);
  unit_ = nullptr;
}

int Mixer::play(const PlayDesc& d) {
  if (!d.snd || d.snd->frames < 2) return 0;
  std::lock_guard<std::mutex> lk(mu_);
  int best = -1;
  for (int i = 0; i < kVoices; i++)
    if (!v_[i].on) {
      best = i;
      break;
    }
  if (best < 0) {  // steal the quietest non-looping voice
    float q = 1e9f;
    for (int i = 0; i < kVoices; i++)
      if (!v_[i].loop && v_[i].vol < q) q = v_[i].vol, best = i;
    if (best < 0) return 0;
  }
  Voice& v = v_[best];
  uint32_t gen = v.gen + 1;
  v = Voice();
  v.gen = gen;
  v.on = true;
  v.s = d.snd;
  v.pos = std::min<double>(d.startSec * d.snd->rate, d.snd->frames - 1);
  v.vol = d.volume, v.pitch = d.pitch, v.pan = d.pan, v.loop = d.loop, v.bus = d.bus;
  v.positional = d.positional, v.ref = d.refDist, v.maxd = d.maxDist;
  std::memcpy(v.p, d.pos, sizeof v.p);
  return best + 1 + (int)(gen << 8);
}

static inline int slotOf(int h) { return (h & 0xFF) - 1; }

void Mixer::set(int h, float volume, float pitch) {
  int i = slotOf(h);
  if (i < 0 || i >= kVoices) return;
  std::lock_guard<std::mutex> lk(mu_);
  Voice& v = v_[i];
  if (!v.on || (int)(v.gen << 8) != (h & ~0xFF)) return;
  v.vol = volume, v.pitch = pitch;
}

void Mixer::setPos(int h, const float pos[3]) {
  int i = slotOf(h);
  if (i < 0 || i >= kVoices) return;
  std::lock_guard<std::mutex> lk(mu_);
  Voice& v = v_[i];
  if (!v.on || (int)(v.gen << 8) != (h & ~0xFF)) return;
  std::memcpy(v.p, pos, sizeof v.p);
}

void Mixer::stop(int h) {
  int i = slotOf(h);
  if (i < 0 || i >= kVoices) return;
  std::lock_guard<std::mutex> lk(mu_);
  Voice& v = v_[i];
  if (v.on && (int)(v.gen << 8) == (h & ~0xFF)) v.stopping = true;
}

bool Mixer::alive(int h) {
  int i = slotOf(h);
  if (i < 0 || i >= kVoices) return false;
  std::lock_guard<std::mutex> lk(mu_);
  const Voice& v = v_[i];
  return v.on && !v.stopping && (int)(v.gen << 8) == (h & ~0xFF);
}

int Mixer::activeVoices() {
  std::lock_guard<std::mutex> lk(mu_);
  int n = 0;
  for (auto& v : v_) n += v.on;
  return n;
}

void Mixer::setListener(const float pos[3], const float right[3]) {
  std::lock_guard<std::mutex> lk(mu_);
  std::memcpy(lis_, pos, sizeof lis_);
  std::memcpy(right_, right, sizeof right_);
}

void Mixer::setBusVolumes(float sfx, float music) {
  std::lock_guard<std::mutex> lk(mu_);
  sfxVol_ = sfx, musicVol_ = music;
}

void Mixer::setPaused(bool p) {
  std::lock_guard<std::mutex> lk(mu_);
  paused_ = p;
}

void Mixer::render(float* out, int frames) {
  std::fill(out, out + frames * 2, 0.f);
  rendered_ += (uint64_t)frames;
  bool paused;
  {
    std::lock_guard<std::mutex> lk(mu_);
    paused = paused_;
    const float inv = 1.f / frames;
    for (auto& v : v_) {
      if (!v.on) continue;
      if (paused && v.bus == kBusGame) continue;
      // Target gains: distance roll-off and constant-power pan.
      float g = v.vol * sfxVol_, pan = v.pan;
      if (v.positional) {
        float dx = v.p[0] - lis_[0], dy = v.p[1] - lis_[1], dz = v.p[2] - lis_[2];
        float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        float att = d <= v.ref ? 1.f : v.ref / d;
        if (d > v.maxd * 0.7f) att *= std::max(0.f, (v.maxd - d) / (v.maxd * 0.3f));
        g *= att;
        pan = d > 0.3f ? std::clamp((dx * right_[0] + dy * right_[1] + dz * right_[2]) / d, -1.f, 1.f) * 0.8f : 0.f;
      }
      if (v.stopping) g = 0;
      float a = (pan + 1.f) * 0.7853982f;  // 0..pi/2
      float tl = g * std::cos(a) * 1.41421f, tr = g * std::sin(a) * 1.41421f;
      if (v.fresh) v.gl = tl, v.gr = tr, v.fresh = false;
      const Sound& s = *v.s;
      double step = (double)s.rate * std::max(0.05f, v.pitch) / kRate;
      double loopStart = s.loop >= 0 ? s.loop : 0;
      for (int i = 0; i < frames; i++) {
        uint32_t i0 = (uint32_t)v.pos;
        if (i0 >= s.frames) {
          if (v.loop) {
            v.pos = loopStart + std::fmod(v.pos - s.frames, std::max(1.0, s.frames - loopStart));
            i0 = (uint32_t)v.pos;
          } else {
            v.on = false;
            break;
          }
        }
        float fr = (float)(v.pos - i0);
        uint32_t i1 = i0 + 1 < s.frames ? i0 + 1 : (v.loop ? (uint32_t)loopStart : i0);
        float x = (s.pcm[i0] + (s.pcm[i1] - s.pcm[i0]) * fr) * (1.f / 32768.f);
        float t = (i + 1) * inv;
        out[i * 2] += x * (v.gl + (tl - v.gl) * t);
        out[i * 2 + 1] += x * (v.gr + (tr - v.gr) * t);
        v.pos += step;
      }
      v.gl = tl, v.gr = tr;
      if (v.stopping) v.on = false;  // faded to zero over this block
    }
  }
  // Music.
  float target = paused ? 0.f : musicVol_ * musicGain_;
  if (music) {
    if (!paused || musicCur_ > 0.001f) {
      tmp_.resize((size_t)frames * 2);
      int got = music->pull(tmp_.data(), frames, offlineWait && !paused);
      if (target > 0) musicFrames_ += (uint64_t)got;
      for (int i = 0; i < got; i++) {
        float g = musicCur_ + (target - musicCur_) * ((i + 1) / (float)frames);
        out[i * 2] += tmp_[(size_t)i * 2] * g;
        out[i * 2 + 1] += tmp_[(size_t)i * 2 + 1] * g;
      }
    }
  }
  musicCur_ = target;
  // Soft limiter: transparent below ~0.7, rounds off peaks instead of clipping.
  float pk = 0;
  for (int i = 0; i < frames * 2; i++) {
    float x = out[i], ax = std::fabs(x);
    if (ax > 0.7f) x = std::copysign(0.7f + 0.3f * std::tanh((ax - 0.7f) / 0.3f), x);
    out[i] = x;
    pk = std::max(pk, std::fabs(x));
  }
  peak_ = std::max(peak_ * 0.9f, pk);
}

// ------------------------------------------------------------------ radio
// Station order (eRadioID): 1 Playback FM (CH), 2 K-Rose (CO), 3 K-DST (CR), 4 Bounce FM (DS),
// 5 SF-UR (HC), 6 Radio Los Santos (MH), 7 Radio X (MR), 8 CSR 103.9 (NJ), 9 K-Jah West (RE),
// 10 Master Sounds 98.3 (RG), 11 WCTR (TK).
static const char* kStationPak[12] = {"", "CH", "CO", "CR", "DS", "HC", "MH", "MR", "NJ", "RE", "RG", "TK"};
static std::vector<std::string> gStrmNames;

int Radio::pakForStation(int st) {
  if (st < 1 || st > kStations) return -1;
  for (size_t i = 0; i < gStrmNames.size(); i++)
    if (gStrmNames[i] == kStationPak[st]) return (int)i;
  return -1;
}

uint32_t Radio::rand() {
  rng_ = rng_ * 1664525u + 1013904223u;
  return rng_ >> 8;
}

bool Radio::open(const std::string& dataDir, MusicStream& ms, std::string& err) {
  std::string sp, tl;
  if (!readFile(resolvePath(dataDir, "audio/CONFIG/StrmPaks.dat"), sp) ||
      !readFile(resolvePath(dataDir, "audio/CONFIG/TrakLkup.dat"), tl)) {
    err = "audio/CONFIG/StrmPaks.dat or TrakLkup.dat missing";
    return false;
  }
  gStrmNames.clear();
  for (size_t i = 0; i + 16 <= sp.size(); i += 16) {
    std::string n(reinterpret_cast<const char*>(&sp[i]), strnlen(reinterpret_cast<const char*>(&sp[i]), 16));
    gStrmNames.push_back(n);
    pakPaths_.push_back(n.empty() ? "" : resolvePath(dataDir, "audio/streams/" + n));
  }
  for (size_t i = 0; i + 12 <= tl.size(); i += 12) {
    TrackRef t;
    t.pak = (uint8_t)tl[i];
    uint32_t off;
    std::memcpy(&off, &tl[i + 4], 4);
    std::memcpy(&t.length, &tl[i + 8], 4);
    t.offset = off;
    tracks_.push_back(t);
  }
  seconds_.assign(tracks_.size(), -1.f);
  ms_ = &ms;
  ms.start(pakPaths_);
  rng_ ^= (uint32_t)std::time(nullptr);
  probe_ = std::thread([this] { probeAll(); });
  return true;
}

Radio::~Radio() {
  quit_ = true;
  if (probe_.joinable()) probe_.join();
}

void Radio::probeAll() {
  pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
  std::vector<int> fds(pakPaths_.size(), -1);
  for (size_t i = 0; i < pakPaths_.size(); i++)
    if (!pakPaths_[i].empty()) fds[i] = ::open(pakPaths_[i].c_str(), O_RDONLY);
  std::vector<uint8_t> hdr(kTrackHeader);
  int real = 0, ph = 0;
  for (size_t k = 0; k < tracks_.size() && !quit_; k++) {
    const TrackRef& t = tracks_[k];
    if (t.pak < 0 || t.pak >= (int)fds.size() || fds[(size_t)t.pak] < 0) continue;
    int fd = fds[(size_t)t.pak];
    if (!readDecrypted(fd, t.offset, kTrackHeader, hdr.data())) continue;
    double s = probeOgg(fd, t.offset + kTrackHeader, oggLengthFromHeader(hdr.data(), t.length), nullptr);
    seconds_[k] = (float)s;
    if (s >= 2.0) real++;
    else if (s >= 0) ph++;
  }
  for (int fd : fds)
    if (fd >= 0) ::close(fd);
  // Playlists: songs (90 s or longer) and the short pieces (idents, DJ links) between them.
  songs_.assign(kStations + 1, {});
  shorts_.assign(kStations + 1, {});
  int beats = -1;
  for (size_t i = 0; i < gStrmNames.size(); i++)
    if (gStrmNames[i] == "BEATS") beats = (int)i;
  std::vector<int> beatSongs;
  for (size_t k = 0; k < tracks_.size(); k++)
    if (tracks_[k].pak == beats && seconds_[k] >= 60) beatSongs.push_back((int)k);
  for (int st = 1; st <= kStations; st++) {
    int pak = pakForStation(st);
    for (size_t k = 0; k < tracks_.size(); k++) {
      if (tracks_[k].pak != pak) continue;
      if (seconds_[k] >= 90) songs_[(size_t)st].push_back((int)k);
      else if (seconds_[k] >= 2) shorts_[(size_t)st].push_back((int)k);
    }
    if (songs_[(size_t)st].empty()) songs_[(size_t)st] = beatSongs;  // stripped copy: fallback
  }
  realTracks_ = real, placeholders_ = ph;
  probed_ = true;
}

bool Radio::hasOwnMusic(int st) const {
  if (!probed_ || st < 1 || st > kStations) return false;
  int pak = pakForStation(st);
  for (int k : songs_[(size_t)st])
    if (tracks_[(size_t)k].pak == pak) return true;
  return false;
}

void Radio::tune(int st) {
  if (st < 0 || st > kStations) st = 0;
  station_ = st;
  sinceSong_ = 0;
  lastSong_ = -1;
  needStart_ = st != 0;
  if (ms_) ms_->flush();
  if (st == 0 || !probed_) return;
  needStart_ = false;
  const auto& songs = songs_[(size_t)st];
  if (songs.empty()) return;
  int k = songs[rand() % songs.size()];
  lastSong_ = k;
  // Join the station mid-song, as if it had been playing all along.
  ms_->enqueue(tracks_[(size_t)k], 0.1f + 0.6f * (rand() % 1000) / 1000.f);
}

void Radio::update() {
  if (!ms_ || station_ == 0 || !probed_) return;
  if (needStart_) {  // tuned before the track lengths were known
    tune(station_);
    return;
  }
  if (ms_->pending() >= 2) return;
  const auto& songs = songs_[(size_t)station_];
  const auto& shorts = shorts_[(size_t)station_];
  if (songs.empty()) return;
  if (!shorts.empty() && sinceSong_ == 0 && rand() % 100 < 60) {
    ms_->enqueue(tracks_[(size_t)shorts[rand() % shorts.size()]]);
    sinceSong_ = 1;
    return;
  }
  int k = songs[rand() % songs.size()];
  if (songs.size() > 1)
    while (k == lastSong_) k = songs[rand() % songs.size()];
  lastSong_ = k;
  sinceSong_ = 0;
  ms_->enqueue(tracks_[(size_t)k]);
}

}  // namespace sa
