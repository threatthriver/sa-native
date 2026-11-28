#include "anim.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sa {

template <typename T>
static T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

static std::string cstr(const uint8_t* p, size_t n) {
  size_t l = 0;
  while (l < n && p[l]) l++;
  return std::string((const char*)p, l);
}

// ---------------------------------------------------------------- IFP

bool IfpLibrary::load(const std::string& path) {
  std::string data;
  if (!readFile(path, data) || data.size() < 0x24 || std::memcmp(data.data(), "ANP3", 4) != 0) return false;
  const uint8_t* d = (const uint8_t*)data.data();
  size_t size = data.size();
  uint32_t n = rd<uint32_t>(d + 0x20);
  size_t p = 0x24;
  for (uint32_t a = 0; a < n; a++) {
    if (p + 36 > size) return false;
    IfpAnim an;
    an.name = lower(cstr(d + p, 24));
    uint32_t nb = rd<uint32_t>(d + p + 24);
    p += 36;
    for (uint32_t b = 0; b < nb; b++) {
      if (p + 36 > size) return false;
      uint32_t type = rd<uint32_t>(d + p + 24), nf = rd<uint32_t>(d + p + 28), id = rd<uint32_t>(d + p + 32);
      p += 36;
      size_t fs = type == 4 ? 16 : type == 3 ? 10 : 0;
      if (!fs || p + (size_t)nf * fs > size) return false;
      IfpTrack tr;
      tr.boneId = (int)id;
      tr.hasT = type == 4;
      for (uint32_t f = 0; f < nf; f++, p += fs) {
        const uint8_t* k = d + p;
        for (int c = 0; c < 4; c++) tr.q.push_back(rd<int16_t>(k + c * 2) / 4096.0f);
        float t = rd<uint16_t>(k + 8) / 60.0f;
        tr.time.push_back(t);
        an.duration = std::max(an.duration, t);
        if (tr.hasT)
          for (int c = 0; c < 3; c++) tr.t.push_back(rd<int16_t>(k + 10 + c * 2) / 1024.0f);
      }
      an.tracks.push_back(std::move(tr));
    }
    anims_[an.name] = std::move(an);
  }
  return true;
}

const IfpAnim* IfpLibrary::find(const std::string& name) const {
  auto it = anims_.find(lower(name));
  return it == anims_.end() ? nullptr : &it->second;
}

// Ground speed (m/s) the clip's own root-bone motion implies, from its horizontal
// displacement over the full cycle. Lets playback speed and target move speed share
// one number per animation instead of separately tuned constants, so feet track the
// ground exactly at that one speed (and only approximately away from it).
float naturalSpeed(const IfpAnim* a) {
  if (!a || a->duration <= 0) return 0;
  for (const IfpTrack& tr : a->tracks) {
    if (tr.boneId != 0 || !tr.hasT || tr.t.size() < 6) continue;
    size_t last = tr.t.size() / 3 - 1;
    float dx = tr.t[last * 3 + 0] - tr.t[0];
    float dy = tr.t[last * 3 + 1] - tr.t[1];
    float dist = std::sqrt(dx * dx + dy * dy);
    return dist / a->duration;
  }
  return 0;
}

// ---------------------------------------------------------------- math

static void mm4(const float* a, const float* b, float* o) {
  float r[16];
  for (int c = 0; c < 4; c++)
    for (int rr = 0; rr < 4; rr++) {
      float s = 0;
      for (int k = 0; k < 4; k++) s += a[k * 4 + rr] * b[c * 4 + k];
      r[c * 4 + rr] = s;
    }
  std::memcpy(o, r, sizeof r);
}

// Column-major 3x3 part from a unit quaternion (x y z w), standard column-vector convention.
static void quatToMat(const float* q, float* m) {
  float x = q[0], y = q[1], z = q[2], w = q[3];
  float l = std::sqrt(x * x + y * y + z * z + w * w);
  if (l < 1e-8f) x = y = z = 0, w = 1, l = 1;
  x /= l, y /= l, z /= l, w /= l;
  m[0] = 1 - 2 * (y * y + z * z), m[1] = 2 * (x * y + z * w), m[2] = 2 * (x * z - y * w);
  m[4] = 2 * (x * y - z * w), m[5] = 1 - 2 * (x * x + z * z), m[6] = 2 * (y * z + x * w);
  m[8] = 2 * (x * z + y * w), m[9] = 2 * (y * z - x * w), m[10] = 1 - 2 * (x * x + y * y);
}

static void matToQuat(const float* m, float* q) {
  // m is column-major: element (row r, col c) = m[c*4 + r]
  float r00 = m[0], r11 = m[5], r22 = m[10];
  float tr = r00 + r11 + r22;
  if (tr > 0) {
    float s = std::sqrt(tr + 1.0f) * 2;
    q[3] = 0.25f * s;
    q[0] = (m[6] - m[9]) / s;
    q[1] = (m[8] - m[2]) / s;
    q[2] = (m[1] - m[4]) / s;
  } else if (r00 > r11 && r00 > r22) {
    float s = std::sqrt(1.0f + r00 - r11 - r22) * 2;
    q[3] = (m[6] - m[9]) / s;
    q[0] = 0.25f * s;
    q[1] = (m[4] + m[1]) / s;
    q[2] = (m[8] + m[2]) / s;
  } else if (r11 > r22) {
    float s = std::sqrt(1.0f + r11 - r00 - r22) * 2;
    q[3] = (m[8] - m[2]) / s;
    q[0] = (m[4] + m[1]) / s;
    q[1] = 0.25f * s;
    q[2] = (m[9] + m[6]) / s;
  } else {
    float s = std::sqrt(1.0f + r22 - r00 - r11) * 2;
    q[3] = (m[1] - m[4]) / s;
    q[0] = (m[8] + m[2]) / s;
    q[1] = (m[9] + m[6]) / s;
    q[2] = 0.25f * s;
  }
}

static void nlerp(const float* a, const float* b, float t, float* o) {
  float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  float sgn = d < 0 ? -1.f : 1.f;
  float l = 0;
  for (int i = 0; i < 4; i++) {
    o[i] = a[i] * (1 - t) + b[i] * sgn * t;
    l += o[i] * o[i];
  }
  l = std::sqrt(l);
  if (l > 1e-8f)
    for (int i = 0; i < 4; i++) o[i] /= l;
}

// ---------------------------------------------------------------- Animator

void Animator::init(const SkinData& skin) {
  skin_ = &skin;
  bind_.assign(skin.bones.size(), BonePose{});
  for (size_t i = 0; i < skin.bones.size(); i++) {
    const float* m = skin.bones[i].local;
    matToQuat(m, bind_[i].q);
    bind_[i].t[0] = m[12], bind_[i].t[1] = m[13], bind_[i].t[2] = m[14];
  }
  prev_ = bind_;
  cur_ = nullptr;
}

const std::vector<int>& Animator::mapping(const IfpAnim* a) {
  auto it = trackBone_.find(a);
  if (it != trackBone_.end()) return it->second;
  std::vector<int> map(a->tracks.size(), -1);
  for (size_t t = 0; t < a->tracks.size(); t++)
    for (size_t b = 0; b < skin_->bones.size(); b++)
      if (skin_->bones[b].nodeId == a->tracks[t].boneId) {
        map[t] = (int)b;
        break;
      }
  return trackBone_[a] = std::move(map);
}

void Animator::sample(const IfpAnim* a, float t, std::vector<BonePose>& out) {
  out = bind_;
  if (!a) return;
  const auto& map = mapping(a);
  for (size_t ti = 0; ti < a->tracks.size(); ti++) {
    int b = map[ti];
    if (b < 0) continue;
    const IfpTrack& tr = a->tracks[ti];
    size_t n = tr.time.size();
    if (!n) continue;
    size_t k = 0;
    while (k + 1 < n && tr.time[k + 1] <= t) k++;
    size_t k2 = std::min(k + 1, n - 1);
    float span = tr.time[k2] - tr.time[k];
    float f = span > 1e-6f ? std::clamp((t - tr.time[k]) / span, 0.f, 1.f) : 0.f;
    float qa[4], qb[4];
    for (int c = 0; c < 4; c++) qa[c] = tr.q[k * 4 + c], qb[c] = tr.q[k2 * 4 + c];
    if (conjugate)
      for (int c = 0; c < 3; c++) qa[c] = -qa[c], qb[c] = -qb[c];
    nlerp(qa, qb, f, out[b].q);
    // The root bone (id 0) carries forward motion; the game moves the character itself, so skip it.
    if (tr.hasT && skin_->bones[b].nodeId != 0)
      for (int c = 0; c < 3; c++) out[b].t[c] = tr.t[k * 3 + c] * (1 - f) + tr.t[k2 * 3 + c] * f;
  }
}

void Animator::blended(std::vector<BonePose>& out) {
  sample(cur_, time_, out);
  if (fadeT_ < fade_ && prev_.size() == out.size()) {
    float f = std::clamp(fadeT_ / fade_, 0.f, 1.f);
    for (size_t i = 0; i < out.size(); i++) {
      float q[4];
      nlerp(prev_[i].q, out[i].q, f, q);
      std::memcpy(out[i].q, q, sizeof q);
      for (int c = 0; c < 3; c++) out[i].t[c] = prev_[i].t[c] * (1 - f) + out[i].t[c] * f;
    }
  }
}

void Animator::play(const IfpAnim* a, float fadeSeconds, bool loop) {
  if (a == cur_) {
    loop_ = loop;
    return;
  }
  if (skin_) blended(prev_);
  cur_ = a;
  time_ = 0;
  loop_ = loop;
  finished_ = false;
  fade_ = std::max(0.001f, fadeSeconds);
  fadeT_ = 0;
}

void Animator::advance(float dt) {
  fadeT_ += dt;
  if (!cur_) return;
  time_ += dt * speed_;
  if (cur_->duration <= 0) return;
  if (loop_) time_ = std::fmod(time_, cur_->duration);
  else if (time_ >= cur_->duration) time_ = cur_->duration, finished_ = true;
}

void Animator::toLocals(const std::vector<BonePose>& p, std::vector<float>& locals) const {
  locals.assign(p.size() * 16, 0.f);
  for (size_t i = 0; i < p.size(); i++) {
    float* m = &locals[i * 16];
    quatToMat(p[i].q, m);
    m[15] = 1;
    m[12] = p[i].t[0], m[13] = p[i].t[1], m[14] = p[i].t[2];
  }
}

void Animator::currentLocals(std::vector<float>& out) {
  std::vector<BonePose> p;
  blended(p);
  toLocals(p, out);
}

void Animator::skinMatrices(std::vector<float>& out) {
  std::vector<BonePose> p;
  blended(p);
  std::vector<float> locals, world(p.size() * 16);
  toLocals(p, locals);
  out.assign(p.size() * 16, 0.f);
  // Bones are stored parent-first in HAnim order, but do not rely on it: resolve recursively.
  std::vector<char> done(p.size(), 0);
  std::vector<int> stack;
  for (size_t i = 0; i < p.size(); i++) {
    stack.clear();
    int b = (int)i;
    while (b >= 0 && !done[b] && stack.size() < 128) {
      stack.push_back(b);
      b = skin_->bones[b].parent;
    }
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
      int k = *it;
      int par = skin_->bones[k].parent;
      const float* parent = par >= 0 ? &world[par * 16] : skin_->base;
      mm4(parent, &locals[k * 16], &world[k * 16]);
      done[k] = 1;
    }
  }
  for (size_t i = 0; i < p.size(); i++) mm4(&world[i * 16], skin_->bones[i].invBind, &out[i * 16]);
}

void skinVertices(const ModelData& md, const SkinData& sk, const std::vector<float>& mats,
                  std::vector<Vertex>& out) {
  out = md.verts;
  size_t nb = sk.bones.size();
  for (size_t v = 0; v < md.verts.size(); v++) {
    const Vertex& src = md.verts[v];
    float pos[3] = {0, 0, 0}, nrm[3] = {0, 0, 0}, wsum = 0;
    for (int k = 0; k < 4; k++) {
      float w = sk.wgt[v * 4 + k];
      if (w <= 0) continue;
      size_t b = sk.idx[v * 4 + k];
      if (b >= nb) continue;
      const float* m = &mats[b * 16];
      wsum += w;
      for (int r = 0; r < 3; r++) {
        pos[r] += w * (m[r] * src.px + m[4 + r] * src.py + m[8 + r] * src.pz + m[12 + r]);
        nrm[r] += w * (m[r] * src.nx + m[4 + r] * src.ny + m[8 + r] * src.nz);
      }
    }
    if (wsum < 1e-4f) continue;  // unskinned vertex stays in bind position
    Vertex& o = out[v];
    o.px = pos[0], o.py = pos[1], o.pz = pos[2];
    float l = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
    if (l > 1e-8f) o.nx = nrm[0] / l, o.ny = nrm[1] / l, o.nz = nrm[2] / l;
  }
}

}  // namespace sa
