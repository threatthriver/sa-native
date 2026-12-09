#include "formats.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace sa {

// ---------------------------------------------------------------- helpers

std::string lower(std::string s) {
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) a++;
  while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
  return s.substr(a, b - a);
}

std::vector<std::string> splitFields(const std::string& line) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : line) {
    if (c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!cur.empty()) out.push_back(cur), cur.clear();
    } else {
      cur += c;
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

static bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

std::string resolvePath(const std::string& root, const std::string& relIn) {
  std::string rel = relIn;
  std::replace(rel.begin(), rel.end(), '\\', '/');
  std::string direct = root + "/" + rel;
  if (exists(direct)) return direct;
  // Case-insensitive walk for case-sensitive volumes.
  std::string cur = root;
  std::stringstream ss(rel);
  std::string part;
  while (std::getline(ss, part, '/')) {
    if (part.empty()) continue;
    DIR* d = opendir(cur.c_str());
    if (!d) return "";
    std::string found;
    std::string want = lower(part);
    while (dirent* e = readdir(d)) {
      if (lower(e->d_name) == want) {
        found = e->d_name;
        break;
      }
    }
    closedir(d);
    if (found.empty()) return "";
    cur += "/" + found;
  }
  return cur;
}

bool readFile(const std::string& path, std::string& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? (size_t)n : 0);
  size_t got = n > 0 ? std::fread(&out[0], 1, (size_t)n, f) : 0;
  std::fclose(f);
  return got == out.size();
}

template <typename T>
static T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

// ---------------------------------------------------------------- IMG

ImgArchive::~ImgArchive() {
  if (base_) munmap((void*)base_, mapSize_);
}

bool ImgArchive::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 8) {
    ::close(fd);
    return false;
  }
  mapSize_ = (size_t)st.st_size;
  void* m = mmap(nullptr, mapSize_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (m == MAP_FAILED) return false;
  base_ = (const uint8_t*)m;
  if (std::memcmp(base_, "VER2", 4) != 0) {
    std::fprintf(stderr, "IMG %s: not a VER2 archive\n", path.c_str());
    return false;
  }
  uint32_t n = rd<uint32_t>(base_ + 4);
  if (8 + (size_t)n * 32 > mapSize_) return false;
  for (uint32_t i = 0; i < n; i++) {
    const uint8_t* e = base_ + 8 + i * 32;
    uint32_t off = rd<uint32_t>(e);
    uint16_t ss = rd<uint16_t>(e + 4), sa = rd<uint16_t>(e + 6);
    char name[25] = {0};
    std::memcpy(name, e + 8, 24);
    Entry en{off * 2048u, (uint32_t)(ss ? ss : sa) * 2048u};
    if ((size_t)en.offset + en.size > mapSize_) continue;
    std::string key = lower(name);
    entries_[key] = en;
    names_.push_back(key);
  }
  return true;
}

bool ImgArchive::find(const std::string& lowerName, Span& out) const {
  auto it = entries_.find(lowerName);
  if (it == entries_.end()) return false;
  out.data = base_ + it->second.offset;
  out.size = it->second.size;
  return true;
}

bool ImgSet::add(const std::string& path) {
  auto* a = new ImgArchive();
  if (!a->open(path)) {
    delete a;
    return false;
  }
  archives_.push_back(a);
  return true;
}

std::vector<std::string> ImgSet::allNames() const {
  std::vector<std::string> out;
  for (auto* a : archives_) out.insert(out.end(), a->names().begin(), a->names().end());
  return out;
}

bool ImgSet::find(const std::string& lowerName, Span& out) const {
  for (auto* a : archives_)
    if (a->find(lowerName, out)) return true;
  return false;
}

// ---------------------------------------------------------------- RenderWare chunks

namespace rw {
enum : uint32_t {
  STRUCT = 0x01,
  STRING = 0x02,
  EXTENSION = 0x03,
  TEXTURE = 0x06,
  MATERIAL = 0x07,
  MATLIST = 0x08,
  FRAMELIST = 0x0E,
  GEOMETRY = 0x0F,
  CLUMP = 0x10,
  ATOMIC = 0x14,
  TEXNATIVE = 0x15,
  TEXDICT = 0x16,
  GEOMLIST = 0x1A,
  BINMESH = 0x50E,
  FRAMENAME = 0x253F2FE,
};
}

struct Chunk {
  uint32_t type = 0, size = 0, version = 0;
  const uint8_t* body = nullptr;  // start of payload
};

static uint32_t decodeVersion(uint32_t lib) {
  if (lib & 0xFFFF0000u) return (((lib >> 14) & 0x3FF00u) + 0x30000u) | ((lib >> 16) & 0x3Fu);
  return lib << 8;
}

// Iterates the child chunks contained in [p, end).
struct ChunkIter {
  const uint8_t* p;
  const uint8_t* end;
  bool next(Chunk& c) {
    if (end - p < 12) return false;
    c.type = rd<uint32_t>(p);
    c.size = rd<uint32_t>(p + 4);
    c.version = decodeVersion(rd<uint32_t>(p + 8));
    c.body = p + 12;
    if ((size_t)(end - c.body) < c.size) return false;
    p = c.body + c.size;
    return true;
  }
};

static bool findChild(const Chunk& parent, uint32_t type, Chunk& out) {
  ChunkIter it{parent.body, parent.body + parent.size};
  Chunk c;
  while (it.next(c))
    if (c.type == type) {
      out = c;
      return true;
    }
  return false;
}

// ---------------------------------------------------------------- DFF

struct RawMaterial {
  std::string texture;
  uint8_t color[4] = {255, 255, 255, 255};
};

struct RawGeometry {
  bool ok = false;
  int numBones = 0;
  std::vector<uint8_t> bi;  // 4 per vertex
  std::vector<float> bw, inv;  // 4 per vertex; numBones * 16
  bool prelit = false, hasNormals = false;
  std::vector<Vertex> verts;
  std::vector<std::vector<uint32_t>> perMat;  // triangle-list indices per material
  std::vector<RawMaterial> mats;
};

static void parseMaterial(const Chunk& m, RawMaterial& out) {
  Chunk st;
  if (!findChild(m, rw::STRUCT, st) || st.size < 16) return;
  std::memcpy(out.color, st.body + 4, 4);
  int32_t textured = rd<int32_t>(st.body + 12);
  if (!textured) return;
  Chunk tex;
  if (!findChild(m, rw::TEXTURE, tex)) return;
  ChunkIter it{tex.body, tex.body + tex.size};
  Chunk c;
  while (it.next(c))
    if (c.type == rw::STRING) {
      out.texture = lower(std::string((const char*)c.body, strnlen((const char*)c.body, c.size)));
      return;
    }
}

static void addStrip(const std::vector<uint32_t>& strip, std::vector<uint32_t>& out) {
  for (size_t i = 2; i < strip.size(); i++) {
    uint32_t a = strip[i - 2], b = strip[i - 1], c = strip[i];
    if (a == b || b == c || a == c) continue;
    if (i & 1) std::swap(a, b);
    out.push_back(a), out.push_back(b), out.push_back(c);
  }
}

static void parseGeometry(const Chunk& g, RawGeometry& out) {
  Chunk st;
  if (!findChild(g, rw::STRUCT, st) || st.size < 16) return;
  const uint8_t* p = st.body;
  const uint8_t* end = st.body + st.size;
  uint32_t flags = rd<uint32_t>(p);
  int32_t numTris = rd<int32_t>(p + 4), numVerts = rd<int32_t>(p + 8), numMorph = rd<int32_t>(p + 12);
  p += 16;
  if (st.version < 0x34000) p += 12;
  if (flags & 0x01000000u) return;  // platform-native geometry is not used on PC
  if (numVerts <= 0 || numVerts > 65536 || numTris < 0) return;
  auto need = [&](size_t n) { return (size_t)(end - p) >= n; };

  out.verts.assign((size_t)numVerts, Vertex{0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255});
  out.prelit = (flags & 0x08) != 0;
  if (out.prelit) {
    if (!need((size_t)numVerts * 4)) return;
    for (int i = 0; i < numVerts; i++, p += 4) {
      Vertex& v = out.verts[i];
      v.r = p[0], v.g = p[1], v.b = p[2], v.a = p[3];
    }
  }
  uint32_t texSets = (flags >> 16) & 0xFF;
  if (texSets == 0) texSets = (flags & 0x80) ? 2 : ((flags & 0x04) ? 1 : 0);
  for (uint32_t s = 0; s < texSets; s++) {
    if (!need((size_t)numVerts * 8)) return;
    if (s == 0)
      for (int i = 0; i < numVerts; i++) {
        out.verts[i].u = rd<float>(p + i * 8);
        out.verts[i].v = rd<float>(p + i * 8 + 4);
      }
    p += (size_t)numVerts * 8;
  }
  struct Tri {
    uint32_t a, b, c, mat;
  };
  std::vector<Tri> tris;
  if (!need((size_t)numTris * 8)) return;
  for (int i = 0; i < numTris; i++, p += 8) {
    uint16_t w0 = rd<uint16_t>(p), w1 = rd<uint16_t>(p + 2), w2 = rd<uint16_t>(p + 4), w3 = rd<uint16_t>(p + 6);
    tris.push_back({w1, w0, w3, w2});
  }
  if (numMorph < 1 || !need(24)) return;
  p += 16;  // bounding sphere
  int32_t hasVerts = rd<int32_t>(p), hasNormals = rd<int32_t>(p + 4);
  p += 8;
  if (!hasVerts || !need((size_t)numVerts * 12)) return;
  for (int i = 0; i < numVerts; i++, p += 12) {
    out.verts[i].px = rd<float>(p);
    out.verts[i].py = rd<float>(p + 4);
    out.verts[i].pz = rd<float>(p + 8);
  }
  if (hasNormals && need((size_t)numVerts * 12)) {
    out.hasNormals = true;
    for (int i = 0; i < numVerts; i++, p += 12) {
      out.verts[i].nx = rd<float>(p);
      out.verts[i].ny = rd<float>(p + 4);
      out.verts[i].nz = rd<float>(p + 8);
    }
  }

  // Materials.
  Chunk ml;
  if (findChild(g, rw::MATLIST, ml)) {
    Chunk mst;
    if (findChild(ml, rw::STRUCT, mst) && mst.size >= 4) {
      int32_t n = rd<int32_t>(mst.body);
      std::vector<int32_t> refs;
      for (int32_t i = 0; i < n && (size_t)(4 + i * 4 + 4) <= mst.size; i++)
        refs.push_back(rd<int32_t>(mst.body + 4 + i * 4));
      std::vector<RawMaterial> uniq;
      ChunkIter it{ml.body, ml.body + ml.size};
      Chunk c;
      while (it.next(c))
        if (c.type == rw::MATERIAL) {
          RawMaterial m;
          parseMaterial(c, m);
          uniq.push_back(m);
        }
      size_t u = 0;
      for (int32_t r : refs) {
        if (r < 0) out.mats.push_back(u < uniq.size() ? uniq[u++] : RawMaterial{});
        else out.mats.push_back(r < (int32_t)out.mats.size() ? out.mats[r] : RawMaterial{});
      }
    }
  }
  if (out.mats.empty()) out.mats.push_back(RawMaterial{});
  out.perMat.assign(out.mats.size(), {});

  if (!tris.empty()) {
    for (auto& t : tris) {
      if (t.a >= (uint32_t)numVerts || t.b >= (uint32_t)numVerts || t.c >= (uint32_t)numVerts) continue;
      uint32_t m = t.mat < out.mats.size() ? t.mat : 0;
      out.perMat[m].push_back(t.a), out.perMat[m].push_back(t.b), out.perMat[m].push_back(t.c);
    }
  } else {
    // Fall back to the Bin Mesh PLG in the geometry extension.
    Chunk ext, bm;
    if (findChild(g, rw::EXTENSION, ext) && findChild(ext, rw::BINMESH, bm) && bm.size >= 12) {
      const uint8_t* q = bm.body;
      const uint8_t* qe = bm.body + bm.size;
      uint32_t strip = rd<uint32_t>(q), meshes = rd<uint32_t>(q + 4);
      q += 12;
      for (uint32_t m = 0; m < meshes && qe - q >= 8; m++) {
        uint32_t ni = rd<uint32_t>(q), mat = rd<uint32_t>(q + 4);
        q += 8;
        if ((size_t)(qe - q) < (size_t)ni * 4) break;
        std::vector<uint32_t> idx(ni);
        for (uint32_t i = 0; i < ni; i++) idx[i] = rd<uint32_t>(q + i * 4);
        q += (size_t)ni * 4;
        if (mat >= out.mats.size()) mat = 0;
        if (strip & 1) addStrip(idx, out.perMat[mat]);
        else out.perMat[mat].insert(out.perMat[mat].end(), idx.begin(), idx.end());
      }
    }
  }

  if (!out.hasNormals) {
    // Smooth normals from faces so unlit (non-prelit) geometry still gets shading.
    for (auto& list : out.perMat)
      for (size_t i = 0; i + 2 < list.size(); i += 3) {
        Vertex &A = out.verts[list[i]], &B = out.verts[list[i + 1]], &C = out.verts[list[i + 2]];
        float ux = B.px - A.px, uy = B.py - A.py, uz = B.pz - A.pz;
        float vx = C.px - A.px, vy = C.py - A.py, vz = C.pz - A.pz;
        float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        for (Vertex* v : {&A, &B, &C}) v->nx += nx, v->ny += ny, v->nz += nz;
      }
    for (auto& v : out.verts) {
      float l = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
      if (l > 1e-8f) v.nx /= l, v.ny /= l, v.nz /= l;
      else v.nz = 1;
    }
  }
  // Skin plugin: bone indices, weights, inverse bind matrices.
  Chunk gext, sk;
  if (findChild(g, rw::EXTENSION, gext) && findChild(gext, 0x116, sk) && sk.size >= 4) {
    const uint8_t* q = sk.body;
    int nb = q[0], nu = q[1];
    q += 4 + nu;
    size_t n = (size_t)numVerts;
    size_t need = n * 4 + n * 16 + (size_t)nb * 64;
    if (nb > 0 && (size_t)((sk.body + sk.size) - q) >= need) {
      out.numBones = nb;
      out.bi.assign(q, q + n * 4);
      q += n * 4;
      out.bw.resize(n * 4);
      std::memcpy(out.bw.data(), q, n * 16);
      q += n * 16;
      out.inv.resize((size_t)nb * 16);
      std::memcpy(out.inv.data(), q, (size_t)nb * 64);
      for (size_t i = 0; i < n; i++) {
        float sum = out.bw[i * 4] + out.bw[i * 4 + 1] + out.bw[i * 4 + 2] + out.bw[i * 4 + 3];
        if (sum > 1e-6f)
          for (int k = 0; k < 4; k++) out.bw[i * 4 + k] /= sum;
      }
    }
  }
  out.ok = true;
}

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

static bool hiddenFrameName(const std::string& n) {
  auto ends = [&](const char* s) {
    size_t l = std::strlen(s);
    return n.size() >= l && n.compare(n.size() - l, l, s) == 0;
  };
  return ends("_dam") || ends("_vlo") || ends("_l1") || ends("_l2");
}

bool parseDff(Span s, ModelData& out, bool applyFrames, SkinData* skin, const VehicleOpts* veh) {
  if (veh) applyFrames = true;
  ChunkIter top{s.data, s.data + s.size};
  Chunk clump;
  bool found = false;
  while (top.next(clump))
    if (clump.type == rw::CLUMP) {
      found = true;
      break;
    }
  if (!found) return false;

  std::vector<std::string> frameNames;
  struct Frame {
    float m[12];  // right, up, at, pos
    int parent;
  };
  std::vector<Frame> frames;
  std::vector<int> hanimId, rootNodes;
  std::vector<RawGeometry> geoms;
  std::vector<int> atomicGeoms, atomicFrames;
  int wheelGeom = -1, wheelFrame = -1;
  ChunkIter it{clump.body, clump.body + clump.size};
  Chunk c;
  while (it.next(c)) {
    if (c.type == rw::FRAMELIST) {
      Chunk st;
      if (!findChild(c, rw::STRUCT, st) || st.size < 4) continue;
      int32_t n = rd<int32_t>(st.body);
      frameNames.assign(n > 0 ? (size_t)n : 0, "");
      hanimId.assign(n > 0 ? (size_t)n : 0, -1);
      for (int32_t f = 0; f < n && (size_t)(4 + (f + 1) * 56) <= st.size; f++) {
        Frame fr;
        for (int k = 0; k < 12; k++) fr.m[k] = rd<float>(st.body + 4 + f * 56 + k * 4);
        fr.parent = rd<int32_t>(st.body + 4 + f * 56 + 48);
        frames.push_back(fr);
      }
      ChunkIter fi{c.body, c.body + c.size};
      Chunk e;
      int idx = 0;
      while (fi.next(e)) {
        if (e.type != rw::EXTENSION) continue;
        Chunk nm;
        if (idx < (int)frameNames.size() && findChild(e, rw::FRAMENAME, nm))
          frameNames[idx] = lower(std::string((const char*)nm.body, nm.size));
        Chunk ha;
        if (idx < (int)hanimId.size() && findChild(e, 0x11E, ha) && ha.size >= 12) {
          hanimId[idx] = rd<int32_t>(ha.body + 4);
          int32_t nn = rd<int32_t>(ha.body + 8);
          if (nn > 0 && rootNodes.empty() && ha.size >= 20 + (size_t)nn * 12)
            for (int32_t k = 0; k < nn; k++) rootNodes.push_back(rd<int32_t>(ha.body + 20 + k * 12));
        }
        idx++;
      }
    } else if (c.type == rw::GEOMLIST) {
      ChunkIter gi{c.body, c.body + c.size};
      Chunk g;
      while (gi.next(g))
        if (g.type == rw::GEOMETRY) {
          geoms.emplace_back();
          parseGeometry(g, geoms.back());
        }
    } else if (c.type == rw::ATOMIC) {
      Chunk st;
      if (!findChild(c, rw::STRUCT, st) || st.size < 8) continue;
      int32_t frame = rd<int32_t>(st.body), geom = rd<int32_t>(st.body + 4);
      std::string fname = frame >= 0 && frame < (int)frameNames.size() ? frameNames[frame] : "";
      if (std::getenv("DFF_DEBUG")) {
        std::string chain;
        for (int f = frame, g = 0; f >= 0 && f < (int)frames.size() && g < 16; f = frames[f].parent, g++) chain += frameNames[f] + " < ";
        std::fprintf(stderr, "atomic geom %d frame %s\n", geom, chain.c_str());
      }
      bool isWheel = veh && wheelGeom < 0 && fname.rfind("wheel", 0) == 0 && frame >= 0 && frame < (int)frames.size() &&
                     frames[frame].parent >= 0 && frames[frame].parent < (int)frameNames.size() &&
                     frameNames[frames[frame].parent].rfind("wheel_", 0) == 0;
      if (isWheel) wheelGeom = geom, wheelFrame = frame;
      else if (!hiddenFrameName(fname)) atomicGeoms.push_back(geom), atomicFrames.push_back(frame);
    }
  }
  if (atomicGeoms.empty() && !geoms.empty()) atomicGeoms.push_back(0), atomicFrames.push_back(-1);
  // Applies frame f (and its parents) to a point or direction.
  auto xform = [&](int f, float v[3], bool point) {
    for (int guard = 0; f >= 0 && f < (int)frames.size() && guard < 64; guard++) {
      const float* m = frames[f].m;
      float r[3];
      for (int k = 0; k < 3; k++) r[k] = v[0] * m[k] + v[1] * m[3 + k] + v[2] * m[6 + k] + (point ? m[9 + k] : 0);
      v[0] = r[0], v[1] = r[1], v[2] = r[2];
      f = frames[f].parent;
    }
  };

  float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
  const std::vector<float>* invSrc = nullptr;
  for (size_t ai = 0; ai < atomicGeoms.size(); ai++) {
    int gi = atomicGeoms[ai];
    if (gi < 0 || gi >= (int)geoms.size() || !geoms[gi].ok) continue;
    RawGeometry& g = geoms[gi];
    if (applyFrames)
      for (auto& v : g.verts) {
        float p[3] = {v.px, v.py, v.pz}, n[3] = {v.nx, v.ny, v.nz};
        xform(atomicFrames[ai], p, true);
        xform(atomicFrames[ai], n, false);
        v.px = p[0], v.py = p[1], v.pz = p[2], v.nx = n[0], v.ny = n[1], v.nz = n[2];
      }
    uint32_t base = (uint32_t)out.verts.size();
    out.prelit = out.prelit || g.prelit;
    for (auto& v : g.verts) {
      out.verts.push_back(v);
      mn[0] = std::min(mn[0], v.px), mn[1] = std::min(mn[1], v.py), mn[2] = std::min(mn[2], v.pz);
      mx[0] = std::max(mx[0], v.px), mx[1] = std::max(mx[1], v.py), mx[2] = std::max(mx[2], v.pz);
    }
    if (skin) {
      size_t n = g.verts.size();
      if (g.numBones > 0 && g.bi.size() == n * 4) {
        skin->idx.insert(skin->idx.end(), g.bi.begin(), g.bi.end());
        skin->wgt.insert(skin->wgt.end(), g.bw.begin(), g.bw.end());
        if (!invSrc) invSrc = &g.inv;
      } else {
        skin->idx.insert(skin->idx.end(), n * 4, 0);
        skin->wgt.insert(skin->wgt.end(), n * 4, 0.f);
      }
    }
    for (size_t m = 0; m < g.mats.size(); m++) {
      if (g.perMat[m].empty()) continue;
      SubMesh sm;
      sm.firstIndex = (uint32_t)out.indices.size();
      sm.indexCount = (uint32_t)g.perMat[m].size();
      sm.texture = g.mats[m].texture;
      std::memcpy(sm.color, g.mats[m].color, 4);
      for (uint32_t i : g.perMat[m]) out.indices.push_back(base + i);
      out.subs.push_back(sm);
    }
  }
  // Vehicles store one wheel (under wheel_rf_dummy); place a copy at every wheel dummy, scaled to the
  // diameter from vehicles.ide. Left-side wheels are turned 180 degrees so the hub faces outwards.
  // Each copy keeps its vertices relative to the dummy (rotation applied, translation in WheelPart::pivot)
  // so the renderer can steer, spin and lift it; the bounds use the rest position.
  if (veh && wheelGeom >= 0 && wheelGeom < (int)geoms.size() && geoms[wheelGeom].ok) {
    const RawGeometry& g = geoms[wheelGeom];
    float zmin = 1e30f, zmax = -1e30f;
    for (auto& v : g.verts) zmin = std::min(zmin, v.pz), zmax = std::max(zmax, v.pz);
    float dia = std::max(zmax - zmin, 1e-3f);
    for (size_t f = 0; f < frameNames.size() && f < frames.size(); f++) {
      const std::string& n = frameNames[f];
      if (n.size() != 14 || n.compare(0, 6, "wheel_") != 0 || n.compare(8, 6, "_dummy") != 0) continue;
      bool left = n[6] == 'l', front = n[7] == 'f';
      float sc = (front ? veh->wheelScaleF : veh->wheelScaleR) / dia;
      if (!(sc > 0)) sc = 1;
      WheelPart wp;
      wp.slot = (uint8_t)((front ? 0 : 2) + (left ? 0 : 1));
      wp.front = front, wp.left = left;
      xform((int)f, wp.pivot, true);
      wp.radius = 0.5f * dia * sc;
      wp.firstSub = (uint32_t)out.subs.size();
      wp.firstVert = (uint32_t)out.verts.size();
      if (std::getenv("DFF_DEBUG")) {
        float ax[3] = {1, 0, 0}, up[3] = {0, 0, 1};
        xform((int)f, ax, false), xform((int)f, up, false);
        std::fprintf(stderr, "wheel %s slot %d pivot %.3f %.3f %.3f radius %.3f axle %.3f %.3f %.3f up %.3f %.3f %.3f\n", n.c_str(),
                     wp.slot, wp.pivot[0], wp.pivot[1], wp.pivot[2], wp.radius, ax[0], ax[1], ax[2], up[0], up[1], up[2]);
      }
      uint32_t base = (uint32_t)out.verts.size();
      for (Vertex v : g.verts) {
        float p[3] = {v.px * sc, v.py * sc, v.pz * sc}, nn[3] = {v.nx, v.ny, v.nz};
        if (left) p[0] = -p[0], p[1] = -p[1], nn[0] = -nn[0], nn[1] = -nn[1];
        xform((int)f, p, false);  // rotation only: the pivot carries the translation
        xform((int)f, nn, false);
        v.px = p[0], v.py = p[1], v.pz = p[2], v.nx = nn[0], v.ny = nn[1], v.nz = nn[2];
        out.verts.push_back(v);
        float rx = v.px + wp.pivot[0], ry = v.py + wp.pivot[1], rz = v.pz + wp.pivot[2];
        mn[0] = std::min(mn[0], rx), mn[1] = std::min(mn[1], ry), mn[2] = std::min(mn[2], rz);
        mx[0] = std::max(mx[0], rx), mx[1] = std::max(mx[1], ry), mx[2] = std::max(mx[2], rz);
      }
      for (size_t m = 0; m < g.mats.size(); m++) {
        if (g.perMat[m].empty()) continue;
        SubMesh sm;
        sm.firstIndex = (uint32_t)out.indices.size();
        sm.indexCount = (uint32_t)g.perMat[m].size();
        sm.texture = g.mats[m].texture;
        std::memcpy(sm.color, g.mats[m].color, 4);
        for (uint32_t i : g.perMat[m]) out.indices.push_back(base + i);
        out.subs.push_back(sm);
      }
      wp.subCount = (uint32_t)out.subs.size() - wp.firstSub;
      wp.vertCount = (uint32_t)out.verts.size() - wp.firstVert;
      out.wheels.push_back(wp);
    }
  }
  (void)wheelFrame;
  if (skin && !rootNodes.empty() && invSrc) {
    auto frameMat = [&](int f, float* o) {
      std::memset(o, 0, 64);
      o[0] = o[5] = o[10] = o[15] = 1;
      if (f < 0) return;
      const float* m = frames[f].m;
      for (int c = 0; c < 3; c++)
        for (int r = 0; r < 3; r++) o[c * 4 + r] = m[c * 3 + r];
      o[12] = m[9], o[13] = m[10], o[14] = m[11];
    };
    size_t nb = rootNodes.size();
    std::vector<int> boneFrame(nb, -1), frameToBone(frames.size(), -1);
    for (size_t i = 0; i < nb; i++)
      for (size_t f = 0; f < hanimId.size() && f < frames.size(); f++)
        if (hanimId[f] == rootNodes[i]) {
          boneFrame[i] = (int)f;
          frameToBone[f] = (int)i;
          break;
        }
    for (size_t i = 0; i < nb; i++) {
      SkinData::Bone b;
      b.nodeId = rootNodes[i];
      frameMat(boneFrame[i], b.local);
      int p = boneFrame[i] >= 0 ? frames[boneFrame[i]].parent : -1;
      for (int guard = 0; p >= 0 && p < (int)frames.size() && frameToBone[p] < 0 && guard < 64; guard++)
        p = frames[p].parent;
      b.parent = (p >= 0 && p < (int)frames.size()) ? frameToBone[p] : -1;
      if ((i + 1) * 16 <= invSrc->size()) std::memcpy(b.invBind, invSrc->data() + i * 16, 64);
      else frameMat(-1, b.invBind);
      b.invBind[3] = b.invBind[7] = b.invBind[11] = 0, b.invBind[15] = 1;  // the file leaves the w column unset
      skin->bones.push_back(b);
    }
    frameMat(-1, skin->base);
    for (size_t i = 0; i < nb; i++)
      if (skin->bones[i].parent < 0 && boneFrame[i] >= 0) {
        std::vector<int> chain;
        int p = frames[boneFrame[i]].parent;
        for (int guard = 0; p >= 0 && p < (int)frames.size() && guard < 64; guard++) {
          chain.push_back(p);
          p = frames[p].parent;
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
          float m[16];
          frameMat(*it, m);
          mm4(skin->base, m, skin->base);
        }
        break;
      }
  }
  if (skin && !skin->bones.empty()) {
    // The root frame in ped DFFs does not match the skin's reference pose. The inverse-bind matrices are
    // authoritative, so rebuild root bones from them (all other bones already agree with their frames).
    for (auto& bn : skin->bones)
      if (bn.parent < 0) {
        const float* m = bn.invBind;
        float* o = bn.local;
        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) o[c * 4 + r] = m[r * 4 + c];
        for (int r = 0; r < 3; r++) o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
        o[3] = o[7] = o[11] = 0, o[15] = 1;
      }
    std::memset(skin->base, 0, sizeof skin->base);
    skin->base[0] = skin->base[5] = skin->base[10] = skin->base[15] = 1;
  }
  if (out.indices.empty()) return false;
  float r2 = 0;
  for (int k = 0; k < 3; k++) out.center[k] = 0.5f * (mn[k] + mx[k]), out.mn[k] = mn[k], out.mx[k] = mx[k];
  size_t bodyVerts = out.wheels.empty() ? out.verts.size() : out.wheels.front().firstVert;
  for (size_t i = 0; i < bodyVerts; i++) {
    const Vertex& v = out.verts[i];
    float dx = v.px - out.center[0], dy = v.py - out.center[1], dz = v.pz - out.center[2];
    r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
  }
  for (const WheelPart& w : out.wheels)
    for (uint32_t i = w.firstVert; i < w.firstVert + w.vertCount; i++) {
      const Vertex& v = out.verts[i];
      float dx = v.px + w.pivot[0] - out.center[0], dy = v.py + w.pivot[1] - out.center[1], dz = v.pz + w.pivot[2] - out.center[2];
      r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
    }
  out.radius = std::sqrt(r2);
  return true;
}

// ---------------------------------------------------------------- TXD

static void put565(uint16_t c, uint8_t* rgb) {
  rgb[0] = (uint8_t)(((c >> 11) & 31) * 255 / 31);
  rgb[1] = (uint8_t)(((c >> 5) & 63) * 255 / 63);
  rgb[2] = (uint8_t)((c & 31) * 255 / 31);
}

// Decodes BC1/BC2/BC3 blocks to BGRA8.
static void decodeBC(const uint8_t* src, size_t srcSize, int w, int h, int kind, std::vector<uint8_t>& dst) {
  dst.assign((size_t)w * h * 4, 0);
  int bw = (w + 3) / 4, bh = (h + 3) / 4;
  size_t blockBytes = kind == 1 ? 8 : 16;
  for (int by = 0; by < bh; by++)
    for (int bx = 0; bx < bw; bx++) {
      size_t off = ((size_t)by * bw + bx) * blockBytes;
      if (off + blockBytes > srcSize) return;
      const uint8_t* b = src + off;
      uint8_t alpha[16];
      for (int i = 0; i < 16; i++) alpha[i] = 255;
      if (kind == 2) {
        for (int i = 0; i < 16; i++) alpha[i] = (uint8_t)(((b[i / 2] >> ((i & 1) * 4)) & 15) * 17);
        b += 8;
      } else if (kind == 3) {
        uint8_t a0 = b[0], a1 = b[1], pal[8];
        pal[0] = a0, pal[1] = a1;
        if (a0 > a1)
          for (int i = 1; i < 7; i++) pal[i + 1] = (uint8_t)(((7 - i) * a0 + i * a1) / 7);
        else {
          for (int i = 1; i < 5; i++) pal[i + 1] = (uint8_t)(((5 - i) * a0 + i * a1) / 5);
          pal[6] = 0, pal[7] = 255;
        }
        uint64_t bits = 0;
        for (int i = 0; i < 6; i++) bits |= (uint64_t)b[2 + i] << (8 * i);
        for (int i = 0; i < 16; i++) alpha[i] = pal[(bits >> (3 * i)) & 7];
        b += 8;
      }
      uint16_t c0 = rd<uint16_t>(b), c1 = rd<uint16_t>(b + 2);
      uint8_t col[4][4];
      put565(c0, col[0]), put565(c1, col[1]);
      col[0][3] = col[1][3] = col[2][3] = 255;
      col[3][3] = 255;
      if (c0 > c1 || kind != 1) {
        for (int k = 0; k < 3; k++) {
          col[2][k] = (uint8_t)((2 * col[0][k] + col[1][k]) / 3);
          col[3][k] = (uint8_t)((col[0][k] + 2 * col[1][k]) / 3);
        }
      } else {
        for (int k = 0; k < 3; k++) col[2][k] = (uint8_t)((col[0][k] + col[1][k]) / 2), col[3][k] = 0;
        col[3][3] = 0;
      }
      uint32_t idx = rd<uint32_t>(b + 4);
      for (int i = 0; i < 16; i++) {
        int x = bx * 4 + (i & 3), y = by * 4 + (i >> 2);
        if (x >= w || y >= h) continue;
        const uint8_t* cc = col[(idx >> (2 * i)) & 3];
        uint8_t* o = &dst[((size_t)y * w + x) * 4];
        o[0] = cc[2], o[1] = cc[1], o[2] = cc[0];
        o[3] = kind == 1 ? cc[3] : alpha[i];
      }
    }
}

static bool decodeRaw(uint32_t rasterFmt, int depth, const uint8_t* pal, const uint8_t* src, size_t srcSize, int w,
                      int h, std::vector<uint8_t>& dst) {
  size_t n = (size_t)w * h;
  dst.assign(n * 4, 255);
  uint32_t base = rasterFmt & 0xF00;
  if (pal) {
    if (srcSize < n) return false;
    for (size_t i = 0; i < n; i++) {
      const uint8_t* c = pal + src[i] * 4;
      dst[i * 4] = c[2], dst[i * 4 + 1] = c[1], dst[i * 4 + 2] = c[0], dst[i * 4 + 3] = c[3];
    }
    return true;
  }
  if (base == 0x500 || base == 0x600) {
    if (depth != 32 || srcSize < n * 4) return false;
    std::memcpy(dst.data(), src, n * 4);
    if (base == 0x600)
      for (size_t i = 0; i < n; i++) dst[i * 4 + 3] = 255;
    return true;
  }
  if (base == 0x400) {
    if (srcSize < n) return false;
    for (size_t i = 0; i < n; i++) dst[i * 4] = dst[i * 4 + 1] = dst[i * 4 + 2] = src[i];
    return true;
  }
  if (srcSize < n * 2) return false;
  for (size_t i = 0; i < n; i++) {
    uint16_t c = rd<uint16_t>(src + i * 2);
    uint8_t* o = &dst[i * 4];
    if (base == 0x200) {
      uint8_t rgb[3];
      put565(c, rgb);
      o[0] = rgb[2], o[1] = rgb[1], o[2] = rgb[0];
    } else if (base == 0x100 || base == 0xA00) {
      o[2] = (uint8_t)(((c >> 10) & 31) * 255 / 31);
      o[1] = (uint8_t)(((c >> 5) & 31) * 255 / 31);
      o[0] = (uint8_t)((c & 31) * 255 / 31);
      o[3] = base == 0x100 ? ((c & 0x8000) ? 255 : 0) : 255;
    } else if (base == 0x300) {
      o[3] = (uint8_t)(((c >> 12) & 15) * 17);
      o[2] = (uint8_t)(((c >> 8) & 15) * 17);
      o[1] = (uint8_t)(((c >> 4) & 15) * 17);
      o[0] = (uint8_t)((c & 15) * 17);
    } else {
      return false;
    }
  }
  return true;
}

static void parseTextureNative(const Chunk& tn, std::vector<TextureData>& out, bool allowBC) {
  Chunk st;
  if (!findChild(tn, rw::STRUCT, st) || st.size < 88) return;
  const uint8_t* p = st.body;
  const uint8_t* end = st.body + st.size;
  uint32_t platform = rd<uint32_t>(p);
  if (platform != 8 && platform != 9) return;
  TextureData t;
  uint32_t filter = rd<uint32_t>(p + 4);
  t.addrU = (filter >> 8) & 0xF;
  t.addrV = (filter >> 12) & 0xF;
  t.name = lower(std::string((const char*)p + 8, strnlen((const char*)p + 8, 32)));
  uint32_t rasterFmt = rd<uint32_t>(p + 72);
  uint32_t fmtField = rd<uint32_t>(p + 76);
  int w = rd<uint16_t>(p + 80), h = rd<uint16_t>(p + 82);
  int depth = p[84], numLevels = p[85];
  uint8_t last = p[87];
  p += 88;

  int bc = 0;  // 0 none, 1 DXT1, 2 DXT3, 3 DXT5
  if (platform == 9) {
    if (fmtField == 0x31545844u) bc = 1;
    else if (fmtField == 0x33545844u) bc = 2;
    else if (fmtField == 0x35545844u) bc = 3;
    t.alpha = (last & 1) != 0;
  } else {
    bc = last == 1 ? 1 : last == 3 ? 2 : last == 5 ? 3 : 0;
    t.alpha = fmtField != 0;
  }
  uint32_t base = rasterFmt & 0xF00;
  if (bc == 1 && base == 0x100) t.alpha = true;
  if (bc >= 2 || base == 0x100 || base == 0x300 || base == 0x500) t.alpha = t.alpha || bc >= 2;

  std::vector<uint8_t> palette;
  if (rasterFmt & 0x2000) {
    if (end - p < 1024) return;
    palette.assign(p, p + 1024);
    p += 1024;
  } else if (rasterFmt & 0x4000) {
    if (end - p < 64) return;
    palette.assign(1024, 0);
    std::memcpy(palette.data(), p, 64);
    p += 64;
  }

  bool keepBC = bc && allowBC;
  t.format = keepBC ? (bc == 1 ? TexFormat::BC1 : bc == 2 ? TexFormat::BC2 : TexFormat::BC3) : TexFormat::BGRA8;
  for (int lv = 0; lv < numLevels; lv++) {
    if (end - p < 4) break;
    uint32_t sz = rd<uint32_t>(p);
    p += 4;
    if (sz == 0 || (size_t)(end - p) < sz) break;
    int lw = std::max(1, w >> lv), lh = std::max(1, h >> lv);
    std::vector<uint8_t> px;
    if (keepBC) {
      px.assign(p, p + sz);
    } else if (bc) {
      decodeBC(p, sz, lw, lh, bc, px);
    } else if (!decodeRaw(rasterFmt, depth, palette.empty() ? nullptr : palette.data(), p, sz, lw, lh, px)) {
      break;
    }
    p += sz;
    t.widths.push_back((uint32_t)lw);
    t.heights.push_back((uint32_t)lh);
    t.levels.push_back(std::move(px));
  }
  if (!t.levels.empty()) out.push_back(std::move(t));
}

bool parseTxd(Span s, std::vector<TextureData>& out, bool allowBC) {
  ChunkIter top{s.data, s.data + s.size};
  Chunk td;
  while (top.next(td)) {
    if (td.type != rw::TEXDICT) continue;
    ChunkIter it{td.body, td.body + td.size};
    Chunk c;
    while (it.next(c))
      if (c.type == rw::TEXNATIVE) parseTextureNative(c, out, allowBC);
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- IDE / IPL / water

static std::vector<std::string> lines(const std::string& text) {
  std::vector<std::string> out;
  std::stringstream ss(text);
  std::string l;
  while (std::getline(ss, l)) {
    size_t hash = l.find('#');
    if (hash != std::string::npos) l = l.substr(0, hash);
    l = trim(l);
    if (!l.empty()) out.push_back(l);
  }
  return out;
}

void parseIde(const std::string& text, std::unordered_map<int, ObjDef>& objs,
              std::unordered_map<std::string, std::string>& txdParent) {
  std::string section;
  for (auto& l : lines(text)) {
    std::string ll = lower(l);
    if (section.empty()) {
      section = ll;
      continue;
    }
    if (ll == "end") {
      section.clear();
      continue;
    }
    auto f = splitFields(l);
    if (section == "objs" && f.size() >= 5) {
      ObjDef d;
      d.id = std::atoi(f[0].c_str());
      d.model = lower(f[1]);
      d.txd = lower(f[2]);
      d.drawDist = (float)std::atof(f[f.size() == 5 ? 3 : 4].c_str());
      d.flags = (uint32_t)std::strtoul(f.back().c_str(), nullptr, 10);
      objs[d.id] = d;
    } else if (section == "tobj" && f.size() >= 7) {
      ObjDef d;
      d.id = std::atoi(f[0].c_str());
      d.model = lower(f[1]);
      d.txd = lower(f[2]);
      d.drawDist = (float)std::atof(f[f.size() == 7 ? 3 : 4].c_str());
      d.flags = (uint32_t)std::strtoul(f[f.size() - 3].c_str(), nullptr, 10);
      d.timeOn = std::atoi(f[f.size() - 2].c_str());
      d.timeOff = std::atoi(f[f.size() - 1].c_str());
      objs[d.id] = d;
    } else if (section == "anim" && f.size() >= 6) {
      ObjDef d;
      d.id = std::atoi(f[0].c_str());
      d.model = lower(f[1]);
      d.txd = lower(f[2]);
      d.drawDist = (float)std::atof(f[4].c_str());
      d.flags = (uint32_t)std::strtoul(f[5].c_str(), nullptr, 10);
      objs[d.id] = d;
    } else if (section == "txdp" && f.size() >= 2) {
      txdParent[lower(f[0])] = lower(f[1]);
    }
  }
}

void parseTextIpl(const std::string& text, std::vector<Placement>& out) {
  std::string section;
  for (auto& l : lines(text)) {
    std::string ll = lower(l);
    if (section.empty()) {
      section = ll;
      continue;
    }
    if (ll == "end") {
      section.clear();
      continue;
    }
    if (section != "inst") continue;
    auto f = splitFields(l);
    if (f.size() < 11) continue;
    Placement pl;
    pl.id = std::atoi(f[0].c_str());
    pl.interior = std::atoi(f[2].c_str());
    for (int k = 0; k < 3; k++) pl.pos[k] = (float)std::atof(f[3 + k].c_str());
    for (int k = 0; k < 4; k++) pl.rot[k] = (float)std::atof(f[6 + k].c_str());
    pl.lod = std::atoi(f[10].c_str());
    out.push_back(pl);
  }
}

bool parseBinaryIpl(Span s, std::vector<Placement>& out) {
  if (s.size < 76 || std::memcmp(s.data, "bnry", 4) != 0) return false;
  int32_t count = rd<int32_t>(s.data + 4);
  int32_t offset = rd<int32_t>(s.data + 28);
  if (count < 0 || offset < 0 || (size_t)offset + (size_t)count * 40 > s.size) return false;
  for (int32_t i = 0; i < count; i++) {
    const uint8_t* p = s.data + offset + (size_t)i * 40;
    Placement pl;
    for (int k = 0; k < 3; k++) pl.pos[k] = rd<float>(p + k * 4);
    for (int k = 0; k < 4; k++) pl.rot[k] = rd<float>(p + 12 + k * 4);
    pl.id = rd<int32_t>(p + 28);
    pl.interior = rd<int32_t>(p + 32);
    pl.lod = rd<int32_t>(p + 36);
    out.push_back(pl);
  }
  return true;
}

void parseWater(const std::string& text, std::vector<WaterPoly>& out) {
  for (auto& l : lines(text)) {
    auto f = splitFields(l);
    int n = f.size() >= 29 ? 4 : f.size() >= 22 ? 3 : 0;
    if (!n) continue;
    WaterPoly w;
    w.count = n;
    for (int i = 0; i < n; i++)
      for (int k = 0; k < 3; k++) w.v[i][k] = (float)std::atof(f[i * 7 + k].c_str());
    out.push_back(w);
  }
}

}  // namespace sa
