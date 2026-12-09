// Parsers for GTA San Andreas PC data formats (RenderWare 3.6 + Rockstar text/binary formats).
// Written from format knowledge only; no third-party code.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sa {

std::string lower(std::string s);
std::string trim(const std::string& s);
std::vector<std::string> splitFields(const std::string& line);  // comma/space separated
// Resolves a game-relative path (may use '\\' and wrong case) against root. Returns "" if missing.
std::string resolvePath(const std::string& root, const std::string& rel);
bool readFile(const std::string& path, std::string& out);

struct Span {
  const uint8_t* data = nullptr;
  size_t size = 0;
};

// IMG version 2 archive (memory-mapped, zero copy).
class ImgArchive {
 public:
  ~ImgArchive();
  bool open(const std::string& path);
  bool find(const std::string& lowerName, Span& out) const;
  const std::vector<std::string>& names() const { return names_; }

 private:
  struct Entry {
    uint32_t offset, size;
  };
  const uint8_t* base_ = nullptr;
  size_t mapSize_ = 0;
  std::unordered_map<std::string, Entry> entries_;
  std::vector<std::string> names_;
};

class ImgSet {
 public:
  bool add(const std::string& path);
  bool find(const std::string& lowerName, Span& out) const;
  std::vector<std::string> allNames() const;

 private:
  std::vector<ImgArchive*> archives_;
};

// ---- Models (DFF) ----
struct Vertex {
  float px, py, pz;
  float nx, ny, nz;
  float u, v;
  uint8_t r, g, b, a;
};
static_assert(sizeof(Vertex) == 36, "vertex layout must match the GPU vertex descriptor");

struct SubMesh {
  uint32_t firstIndex = 0, indexCount = 0;
  std::string texture;  // lowercase
  uint8_t color[4] = {255, 255, 255, 255};
};

// One copy of a vehicle's wheel: its own run of subs whose vertices are relative to the wheel's
// dummy (already scaled, rotated by the dummy's frames and turned around for the left side).
// Rest pose = translate(pivot); the axle is local X.
struct WheelPart {
  uint8_t slot = 0;    // 0 front-left, 1 front-right, 2 rear-left, 3 rear-right (middle axles use 2/3)
  bool front = false;  // steered (wheel_lf / wheel_rf)
  bool left = false;
  float pivot[3] = {0, 0, 0};  // dummy position in model space
  float radius = 0.35f;        // rolling radius (m)
  uint32_t firstSub = 0, subCount = 0;
  uint32_t firstVert = 0, vertCount = 0;
};
struct ModelData {
  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;
  std::vector<SubMesh> subs;
  bool prelit = false;
  float center[3] = {0, 0, 0};
  float radius = 0;
  float mn[3] = {0, 0, 0}, mx[3] = {0, 0, 0};
  std::vector<WheelPart> wheels;  // vehicles only; bounds above include the wheels at rest
};

// Skeleton and per-vertex skin weights for animated characters (RenderWare HAnim + Skin plugins).
// Matrices are column-major, column-vector convention (what a RenderWare 4x4 looks like when read as-is).
struct SkinData {
  struct Bone {
    int nodeId = 0;    // matches the bone id used by IFP animations
    int parent = -1;   // index into bones, -1 for the root
    float local[16];   // bind-pose transform relative to the parent bone
    float invBind[16]; // inverse bind matrix from the skin plugin
  };
  std::vector<Bone> bones;
  float base[16];            // transform of non-bone frames above the root bone
  std::vector<uint8_t> idx;  // 4 bone indices per vertex
  std::vector<float> wgt;    // 4 weights per vertex
  bool valid() const { return !bones.empty() && idx.size() == wgt.size() && !idx.empty(); }
};

// applyFrames: bake each atomic's frame hierarchy into its vertices (needed for some peds, not map objects).
// skin: when non-null, also returns the skeleton and weights (use with applyFrames = false).
// veh: when non-null, the model is a vehicle: frames are applied and the single wheel is copied to every
// wheel_??_dummy, scaled to the diameters from vehicles.ide (one WheelPart per copy, see above).
struct VehicleOpts {
  float wheelScaleF = 0.7f, wheelScaleR = 0.7f;
};
bool parseDff(Span s, ModelData& out, bool applyFrames = false, SkinData* skin = nullptr,
              const VehicleOpts* veh = nullptr);

// ---- Textures (TXD) ----
enum class TexFormat { BC1, BC2, BC3, BGRA8 };

struct TextureData {
  std::string name;  // lowercase
  TexFormat format = TexFormat::BGRA8;
  bool alpha = false;
  uint8_t addrU = 1, addrV = 1;  // 1 wrap, 2 mirror, 3 clamp
  std::vector<uint32_t> widths, heights;
  std::vector<std::vector<uint8_t>> levels;
};

bool parseTxd(Span s, std::vector<TextureData>& out, bool allowBC);

// ---- Map definitions ----
struct ObjDef {
  int id = 0;
  std::string model, txd;  // lowercase
  float drawDist = 100;
  uint32_t flags = 0;
  int timeOn = -1, timeOff = -1;
};

void parseIde(const std::string& text, std::unordered_map<int, ObjDef>& objs,
              std::unordered_map<std::string, std::string>& txdParent);

struct Placement {
  int id = 0;
  int interior = 0;
  float pos[3] = {0, 0, 0};
  float rot[4] = {0, 0, 0, 1};  // x y z w as stored in the file
  int lod = -1;                 // index into the matching text IPL, -1 = none
};

void parseTextIpl(const std::string& text, std::vector<Placement>& out);
bool parseBinaryIpl(Span s, std::vector<Placement>& out);

struct WaterPoly {
  int count = 0;  // 3 or 4
  float v[4][3];
};
void parseWater(const std::string& text, std::vector<WaterPoly>& out);

}  // namespace sa
