// SA Native: a from-scratch macOS (Apple Silicon, Metal) engine that renders the GTA San Andreas world
// directly from the original PC game data. No Wine, no emulation, no third-party libraries.
#import <Cocoa/Cocoa.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <map>
#include <set>
#include <sstream>
#include <unordered_set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "anim.hpp"
#include "atmosphere.hpp"
#include "audio.hpp"
#include "paths.hpp"
#include "traffic.hpp"
#include "player.hpp"
#include "population.hpp"
#include "pednav.hpp"
#include "vehicle.hpp"
#include <climits>
#include <functional>
#include <memory>
#include <random>
#include "world.hpp"

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------- math (column-major 4x4)

struct Mat4 {
  float m[16];
};

static Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 r;
  for (int c = 0; c < 4; c++)
    for (int rr = 0; rr < 4; rr++) {
      float s = 0;
      for (int k = 0; k < 4; k++) s += a.m[k * 4 + rr] * b.m[c * 4 + k];
      r.m[c * 4 + rr] = s;
    }
  return r;
}

struct Camera {
  float pos[3] = {2440, -1665, 45};
  float yaw = 0.0f, pitch = -0.25f;
  float fovy = 1.05f, nearZ = 0.5f, farZ = 3000.f;
  void forward(float f[3]) const {
    f[0] = std::cos(pitch) * std::cos(yaw);
    f[1] = std::cos(pitch) * std::sin(yaw);
    f[2] = std::sin(pitch);
  }
  void basis(float f[3], float r[3], float u[3]) const {
    forward(f);
    float l = std::sqrt(f[1] * f[1] + f[0] * f[0]);
    r[0] = f[1] / l, r[1] = -f[0] / l, r[2] = 0;
    u[0] = r[1] * f[2] - r[2] * f[1];
    u[1] = r[2] * f[0] - r[0] * f[2];
    u[2] = r[0] * f[1] - r[1] * f[0];
  }
  Mat4 view() const {
    float f[3], r[3], u[3];
    basis(f, r, u);
    auto dot = [&](const float* a) { return a[0] * pos[0] + a[1] * pos[1] + a[2] * pos[2]; };
    Mat4 v = {{r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r), -dot(u), dot(f), 1}};
    return v;
  }
  // Reverse-Z projection: near -> depth 1, far -> depth 0.
  Mat4 proj(float aspect) const {
    float t = 1.0f / std::tan(fovy * 0.5f);
    Mat4 p = {{0}};
    p.m[0] = t / aspect;
    p.m[5] = t;
    p.m[10] = nearZ / (farZ - nearZ);
    p.m[11] = -1;
    p.m[14] = nearZ * farZ / (farZ - nearZ);
    return p;
  }
};

// ---------------------------------------------------------------- GPU-side structures

struct FrameU {
  Mat4 viewProj;
  float camPos[4];
  float fogColor[4];
  float sunDir[4];
  float fogRange[4];
  float skyTop[4];
  float skyHorizon[4];
  float lightScale[4];
  float waterCol[4];
  float camFwd[4];
  float camRight[4];
  float camUp[4];
  Mat4 lightViewProj;
  float shadowParams[4];
};

struct DrawU {
  Mat4 model;
  float matColor[4];
  uint32_t flags[4];
};

struct GpuTex {
  __strong id<MTLTexture> tex;
  bool alpha = false;
  int sampler = 0;
};

struct GpuSub {
  uint32_t first = 0, count = 0;
  __strong id<MTLTexture> tex;
  int sampler = 0;
  bool alphaTest = false, blend = false;
  float color[4];
  uint8_t role = 0;  // vehicles: 1 primary paint, 2 secondary paint
  int8_t wheel = -1;   // vehicles: index into GpuModel::wheels when this sub belongs to a wheel
  uint8_t light = 0;   // vehicles: 1 head light, 2 tail light (material colour keys)
  __strong id<MTLTexture> texOn;  // vehicles: the lit lamp texture (vehiclelightson128) for light subs
};

struct GpuModel {
  int state = 0;  // 0 not loaded, 1 ready, 2 failed, 3 queued for a loader thread
  uint32_t requestedFrame = 0;
  __strong id<MTLBuffer> vb, ib;
  std::vector<GpuSub> subs;
  float center[3] = {0, 0, 0};
  float radius = 0;
  float minZ = 0;
  float bmin[3] = {0, 0, 0}, bmax[3] = {0, 0, 0};
  bool prelit = false;
  std::vector<sa::WheelPart> wheels;  // vehicles: separately drawn wheels (pivot, slot, sub range)
  struct Lamp {
    float pos[3];
    float size;
    uint8_t type;  // 1 head, 2 tail
  };
  std::vector<Lamp> lamps;  // vehicles: light material centres, for the night glow
};

struct LoadJob {
  int defId;
  std::string model, txd;
  std::function<void()> fn;  // when set, the worker just runs this (character templates)
};
// A skinned character model split into parts (CJ is built from clothing pieces; peds have one part).
struct CharTemplate {
  struct Part {
    sa::ModelData md;
    sa::SkinData skin;
    GpuModel gpu;
  };
  std::vector<std::unique_ptr<Part>> parts;
  std::string animGroup;
  std::atomic<int> state{0};  // 0 not requested, 3 loading, 1 ready, 2 failed
};
// One animated copy of a template: its own animators and skinned vertex buffers.
struct CharInstance {
  const CharTemplate* tpl = nullptr;
  std::vector<sa::Animator> anims;
  std::vector<std::array<__strong id<MTLBuffer>, 3>> vb;
  int ring = 0;
  float minZ = 0;
  // Footfalls, found from the animation itself: a foot bone reaching its lowest point near the
  // ground. footBind is each foot bone's bind-pose position (model space).
  int footBone[2] = {-1, -1};
  float footBind[2][3] = {{0, 0, 0}, {0, 0, 0}};
  float footZ[2] = {0, 0}, footLo[2] = {0, 0}, footHi[2] = {0, 0}, footSince[2] = {1, 1}, footGround = 0;
  bool footUp[2] = {false, false};
  uint8_t steps = 0;  // bit 0 left, bit 1 right: footfalls since the sound code last looked
};
struct Ped {
  std::string model;
  bool female = false;  // picks the pain voice
  CharInstance ch;
  sa::Player body;
  float yaw = 0, think = 0, stuck = 0, life = 0;
  const sa::IfpAnim* walk = nullptr;
  float walkSpeed = 1.556f;  // walk's own root-bone ground speed; keeps its feet from sliding
  // Reactions to the player: a stagger or a fall (then getting up), then running away.
  enum State { Wander, Stagger, Down, GetUp, Flee, Face } state = Wander;
  float stateT = 0, fleeLeft = 0;
  const sa::IfpAnim* react = nullptr;  // the one-shot clip of Stagger / Down / GetUp
  const sa::IfpAnim* run = nullptr;    // flee gait for this ped type
  float runSpeed = 4.304f;             // run's own root-bone ground speed
  sa::V3 threat;                       // where the danger came from (flee away from it)
  bool gang = false, fellFront = false;
  sa::V3 slide;  // shove velocity from a hit, decays over ~0.5 s
  // Walking the ped path network (wanderStep): the segment from -> to, the node after it, the
  // crossing flags of both links, and this ped's own sideways place across the path width.
  enum Nav : uint8_t { NavFree, NavWalk, NavKerb, NavCross, NavPause, NavChat } nav = NavFree;
  sa::PedNodeRef navFrom, navTo, navNext;
  uint8_t navCross = 0, navNextCross = 0;
  float lane = 0;      // -0.5..0.5 of the path width, to the right of the walking direction
  float shift = 0;     // smoothed sideways shift (m, + = right) for passing people and obstacles
  float obsShift = 0;  // sideways shift wanted for parked cars and walls, refreshed by scans
  float navT = 0, navLeft = 0, scanT = 0, chatCool = 0, crossLeft = 0;
  uint32_t uid = 0, chatWith = 0;
  const sa::IfpAnim* idle = nullptr;  // clip of a pause, chat or kerb wait (one-shot when idleOnce)
  const sa::IfpAnim* stance = nullptr;    // standing clip for this walk style
  const sa::IfpAnim* kerbClip = nullptr;  // looking left and right before crossing
  float idleT = 0, pace = 1, roleT = 0;
  int stuckHits = 0;
  bool idleOnce = false, talker = false, rejoin = false;
  float segAx = 0, segAy = 0;  // start of this ped's line on the current segment
  float holdT = 0;             // keeps a sideways shift chosen after getting stuck (e.g. on a pole)
  // --pedlog statistics for this ped.
  float logYaw[12] = {0}, logYawT[12] = {0};
  int logN = 0, logSamples = 0, logRev = 0, logCross = 0;
  float logDist = 0, logDistMax = 0, logRoadStill = 0;
};
struct ParkedCar {
  int id = 0;
  float pos[3] = {0, 0, 0}, angle = 0;
  float col[2][4];
  bool placed = false;
};
struct TrafficCar {
  ParkedCar car;
  uint32_t uid = 0;  // stable identity (the vector reorders on removal); keys its engine sound
  uint16_t curArea = 0, curNode = 0;
  uint16_t nextArea = 0, nextNode = 0;
  float speed = 0, targetSpeed = 12.f, laneOffset = 2.0f;
  float steer = 0;      // front-wheel angle the AI is using (radians, + = left), for drawing
  float wheelSpin = 0;  // rolling angle (radians), for drawing
  sa::TrafficAgent ai;  // traffic AI: route, lane line, driver, junction state (src/traffic.*)
};

struct LoadDone {
  int defId;
  GpuModel model;
  std::vector<id<MTLTexture>> mips;
};

struct TxdCache {
  bool loaded = false;
  std::unordered_map<std::string, GpuTex> tex;
};

static const char* kShaderSource =
#include "shaders.metal.inc"
    ;

// ---------------------------------------------------------------- renderer

// Per-model vehicle sounds (models 400-631): engine banks, horn, doors, default radio station.
struct VehAudio {
  int type, playerBank, dummyBank, horn;
  float hornPitch;
  int door, radio;
  float enginePitch, volOffset;
};
static const VehAudio kVehAudio[] = {
#include "vehaudio.inc"
};
class Renderer {
 public:
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLRenderPipelineState> opaquePso, blendPso, waterPso, shadowPso, skyPso, shadowCastPso, shadowCastAlphaPso;
  bool shadowsOn = true;
  float lastShadowStrength = 0;
  id<MTLDepthStencilState> shadowDepth;
  id<MTLTexture> shadowMap;
  static constexpr int kShadowRes = 2048;
  static constexpr float kShadowExtent = 40.f;  // half-size of the sun shadow map in metres
  id<MTLDepthStencilState> depthWrite, depthRead, depthOff;
  id<MTLSamplerState> samplers[9];
  id<MTLTexture> white;
  id<MTLBuffer> waterVB, waterIB;
  uint32_t waterIndexCount = 0;
  bool bcSupported = false;

  sa::World world;
  sa::Atmosphere atmosphere;
  sa::Atmos atmos;
  float clockHours = 12.0f;  // game clock, 1 game minute per real second
  bool clockRunning = true;
  double timeSeconds = 0;
  sa::CollisionWorld collision;
  sa::Player player;
  sa::IfpLibrary ifp;
  CharTemplate playerTpl;  // CJ (clothing pieces from player.img), or the fam1 ped as a fallback
  CharInstance playerChar;
  bool playerIsCJ = false;
  std::vector<float> boneMats;
  std::vector<sa::Vertex> skinned;
  sa::ImgArchive playerImg;
  // Living world.
  sa::Population pop;
  std::unordered_map<std::string, std::unique_ptr<CharTemplate>> pedTpl;
  std::vector<std::unique_ptr<Ped>> peds;
  uint8_t pedSurf[256] = {0};
  float pedSpawnTimer = 0, carScanTimer = 0;
  bool populateNow = false;
  // Reaction counters and the closest ped-to-ped gap seen (reported by --snapshot for testing).
  int statStagger = 0, statFalls = 0, statFlee = 0, statDives = 0;
  float statMinGap = 1e9f;
  bool pedsOn = true, carsOn = true;
  std::mt19937 rng{12345};
  std::unordered_map<std::string, sa::VehicleOpts> vehOpts;  // by model name; read-only after init
  std::unordered_map<int, ParkedCar> parked;               // by car generator index
  sa::RoadPaths roadPaths;
  std::vector<TrafficCar> traffic;
  float trafficSpawnTimer = 0;
  bool driving = false;
  bool hornHeld = false;  // H while driving
  bool coasting = false;  // left a moving car: activeCar keeps rolling driverless until it stops
  sa::VehicleState activeCar;
  int nextDrivenKey = -1;
  std::string vehText;
  float vehTimer = 0;
  struct Stats {
    float health = 100, armour = 0;
    int money = 0, wanted = 0;
  } stats;
  std::string zoneLabel, zoneText;
  float zoneTimer = 0;
  // Frontend (title screen, main menu, pause menu).
  enum class Page { Title, Main, Pause, StartGame, Options, Display, Controls, Map, ConfirmQuit, ConfirmNew, LoadGame, SaveGame, Audio };
  bool inMenu = false, gameStarted = false, wantQuit = false, wantCapture = false;
  Page page = Page::Title;
  std::vector<Page> pageStack;
  int sel = 0;
  float menuTime = 0, pageTime = 0, brightness = 1.0f;
  float mouseX = -1, mouseY = -1;  // pixels, top-left origin; -1 when unknown
  bool frameLimit = true;
  float mapZoom = 1.0f, mapPan[2] = {0, 0};
  std::unordered_map<std::string, __strong id<MTLTexture>> feTex;  // fronten*.txd, loadscs.txd art
  struct MenuRect {
    float y0, y1;
  };
  std::vector<MenuRect> itemRects;  // last drawn item rows, for the mouse
  float airTime = 0, landTimer = 0;
  bool wasGrounded = true;
  bool walkMode = true;

  // Grass tufts scattered on grass-type ground around the player.
  struct Tuft {
    float x, y, z, rot, scale;
    uint8_t variant;  // mesh: 0-3 lawn grass, 4 + slot*4 + model = plants.dat plant
    bool valid;
    uint8_t group = 8;  // texture batch: slot*4 + uvoff (txgrass), 8 = lawn grass (gras07si)
    float scaleZ = 0;   // 0 = same as scale
    uint8_t col[3] = {0, 0, 0};  // plants.dat colour; 0,0,0 = lawn shading
  };
  // plants.dat: up to 3 plant covers per surface type.
  struct PlantDef {
    uint8_t slot = 0, model = 0, uv = 0;
    float r = 1, g = 1, b = 1, inten = 1, varI = 0, sxy = 1, sz = 1, varXY = 0, varZ = 0, density = 0;
  };
  std::vector<PlantDef> plantDefs[256];
  float plantDensity[256] = {0};
  std::vector<std::string> surfNames;  // surfinfo.dat order = collision surface id
  __strong id<MTLTexture> plantTex[8];
  int plantSampler[8] = {0};
  uint32_t grassGroupFirst[9] = {0}, grassGroupCount[9] = {0};
  // procobj.dat: bushes, rocks, cacti and trees scattered on P_* surfaces. They live in a fixed pool of
  // slots at the end of world.instances (unused slots have drawDist 0), so the normal culling draws them.
  struct ProcRule {
    int defId = 0;
    float spacing = 10, minRot = 0, maxRot = 360, minS = 1, maxS = 1, minSZ = 1, maxSZ = 1, zMin = 0, zMax = 0;
    bool align = false;
  };
  std::vector<ProcRule> procRules;
  std::vector<int> procBySurf[256];
  static constexpr int kProcSlots = 6000;
  size_t procBase = 0;
  std::vector<int> procFree;
  std::unordered_map<int64_t, int> procCells;  // cell -> slot (-1 = nothing here)
  int procFrame = 0;
  double scatterMaxMs = 0, procMaxMs = 0, scatterSumMs = 0;  // grass + procobj update cost (bench report)
  std::unordered_map<int64_t, Tuft> tufts;
  std::vector<sa::ModelData> grassModels;
  uint8_t grassSurf[256] = {0};
  __strong id<MTLTexture> grassTex;
  int grassSampler = 0;
  __strong id<MTLBuffer> grassVB[3], grassIB[3];
  size_t grassVCap = 0, grassICap = 0;
  uint32_t grassIndexCount = 0;
  int grassRing = 0;
  uint32_t grassFrame = 0;
  std::vector<sa::Vertex> grassVerts;
  std::vector<uint32_t> grassIdx;
  bool grassOn = true;
  double stepProf[3] = {0};  // player, cars+zone, peds
  double prof[8] = {0};  // ms per stage of the last frame: step, cull, pump, mips, grass, draw, hud, total encode
  std::vector<uint8_t> radarPx;  // CPU copy of the radar atlas (BGRA, 1536 x 1536) for ground classification

  // HUD.
  struct HV {
    float x, y, u, v, r, g, b, a;
  };
  id<MTLRenderPipelineState> hudTextPso, hudSolidPso, hudMapPso, hudImgPso;
  __strong id<MTLTexture> fontTex[2], radarTex;  // fonts.txd: font1 (subtitles + pricedown), font2 (gothic + menu)
  std::unordered_map<std::string, __strong id<MTLTexture>> hudTex;  // hud.txd
  float fontProp[2][208];  // fonts.dat proportional widths: [0] gothic/menu (font2), [1] subtitles/pricedown (font1)
  bool hudOn = true;
  Camera cam;
  std::unordered_map<int, GpuModel> models;
  std::unordered_map<std::string, TxdCache> txds;  // guarded by txdMutex
  std::mutex txdMutex;
  std::vector<id<MTLTexture>> needMips;
  uint32_t frameNo = 0;
  float drawScale = 1.0f;

  // Background streaming.
  std::vector<std::thread> workers;
  std::mutex jobMutex, doneMutex;
  std::condition_variable jobCv;
  std::deque<LoadJob> jobs;
  std::vector<LoadDone> done;
  std::atomic<int> inFlight{0};
  std::atomic<bool> quitting{false};
  bool async = false;

  // stats
  int lastDraws = 0, lastVisible = 0, lastPending = 0, loadedModels = 0;

  bool init(id<MTLDevice> dev, MTLPixelFormat colorFmt, const std::string& dataDir, std::string& err) {
    device = dev;
    queue = [device newCommandQueue];
    bcSupported = [device supportsBCTextureCompression];
    NSError* e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:@(kShaderSource) options:nil error:&e];
    if (!lib) {
      err = std::string("shader compile failed: ") + e.localizedDescription.UTF8String;
      return false;
    }
    MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat3;
    vd.attributes[0].offset = 0;
    vd.attributes[1].format = MTLVertexFormatFloat3;
    vd.attributes[1].offset = 12;
    vd.attributes[2].format = MTLVertexFormatFloat2;
    vd.attributes[2].offset = 24;
    vd.attributes[3].format = MTLVertexFormatUChar4Normalized;
    vd.attributes[3].offset = 32;
    for (int i = 0; i < 4; i++) vd.attributes[i].bufferIndex = 0;
    vd.layouts[0].stride = sizeof(sa::Vertex);

    MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"vmain"];
    pd.fragmentFunction = [lib newFunctionWithName:@"fmain"];
    pd.vertexDescriptor = vd;
    pd.colorAttachments[0].pixelFormat = colorFmt;
    pd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;  // scene distance (tile memory)
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    opaquePso = [device newRenderPipelineStateWithDescriptor:pd error:&e];
    pd.colorAttachments[1].writeMask = MTLColorWriteMaskNone;  // only opaque geometry records distance
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    blendPso = [device newRenderPipelineStateWithDescriptor:pd error:&e];
    pd.fragmentFunction = [lib newFunctionWithName:@"fwater"];
    waterPso = [device newRenderPipelineStateWithDescriptor:pd error:&e];
    pd.fragmentFunction = [lib newFunctionWithName:@"fshadow"];
    shadowPso = [device newRenderPipelineStateWithDescriptor:pd error:&e];
    {
      MTLRenderPipelineDescriptor* cd = [MTLRenderPipelineDescriptor new];
      cd.vertexFunction = [lib newFunctionWithName:@"vshadowcast"];
      cd.vertexDescriptor = vd;
      cd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      shadowCastPso = [device newRenderPipelineStateWithDescriptor:cd error:&e];
      cd.fragmentFunction = [lib newFunctionWithName:@"fshadowcast"];
      shadowCastAlphaPso = [device newRenderPipelineStateWithDescriptor:cd error:&e];
      MTLDepthStencilDescriptor* sdd = [MTLDepthStencilDescriptor new];
      sdd.depthCompareFunction = MTLCompareFunctionLess;
      sdd.depthWriteEnabled = YES;
      shadowDepth = [device newDepthStencilStateWithDescriptor:sdd];
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                    width:kShadowRes
                                                                                   height:kShadowRes
                                                                                mipmapped:NO];
      td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModePrivate;
      shadowMap = [device newTextureWithDescriptor:td];
    }
    MTLRenderPipelineDescriptor* sd = [MTLRenderPipelineDescriptor new];
    sd.vertexFunction = [lib newFunctionWithName:@"vsky"];
    sd.fragmentFunction = [lib newFunctionWithName:@"fsky"];
    sd.colorAttachments[0].pixelFormat = colorFmt;
    sd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
    sd.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
    sd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    skyPso = [device newRenderPipelineStateWithDescriptor:sd error:&e];
    {
      MTLRenderPipelineDescriptor* hd = [MTLRenderPipelineDescriptor new];
      hd.vertexFunction = [lib newFunctionWithName:@"vhud"];
      hd.colorAttachments[0].pixelFormat = colorFmt;
      hd.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
      hd.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
      hd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      hd.colorAttachments[0].blendingEnabled = YES;
      hd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      hd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      hd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      hd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      hd.fragmentFunction = [lib newFunctionWithName:@"fhud"];
      hudTextPso = [device newRenderPipelineStateWithDescriptor:hd error:&e];
      hd.fragmentFunction = [lib newFunctionWithName:@"fplain"];
      hudSolidPso = [device newRenderPipelineStateWithDescriptor:hd error:&e];
      hd.fragmentFunction = [lib newFunctionWithName:@"fmap"];
      hudMapPso = [device newRenderPipelineStateWithDescriptor:hd error:&e];
      hd.fragmentFunction = [lib newFunctionWithName:@"fhudimg"];
      hudImgPso = [device newRenderPipelineStateWithDescriptor:hd error:&e];
    }
    if (!opaquePso || !blendPso || !waterPso || !shadowPso || !skyPso || !shadowCastPso || !shadowCastAlphaPso || !shadowMap || !hudTextPso || !hudSolidPso || !hudMapPso || !hudImgPso) {
      err = "pipeline creation failed";
      return false;
    }

    MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionGreater;  // reverse-Z
    dd.depthWriteEnabled = YES;
    depthWrite = [device newDepthStencilStateWithDescriptor:dd];
    dd.depthWriteEnabled = NO;
    depthRead = [device newDepthStencilStateWithDescriptor:dd];
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    depthOff = [device newDepthStencilStateWithDescriptor:dd];

    MTLSamplerAddressMode modes[3] = {MTLSamplerAddressModeRepeat, MTLSamplerAddressModeMirrorRepeat,
                                      MTLSamplerAddressModeClampToEdge};
    for (int u = 0; u < 3; u++)
      for (int v = 0; v < 3; v++) {
        MTLSamplerDescriptor* s = [MTLSamplerDescriptor new];
        s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
        s.mipFilter = MTLSamplerMipFilterLinear;
        s.maxAnisotropy = 8;
        s.sAddressMode = modes[u];
        s.tAddressMode = modes[v];
        samplers[u * 3 + v] = [device newSamplerStateWithDescriptor:s];
      }
    MTLTextureDescriptor* wd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:1
                                                                                 height:1
                                                                              mipmapped:NO];
    white = [device newTextureWithDescriptor:wd];
    uint32_t px = 0xFFFFFFFF;
    [white replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&px bytesPerRow:4];
    bootMark(1);  // loading screen progress (see bootProgress)

    if (!world.load(dataDir, err)) return false;
    bootMark(2);
    buildWater();
    collision.build(world);
    if (!atmosphere.load(sa::resolvePath(dataDir, "data/timecyc.dat"))) std::fprintf(stderr, "warning: timecyc.dat\n");
    bootMark(3);
    initPopulation(dataDir);
    bootMark(4);
    initGrass(dataDir);
    initProcObjs(dataDir);
    bootMark(5);
    initCharacter(dataDir);
    bootMark(6);
    initHud(dataDir);
    bootMark(7);
    return true;
  }

  id<MTLTexture> makeTexture(const sa::TextureData& t) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                 width:t.widths[0]
                                                                                height:t.heights[0]
                                                                             mipmapped:YES];
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:d];
    [tex replaceRegion:MTLRegionMake2D(0, 0, t.widths[0], t.heights[0])
           mipmapLevel:0
             withBytes:t.levels[0].data()
           bytesPerRow:t.widths[0] * 4];
    needMips.push_back(tex);
    return tex;
  }

  void initGrass(const std::string& dataDir) {
    std::string text;
    if (sa::readFile(sa::resolvePath(dataDir, "data/surfinfo.dat"), text)) {
      std::stringstream ss(text);
      std::string line;
      int id = 0;
      while (std::getline(ss, line)) {
        line = sa::trim(line);
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        auto f = sa::splitFields(line);
        if (!f.empty()) surfNames.push_back(f[0]);
        if (id < 256 && !f.empty() &&
            (f[0].rfind("GRASS", 0) == 0 || f[0].rfind("GOLFGRASS", 0) == 0 || f[0].rfind("P_GRASS", 0) == 0))
          grassSurf[id] = 1;
        if (id < 256 && !f.empty() &&
            (f[0].rfind("PAVEMENT", 0) == 0 || f[0].rfind("P_PAVE", 0) == 0))
          pedSurf[id] = 1;
        id++;
      }
    }
    for (const char* n : {"grass0_1", "grass1_1", "grass2_1", "grass3_1"}) {
      std::string d;
      sa::ModelData m;
      if (!sa::readFile(sa::resolvePath(dataDir, std::string("models/grass/") + n + ".dff"), d)) continue;
      if (!sa::parseDff({(const uint8_t*)d.data(), d.size()}, m)) continue;
      for (auto& v : m.verts) v.nx = 0, v.ny = 0, v.nz = 1;  // light like the ground
      grassModels.push_back(std::move(m));
    }
    std::string td;
    std::vector<sa::TextureData> list;
    if (sa::readFile(sa::resolvePath(dataDir, "models/grass/plant1.txd"), td))
      sa::parseTxd({(const uint8_t*)td.data(), td.size()}, list, false);
    for (auto& t : list)
      if (t.name == "gras07si") {
        grassTex = makeTexture(t);
        grassSampler = samplerIndex(t.addrU, t.addrV);
      }
    if (!grassTex || grassModels.empty()) {
      grassModels.clear();
      return;
    }
    // plants.dat plants: meshes grass{slot}_{model+1}, textures txgrass{slot}_{uvoff}; the game binds the
    // slot texture onto the mesh instead of the mesh's own material texture.
    bool plantsOk = true;
    for (int sl = 0; sl < 2; sl++)
      for (int mo = 0; mo < 4; mo++) {
        std::string d;
        sa::ModelData m;
        std::string n = "models/grass/grass" + std::to_string(sl) + "_" + std::to_string(mo + 1) + ".dff";
        if (!sa::readFile(sa::resolvePath(dataDir, n), d) || !sa::parseDff({(const uint8_t*)d.data(), d.size()}, m))
          plantsOk = false;
        for (auto& v : m.verts) v.nx = 0, v.ny = 0, v.nz = 1;
        grassModels.push_back(std::move(m));
      }
    for (auto& t : list)
      if (t.name.size() == 10 && t.name.rfind("txgrass", 0) == 0) {
        int sl = t.name[7] - '0', uv = t.name[9] - '0';
        if (sl >= 0 && sl < 2 && uv >= 0 && uv < 4) {
          plantTex[sl * 4 + uv] = makeTexture(t);
          plantSampler[sl * 4 + uv] = samplerIndex(t.addrU, t.addrV);
        }
      }
    for (auto& t : plantTex) plantsOk = plantsOk && t;
    std::string pd;
    int rows = 0;
    if (plantsOk && sa::readFile(sa::resolvePath(dataDir, "data/plants.dat"), pd)) {
      std::stringstream ss(pd);
      std::string line;
      while (std::getline(ss, line)) {
        line = sa::trim(line);
        if (line.empty() || line[0] == ';') continue;
        auto f = sa::splitFields(line);
        if (f.size() < 18) continue;
        auto it = std::find(surfNames.begin(), surfNames.end(), f[0]);
        if (it == surfNames.end() || it - surfNames.begin() >= 256) continue;
        int sid = (int)(it - surfNames.begin());
        auto num = [&](int i) { return (float)std::atof(f[i].c_str()); };
        PlantDef p;
        p.slot = (uint8_t)std::clamp((int)num(2), 0, 1);
        p.model = (uint8_t)std::clamp((int)num(3), 0, 3);
        p.uv = (uint8_t)std::clamp((int)num(4), 0, 3);
        p.r = num(5) / 255.f, p.g = num(6) / 255.f, p.b = num(7) / 255.f;
        p.inten = num(8) / 255.f, p.varI = num(9) / 255.f;
        p.sxy = num(11), p.sz = num(12), p.varXY = num(13), p.varZ = num(14);
        p.density = num(17);
        if (p.density <= 0 || plantDefs[sid].size() >= 3) continue;
        plantDefs[sid].push_back(p);
        plantDensity[sid] += p.density;
        rows++;
      }
    }
    int surfs = 0;
    for (auto& v : plantDefs) surfs += !v.empty();
    std::fprintf(stderr, "plants: %d covers on %d surface types\n", rows, surfs);
  }

  void initProcObjs(const std::string& dataDir) {
    std::string text;
    if (!sa::readFile(sa::resolvePath(dataDir, "data/procobj.dat"), text)) return;
    std::unordered_map<std::string, int> byName;
    for (auto& kv : world.defs) {
      std::string n = kv.second.model;
      for (auto& ch : n) ch = (char)std::tolower((unsigned char)ch);
      byName[n] = kv.first;
    }
    std::stringstream ss(text);
    std::string line;
    int missing = 0;
    while (std::getline(ss, line)) {
      line = sa::trim(line);
      if (line.empty() || line[0] == '#') continue;
      auto f = sa::splitFields(line);
      if (f.size() < 14) continue;
      auto sit = std::find(surfNames.begin(), surfNames.end(), f[0]);
      std::string obj = f[1];
      for (auto& ch : obj) ch = (char)std::tolower((unsigned char)ch);
      auto oit = byName.find(obj);
      if (sit == surfNames.end() || sit - surfNames.begin() >= 256 || oit == byName.end()) {
        missing++;
        continue;
      }
      auto num = [&](int i) { return (float)std::atof(f[i].c_str()); };
      ProcRule r;
      r.defId = oit->second;
      r.spacing = std::max(1.f, num(2));
      r.minRot = num(4), r.maxRot = num(5), r.minS = num(6), r.maxS = num(7), r.minSZ = num(8), r.maxSZ = num(9);
      r.zMin = num(10), r.zMax = num(11);
      r.align = num(12) != 0;
      procBySurf[sit - surfNames.begin()].push_back((int)procRules.size());
      procRules.push_back(r);
    }
    procBase = world.instances.size();
    sa::Instance blank;
    blank.drawDist = 0;
    std::fill(blank.pos, blank.pos + 3, 0.f);
    std::fill(blank.rot, blank.rot + 9, 0.f);
    world.instances.resize(procBase + kProcSlots, blank);
    for (int i = kProcSlots - 1; i >= 0; i--) procFree.push_back(i);
    std::fprintf(stderr, "procobj: %zu rules (%d skipped), %d slots\n", procRules.size(), missing, kProcSlots);
  }
  // Scatters procobj.dat objects on the ground around the player: 4 m cells, each hashed so the same spot
  // always gets the same object; each rule's chance per cell is cell area / spacing^2.
  void updateProcObjs(int budget) {
    if (procRules.empty()) return;
    const float cell = 4.f, R = 110.f;
    sa::V3 c = player.pos;
    int cx = (int)std::floor(c.x / cell), cy = (int)std::floor(c.y / cell), rr = (int)(R / cell) + 1;
    int rays = 0;
    for (int ring = 0; ring <= rr && rays < budget; ring++)
      for (int dx = -ring; dx <= ring && rays < budget; dx++)
        for (int dy = -ring; dy <= ring && rays < budget; dy++) {
          if (std::max(std::abs(dx), std::abs(dy)) != ring || dx * dx + dy * dy > rr * rr) continue;
          int ix = cx + dx, iy = cy + dy;
          int64_t key = ((int64_t)ix << 32) ^ (uint32_t)iy;
          if (procCells.count(key)) continue;
          int& slot = procCells[key];
          slot = -1;
          uint64_t h = hash64((uint64_t)key ^ 0xC0FFEE123ULL);
          auto fr = [&](int sh) { return ((h >> sh) & 0xFFFF) / 65535.0f; };
          float x = (ix + fr(0)) * cell, y = (iy + fr(16)) * cell;
          rays++;
          sa::Hit hit = collision.raycast({x, y, c.z + 60.f}, {x, y, c.z - 60.f});
          if (!hit.hit || procBySurf[hit.material].empty() || procFree.empty()) continue;
          float pick = fr(32);
          const ProcRule* rule = nullptr;
          for (int ri : procBySurf[hit.material]) {
            float p = cell * cell / (procRules[ri].spacing * procRules[ri].spacing);
            if ((pick -= p) < 0) {
              rule = &procRules[ri];
              break;
            }
          }
          if (!rule) continue;
          uint64_t h2 = hash64(h);
          auto f2 = [&](int sh) { return ((h2 >> sh) & 0xFFFF) / 65535.0f; };
          float yaw = (rule->minRot + (rule->maxRot - rule->minRot) * f2(0)) * 0.0174533f;
          float sxy = rule->minS + (rule->maxS - rule->minS) * f2(16);
          float sz = rule->minSZ + (rule->maxSZ - rule->minSZ) * f2(32);
          float gz = c.z + 60.f - hit.t * 120.f;
          sa::V3 up = rule->align ? hit.normal : sa::V3{0, 0, 1};
          float tx = std::cos(yaw), ty = std::sin(yaw);
          float d = tx * up.x + ty * up.y;
          float ax = tx - up.x * d, ay = ty - up.y * d, az = -up.z * d;
          float al = std::sqrt(ax * ax + ay * ay + az * az);
          ax /= al, ay /= al, az /= al;
          float bx = up.y * az - up.z * ay, by = up.z * ax - up.x * az, bz = up.x * ay - up.y * ax;  // up x a
          slot = procFree.back();
          procFree.pop_back();
          sa::Instance& in = world.instances[procBase + slot];
          in.defId = rule->defId;
          in.pos[0] = x, in.pos[1] = y, in.pos[2] = gz + rule->zMin + (rule->zMax - rule->zMin) * f2(48);
          float rot[9] = {ax * sxy, ay * sxy, az * sxy, bx * sxy, by * sxy, bz * sxy, up.x * sz, up.y * sz, up.z * sz};
          std::copy(rot, rot + 9, in.rot);
          in.drawDist = std::max(40.f, world.defs[rule->defId].drawDist);
        }
    if (++procFrame % 60 == 0)
      for (auto it = procCells.begin(); it != procCells.end();) {
        int64_t key = it->first;
        float px = ((int32_t)(key >> 32) + 0.5f) * cell, py = ((int32_t)(uint32_t)key + 0.5f) * cell;
        if ((px - c.x) * (px - c.x) + (py - c.y) * (py - c.y) > (R + 30) * (R + 30)) {
          if (it->second >= 0) {
            world.instances[procBase + it->second].drawDist = 0;
            procFree.push_back(it->second);
          }
          it = procCells.erase(it);
        } else {
          ++it;
        }
      }
  }
  // True when the radar map shows green (park or lawn) at this world position.
  bool radarGreen(float x, float y) const {
    if (radarPx.empty()) return true;
    int px = (int)((x + 3000.f) / 6000.f * 1536.f), py = (int)((3000.f - y) / 6000.f * 1536.f);
    if (px < 2 || py < 2 || px >= 1534 || py >= 1534) return false;
    // The centre pixel and all four neighbours must be green, so lawn edges blurred into roads are rejected.
    static const int off[5][2] = {{0, 0}, {2, 0}, {-2, 0}, {0, 2}, {0, -2}};
    for (auto& o : off) {
      const uint8_t* c = &radarPx[((size_t)(py + o[1]) * 1536 + (px + o[0])) * 4];  // B G R A
      int b = c[0], g = c[1], r = c[2];
      if (!(g > r + 12 && g > b + 12)) return false;
    }
    return true;
  }
  static uint64_t hash64(uint64_t x) {
    x ^= x >> 33, x *= 0xff51afd7ed558ccdULL, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ULL, x ^= x >> 33;
    return x;
  }

  void updateGrass(int budget) {
    if (!walkMode || !grassOn || grassModels.empty()) return;
    const float cell = 1.15f, R = 30.f;
    sa::V3 c = player.pos;
    int cx = (int)std::floor(c.x / cell), cy = (int)std::floor(c.y / cell), rr = (int)(R / cell) + 1;
    int rays = 0;
    for (int ring = 0; ring <= rr && rays < budget; ring++)
      for (int dx = -ring; dx <= ring && rays < budget; dx++)
        for (int dy = -ring; dy <= ring && rays < budget; dy++) {
          if (std::max(std::abs(dx), std::abs(dy)) != ring) continue;
          int ix = cx + dx, iy = cy + dy;
          int64_t key = ((int64_t)ix << 32) ^ (uint32_t)iy;
          if (tufts.count(key)) continue;
          uint64_t h = hash64((uint64_t)key);
          auto fr = [&](int sh) { return ((h >> sh) & 0xFFFF) / 65535.0f; };
          Tuft t{(ix + fr(0)) * cell, (iy + fr(16)) * cell, 0, fr(32) * 6.2831853f, 0.28f + 0.30f * fr(48),
                 (uint8_t)(h % 4), false};
          rays++;
          sa::Hit hit = collision.raycast({t.x, t.y, c.z + 4.f}, {t.x, t.y, c.z - 8.f});
          if (hit.hit && hit.normal.z > 0.7f) {
            const auto& defs = plantDefs[hit.material];
            uint64_t h2 = hash64(h ^ 0x5bd1e995ULL);
            auto fr2 = [&](int sh) { return ((h2 >> sh) & 0xFFFF) / 65535.0f; };
            bool ok = false;
            if (!defs.empty()) {
              // plants.dat density is plants per square metre; one tuft cluster stands for ~4 plants.
              if (fr(24) < std::min(0.95f, plantDensity[hit.material] * cell * cell * 4.f)) {
                float pick = fr2(0) * plantDensity[hit.material];
                const PlantDef* pd = &defs.back();
                for (auto& d : defs)
                  if ((pick -= d.density) <= 0) {
                    pd = &d;
                    break;
                  }
                t.variant = (uint8_t)(4 + pd->slot * 4 + pd->model);
                t.group = (uint8_t)(pd->slot * 4 + pd->uv);
                t.scale = 0.45f * (pd->sxy + pd->varXY * fr2(16));
                t.scaleZ = 0.45f * (pd->sz + pd->varZ * fr2(32));
                float in = std::min(1.f, pd->inten + pd->varI * fr2(48));
                t.col[0] = (uint8_t)std::min(255.f, 255 * pd->r * in * 1.5f);
                t.col[1] = (uint8_t)std::min(255.f, 255 * pd->g * in * 1.5f);
                t.col[2] = (uint8_t)std::min(255.f, 255 * pd->b * in * 1.5f);
                ok = true;
              }
            } else {
              // Grass surfaces without a plants.dat cover, and flat "default" ground on lawns shown green
              // on the radar (most lawns are tagged that way in the collision data), get the lawn grass.
              ok = fr(24) < 0.75f && ((hit.normal.z > 0.75f && grassSurf[hit.material]) ||
                                      (hit.material == 0 && hit.normal.z > 0.92f && fr(40) < 0.8f && radarGreen(t.x, t.y)));
            }
            if (ok) {
              t.z = c.z + 4.f - hit.t * 12.f;
              t.valid = true;
            }
          }
          tufts[key] = t;
        }
    if (++grassFrame % 120 == 0)
      for (auto it = tufts.begin(); it != tufts.end();) {
        float dx = it->second.x - c.x, dy = it->second.y - c.y;
        if (dx * dx + dy * dy > (R + 30) * (R + 30)) it = tufts.erase(it);
        else ++it;
      }
  }

  void buildGrass() {
    grassVerts.clear();
    grassIdx.clear();
    grassIndexCount = 0;
    static std::vector<uint32_t> groupIdx[9];
    for (auto& g : groupIdx) g.clear();
    if (!walkMode || !grassOn || grassModels.empty()) return;
    const float R = 30.f;
    sa::V3 c = player.pos;
    for (auto& kv : tufts) {
      const Tuft& t = kv.second;
      if (!t.valid) continue;
      float dx = t.x - c.x, dy = t.y - c.y, d = std::sqrt(dx * dx + dy * dy);
      if (d > R) continue;
      float fade = std::clamp((R - d) / 10.f, 0.f, 1.f);
      float sc = t.scale * fade, scz = (t.scaleZ > 0 ? t.scaleZ : t.scale * 0.85f) * fade;
      if (sc < 0.05f) continue;
      const sa::ModelData& m = grassModels[t.variant];
      if (grassVerts.size() + m.verts.size() > 90000) break;
      float cs = std::cos(t.rot), sn = std::sin(t.rot);
      uint32_t base = (uint32_t)grassVerts.size();
      // Per-tuft shade so the lawn is not one flat green (vertex colour is used as the light in prelit mode).
      uint64_t hs = hash64((uint64_t)kv.first ^ 0x9e3779b97f4a7c15ULL);
      float shade = 0.50f + 0.45f * ((hs & 0xFFFF) / 65535.f), warm = ((hs >> 16) & 0xFFFF) / 65535.f;
      uint8_t cr = (uint8_t)(255 * shade * (0.80f + 0.20f * warm)), cg = (uint8_t)(255 * shade),
              cb = (uint8_t)(255 * shade * 0.65f);
      if (t.group < 8) {  // plants.dat colour, with a little per-plant brightness variation
        float k = 0.75f + 0.25f * shade;
        cr = (uint8_t)(t.col[0] * k), cg = (uint8_t)(t.col[1] * k), cb = (uint8_t)(t.col[2] * k);
      }
      for (auto& v : m.verts) {
        sa::Vertex o = v;
        o.r = cr, o.g = cg, o.b = cb, o.a = 255;
        float x = v.px * sc, y = v.py * sc;
        o.px = t.x + cs * x - sn * y;
        o.py = t.y + sn * x + cs * y;
        o.pz = t.z + v.pz * scz - 0.03f;
        grassVerts.push_back(o);
      }
      for (uint32_t i : m.indices) groupIdx[t.group].push_back(base + i);
    }
    for (int g = 0; g < 9; g++) {
      grassGroupFirst[g] = (uint32_t)grassIdx.size();
      grassGroupCount[g] = (uint32_t)groupIdx[g].size();
      grassIdx.insert(grassIdx.end(), groupIdx[g].begin(), groupIdx[g].end());
    }
    grassIndexCount = (uint32_t)grassIdx.size();
    if (!grassIndexCount) return;
    grassRing = (grassRing + 1) % 3;
    size_t vb = grassVerts.size() * sizeof(sa::Vertex), ib = grassIdx.size() * 4;
    if (!grassVB[grassRing] || grassVB[grassRing].length < vb)
      grassVB[grassRing] = [device newBufferWithLength:std::max<size_t>(vb * 2, 1 << 20) options:0];
    if (!grassIB[grassRing] || grassIB[grassRing].length < ib)
      grassIB[grassRing] = [device newBufferWithLength:std::max<size_t>(ib * 2, 1 << 20) options:0];
    std::memcpy([grassVB[grassRing] contents], grassVerts.data(), vb);
    std::memcpy([grassIB[grassRing] contents], grassIdx.data(), ib);
  }

  void initHud(const std::string& dataDir) {
    // The game's own fonts and HUD sprites.
    auto loadLooseTxd = [&](const char* rel, std::vector<sa::TextureData>& list) {
      std::string d;
      if (sa::readFile(sa::resolvePath(dataDir, rel), d)) sa::parseTxd({(const uint8_t*)d.data(), d.size()}, list, false);
    };
    std::vector<sa::TextureData> list;
    loadLooseTxd("models/fonts.txd", list);
    for (auto& t : list) {
      if (t.name == "font1") fontTex[1] = makeTexture(t);
      if (t.name == "font2") fontTex[0] = makeTexture(t);
    }
    list.clear();
    loadLooseTxd("models/hud.txd", list);
    for (auto& t : list) hudTex[t.name] = makeTexture(t);
    for (auto& f : fontProp)
      for (float& v : f) v = 27;
    std::string fd;
    if (sa::readFile(sa::resolvePath(dataDir, "data/fonts.dat"), fd)) {
      std::stringstream ss(fd);
      std::string line;
      int font = -1, idx = 0;
      bool inProp = false, wantId = false;
      while (std::getline(ss, line)) {
        size_t h = line.find('#');
        if (h != std::string::npos) line = line.substr(0, h);
        line = sa::trim(line);
        if (line.empty()) continue;
        if (line[0] == '[') {
          wantId = line == "[FONT_ID]";
          inProp = line == "[PROP]";
          idx = 0;
          continue;
        }
        if (wantId) {
          font = std::atoi(line.c_str());
          wantId = false;
          continue;
        }
        if (inProp && font >= 0 && font < 2)
          for (auto& v : sa::splitFields(line))
            if (idx < 208) fontProp[font][idx++] = (float)std::atof(v.c_str());
      }
    }
    if (!fontTex[0] || !fontTex[1] || hudTex.empty()) std::fprintf(stderr, "warning: fonts.txd / hud.txd missing\n");
    for (const char* f : {"models/fronten2.txd", "models/fronten3.txd", "models/fronten_pc.txd"}) {
      list.clear();
      loadLooseTxd(f, list);
      for (auto& t : list) feTex[t.name] = makeTexture(t);
    }
    list.clear();
    loadLooseTxd("models/txd/loadscs.txd", list);
    for (auto& t : list)  // title_pc_us and the loading screen pictures loadsc1..14 (loadsc0 is the PS2 legal screen)
      if (t.name == "title_pc_us" || (t.name.rfind("loadsc", 0) == 0 && t.name != "loadsc0")) feTex[t.name] = makeTexture(t);
    // Radar atlas: radar00..radar143, 12 x 12 tiles of 128 px, row 0 at the north edge.
    MTLTextureDescriptor* rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:1536
                                                                                 height:1536
                                                                              mipmapped:YES];
    radarTex = [device newTextureWithDescriptor:rd];
    radarPx.assign((size_t)1536 * 1536 * 4, 0);
    int loaded = 0;
    for (int i = 0; i < 144; i++) {
      char name[32];
      std::snprintf(name, sizeof name, "radar%02d.txd", i);
      sa::Span s;
      std::vector<sa::TextureData> list;
      if (!world.img.find(name, s) || !sa::parseTxd(s, list, false) || list.empty()) continue;
      const sa::TextureData& t = list[0];
      if (t.widths[0] != 128 || t.heights[0] != 128) continue;
      [radarTex replaceRegion:MTLRegionMake2D((i % 12) * 128, (i / 12) * 128, 128, 128)
                  mipmapLevel:0
                    withBytes:t.levels[0].data()
                  bytesPerRow:128 * 4];
      for (int row = 0; row < 128; row++)
        std::memcpy(&radarPx[((size_t)((i / 12) * 128 + row) * 1536 + (i % 12) * 128) * 4], &t.levels[0][(size_t)row * 128 * 4],
                    128 * 4);
      loaded++;
    }
    needMips.push_back(radarTex);
    if (loaded < 100) std::fprintf(stderr, "warning: only %d radar tiles loaded\n", loaded);
  }

  // HUD laid out like the original: the game works in a 640 x 448 space anchored to the screen edges.
  void drawHud(id<MTLRenderCommandEncoder> enc, float W, float H) {
    const float S = H / 448.f;                      // HUD units to pixels
    auto RX = [&](float u) { return W - u * S; };   // distance from the right edge
    auto nx = [&](float px) { return px / W * 2 - 1; };
    auto ny = [&](float py) { return 1 - py / H * 2; };
    auto quad = [&](std::vector<HV>& o, float x0, float y0, float x1, float y1, float u0, float v0, float u1,
                    float v1, const float* c) {
      HV a{nx(x0), ny(y0), u0, v0, c[0], c[1], c[2], c[3]}, b{nx(x1), ny(y0), u1, v0, c[0], c[1], c[2], c[3]},
          cc{nx(x1), ny(y1), u1, v1, c[0], c[1], c[2], c[3]}, d{nx(x0), ny(y1), u0, v1, c[0], c[1], c[2], c[3]};
      o.insert(o.end(), {a, b, cc, a, cc, d});
    };
    auto draw = [&](id<MTLRenderPipelineState> pso, std::vector<HV>& v, id<MTLTexture> tex) {
      if (v.empty() || (pso != hudSolidPso && !tex)) return;
      id<MTLBuffer> b = [device newBufferWithBytes:v.data() length:v.size() * sizeof(HV) options:0];
      [enc setRenderPipelineState:pso];
      [enc setVertexBuffer:b offset:0 atIndex:0];
      if (tex) {
        [enc setFragmentTexture:tex atIndex:0];
        [enc setFragmentSamplerState:samplers[8] atIndex:0];
      }
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:v.size()];
      v.clear();
    };
    // Game font text. style 0 gothic (font2 top), 1 pricedown (font1 bottom), 2 menu (font2 bottom).
    // Glyph cells are 32 x 40 texels; a glyph is 32*sx wide and 20*sy tall in HUD units.
    auto glyph = [&](int style, unsigned char ch) -> int {
      if (style == 0) return ch >= 32 && ch < 32 + 144 ? ch - 32 : 0;
      if (ch >= '0' && ch <= '9') return 144 + (ch - '0');
      if (ch == ':') return 154;
      if (ch >= 'a' && ch <= 'z') ch = (unsigned char)(ch - 32);
      if (ch >= 'A' && ch <= 'Z') return 155 + (ch - 'A');
      if (ch == '$' && style == 1) return 93;
      return ch >= 32 ? ch - 32 : 0;
    };
    auto propOf = [&](int style, int g) { return fontProp[style == 1 ? 1 : 0][std::clamp(g, 0, 207)]; };
    auto textWidth = [&](int style, const std::string& str, float sx) {
      float w = 0;
      for (unsigned char ch : str) w += (ch == ' ' ? 10.f : propOf(style, glyph(style, ch))) * sx;
      return w * S;
    };
    std::vector<HV> txt[2];
    auto addText = [&](int style, const std::string& str, float x, float y, float sx, float sy, const float* c) {
      std::vector<HV>& o = txt[style == 1 ? 1 : 0];
      for (unsigned char ch : str) {
        if (ch == ' ') {
          x += 10.f * sx * S;
          continue;
        }
        int g = glyph(style, ch);
        float u0 = (g % 16) * 32.f / 512.f, v0 = (g / 16) * 40.f / 512.f;
        quad(o, x, y, x + 32.f * sx * S, y + 20.f * sy * S, u0, v0, u0 + 32.f / 512.f, v0 + 40.f / 512.f, c);
        x += propOf(style, g) * sx * S;
      }
    };
    // Black outline the way the game draws it: the string offset in eight directions underneath.
    auto outlined = [&](int style, const std::string& str, float x, float y, float sx, float sy, const float* c,
                        float outline) {
      const float black[4] = {0, 0, 0, c[3]};
      float o = outline * S;
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
          if (dx || dy) addText(style, str, x + dx * o, y + dy * o, sx, sy, black);
      addText(style, str, x, y, sx, sy, c);
    };
    [enc setDepthStencilState:depthOff];
    [enc setCullMode:MTLCullModeNone];
    std::vector<HV> solid, img;
    // ---- radar, bottom-left ----
    float rad = 41.f * S;
    float cx = 40.f * S + rad + 4.f * S, cy = H - 104.f * S + rad - 4.f * S;
    float fwd[2] = {std::cos(cam.yaw), std::sin(cam.yaw)};
    struct MapU {
      float c[4], d[4];
    } mu;
    sa::V3 centre = walkMode ? player.pos : sa::V3{cam.pos[0], cam.pos[1], cam.pos[2]};
    mu.c[0] = centre.x, mu.c[1] = centre.y, mu.c[2] = 180.f, mu.c[3] = 0;
    mu.d[0] = fwd[0], mu.d[1] = fwd[1], mu.d[2] = fwd[1], mu.d[3] = -fwd[0];
    {
      std::vector<HV> m;
      const float white[4] = {1, 1, 1, 1};
      quad(m, cx - rad, cy - rad, cx + rad, cy + rad, 0, 0, 1, 1, white);
      id<MTLBuffer> b = [device newBufferWithBytes:m.data() length:m.size() * sizeof(HV) options:0];
      [enc setRenderPipelineState:hudMapPso];
      [enc setVertexBuffer:b offset:0 atIndex:0];
      [enc setFragmentBytes:&mu length:sizeof mu atIndex:1];
      [enc setFragmentTexture:radarTex atIndex:0];
      [enc setFragmentSamplerState:samplers[8] atIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    const float white[4] = {1, 1, 1, 1};
    // Ring: radardisc is the top-left quarter, mirrored into the other three.
    if (id<MTLTexture> disc = hudTex["radardisc"]) {
      float R = rad * 1.09f;
      quad(img, cx - R, cy - R, cx, cy, 0, 0, 1, 1, white);
      quad(img, cx, cy - R, cx + R, cy, 1, 0, 0, 1, white);
      quad(img, cx - R, cy, cx, cy + R, 0, 1, 1, 0, white);
      quad(img, cx, cy, cx + R, cy + R, 1, 1, 0, 0, white);
      draw(hudImgPso, img, disc);
    }
    // Player blip, rotated by the body's heading relative to the camera (the map turns with the camera).
    if (id<MTLTexture> ctr = hudTex["radar_centre"]) {
      float rel = walkMode ? (player.heading - cam.yaw) : 0.f;
      float c = std::cos(-rel), s = std::sin(-rel), h = 7.f * S;
      float corners[4][2] = {{-h, -h}, {h, -h}, {h, h}, {-h, h}}, uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
      HV v[4];
      for (int i = 0; i < 4; i++) {
        float x = corners[i][0] * c - corners[i][1] * s, y = corners[i][0] * s + corners[i][1] * c;
        v[i] = HV{nx(cx + x), ny(cy + y), uv[i][0], uv[i][1], 1, 1, 1, 1};
      }
      img.insert(img.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
      draw(hudImgPso, img, ctr);
    }
    // North blip on the rim.
    if (id<MTLTexture> north = hudTex["radar_north"]) {
      float ndx = -fwd[0], ndy = fwd[1];
      float bx = cx + ndx * rad, by = cy - ndy * rad, h = 6.f * S;
      quad(img, bx - h, by - h, bx + h, by + h, 0, 0, 1, 1, white);
      draw(hudImgPso, img, north);
    }
    // ---- top-right block: weapon icon, clock, health, money, wanted stars ----
    if (id<MTLTexture> fist = hudTex["fist"]) {
      quad(img, RX(32.f + 109.f + 62.f), 20.f * S, RX(32.f + 109.f + 4.f), 78.f * S, 0, 0, 1, 1, white);
      draw(hudImgPso, img, fist);
    }
    char buf[64];
    int hh = (int)clockHours, mmn = (int)((clockHours - std::floor(clockHours)) * 60);
    std::snprintf(buf, sizeof buf, "%02d:%02d", hh, mmn);
    const float clockCol[4] = {0.88f, 0.88f, 0.88f, 1};
    outlined(1, buf, RX(32.f) - textWidth(1, buf, 0.55f), 22.f * S, 0.55f, 1.1f, clockCol, 1.0f);
    auto bar = [&](float rightU, float topU, float widthU, float value, const float* fill, const float* back) {
      float x0 = RX(rightU + widthU), x1 = RX(rightU), y0 = topU * S, y1 = (topU + 9.f) * S, b = 1.5f * S;
      const float black[4] = {0, 0, 0, 1};
      quad(solid, x0 - b, y0 - b, x1 + b, y1 + b, 0, 0, 0, 0, black);
      quad(solid, x0, y0, x1, y1, 0, 0, 0, 0, back);
      quad(solid, x0, y0, x0 + (x1 - x0) * std::clamp(value, 0.f, 1.f), y1, 0, 0, 0, 0, fill);
    };
    if (stats.armour > 0) {
      const float af[4] = {0.88f, 0.88f, 0.88f, 1}, ab[4] = {0.35f, 0.35f, 0.35f, 1};
      bar(32.f, 48.f, 62.f, stats.armour / 100.f, af, ab);
    }
    const float hf[4] = {0.706f, 0.098f, 0.114f, 1}, hb[4] = {0.27f, 0.04f, 0.05f, 1};
    bar(32.f, 77.f, 109.f, stats.health / 100.f, hf, hb);
    draw(hudSolidPso, solid, nil);
    std::snprintf(buf, sizeof buf, "$%08d", std::max(0, stats.money));
    const float moneyCol[4] = {0.212f, 0.408f, 0.173f, 1};
    outlined(1, buf, RX(32.f) - textWidth(1, buf, 0.55f), 89.f * S, 0.55f, 1.1f, moneyCol, 1.0f);
    if (stats.wanted > 0) {
      std::string stars(std::min(stats.wanted, 6), ']');
      const float gold[4] = {0.565f, 0.384f, 0.063f, 1};
      outlined(0, stars, RX(32.f) - textWidth(0, stars, 0.6f), 114.f * S, 0.6f, 1.2f, gold, 1.f);
    }
    // ---- area name, bottom-right, fading out ----
    if (zoneTimer > 0 && !zoneText.empty()) {
      float a = std::min(1.f, std::min(zoneTimer, 4.5f - zoneTimer) * 2.f);
      const float zc[4] = {0.86f, 0.86f, 0.86f, a};
      outlined(0, zoneText, RX(32.f) - textWidth(0, zoneText, 1.2f), H - 70.f * S, 1.2f, 1.9f, zc, 1.5f);
    }
    if (vehTimer > 0 && !vehText.empty()) {
      float a = std::min(1.f, std::min(vehTimer, 3.5f - vehTimer) * 2.f);
      const float vc[4] = {0.32f, 0.65f, 0.42f, a};
      outlined(0, vehText, RX(32.f) - textWidth(0, vehText, 1.1f), H - 102.f * S, 1.1f, 1.8f, vc, 1.5f);
    }
    // ---- radio station name, top centre, while tuning ----
    if (radioTimer > 0 && !radioText.empty()) {
      float a = std::min(1.f, radioTimer * 2.f);
      const float rc[4] = {0.565f, 0.384f, 0.063f, a};
      outlined(0, radioText, W * 0.5f - textWidth(0, radioText, 1.0f) * 0.5f, 22.f * S, 1.0f, 1.6f, rc, 1.5f);
    }
    draw(hudTextPso, txt[0], fontTex[0]);
    draw(hudTextPso, txt[1], fontTex[1]);
  }
  // ---- frontend: title screen, main and pause menus (text from american.gxt) ----
  std::string gxt(const char* key, const char* fallback) {
    std::string t = pop.text.get(key);
    return t.empty() ? fallback : t;
  }
  struct Item {
    std::string label, value;
    bool enabled = true;
    int slider = -1;  // 0..10 when the item is a slider
  };
  std::vector<Item> menuItems() {
    auto onoff = [&](bool v) { return v ? gxt("FEM_ON", "ON") : gxt("FEM_OFF", "OFF"); };
    std::vector<Item> it;
    switch (page) {
      case Page::Main:
        it = {{gxt("FEP_STG", "Start Game")}, {gxt("FEP_OPT", "Options")}, {gxt("FEP_QUI", "Quit Game")}};
        break;
      case Page::Pause:
        it = {{gxt("FEP_RES", "Resume")}, {gxt("FEH_MAP", "Map")}, {gxt("FEH_SGA", "Start New Game")},
              {gxt("FEP_OPT", "Options")}, {gxt("FEP_QUI", "Quit Game")}};
        break;
      case Page::StartGame:
        it = {{gxt("FES_NGA", "New Game")}, {gxt("FES_LOA", "Load Game"), "", anySave()}, {gxt("FEDS_TB", "Back")}};
        break;
      case Page::LoadGame:
      case Page::SaveGame:
        for (int i = 0; i < kSlots; i++) {
          SaveData d;
          bool ok = readSlot(i, d);
          Item e{std::to_string(i + 1) + "  " + (ok ? (d.zone.empty() ? "SAN ANDREAS" : d.zone) : "SLOT EMPTY"),
                 ok ? d.when : "", ok || page == Page::SaveGame};
          it.push_back(e);
        }
        it.push_back({page == Page::SaveGame ? "CANCEL" : gxt("FEDS_TB", "Back")});
        break;
      case Page::Options:
        it = {{gxt("FEO_DIS", "Display Setup")}, {gxt("FEO_CON", "Controller Setup")}, {gxt("FEO_AUD", "Audio Setup")},
              {gxt("FEDS_TB", "Back")}};
        break;
      case Page::Audio: {
        Item m{gxt("FEA_MUS", "Radio")};
        m.slider = (int)std::lround(radioVolume * 10);
        Item f{gxt("FEA_SFX", "SFX")};
        f.slider = (int)std::lround(sfxVolume * 10);
        it = {m, f, {gxt("FEA_RSS", "Radio station"), stationName(radio.station()), driving}, {gxt("FEDS_TB", "Back")}};
        break;
      }
      case Page::Display: {
        Item b{gxt("FED_BRI", "Brightness")};
        b.slider = (int)std::lround((brightness - 0.5f) / 1.0f * 10);
        Item d{gxt("FEM_LOD", "Draw Distance")};
        d.slider = (int)std::lround((drawScale - 0.4f) / 2.6f * 10);
        it = {b,
              d,
              {gxt("FEM_FRM", "Frame Limiter"), onoff(frameLimit)},
              {gxt("FED_HUD", "HUD Mode"), onoff(hudOn)},
              {"GRASS", onoff(grassOn)},
              {"PEDESTRIANS", onoff(pedsOn)},
              {"PARKED CARS", onoff(carsOn)},
              {gxt("FEDS_TB", "Back")}};
        break;
      }
      case Page::Controls:
        // Game controls first; the debug toggles sit on F5-F10 / Control+key so they never shadow a game key.
        it = {{"W A S D", "MOVE / DRIVE", false},      {"MOUSE", "LOOK", false},
              {"SHIFT", "SPRINT", false},              {"OPTION", "WALK", false},
              {"SPACE", "JUMP / HANDBRAKE", false},    {"F / ENTER", "ENTER / EXIT CAR", false},
              {"H", "HORN", false},                    {"R / WHEEL", "RADIO STATION", false},
              {"ESC", "PAUSE MENU", false},            {"DEBUG KEYS", "", false},
              {"F5 / CTRL+H", "HUD ON / OFF", false},  {"F6 / CTRL+G", "GRASS ON / OFF", false},
              {"F7 / CTRL+P", "PEDESTRIANS ON / OFF", false}, {"F8 / CTRL+V", "PARKED CARS ON / OFF", false},
              {"F9 / CTRL+T", "FREEZE CLOCK", false},  {"F10 / CTRL+0", "FREE CAMERA", false},
              {"CTRL+1 - 5", "TELEPORT", false},       {"CTRL+BRACKETS", "DRAW DISTANCE", false},
              {"CTRL+, .", "TIME OF DAY", false},      {gxt("FEDS_TB", "Back")}};
        break;
      case Page::ConfirmQuit:
      case Page::ConfirmNew:
        it = {{gxt("FEM_NO", "No")}, {gxt("FEM_YES", "Yes")}};
        break;
      default:
        break;
    }
    return it;
  }
  std::string pageTitle() {
    switch (page) {
      case Page::Main: return gxt("FEM_MM", "Main Menu");
      case Page::Pause: return gxt("FEM_MM", "Main Menu");
      case Page::StartGame: return gxt("FEN_STA", "Start Game");
      case Page::Options: return gxt("FEP_OPT", "Options");
      case Page::Audio: return gxt("FEH_AUD", "Audio");
      case Page::Display: return gxt("FEH_DIS", "Display");
      case Page::Controls: return gxt("FEH_CON", "Controller");
      case Page::Map: return gxt("FEH_MAP", "Map");
      case Page::ConfirmQuit: return gxt("FEP_QUI", "Quit Game");
      case Page::ConfirmNew: return gxt("FEH_SGA", "Start New Game");
      case Page::LoadGame: return gxt("FES_LOA", "Load Game");
      case Page::SaveGame: return "SAVE GAME";
      default: return "";
    }
  }
  void openMenu(Page p) {
    inMenu = true;
    pageStack.clear();
    page = p;
    sel = 0;
    pageTime = 0;
  }
  void goPage(Page p) {
    pageStack.push_back(page);
    page = p;
    sel = 0;
    pageTime = 0;
    mapZoom = 1, mapPan[0] = mapPan[1] = 0;
  }
  void goBack() {
    if (pageStack.empty()) {
      if (page == Page::Pause || page == Page::SaveGame) resumeGame();
      return;
    }
    page = pageStack.back();
    pageStack.pop_back();
    sel = 0;
    pageTime = 0;
  }
  void resumeGame() {
    inMenu = false;
    wantCapture = true;
  }
  // ---- save games: 8 slots of plain key=value text, like the original's 8 GTASAsf files ----
  static constexpr int kSlots = 8;
  struct SaveData {
    float x = 0, y = 0, z = 0, heading = 0, camYaw = 0, hours = 12;
    float health = 100, armour = 0;
    int money = 0, wanted = 0;
    std::string zone, when;
  };
  static std::string saveDir() {
    const char* home = std::getenv("HOME");
    return std::string(home ? home : ".") + "/Library/Application Support/SANative";
  }
  static std::string slotPath(int i) { return saveDir() + "/GTASAsf" + std::to_string(i + 1) + ".txt"; }
  static bool readSlot(int i, SaveData& d) {
    std::ifstream f(slotPath(i));
    if (!f) return false;
    std::string line;
    bool magic = false;
    while (std::getline(f, line)) {
      if (line == "SANATIVE-SAVE 1") magic = true;
      size_t eq = line.find('=');
      if (eq == std::string::npos) continue;
      std::string k = line.substr(0, eq), v = line.substr(eq + 1);
      float fv = (float)std::atof(v.c_str());
      if (k == "pos") std::sscanf(v.c_str(), "%f %f %f", &d.x, &d.y, &d.z);
      else if (k == "heading") d.heading = fv;
      else if (k == "camyaw") d.camYaw = fv;
      else if (k == "hours") d.hours = std::fmod(std::max(0.f, fv), 24.f);
      else if (k == "health") d.health = std::clamp(fv, 0.f, 200.f);
      else if (k == "armour") d.armour = std::clamp(fv, 0.f, 200.f);
      else if (k == "money") d.money = std::atoi(v.c_str());
      else if (k == "wanted") d.wanted = std::clamp(std::atoi(v.c_str()), 0, 6);
      else if (k == "zone") d.zone = v;
      else if (k == "when") d.when = v;
    }
    // Reject damaged files and positions outside the map.
    return magic && std::fabs(d.x) <= 3000 && std::fabs(d.y) <= 3000 && d.z > -100 && d.z < 2000;
  }
  bool anySave() const {
    SaveData d;
    for (int i = 0; i < kSlots; i++)
      if (readSlot(i, d)) return true;
    return false;
  }
  bool writeSlot(int i) {
    std::error_code ec;
    std::filesystem::create_directories(saveDir(), ec);
    char when[64];
    std::time_t t = std::time(nullptr);
    std::strftime(when, sizeof when, "%d %b %Y %H:%M", std::localtime(&t));
    std::string tmp = slotPath(i) + ".tmp";
    {
      std::ofstream f(tmp, std::ios::trunc);
      if (!f) return false;
      f << "SANATIVE-SAVE 1\n";
      f << "pos=" << player.pos.x << " " << player.pos.y << " " << player.pos.z << "\n";
      f << "heading=" << player.heading << "\ncamyaw=" << cam.yaw << "\nhours=" << clockHours << "\n";
      f << "health=" << stats.health << "\narmour=" << stats.armour << "\nmoney=" << stats.money << "\nwanted=" << stats.wanted
        << "\n";
      f << "zone=" << zoneText << "\nwhen=" << when << "\n";
      if (!f) return false;
    }
    std::filesystem::rename(tmp, slotPath(i), ec);  // atomic replace: a crash never leaves half a save
    return !ec;
  }
  void loadSlot(int i) {
    SaveData d;
    if (!readSlot(i, d)) return;
    newGame();
    player.pos = {d.x, d.y, d.z + 0.05f};
    player.heading = d.heading;
    cam.yaw = d.camYaw;
    clockHours = d.hours;
    stats.health = d.health, stats.armour = d.armour, stats.money = d.money, stats.wanted = d.wanted;
    saveArmed = false;  // loaded on top of the save point: don't reopen the save menu at once
  }
  // The save pickup on CJ's front steps (Grove Street), drawn with the game's pickupsave model.
  static constexpr float kSaveX = 2495.0f, kSaveY = -1688.4f;
  float saveZ = 0, saveSpin = 0;
  bool saveArmed = true, saveZKnown = false;
  void updateSavePoint(float dt) {
    saveSpin += dt * 2.0f;
    if (!saveZKnown) {
      sa::Hit h;
      float gz;
      if (groundAt(kSaveX, kSaveY, 40.f, 0.f, h, gz)) saveZ = gz, saveZKnown = true;
    }
    if (models[1277].state == 0 && world.defs.count(1277)) loadModel(1277);
    float dx = player.pos.x - kSaveX, dy = player.pos.y - kSaveY;
    bool near = !driving && dx * dx + dy * dy < 1.0f && std::fabs(player.pos.z - saveZ) < 1.5f;
    if (near && saveArmed) {
      saveArmed = false;
      openMenu(Page::SaveGame);
      uiSound(14, 59);  // the original's "info" chime
    } else if (!near && dx * dx + dy * dy > 4.0f) {
      saveArmed = true;
    }
  }
  void newGame() {
    // A new game starts on Grove Street in front of CJ's house.
    player = sa::Player();
    sa::Hit h = collision.raycast({2495, -1687, 1200}, {2495, -1687, -100});
    player.pos = {2495, -1687, h.hit ? 1200 - h.t * 1300 + 0.05f : 14.f};
    cam.yaw = 1.5708f - 3.1416f, cam.pitch = -0.2f;
    clockHours = 12.0f;
    stats = Stats();
    walkMode = true;
    driving = false;
    coasting = false;
    vehTimer = 0;
    peds.clear();
    traffic.clear();
    populateNow = true;
    gameStarted = true;
    zoneLabel.clear();
    beginLoading();  // loading screen until the start area has streamed in, then resumeGame()
  }
  void activate(int i) {
    auto items = menuItems();
    if (i < 0 || i >= (int)items.size() || !items[i].enabled) return;
    switch (page) {
      case Page::Main:
        if (i == 0) goPage(Page::StartGame);
        if (i == 1) goPage(Page::Options);
        if (i == 2) goPage(Page::ConfirmQuit);
        break;
      case Page::Pause:
        if (i == 0) resumeGame();
        if (i == 1) goPage(Page::Map);
        if (i == 2) goPage(Page::ConfirmNew);
        if (i == 3) goPage(Page::Options);
        if (i == 4) goPage(Page::ConfirmQuit);
        break;
      case Page::StartGame:
        if (i == 0) newGame();
        if (i == 1) goPage(Page::LoadGame);
        if (i == 2) goBack();
        break;
      case Page::LoadGame:
        if (i == kSlots) goBack();
        else loadSlot(i);
        break;
      case Page::SaveGame:
        if (i == kSlots) goBack();
        else if (writeSlot(i)) sel = kSlots;  // the slot now shows this save; Cancel closes
        break;
      case Page::Options:
        if (i == 0) goPage(Page::Display);
        if (i == 1) goPage(Page::Controls);
        if (i == 2) goPage(Page::Audio);
        if (i == 3) goBack();
        break;
      case Page::Audio:
        if (i <= 1) adjust(i, 1);
        if (i == 2) adjust(i, 1);
        if (i == 3) goBack();
        break;
      case Page::Display:
        if (i <= 1) adjust(i, 1);
        if (i == 2) frameLimit = !frameLimit;
        if (i == 3) hudOn = !hudOn;
        if (i == 4) grassOn = !grassOn;
        if (i == 5) pedsOn = !pedsOn;
        if (i == 6) carsOn = !carsOn;
        if (i == 7) goBack();
        break;
      case Page::Controls:
        goBack();
        break;
      case Page::ConfirmQuit:
        if (i == 0) goBack();
        else wantQuit = true;
        break;
      case Page::ConfirmNew:
        if (i == 0) goBack();
        else newGame();
        break;
      default:
        break;
    }
  }
  void adjust(int i, int dir) {
    if (page == Page::Audio) {
      if (i == 0) radioVolume = std::clamp(radioVolume + dir * 0.1f, 0.f, 1.f);
      if (i == 1) {
        sfxVolume = std::clamp(sfxVolume + dir * 0.1f, 0.f, 1.f);
        mixer.setBusVolumes(sfxVolume, radioVolume);
        sfxPlay(60, 8, 0.5f, 1, sa::kBusFrontend);  // the original's volume test beep
      }
      if (i == 2 && driving) {
        radioCooldown = 0;
        nextStation(dir);
      }
      return;
    }
    if (page != Page::Display) return;
    if (i == 0) brightness = std::clamp(brightness + dir * 0.1f, 0.5f, 1.5f);
    else if (i == 1) drawScale = std::clamp(drawScale + dir * 0.26f, 0.4f, 3.0f);
    else if (i >= 2 && i <= 6) activate(i);
  }
  // Keyboard: arrows/WASD move, Enter/Space select, Esc/Backspace back. Returns true when handled.
  bool menuKey(unsigned short k) {
    if (!inMenu) return false;
    if (page == Page::Title) {
      page = Page::Main, sel = 0, pageTime = 0;
      uiSound(6);
      return true;
    }
    auto items = menuItems();
    int n = (int)items.size();
    auto step = [&](int d) {
      for (int t = 0; t < n; t++) {
        sel = (sel + d + n) % n;
        if (items[sel].enabled) break;
      }
    };
    if (page == Page::Map) {
      if (k == 53 || k == 51 || k == 36) goBack();
      if (k == 24 || k == 69) mapZoom = std::min(6.f, mapZoom * 1.25f);   // = +
      if (k == 27 || k == 78) mapZoom = std::max(1.f, mapZoom / 1.25f);   // - 
      float st = 0.08f / mapZoom;
      if (k == 126 || k == 13) mapPan[1] -= st;
      if (k == 125 || k == 1) mapPan[0] += 0, mapPan[1] += st;
      if (k == 123 || k == 0) mapPan[0] -= st;
      if (k == 124 || k == 2) mapPan[0] += st;
      return true;
    }
    if (n == 0) return true;
    int was = sel;
    if (k == 126 || k == 13) step(-1);
    else if (k == 125 || k == 1) step(1);
    else if (k == 123 || k == 0 || k == 124 || k == 2) {
      if (sel < n && (items[sel].slider >= 0 || page == Page::Audio || page == Page::Display)) uiSound(4);
      adjust(sel, k == 123 || k == 0 ? -1 : 1);
    } else if (k == 36 || k == 49 || k == 76) {
      bool ok = sel < n && items[sel].enabled;
      bool back = ok && sel == n - 1 && page != Page::Pause && page != Page::Main && page != Page::ConfirmQuit && page != Page::ConfirmNew;
      uiSound(!ok ? 2 : back ? 0 : 6);
      activate(sel);
    } else if (k == 53 || k == 51) {
      uiSound(0);
      goBack();
    }
    if (sel != was && (k == 126 || k == 13 || k == 125 || k == 1)) uiSound(4);
    return true;
  }
  void menuClick() {
    if (!inMenu) return;
    if (page == Page::Title) {
      page = Page::Main, sel = 0, pageTime = 0;
      uiSound(6);
      return;
    }
    for (size_t i = 0; i < itemRects.size(); i++)
      if (mouseY >= itemRects[i].y0 && mouseY < itemRects[i].y1) {
        sel = (int)i;
        auto items = menuItems();
        if (i < items.size() && items[i].slider >= 0) {
          uiSound(4);
          adjust((int)i, mouseX > lastW * 0.6f ? 1 : -1);
        } else {
          uiSound(i < items.size() && items[i].enabled ? 6 : 2);
          activate((int)i);
        }
        return;
      }
  }
  void menuHover() {
    for (size_t i = 0; i < itemRects.size(); i++)
      if (mouseY >= itemRects[i].y0 && mouseY < itemRects[i].y1) {
        auto items = menuItems();
        if (i < items.size() && items[i].enabled && sel != (int)i) sel = (int)i, uiSound(4);
      }
  }
  float lastW = 1600, lastH = 900;
  void tickMenu(float dt) {
    menuTime += dt;
    pageTime += dt;
    if (page == Page::Title && pageTime > kTitleSecs) page = Page::Main, pageTime = 0;
  }
  // Title (copyright) screen: like the original's 50-frame fade in, 200-frame hold, 50-frame fade out at 60 Hz.
  static constexpr float kTitleSecs = 5.0f, kTitleFade = 0.8f;
  // Memoryless R32Float target holding camera distance of opaque pixels; water
  // reads it in-tile for the shoreline fade. Every pass using the shared
  // pipelines needs it attached because the pipelines declare it.
  id<MTLTexture> sceneDistTex;
  void attachSceneDist(MTLRenderPassDescriptor* rp) {
    id<MTLTexture> c = rp.colorAttachments[0].texture;
    if (!sceneDistTex || sceneDistTex.width != c.width || sceneDistTex.height != c.height) {
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                    width:c.width
                                                                                   height:c.height
                                                                                mipmapped:NO];
      td.usage = MTLTextureUsageRenderTarget;
      td.storageMode = MTLStorageModeMemoryless;
      sceneDistTex = [device newTextureWithDescriptor:td];
    }
    rp.colorAttachments[1].texture = sceneDistTex;
    rp.colorAttachments[1].loadAction = MTLLoadActionClear;
    rp.colorAttachments[1].clearColor = MTLClearColorMake(1e6, 0, 0, 0);
    rp.colorAttachments[1].storeAction = MTLStoreActionDontCare;
  }
  void encodeMenu(id<MTLCommandBuffer> cb, MTLRenderPassDescriptor* rp) {
    attachSceneDist(rp);
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 0.0;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    if (!needMips.empty()) {
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      for (auto& t : needMips) [bl generateMipmapsForTexture:t];
      [bl endEncoding];
      needMips.clear();
    }
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    float W = (float)rp.colorAttachments[0].texture.width, H = (float)rp.colorAttachments[0].texture.height;
    lastW = W, lastH = H;
    drawMenu(enc, W, H);
    [enc endEncoding];
  }
  void drawMenu(id<MTLRenderCommandEncoder> enc, float W, float H) {
    const float S = H / 448.f;
    auto nx = [&](float px) { return px / W * 2 - 1; };
    auto ny = [&](float py) { return 1 - py / H * 2; };
    auto quad = [&](std::vector<HV>& o, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1,
                    const float* c) {
      HV a{nx(x0), ny(y0), u0, v0, c[0], c[1], c[2], c[3]}, b{nx(x1), ny(y0), u1, v0, c[0], c[1], c[2], c[3]},
          cc{nx(x1), ny(y1), u1, v1, c[0], c[1], c[2], c[3]}, d{nx(x0), ny(y1), u0, v1, c[0], c[1], c[2], c[3]};
      o.insert(o.end(), {a, b, cc, a, cc, d});
    };
    auto draw = [&](id<MTLRenderPipelineState> pso, std::vector<HV>& v, id<MTLTexture> tex) {
      if (v.empty() || (pso != hudSolidPso && !tex)) {
        v.clear();
        return;
      }
      id<MTLBuffer> b = [device newBufferWithBytes:v.data() length:v.size() * sizeof(HV) options:0];
      [enc setRenderPipelineState:pso];
      [enc setVertexBuffer:b offset:0 atIndex:0];
      if (tex) {
        [enc setFragmentTexture:tex atIndex:0];
        [enc setFragmentSamplerState:samplers[8] atIndex:0];
      }
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:v.size()];
      v.clear();
    };
    auto glyph = [&](int style, unsigned char ch) -> int {
      if (style == 0) return ch >= 32 && ch < 32 + 144 ? ch - 32 : 0;
      if (ch >= '0' && ch <= '9') return 144 + (ch - '0');
      if (ch == ':') return 154;
      if (ch >= 'a' && ch <= 'z') ch = (unsigned char)(ch - 32);
      if (ch >= 'A' && ch <= 'Z') return 155 + (ch - 'A');
      return ch >= 32 ? ch - 32 : 0;
    };
    auto propOf = [&](int style, int g) { return fontProp[style == 1 ? 1 : 0][std::clamp(g, 0, 207)]; };
    auto textWidth = [&](int style, const std::string& str, float sx) {
      float w = 0;
      for (unsigned char ch : str) w += (ch == ' ' ? 12.f : propOf(style, glyph(style, ch))) * sx;
      return w * S;
    };
    std::vector<HV> txt[2];
    auto addText = [&](int style, const std::string& str, float x, float y, float sx, float sy, const float* c) {
      std::vector<HV>& o = txt[style == 1 ? 1 : 0];
      for (unsigned char ch : str) {
        if (ch == ' ') {
          x += 12.f * sx * S;
          continue;
        }
        int g = glyph(style, ch);
        float u0 = (g % 16) * 32.f / 512.f, v0 = (g / 16) * 40.f / 512.f;
        quad(o, x, y, x + 32.f * sx * S, y + 20.f * sy * S, u0, v0, u0 + 32.f / 512.f, v0 + 40.f / 512.f, c);
        x += propOf(style, g) * sx * S;
      }
    };
    auto outlined = [&](int style, const std::string& str, float x, float y, float sx, float sy, const float* c, float ol) {
      const float black[4] = {0, 0, 0, c[3]};
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
          if (dx || dy) addText(style, str, x + dx * ol * S, y + dy * ol * S, sx, sy, black);
      addText(style, str, x, y, sx, sy, c);
    };
    auto flushText = [&] {
      draw(hudTextPso, txt[0], fontTex[0]);
      draw(hudTextPso, txt[1], fontTex[1]);
    };
    // The game's mouse pointer (fronten_pc.txd). mouseX < 0 while the mouse is outside the view; the
    // macOS cursor is hidden over the view while a menu is up (syncCursor), so this is the only pointer.
    auto drawPointer = [&] {
      if (mouseX < 0) return;
      if (id<MTLTexture> m = feTex["mouse"]) {
        const float c[4] = {1, 1, 1, 1};
        std::vector<HV> p;
        quad(p, mouseX, mouseY, mouseX + 16.f * S, mouseY + 16.f * S, 0, 0, 1, 1, c);
        draw(hudImgPso, p, m);
      }
    };
    [enc setDepthStencilState:depthOff];
    [enc setCullMode:MTLCullModeNone];
    std::vector<HV> img, solid;
    float fadeIn = std::min(1.f, pageTime * 3.f);
    itemRects.clear();
    // ---- title screen ----
    if (page == Page::Title) {
      float a = std::min(1.f, std::min(pageTime, kTitleSecs - pageTime) / kTitleFade);
      const float c[4] = {1, 1, 1, std::max(0.f, a)};
      float side = std::min(W, H * 4.f / 3.f), hh = side * 0.75f;  // the art is authored for a 4:3 screen
      quad(img, (W - side) / 2, (H - hh) / 2, (W + side) / 2, (H + hh) / 2, 0, 0, 1, 1, c);
      draw(hudImgPso, img, feTex["title_pc_us"]);
      return;
    }
    // ---- background art: a different picture per page, like the original ----
    const char* art = "back8";
    switch (page) {
      case Page::Pause: art = "back2"; break;
      case Page::StartGame: case Page::LoadGame: case Page::SaveGame: art = "back3"; break;
      case Page::Options: case Page::Audio: art = "back4"; break;
      case Page::Display: art = "back5"; break;
      case Page::Controls: art = "back6"; break;
      case Page::ConfirmQuit: case Page::ConfirmNew: art = "back7"; break;
      default: break;
    }
    if (page != Page::Map) {
      const float c[4] = {1, 1, 1, fadeIn};
      if (std::string(art) == "back8") {
        // Main menu: the Vinewood sign across the top (512 x 256).
        float w = W, h = W * 0.5f;
        if (h > H * 0.75f) h = H * 0.75f, w = h * 2;
        quad(img, (W - w) / 2, H * 0.06f, (W + w) / 2, H * 0.06f + h, 0, 0, 1, 1, c);
      } else {
        float side = H * 0.92f;
        quad(img, W - side - H * 0.04f, H * 0.04f, W - H * 0.04f, H * 0.04f + side, 0, 0, 1, 1, c);
      }
      draw(hudImgPso, img, feTex[art]);
    }
    const float white[4] = {1, 1, 1, fadeIn};
    const float dim[4] = {0.55f, 0.62f, 0.71f, fadeIn};
    const float off[4] = {0.35f, 0.38f, 0.42f, fadeIn};
    const float gold[4] = {0.83f, 0.70f, 0.42f, fadeIn};
    // ---- map page ----
    if (page == Page::Map) {
      float side = std::min(W, H) * 0.86f * mapZoom;
      float cx = W / 2 - mapPan[0] * side, cy = H / 2 - mapPan[1] * side;
      const float c[4] = {1, 1, 1, 1};
      quad(img, cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2, 0, 0, 1, 1, c);
      draw(hudImgPso, img, radarTex);
      // Player blip.
      float px = cx + (player.pos.x / 6000.f) * side, py = cy - (player.pos.y / 6000.f) * side;
      if (id<MTLTexture> ctr = hudTex["radar_centre"]) {
        float h = 9.f * S, a = -(player.heading - 1.5708f);
        float co = std::cos(a), si = std::sin(a);
        float cr[4][2] = {{-h, -h}, {h, -h}, {h, h}, {-h, h}}, uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        HV v[4];
        for (int i = 0; i < 4; i++) {
          float x = cr[i][0] * co - cr[i][1] * si, y = cr[i][0] * si + cr[i][1] * co;
          v[i] = HV{nx(px + x), ny(py + y), uv[i][0], uv[i][1], 1, 1, 1, 1};
        }
        img.insert(img.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
        draw(hudImgPso, img, ctr);
      }
      outlined(0, pageTitle(), 30.f * S, 18.f * S, 1.3f, 2.4f, white, 1.2f);
      std::string zn = zoneText.empty() ? "" : zoneText;
      if (!zn.empty()) outlined(2, zn, 32.f * S, H - 40.f * S, 0.6f, 1.2f, white, 1.f);
      outlined(2, "+ -  ZOOM    ARROWS  MOVE    ESC  BACK", W - 32.f * S - textWidth(2, "+ -  ZOOM    ARROWS  MOVE    ESC  BACK", 0.45f),
               H - 30.f * S, 0.45f, 0.9f, dim, 0.8f);
      flushText();
      drawPointer();
      return;
    }
    // ---- header and items ----
    if (page != Page::Main) outlined(0, pageTitle(), 30.f * S, 18.f * S, 1.3f, 2.4f, white, 1.2f);
    auto items = menuItems();
    bool confirm = page == Page::ConfirmQuit || page == Page::ConfirmNew;
    float y = page == Page::Main ? 262.f * S : 120.f * S;
    if (confirm) {
      std::string q = page == Page::ConfirmQuit
                          ? gxt("FEQ_SRE", "Are you sure you want to quit?")
                          : std::string("Start a new game? Progress since the last save will be lost.");
      // Word-wrap the question into lines that fit the left half.
      std::vector<std::string> lines;
      std::string line, word;
      std::stringstream ss(q);
      while (ss >> word) {
        std::string t = line.empty() ? word : line + " " + word;
        if (textWidth(2, t, 0.55f) > W * 0.48f && !line.empty()) lines.push_back(line), line = word;
        else line = t;
      }
      if (!line.empty()) lines.push_back(line);
      for (auto& l : lines) {
        outlined(2, l, 40.f * S, y, 0.55f, 1.1f, gold, 1.f);
        y += 24.f * S;
      }
      y += 20.f * S;
    }
    float rowH = (page == Page::Main ? 34.f : 27.f) * S;
    float sx = page == Page::Main ? 0.95f : 0.7f, sy = sx * 2.f;
    if (page == Page::Controls) y = 78.f * S, rowH = 16.5f * S, sx = 0.44f, sy = 0.8f;  // 20 rows: compact list
    for (size_t i = 0; i < items.size(); i++) {
      const Item& it = items[i];
      bool on = (int)i == sel && it.enabled;
      const float* col = !it.enabled && page != Page::Controls ? off : on ? white : dim;
      if (page == Page::Controls && !it.enabled) col = dim;
      float x = page == Page::Main ? (W - textWidth(2, it.label, sx)) / 2 : 48.f * S;
      if (page == Page::Controls && it.value.empty() && !it.enabled) col = gold;  // section header
      outlined(2, it.label, x, y, sx, sy, col, 1.f);
      if (!it.value.empty()) outlined(2, it.value, (page == Page::Controls ? 210.f : 300.f) * S, y, sx, sy, on ? gold : col, 1.f);
      if (it.slider >= 0) {
        for (int k = 0; k < 10; k++) {
          const float lit[4] = {0.83f, 0.70f, 0.42f, fadeIn}, unlit[4] = {0.2f, 0.22f, 0.25f, fadeIn};
          float bx = 300.f * S + k * 11.f * S, bh = (6.f + k * 1.2f) * S;
          quad(solid, bx, y + 20.f * sy * S - bh, bx + 8.f * S, y + 20.f * sy * S, 0, 0, 0, 0, k < it.slider ? lit : unlit);
        }
        draw(hudSolidPso, solid, nil);
      }
      itemRects.push_back({y - 4.f * S, y + rowH - 4.f * S});
      y += rowH;
    }
    std::string help = page == Page::Main ? "ENTER  SELECT      ESC  BACK" : "ENTER  SELECT      ARROWS  CHANGE      ESC  BACK";
    outlined(2, help, W - 32.f * S - textWidth(2, help, 0.45f), H - 30.f * S, 0.45f, 0.9f, dim, 0.8f);
    flushText();
    drawPointer();
  }
  // ---- loading screens ----
  // Start-up: init() runs on a loader thread while the window already shows the loading screen. The
  // stages report here; until the loader has finished, these atomics are all the main thread reads.
  static constexpr int kBootStages = 8;  // audio, pipelines, world, collision, population, vegetation, character, HUD
  std::atomic<int> bootStage{0};
  std::atomic<int64_t> bootStageUs{0};
  double bootStageMs[kBootStages] = {0};
  static int64_t nowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
  }
  void bootBegin() { bootStage = 0, bootStageUs = nowUs(); }
  void bootMark(int stage) {  // stage `stage` has just finished
    if (stage < 0 || stage >= kBootStages) return;
    int64_t t = nowUs();
    bootStageMs[stage] = (t - bootStageUs.load()) / 1000.0;
    bootStageUs = t;
    bootStage = std::max(bootStage.load(), stage + 1);
  }
  // 0..1 for the progress bar: finished stages count with their usual share of the start-up time (measured
  // on an M1 with a warm file cache), the running stage by its elapsed time, so the bar moves smoothly.
  float bootProgress() const {
    static const float kMs[kBootStages] = {300, 250, 150, 270, 25, 8, 25, 110};
    float total = 0, done = 0;
    for (float m : kMs) total += m;
    int s = std::min(bootStage.load(), kBootStages);
    for (int i = 0; i < s; i++) done += kMs[i];
    if (s < kBootStages) done += kMs[s] * (float)std::min(0.9, (nowUs() - bootStageUs.load()) / 1000.0 / kMs[s]);
    return done / total;
  }
  std::string bootReport() const {
    static const char* names[kBootStages] = {"audio", "pipelines", "world", "collision", "population", "vegetation", "character", "hud"};
    std::string s;
    double sum = 0;
    char b[64];
    for (int i = 0; i < kBootStages; i++) {
      std::snprintf(b, sizeof b, "%s%s %.0f", i ? ", " : "", names[i], bootStageMs[i]);
      s += b, sum += bootStageMs[i];
    }
    std::snprintf(b, sizeof b, " ms (total %.0f ms)", sum);
    return s + b;
  }
  // New Game / Load Game: the loading screen stays up until everything around the start position has
  // streamed in (map models, LOD children, peds, parked and traffic cars, grass, procedural objects),
  // at least kLoadMin seconds, then it fades to black and the game fades in. Driven by tickLoading().
  bool loading = false;
  int loadStep = 0, loadBase = 0, loadLeft = 0;
  float loadT = 0, loadBar = 0, loadOut = 0, gameFade = 0;
  std::string loadPic = "loadsc1";
  static constexpr float kLoadMin = 1.75f, kLoadFadeIn = 0.3f, kLoadOut = 0.45f, kGameFadeIn = 0.8f, kLoadMax = 20.f;
  void beginLoading() {
    loading = true;
    inMenu = false;
    loadStep = 0, loadBase = loadedModels, loadLeft = 0;
    loadT = loadBar = loadOut = gameFade = 0;
    static std::mt19937 pick{std::random_device{}()};  // own generator: the game's rng stays deterministic
    loadPic = "loadsc" + std::to_string(1 + (int)(pick() % 14));
  }
  // One streaming pass with the same requests as a frame of encode(), without drawing. True when nothing
  // in view is missing and no load was in flight.
  bool streamAround(float aspect) {
    int flying = inFlight;
    std::vector<Visible> vis;
    std::vector<std::pair<float, int>> pending;
    cull(aspect, vis, pending);
    auto queueCar = [&](int id, const float* pos) {
      GpuModel& gm = models[id];
      if (gm.state != 0 || gm.requestedFrame == frameNo) return;
      gm.requestedFrame = frameNo;
      float dx = pos[0] - cam.pos[0], dy = pos[1] - cam.pos[1];
      pending.push_back({std::sqrt(dx * dx + dy * dy), id});
    };
    for (auto& kv : parked) queueCar(kv.second.id, kv.second.pos);
    for (auto& tc : traffic) queueCar(tc.car.id, tc.car.pos);
    std::sort(pending.begin(), pending.end());
    bool idle = pending.empty() && flying == 0;
    if (async) pumpStreaming(pending);
    else loadPending(pending, 0);
    loadLeft = (int)pending.size() + inFlight;
    return idle;
  }
  void flushMips(id<MTLCommandBuffer> cb) {
    if (needMips.empty()) return;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (auto& t : needMips) [bl generateMipmapsForTexture:t];
    [bl endEncoding];
    needMips.clear();
  }
  // ---- characters ----
  // CJ's default outfit, as in a new game: head (face + hair), white vest, hands, blue jeans, black sneakers.
  bool buildCJ(const std::string& dataDir) {
    if (!playerImg.open(sa::resolvePath(dataDir, "models/player.img"))) return false;
    struct Piece {
      const char* dff;
      std::vector<const char*> txd;  // one texture dictionary per material, in order
    };
    const Piece pieces[] = {{"head", {"player_face", "bald"}},
                            {"vest", {"vest"}},
                            {"hands", {"hands"}},
                            {"jeans", {"jeansdenim"}},
                            {"sneaker", {"sneakerbincblk"}}};
    std::vector<id<MTLTexture>> mips;
    std::lock_guard<std::mutex> lk(txdMutex);
    for (auto& pc : pieces) {
      sa::Span s;
      auto part = std::make_unique<CharTemplate::Part>();
      if (!playerImg.find(std::string(pc.dff) + ".dff", s) || !sa::parseDff(s, part->md, false, &part->skin) ||
          !part->skin.valid())
        return false;
      GpuModel& gm = part->gpu;
      gm.ib = [device newBufferWithBytes:part->md.indices.data() length:part->md.indices.size() * 4 options:0];
      for (size_t i = 0; i < part->md.subs.size(); i++) {
        const sa::SubMesh& sm = part->md.subs[i];
        std::string txd = std::string("pimg:") + pc.txd[std::min(i, pc.txd.size() - 1)];
        loadTxdLocked(txd, mips);
        auto& tc = txds[txd].tex;
        GpuSub g;
        g.first = sm.firstIndex, g.count = sm.indexCount;
        g.tex = tc.empty() ? white : tc.begin()->second.tex;
        g.alphaTest = !tc.empty() && tc.begin()->second.alpha;
        for (int k = 0; k < 4; k++) g.color[k] = 1;
        gm.subs.push_back(g);
      }
      gm.state = 1;
      playerTpl.parts.push_back(std::move(part));
    }
    needMips.insert(needMips.end(), mips.begin(), mips.end());
    playerTpl.animGroup = "player";
    playerTpl.state = 1;
    return true;
  }
  // Thread-safe: loads a single-part ped model with its skeleton.
  void buildPedTemplate(const std::string& model, const std::string& txd, const std::string& group, CharTemplate& t,
                        std::vector<id<MTLTexture>>& mips) {
    auto part = std::make_unique<CharTemplate::Part>();
    if (!buildModel(model, txd, part->gpu, mips, &part->md, &part->skin) || !part->skin.valid()) {
      t.state = 2;
      return;
    }
    t.parts.push_back(std::move(part));
    t.animGroup = group;
    t.state = 1;
  }
  void initInstance(CharInstance& ci, const CharTemplate& t) {
    ci.tpl = &t;
    ci.anims.assign(t.parts.size(), sa::Animator());
    ci.vb.assign(t.parts.size(), {});
    float mn = 1e9f;
    for (size_t i = 0; i < t.parts.size(); i++) {
      const auto& pt = *t.parts[i];
      ci.anims[i].init(pt.skin);
      for (int k = 0; k < 3; k++)
        ci.vb[i][k] = [device newBufferWithLength:std::max<size_t>(1, pt.md.verts.size()) * sizeof(sa::Vertex) options:0];
      ci.anims[i].play(ifp.find("idle_stance"), 0.001f, true);
      ci.anims[i].advance(0.01f);
      ci.anims[i].skinMatrices(boneMats);
      sa::skinVertices(pt.md, pt.skin, boneMats, skinned);
      for (auto& v : skinned) mn = std::min(mn, v.pz);
      std::memcpy([ci.vb[i][0] contents], skinned.data(), skinned.size() * sizeof(sa::Vertex));
      if (i == 0) initFeet(ci, pt.skin);
    }
    ci.minZ = mn < 1e8f ? mn : 0;  // feet height in the idle pose
  }
  // Foot bones of the ped skeleton (HAnim ids 43 left foot, 53 right foot) and their bind-pose
  // positions: the translation of the inverse of the inverse-bind matrix.
  void initFeet(CharInstance& ci, const sa::SkinData& sk) {
    static const int ids[2] = {43, 53};
    for (int k = 0; k < 2; k++) {
      ci.footBone[k] = -1;
      for (size_t b = 0; b < sk.bones.size(); b++)
        if (sk.bones[b].nodeId == ids[k]) ci.footBone[k] = (int)b;
      if (ci.footBone[k] < 0) continue;
      const float* m = sk.bones[(size_t)ci.footBone[k]].invBind;  // column-major affine
      float a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
      float det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
      if (std::fabs(det) < 1e-8f) {
        ci.footBone[k] = -1;
        continue;
      }
      float inv[9] = {(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
                      (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
                      (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det};
      for (int r = 0; r < 3; r++)
        ci.footBind[k][r] = -(inv[r * 3] * m[12] + inv[r * 3 + 1] * m[13] + inv[r * 3 + 2] * m[14]);
    }
    footUpdate(ci, 0);  // boneMats still hold the idle pose
    ci.footGround = std::min(ci.footZ[0], ci.footZ[1]);
    ci.steps = 0;
  }
  // A footfall is a foot coming back down after a swing. Each foot's recent lowest and highest
  // points (slowly relaxing envelopes) give a per-gait scale: a sprinting body never puts its
  // feet as low as standing does. Up = above 60% of that range, down = below 25%.
  void footUpdate(CharInstance& ci, float dt) {
    for (int k = 0; k < 2; k++) {
      int b = ci.footBone[k];
      if (b < 0 || (size_t)b * 16 + 16 > boneMats.size()) continue;
      const float* m = &boneMats[(size_t)b * 16];
      const float* q = ci.footBind[k];
      float z = m[2] * q[0] + m[6] * q[1] + m[10] * q[2] + m[14];
      ci.footZ[k] = z;
      if (dt <= 0) {
        ci.footLo[k] = ci.footHi[k] = z, ci.footUp[k] = false;
        continue;
      }
      ci.footLo[k] = std::min(ci.footLo[k] + 0.05f * dt, z);
      ci.footHi[k] = std::max(ci.footHi[k] - 0.05f * dt, z);
      float range = ci.footHi[k] - ci.footLo[k];
      ci.footSince[k] += dt;
      if (range < 0.07f) continue;  // standing about
      if (z > ci.footLo[k] + 0.6f * range) ci.footUp[k] = true;
      else if (ci.footUp[k] && z < ci.footLo[k] + 0.25f * range && ci.footSince[k] > 0.15f) {
        ci.footUp[k] = false;
        ci.steps |= (uint8_t)(1 << k);
        ci.footSince[k] = 0;
      }
    }
  }
  void animateInstance(CharInstance& ci, const sa::IfpAnim* a, float fade, bool loop, float speed, float dt) {
    if (!ci.tpl) return;
    ci.ring = (ci.ring + 1) % 3;
    for (size_t i = 0; i < ci.anims.size(); i++) {
      const auto& pt = *ci.tpl->parts[i];
      ci.anims[i].play(a, fade, loop);
      ci.anims[i].setSpeed(speed);
      ci.anims[i].advance(dt);
      ci.anims[i].skinMatrices(boneMats);
      if (i == 0) footUpdate(ci, dt);
      sa::skinVertices(pt.md, pt.skin, boneMats, skinned);
      std::memcpy([ci.vb[i][ci.ring] contents], skinned.data(), skinned.size() * sizeof(sa::Vertex));
    }
  }
  void initCharacter(const std::string& dataDir) {
    if (!ifp.load(sa::resolvePath(dataDir, "anim/ped.ifp"))) {
      std::fprintf(stderr, "warning: cannot load anim/ped.ifp\n");
      return;
    }
    playerIsCJ = buildCJ(dataDir);
    if (!playerIsCJ) {
      std::fprintf(stderr, "warning: CJ clothing not found in models/player.img, using the fam1 ped\n");
      playerTpl.parts.clear();
      std::vector<id<MTLTexture>> mips;
      buildPedTemplate("fam1", "fam1", "man", playerTpl, mips);
      needMips.insert(needMips.end(), mips.begin(), mips.end());
    }
    if (playerTpl.state == 1) initInstance(playerChar, playerTpl);
  }
  void updateCharacter(float dt) {
    if (!playerChar.tpl) return;
    const sa::Player& p = player;
    const sa::IfpAnim* a = ifp.find("idle_stance");
    bool loop = true;
    float fade = 0.2f, speed = 1.0f;
    if (!p.grounded) {
      airTime += dt;
      if (airTime < 0.3f && p.vel.z > 0) a = ifp.find("jump_launch"), loop = false, fade = 0.08f;
      else if (p.vel.z > -3.0f) a = ifp.find("jump_glide");
      else a = ifp.find("fall_fall");
    } else {
      if (!wasGrounded && airTime > 0.25f) landTimer = 0.3f;
      if (!wasGrounded && airTime > 0.3f) landedAir = airTime;
      airTime = 0;
      if (landTimer > 0) {
        landTimer -= dt;
        a = ifp.find("jump_land");
        loop = false;
        fade = 0.06f;
      } else if (p.speed2d > 7.2f) {
        a = ifp.find("sprint_civi");
        // 9.562 = sprint_civi's own root-bone ground speed (anim/ped.ifp); speed stays ~1.0
        // at the player's sprint target so feet don't slide, and only drifts from it at the
        // edges of the gait while accelerating/decelerating.
        speed = std::clamp(p.speed2d / 9.562f, 0.6f, 1.5f);
      } else if (p.speed2d > 3.5f) {
        a = ifp.find("run_player");
        speed = std::clamp(p.speed2d / 5.706f, 0.6f, 1.5f);  // run_player's own ground speed
      } else if (p.speed2d > 0.3f) {
        a = ifp.find("walk_player");
        speed = std::clamp(p.speed2d / 1.556f, 0.6f, 1.6f);  // walk_player's own ground speed
      }
    }
    wasGrounded = p.grounded;
    animateInstance(playerChar, a, fade, loop, speed, dt);
  }
  // ---- population: pedestrians and parked cars ----
  void initPopulation(const std::string& dataDir) {
    std::string err;
    if (!pop.load(dataDir, world.img, err)) {
      std::fprintf(stderr, "warning: population data: %s\n", err.c_str());
      return;
    }
    for (auto& kv : pop.vehicles) {
      const sa::VehicleDef& v = kv.second;
      sa::VehicleOpts o;
      o.wheelScaleF = v.wheelScaleF, o.wheelScaleR = v.wheelScaleR;
      vehOpts[v.model] = o;
      sa::ObjDef d;
      d.id = v.id, d.model = v.model, d.txd = v.txd, d.drawDist = 150;
      if (!world.defs.count(v.id)) world.defs[v.id] = d;
      if (!world.txdParent.count(v.txd)) world.txdParent[v.txd] = "vehicle";
    }
    roadPaths.load(dataDir);
  }
  const sa::IfpAnim* walkAnimFor(const std::string& group) {
    static const std::pair<const char*, const char*> map[] = {
        {"woman", "woman_walknorm"},    {"busywoman", "woman_walkbusy"}, {"sexywoman", "woman_walksexy"},
        {"oldwoman", "woman_walkold"},  {"fatwoman", "woman_walkfatold"}, {"pro", "woman_walkpro"},
        {"oldman", "walk_old"},         {"fatman", "walk_fat"},           {"oldfatman", "walk_fatold"},
        {"gang1", "walk_gang1"},        {"gang2", "walk_gang2"},          {"shopping", "woman_walkshop"},
        {"man", "walk_civi"}};
    for (auto& m : map)
      if (group == m.first)
        if (const sa::IfpAnim* a = ifp.find(m.second)) return a;
    return ifp.find("walk_civi");
  }
  // Ped models that belong around the player, from pedgrp.dat (plus the local gang in its own hood).
  std::vector<std::string> pedPool() {
    int city = pop.cityAt(player.pos.x, player.pos.y);
    if (city == 0) city = 1;
    std::vector<std::string> pool = pop.groupNames(pop.pedGroups, "CASUAL_POOR", city);
    auto avg = pop.groupNames(pop.pedGroups, "CASUAL_AVERAGE", city);
    pool.insert(pool.end(), avg.begin(), avg.end());
    if (zoneLabel == "GAN" || zoneLabel == "ELCO" || zoneLabel == "IWD")
      for (const char* g : {"fam1", "fam2", "fam3", "fam1", "fam2", "fam3"}) pool.push_back(g);
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const std::string& n) { return !pop.pedByName.count(n); }),
               pool.end());
    return pool;
  }
  CharTemplate* requestPedTemplate(const std::string& model, bool sync) {
    auto& slot = pedTpl[model];
    if (!slot) slot = std::make_unique<CharTemplate>();
    CharTemplate* t = slot.get();
    if (t->state != 0) return t;
    const sa::PedDef& d = pop.peds[pop.pedByName[model]];
    if (sync || !async) {
      std::vector<id<MTLTexture>> mips;
      buildPedTemplate(d.model, d.txd, d.animGroup, *t, mips);
      needMips.insert(needMips.end(), mips.begin(), mips.end());
      return t;
    }
    t->state = 3;
    std::string m = d.model, tx = d.txd, g = d.animGroup;
    LoadJob j;
    j.defId = -1;
    j.fn = [this, t, m, tx, g] {
      std::vector<id<MTLTexture>> mips;
      buildPedTemplate(m, tx, g, *t, mips);
      std::lock_guard<std::mutex> lk(doneMutex);
      LoadDone ld;
      ld.defId = -1;
      ld.mips = std::move(mips);
      done.push_back(std::move(ld));
    };
    {
      std::lock_guard<std::mutex> lk(jobMutex);
      jobs.push_front(std::move(j));
    }
    jobCv.notify_one();
    return t;
  }
  // Ground under (x, y) near height z: returns false when there is none within the probe range.
  bool groundAt(float x, float y, float zTop, float zBottom, sa::Hit& h, float& gz) {
    h = collision.raycast({x, y, zTop}, {x, y, zBottom});
    if (!h.hit) return false;
    gz = zTop + (zBottom - zTop) * h.t;
    return true;
  }
  // Flee gait per walk style: panicked sprints for most, slower runs for old and fat peds.
  const sa::IfpAnim* runAnimFor(const std::string& g) {
    const char* n = "sprint_panic";
    if (g == "woman" || g == "busywoman" || g == "sexywoman" || g == "pro" || g == "shopping") n = "woman_runpanic";
    else if (g == "oldman") n = "run_old";
    else if (g == "fatman") n = "run_fat";
    else if (g == "oldfatman") n = "run_fatold";
    else if (g == "oldwoman" || g == "fatwoman") n = "woman_runfatold";
    else if (g == "gang1" || g == "gang2") n = "run_gang1";
    const sa::IfpAnim* a = ifp.find(n);
    return a ? a : ifp.find("run_civi");
  }
  static bool pedBusy(const Ped& pd) { return pd.state == Ped::Stagger || pd.state == Ped::Down || pd.state == Ped::GetUp; }
  // Makes a ped run away from `from` for `secs`; bystanders within 10 m may panic too.
  void startFlee(Ped& pd, sa::V3 from, float secs, bool spread) {
    pd.threat = from;
    pd.fleeLeft = std::max(pd.fleeLeft, secs);
    if (pedBusy(pd)) return;  // it runs once it is back on its feet
    bool was = pd.state == Ped::Flee;
    pd.state = Ped::Flee;
    pd.stateT = 0;
    pd.think = 0;
    if (was) return;
    statFlee++;
    if (!spread) return;
    std::uniform_real_distribution<float> U(0.f, 1.f);
    for (auto& op : peds) {
      Ped& o = *op;
      if (&o == &pd || o.gang || o.state == Ped::Flee || pedBusy(o)) continue;
      float dx = o.body.pos.x - pd.body.pos.x, dy = o.body.pos.y - pd.body.pos.y;
      if (dx * dx + dy * dy < 100.f && U(rng) < 0.6f) startFlee(o, from, secs * (0.7f + 0.3f * U(rng)), false);
    }
  }
  // A hit from `from`: a stagger, or a fall when `fall`; `slide` is the shove (m/s), `up` the lift.
  void hitPed(Ped& pd, sa::V3 from, float sx, float sy, float up, bool fall) {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    float ax = from.x - pd.body.pos.x, ay = from.y - pd.body.pos.y;
    bool front = ax * std::cos(pd.body.heading) + ay * std::sin(pd.body.heading) > 0;
    pd.slide = {sx, sy, 0};
    if (up > 0) pd.body.vel.z = up, pd.body.grounded = false;
    pedPain(pd, up > 2.f);  // knocked flying by a car: a scream; a shove: a groan
    if (fall) {
      pd.state = Ped::Down;
      pd.fellFront = !front;
      pd.react = ifp.find(front ? "FALL_back" : "FALL_front");
      statFalls++;
    } else {
      pd.state = Ped::Stagger;
      pd.react = ifp.find(front ? "HIT_front" : "HIT_behind");
      statStagger++;
    }
    pd.stateT = 0;
    pd.threat = from;
    pd.fleeLeft = pd.gang ? 0.f : 6.f + 3.f * U(rng);
    if (!pd.gang)
      for (auto& op : peds)
        if (op.get() != &pd && !op->gang && !pedBusy(*op)) {
          float dx = op->body.pos.x - pd.body.pos.x, dy = op->body.pos.y - pd.body.pos.y;
          if (dx * dx + dy * dy < 64.f && U(rng) < 0.5f) startFlee(*op, from, 5.f + 3.f * U(rng), false);
        }
  }
  // Player-caused events: running or sprinting into peds, and driving at or into them.
  void reactToPlayer() {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    if (driving) {
      const sa::VehicleState& c = activeCar;
      float sp = std::fabs(c.speed), dir = c.speed >= 0 ? 1.f : -1.f;
      float fx = -std::sin(c.angle), fy = std::cos(c.angle), rx = fy, ry = -fx;  // forward, right
      for (auto& pp : peds) {
        Ped& pd = *pp;
        float dx = pd.body.pos.x - c.pos.x, dy = pd.body.pos.y - c.pos.y;
        if (dx * dx + dy * dy > 900.f || std::fabs(pd.body.pos.z - c.pos.z) > 3.f) continue;
        float lx = dx * rx + dy * ry, ly = dx * fx + dy * fy;
        if (std::fabs(lx) < c.halfW + 0.45f && std::fabs(ly) < c.halfL + 0.45f) {
          if (sp > 3.f && pd.state != Ped::Down && pd.state != Ped::GetUp) {
            float side = lx >= 0 ? 1.f : -1.f;
            hitPed(pd, c.pos, fx * dir * sp * 0.75f + rx * side * 1.5f, fy * dir * sp * 0.75f + ry * side * 1.5f,
                   std::min(1.5f + sp * 0.2f, 6.f), true);
            sfxAt(39, 0x1D, pd.body.pos, std::clamp(sp / 15.f, 0.3f, 1.f), 1.f, 5.f, 60.f);  // car hits ped
          }
          continue;
        }
        if (sp < 6.f || pedBusy(pd)) continue;
        float ahead = ly * dir - c.halfL;  // distance in front of the bumper along the travel direction
        if (ahead <= 0 || ahead > sp * 1.5f + 3.f || std::fabs(lx) > c.halfW + 1.3f) continue;
        float side = std::fabs(lx) > 0.2f ? (lx > 0 ? 1.f : -1.f) : (U(rng) < 0.5f ? 1.f : -1.f);
        if (ahead < sp * 0.45f) {  // too close to run: dive out of the way
          pd.state = Ped::Down;
          pd.react = ifp.find("EV_dive");
          pd.fellFront = true;
          pd.stateT = 0;
          pd.body.heading = std::atan2(ry * side, rx * side);
          pd.slide = {rx * side * 5.f, ry * side * 5.f, 0};
          pd.threat = c.pos;
          pd.fleeLeft = pd.gang ? 0.f : 5.f;
          statDives++;
        } else if (pd.state != Ped::Flee) {
          // Threat on the car's line beside the ped, so it runs sideways out of the lane.
          sa::V3 t{pd.body.pos.x - rx * side * 4.f, pd.body.pos.y - ry * side * 4.f, pd.body.pos.z};
          startFlee(pd, t, 3.f + 2.f * U(rng), !pd.gang);
        }
      }
      return;
    }
    float psp = player.speed2d;
    for (auto& pp : peds) {
      Ped& pd = *pp;
      float dx = pd.body.pos.x - player.pos.x, dy = pd.body.pos.y - player.pos.y;
      float d2 = dx * dx + dy * dy;
      if (d2 > 0.8f * 0.8f || std::fabs(pd.body.pos.z - player.pos.z) > 1.3f || pedBusy(pd)) continue;
      float d = std::max(std::sqrt(d2), 1e-3f), nx = dx / d, ny = dy / d;
      float approach = player.vel.x * nx + player.vel.y * ny;
      if (approach > 3.2f) {
        bool fall = psp > 7.5f && U(rng) < 0.55f;
        float k = fall ? 3.5f : 2.4f;
        hitPed(pd, player.pos, nx * k, ny * k, fall ? 1.2f : 0.f, fall);
      } else if (approach > 0.4f && pd.state == Ped::Wander && pd.nav != Ped::NavCross) {
        pd.state = Ped::Face;  // walked into: stop and look at the player
        pd.stateT = 0;
      }
    }
  }
  // Steering offset (radians) away from people within 2.5 m ahead; keeps right when head-on.
  float avoidOffset(const Ped& pd, float yaw) const {
    float fx = std::cos(yaw), fy = std::sin(yaw), off = 0;
    auto avoid = [&](float ox, float oy) {
      float dx = ox - pd.body.pos.x, dy = oy - pd.body.pos.y;
      float fwd = dx * fx + dy * fy;
      if (fwd <= 0.05f || fwd > 2.5f) return;
      float lat = -dx * fy + dy * fx;  // + = to the left
      if (std::fabs(lat) > 0.9f) return;
      off += (lat > 0.05f ? -1.f : lat < -0.05f ? 1.f : -1.f) * (1.f - fwd / 2.5f) * 0.9f;
    };
    for (auto& op : peds)
      if (op.get() != &pd) avoid(op->body.pos.x, op->body.pos.y);
    if (!driving) avoid(player.pos.x, player.pos.y);
    return std::clamp(off, -1.2f, 1.2f);
  }
  // Is the ground 1.6 m along `yaw` walkable (no wall, no drop)? `paveOnly` keeps wanderers on pavement.
  bool pathClear(const sa::V3& pos, float yaw, bool paveOnly) {
    float ax = pos.x + std::cos(yaw) * 1.6f, ay = pos.y + std::sin(yaw) * 1.6f;
    sa::Hit g;
    float gz;
    if (!groundAt(ax, ay, pos.z + 1.2f, pos.z - 1.5f, g, gz) || std::fabs(gz - pos.z) > 0.7f || g.normal.z < 0.7f) return false;
    if (paveOnly && !pedSurf[g.material]) return false;
    return !collision.raycast({pos.x, pos.y, pos.z + 1.0f}, {ax, ay, pos.z + 1.0f}).hit;
  }
  void stepPed(Ped& pd, float dt) {
    std::uniform_real_distribution<float> turn(1.4f, 3.1f);
    pd.life += dt;
    pd.think -= dt;
    pd.stateT += dt;
    sa::V3 pos = pd.body.pos;
    sa::PlayerInput in;
    in.walk = true;
    in.walkSpeedOverride = pd.walkSpeed;
    in.runSpeedOverride = pd.runSpeed;
    in.camYaw = pd.body.heading;
    auto recover = [&] {
      pd.react = nullptr;
      pd.stateT = 0;
      if (pd.fleeLeft > 0 && !pd.gang) pd.state = Ped::Flee, pd.think = 0;
      else pd.state = pd.gang ? Ped::Face : Ped::Wander, pd.yaw = pd.body.heading;
    };
    float dur = pd.react ? pd.react->duration : 0.6f;
    switch (pd.state) {
      case Ped::Stagger:
        if (pd.stateT >= dur * 0.9f) recover();
        break;
      case Ped::Down:
        if (pd.stateT >= dur + 1.2f && pd.body.grounded) {
          pd.state = Ped::GetUp;
          pd.react = ifp.find(pd.fellFront ? "getup_front" : "getup");
          pd.stateT = 0;
        }
        break;
      case Ped::GetUp:
        if (pd.stateT >= dur) recover();
        break;
      case Ped::Face: {
        float px = (driving ? activeCar.pos.x : player.pos.x) - pos.x, py = (driving ? activeCar.pos.y : player.pos.y) - pos.y;
        float diff = std::remainder(std::atan2(py, px) - pd.body.heading, 6.2831853f);
        pd.body.heading += std::clamp(diff, -6.f * dt, 6.f * dt);
        if (pd.stateT > (pd.gang ? 3.f : 1.5f)) pd.state = Ped::Wander, pd.yaw = pd.body.heading;
        break;
      }
      case Ped::Flee: {
        pd.fleeLeft -= dt;
        if (pd.fleeLeft <= 0) {
          pd.state = Ped::Wander;
          pd.yaw = pd.body.heading;
          afterFlee(pd);
          break;
        }
        if (pd.think <= 0) {
          pd.think = 0.25f;
          float away = std::atan2(pos.y - pd.threat.y, pos.x - pd.threat.x);
          static const float tries[] = {0.f, 0.6f, -0.6f, 1.2f, -1.2f, 1.8f, -1.8f};
          pd.yaw = away + 2.4f;  // cornered: turn along the wall
          for (float t : tries)
            if (pathClear(pos, away + t, false)) {
              pd.yaw = away + t;
              break;
            }
        }
        in.walk = false;
        in.forward = 1;
        in.camYaw = pd.yaw + avoidOffset(pd, pd.yaw) * 0.5f;
        break;
      }
      case Ped::Wander: {
        if (wanderStep(pd, dt, in)) break;  // on the ped path network; else roam the pavement
        if (pd.think <= 0) {
          pd.think = 0.3f;
          // Stay on pavement; a ped that ended up elsewhere (after fleeing) may cross anything walkable.
          sa::Hit under;
          float uz;
          bool onPave = groundAt(pos.x, pos.y, pos.z + 0.5f, pos.z - 1.0f, under, uz) && pedSurf[under.material];
          if (!pathClear(pos, pd.yaw, onPave) || pd.stuck > 0.8f) {
            pd.yaw += (rng() & 1 ? 1.f : -1.f) * turn(rng);
            pd.stuck = 0;
          }
        }
        in.forward = 1;
        in.camYaw = pd.yaw + avoidOffset(pd, pd.yaw);
        break;
      }
    }
    if (pd.slide.x != 0 || pd.slide.y != 0) {  // shove from a hit, fading out
      pd.body.pos.x += pd.slide.x * dt, pd.body.pos.y += pd.slide.y * dt;
      float k = std::exp(-4.f * dt);
      pd.slide.x *= k, pd.slide.y *= k;
      if (pd.slide.x * pd.slide.x + pd.slide.y * pd.slide.y < 0.01f) pd.slide = {0, 0, 0};
    }
    if (in.forward > 0 && pd.body.grounded && pd.body.speed2d < 0.5f * (in.walk ? in.walkSpeedOverride : 1.5f)) {
      // Held up by a kerb the body spheres can't climb (anything over ~16 cm): step up onto it.
      float cx = std::cos(in.camYaw), cy = std::sin(in.camYaw);
      for (float ahead : {0.2f, 0.32f, 0.45f}) {
        float sx = pd.body.pos.x + cx * ahead, sy = pd.body.pos.y + cy * ahead;
        sa::Hit g;
        float gz;
        if (!groundAt(sx, sy, pd.body.pos.z + 0.6f, pd.body.pos.z - 0.2f, g, gz) || g.normal.z < 0.7f) break;
        float rise = gz - pd.body.pos.z;
        if (rise > 0.32f) break;
        if (rise > 0.05f) {
          pd.body.pos = {sx, sy, gz + 0.02f};
          break;
        }
      }
    }
    pd.body.update(collision, in, dt);
    pushOutOfCars(pd.body.pos, 0.35f);
    pd.stuck = pd.body.speed2d < 0.3f && in.forward > 0 ? pd.stuck + dt : 0;
    if (pedBusy(pd) && pd.react) {
      animateInstance(pd.ch, pd.react, 0.08f, false, 1.f, dt);
    } else if (pd.state == Ped::Flee && pd.body.speed2d > 0.8f) {
      float sp = std::clamp(pd.body.speed2d / pd.runSpeed, 0.6f, 1.4f);
      animateInstance(pd.ch, pd.run, 0.15f, true, sp, dt);
    } else if (pd.body.speed2d < 0.2f || pd.state == Ped::Face) {
      // Standing: the clip of a kerb wait, pause or chat (a one-shot plays once), else the stance.
      const sa::IfpAnim* a = pd.stance ? pd.stance : ifp.find("idle_stance");
      bool loop = true;
      bool idling = pd.state == Ped::Wander && (pd.nav == Ped::NavKerb || pd.nav == Ped::NavPause || pd.nav == Ped::NavChat);
      if (idling && pd.idle && (!pd.idleOnce || pd.idleT < pd.idle->duration - 0.05f))
        a = layeredClip(pd.idle, a), loop = !pd.idleOnce;
      animateInstance(pd.ch, a, 0.3f, loop, 1.f, dt);
    } else {
      // pd.walkSpeed is this ped's own walk clip's natural ground speed, so at the ped's
      // target speed this ratio is ~1.0 and the stride matches the ground exactly.
      float sp = std::clamp(pd.body.speed2d / pd.walkSpeed, 0.6f, 1.4f);
      animateInstance(pd.ch, pd.walk, 0.25f, true, sp, dt);
    }
  }
  // Keeps bodies apart: peds push each other evenly; the player on foot moves less than a ped.
  void separatePeds() {
    const float minD = 0.7f;
    auto sep = [&](sa::V3& a, sa::V3& b, float wa) {
      float dx = b.x - a.x, dy = b.y - a.y, d2 = dx * dx + dy * dy;
      if (d2 >= minD * minD || std::fabs(a.z - b.z) > 1.5f) return;
      float d = std::sqrt(d2);
      if (d < 1e-4f) dx = 1, dy = 0, d = 1e-4f;
      else dx /= d, dy /= d;
      float push = minD - d;
      a.x -= dx * push * wa, a.y -= dy * push * wa;
      b.x += dx * push * (1 - wa), b.y += dy * push * (1 - wa);
    };
    for (size_t i = 0; i < peds.size(); i++) {
      for (size_t j = i + 1; j < peds.size(); j++) sep(peds[i]->body.pos, peds[j]->body.pos, 0.5f);
      if (!driving) sep(player.pos, peds[i]->body.pos, 0.3f);
    }
    for (size_t i = 0; i < peds.size(); i++)
      for (size_t j = i + 1; j < peds.size(); j++) {
        const sa::V3 &a = peds[i]->body.pos, &b = peds[j]->body.pos;
        if (std::fabs(a.z - b.z) < 1.5f) statMinGap = std::min(statMinGap, std::hypot(a.x - b.x, a.y - b.y));
      }
  }
  // ---- ped path network (W3): navigation state and --pedlog test statistics ----
  sa::PedNav pedNav;
  bool pedNavBuilt = false;
  bool pedNavOff = false;  // test hook --pedsold: the old pavement roaming, for before/after numbers
  uint32_t nextPedUid = 1;
  struct PedLog {
    bool on = false;
    float sampleT = 0;
    double pedSeconds = 0, distSum = 0, roadTime = 0, roadStill = 0, roadishStill = 0, bumpTime = 0;
    float distMax = 0;
    int samples = 0, far3 = 0, reversals = 0, crossings = 0, lightWaits = 0, kerbWaits = 0, chats = 0, pauses = 0;
    int spawnNode = 0, spawnPave = 0, joins = 0;
    std::vector<float> stepMs;  // per frame: reactions + stepPed for all peds + separation
    std::vector<float> spawnMs;  // per frame: despawning and spawning
    size_t pedCount = 0;
  } pedLog;
  // Every 0.1 s: each wandering ped's distance from the ped path network, whether it stands in a
  // car lane (within 2.5 m of a car path line), and sharp reversals (>120 deg within 1 s of moving).
  void pedLogSample(float dt) {
    pedLog.sampleT += dt;
    if (pedLog.sampleT < 0.1f) return;
    pedLog.sampleT -= 0.1f;
    for (size_t i = 0; i < peds.size(); i++)  // walking people bumping into each other (not chatting pairs)
      for (size_t j = i + 1; j < peds.size(); j++) {
        const Ped &a = *peds[i], &b = *peds[j];
        if (a.state != Ped::Wander || b.state != Ped::Wander || a.body.speed2d < 0.3f || b.body.speed2d < 0.3f) continue;
        if (std::hypot(a.body.pos.x - b.body.pos.x, a.body.pos.y - b.body.pos.y) < 0.8f && std::fabs(a.body.pos.z - b.body.pos.z) < 1.5f)
          pedLog.bumpTime += 0.1;
      }
    for (auto& pp : peds) {
      Ped& pd = *pp;
      if (pd.state != Ped::Wander) {
        pd.logN = 0;
        continue;
      }
      const sa::V3& p = pd.body.pos;
      float t, d;
      pedNav.nearestSegment(p.x, p.y, p.z, 30.f, 4.f, false, t, d);
      pedLog.pedSeconds += 0.1, pedLog.samples++, pedLog.distSum += d;
      pedLog.distMax = std::max(pedLog.distMax, d);
      pedLog.far3 += d > 3.f;
      pd.logSamples++, pd.logDist += d, pd.logDistMax = std::max(pd.logDistMax, d);
      if (pedNav.roadDistance(p.x, p.y, p.z, 2.5f) < 2.5f) {
        pedLog.roadTime += 0.1;
        if (pd.body.speed2d < 0.3f) pedLog.roadStill += 0.1, pd.logRoadStill += 0.1f;
      }
      if (pd.body.speed2d < 0.3f && roadish(p)) pedLog.roadishStill += 0.1;
      if (pd.body.speed2d < 0.5f) continue;
      float yaw = std::atan2(pd.body.vel.y, pd.body.vel.x);
      bool rev = false;
      for (int k = 0; k < pd.logN && k < 12; k++)
        if (pd.life - pd.logYawT[k] <= 1.0f && std::fabs(std::remainder(yaw - pd.logYaw[k], 6.2831853f)) > 2.0944f) rev = true;
      if (rev) {
        pedLog.reversals++, pd.logRev++;
        pd.logN = 0;
      }
      int slot = pd.logN % 12;
      pd.logYaw[slot] = yaw, pd.logYawT[slot] = pd.life;
      pd.logN++;
    }
  }
  void printPedLog() {
    const PedLog& L = pedLog;
    double mins = std::max(1e-6, L.pedSeconds / 60.0);
    std::fprintf(stderr,
                 "pedlog: %.0f ped-s wandering; path distance mean %.2f m, max %.2f m, %.1f%% of samples > 3 m; "
                 "sharp reversals %d (%.2f per ped-minute); in a car lane %.1f s, standing there %.1f s, standing off "
                 "pavement near a road %.1f s; walking peds closer than 0.8 m %.1f s; crossings %d, "
                 "kerb waits %d (light waits %d), chats %d, pauses %d; spawns on nodes %d, on pavement %d, rejoins %d\n",
                 L.pedSeconds, L.samples ? L.distSum / L.samples : 0.0, L.distMax, L.samples ? 100.0 * L.far3 / L.samples : 0.0,
                 L.reversals, L.reversals / mins, L.roadTime, L.roadStill, L.roadishStill, L.bumpTime, L.crossings, L.kerbWaits, L.lightWaits, L.chats,
                 L.pauses, L.spawnNode, L.spawnPave, L.joins);
    if (!L.stepMs.empty()) {
      std::vector<float> v = L.stepMs;
      std::sort(v.begin(), v.end());
      double sum = 0;
      for (float x : v) sum += x;
      std::fprintf(stderr, "pedlog timing: ped step (reactions, %.1f peds avg, animation and skinning included) avg %.3f ms, "
                   "p50 %.3f, p99 %.3f, max %.3f over %zu frames\n",
                   (double)L.pedCount / v.size(), sum / v.size(), v[v.size() / 2], v[v.size() * 99 / 100], v.back(), v.size());
      std::vector<float> w = L.spawnMs;
      std::sort(w.begin(), w.end());
      double ws = 0;
      for (float x : w) ws += x;
      std::fprintf(stderr, "pedlog timing: spawning avg %.3f ms, p99 %.3f, max %.3f (the first frame populates the area)\n",
                   ws / w.size(), w[w.size() * 99 / 100], w.back());
    }
    static const char* navNames[] = {"free", "walk", "kerb", "cross", "pause", "chat"};
    for (auto& pp : peds) {
      const Ped& pd = *pp;
      sa::Hit g;
      float gz;
      bool ground = groundAt(pd.body.pos.x, pd.body.pos.y, pd.body.pos.z + 0.5f, pd.body.pos.z - 1.f, g, gz);
      std::fprintf(stderr, "  ped %-9s life %5.1f s state %d nav %-5s for %4.1f s pos %.1f %.1f %.1f on %s, %.1f m from a car path, "
                   "speed %.2f shift %.2f/%.2f, path dist mean %.2f max %.2f, reversals %d, crossings %d, standing in a lane %.1f s\n",
                   pd.model.c_str(), pd.life, (int)pd.state, navNames[pd.nav], pd.navT, pd.body.pos.x, pd.body.pos.y,
                   pd.body.pos.z, ground && g.material < surfNames.size() ? surfNames[g.material].c_str() : "?",
                   pedNav.roadDistance(pd.body.pos.x, pd.body.pos.y, pd.body.pos.z, 20.f), pd.body.speed2d, pd.shift,
                   pd.obsShift, pd.logSamples ? pd.logDist / pd.logSamples : 0.f, pd.logDistMax, pd.logRev, pd.logCross,
                   pd.logRoadStill);
    }
  }
  // Upper-body clips (IDLE_chat, endchat_*, flee_lkaround_01) have no root or leg tracks: the
  // game plays them over a base clip. Here they get completed once with the base's tracks.
  std::map<std::pair<const sa::IfpAnim*, const sa::IfpAnim*>, std::unique_ptr<sa::IfpAnim>> layeredClips;
  const sa::IfpAnim* layeredClip(const sa::IfpAnim* part, const sa::IfpAnim* base) {
    if (!part || !base || part == base) return part;
    auto& slot = layeredClips[{part, base}];
    if (!slot) {
      slot = std::make_unique<sa::IfpAnim>(*part);
      for (const sa::IfpTrack& bt : base->tracks) {
        bool has = false;
        for (const sa::IfpTrack& t : part->tracks) has = has || t.boneId == bt.boneId;
        if (!has) slot->tracks.push_back(bt);
      }
    }
    return slot.get();
  }
  // Standing and kerb-side clips per walk style.
  const sa::IfpAnim* stanceFor(const std::string& g) {
    const char* n = "idle_stance";
    if (g == "woman" || g == "busywoman" || g == "sexywoman" || g == "pro" || g == "shopping" || g == "oldwoman" ||
        g == "fatwoman")
      n = "woman_idlestance";
    else if (g == "oldman") n = "idlestance_old";
    else if (g == "fatman" || g == "oldfatman") n = "Idlestance_fat";
    else if (g == "gang1" || g == "gang2") n = "Idle_Gang1";
    const sa::IfpAnim* a = ifp.find(n);
    return a ? a : ifp.find("idle_stance");
  }
  const sa::IfpAnim* kerbClipFor(const std::string& g) {
    const char* n = "roadcross";
    if (g == "woman" || g == "busywoman" || g == "sexywoman" || g == "pro" || g == "shopping") n = "roadcross_female";
    else if (g == "oldman" || g == "oldwoman" || g == "fatwoman" || g == "oldfatman") n = "roadcross_old";
    else if (g == "gang1" || g == "gang2") n = "roadcross_gang";
    return ifp.find(n);
  }
  // A ped segment walked from a to b: ends, unit direction, length and usable width.
  struct NavSeg {
    float ax, ay, az, bx, by, bz, dx, dy, len, w;
  };
  NavSeg navSeg(sa::PedNodeRef a, sa::PedNodeRef b) const {
    const sa::PathNode &p = pedNav.node(a), &q = pedNav.node(b);
    NavSeg s{p.x, p.y, p.z, q.x, q.y, q.z, q.x - p.x, q.y - p.y, 0, std::min(p.width, q.width)};
    s.len = std::max(0.01f, std::hypot(s.dx, s.dy));
    s.dx /= s.len, s.dy /= s.len;
    return s;
  }
  // The node to walk to after `at` (coming from `from`): never straight back unless it is a dead
  // end; straight on is likelier than sharp turns; dead-end stubs and road crossings less likely.
  sa::PedNodeRef pickNext(sa::PedNodeRef from, sa::PedNodeRef at, uint8_t& cross) {
    sa::PedNeighbour nb[16];
    int c = pedNav.neighbours(at, nb, 16);
    cross = 0;
    if (c == 0) return {};
    const sa::PathNode& A = pedNav.node(at);
    float ix = 0, iy = 0;
    if (from.valid()) {
      const sa::PathNode& F = pedNav.node(from);
      float l = std::max(0.01f, std::hypot(A.x - F.x, A.y - F.y));
      ix = (A.x - F.x) / l, iy = (A.y - F.y) / l;
    }
    bool atStub = pedNav.isStub(at);
    float w[16], total = 0;
    for (int k = 0; k < c; k++) {
      const sa::PathNode& N = pedNav.node(nb[k].n);
      float l = std::max(0.01f, std::hypot(N.x - A.x, N.y - A.y));
      float cosT = from.valid() ? ((N.x - A.x) * ix + (N.y - A.y) * iy) / l : 0.f;
      float wk = (cosT < -0.5f ? 0.04f : 0.3f) + std::max(0.f, cosT) + (cosT > -0.4f ? 0.3f : 0.f);
      if (nb[k].n == from) wk = c == 1 ? 1.f : 0.f;
      if (!atStub && pedNav.isStub(nb[k].n)) wk *= 0.08f;
      if (nb[k].cross & sa::kPedCrossRoad) wk *= 1.6f;  // crossing links are rare: take them when there
      w[k] = wk, total += wk;
    }
    std::uniform_real_distribution<float> U(0.f, 1.f);
    float r = U(rng) * total;
    int pick = c - 1;
    for (int k = 0; k < c; k++)
      if ((r -= w[k]) <= 0 && w[k] > 0) {
        pick = k;
        break;
      }
    if (w[pick] <= 0)
      for (int k = 0; k < c; k++)
        if (w[k] > 0) pick = k;
    cross = nb[pick].cross;
    return nb[pick].n;
  }
  // This ped's own point at node `to` (reached from `from`, leaving to `next`): moved sideways by
  // its lane times the node's path width, along the corner's mitre so the lines of consecutive
  // segments meet instead of overshooting.
  void lanePoint(const Ped& pd, sa::PedNodeRef from, sa::PedNodeRef to, sa::PedNodeRef next, float& x, float& y) const {
    NavSeg s = navSeg(from, to);
    float nx = s.dy, ny = -s.dx;
    if (next.valid() && next != from) {
      NavSeg t = navSeg(to, next);
      float mx = nx + t.dy, my = ny - t.dx, ml = std::hypot(mx, my);
      if (ml > 0.3f) nx = mx / ml, ny = my / ml;
    }
    float o = pd.lane * pedNav.node(to).width;
    x = s.bx + nx * o, y = s.by + ny * o;
  }
  // Starts walking from -> to. The ped's line starts where its last one ended when it carries
  // on from the node it reached, else (joining, turning back mid-way) where it stands.
  void beginSegment(Ped& pd, sa::PedNodeRef from, sa::PedNodeRef to, uint8_t cross, bool fromHere = false) {
    if (!fromHere && pd.navTo.valid() && pd.navTo == from && pd.navFrom.valid()) {
      lanePoint(pd, pd.navFrom, pd.navTo, to, pd.segAx, pd.segAy);
    } else {
      pd.segAx = pd.body.pos.x, pd.segAy = pd.body.pos.y;
    }
    pd.navFrom = from, pd.navTo = to, pd.navCross = cross;
    pd.navNext = pickNext(from, to, pd.navNextCross);
  }
  // Puts a ped on the nearest ped segment (no road crossings), heading the way it already faces.
  bool joinNet(Ped& pd, float maxDist) {
    float t, d;
    const sa::V3& p = pd.body.pos;
    int si = pedNav.nearestSegment(p.x, p.y, p.z, maxDist, 3.f, true, t, d);
    if (si < 0) return false;
    const sa::PedSeg& s = pedNav.seg(si);
    NavSeg g = navSeg(s.a, s.b);
    bool fwd = std::cos(pd.body.heading) * g.dx + std::sin(pd.body.heading) * g.dy >= 0;
    if (fwd) beginSegment(pd, s.a, s.b, s.cross, true);
    else beginSegment(pd, s.b, s.a, s.cross, true);
    pd.nav = Ped::NavWalk;
    pd.navT = 0, pd.shift = 0, pd.obsShift = 0, pd.stuckHits = 0;
    pedLog.joins++;
    return true;
  }
  // After running away: look around for a moment, then walk back to the nearest ped path.
  void afterFlee(Ped& pd) {
    if (pedNavOff) return;
    pd.nav = Ped::NavPause;
    pd.rejoin = true;
    pd.navLeft = 2.2f;
    pd.idle = ifp.find("flee_lkaround_01");
    pd.idleOnce = true, pd.idleT = 0;
    pd.chatWith = 0;
  }
  // Probably on a road: not on a pavement surface and within 6 m of a car path line (roads and
  // lawns share surface 0, so the surface alone can't tell). Peds don't stop or chat there.
  bool roadish(const sa::V3& p) {
    sa::Hit g;
    float gz;
    if (groundAt(p.x, p.y, p.z + 0.5f, p.z - 1.f, g, gz) && pedSurf[g.material]) return false;
    return pedNav.roadDistance(p.x, p.y, p.z, 6.f) < 6.f;
  }
  Ped* pedByUid(uint32_t uid) {
    for (auto& op : peds)
      if (op->uid == uid) return op.get();
    return nullptr;
  }
  // Is a point inside a parked or traffic car's box grown by r?
  bool carBoxHit(float x, float y, float z, float r) {
    auto test = [&](const ParkedCar& pc) {
      if (!pc.placed) return false;
      float dx = x - pc.pos[0], dy = y - pc.pos[1];
      if (dx * dx + dy * dy > 49.f) return false;
      auto it = models.find(pc.id);
      if (it == models.end() || it->second.state != 1) return false;
      const GpuModel& gm = it->second;
      float c = std::cos(pc.angle), s = std::sin(pc.angle);
      float lx = dx * c + dy * s, ly = -dx * s + dy * c, lz = z - pc.pos[2];
      if (lz < gm.bmin[2] - 1.f || lz > gm.bmax[2]) return false;
      return lx > gm.bmin[0] - r && lx < gm.bmax[0] + r && ly > gm.bmin[1] - r && ly < gm.bmax[1] + r;
    };
    for (auto& kv : parked)
      if (test(kv.second)) return true;
    for (auto& tc : traffic)
      if (tc.speed < 1.f && test(tc.car)) return true;
    return false;
  }
  // Would a car reach the crossing soon? Each moving car's next max(25 m, 3 s) of travel (10 m /
  // 1.5 s at a ped light, where only red-light runners matter) is tested against the crossing line.
  bool carDanger(const NavSeg& c, bool light) {
    auto segSeg = [](float ax, float ay, float bx, float by, float cx, float cy, float dx, float dy) {
      auto orient = [](float px, float py, float qx, float qy, float rx, float ry) {
        return (qx - px) * (ry - py) - (qy - py) * (rx - px);
      };
      float o1 = orient(ax, ay, bx, by, cx, cy), o2 = orient(ax, ay, bx, by, dx, dy);
      float o3 = orient(cx, cy, dx, dy, ax, ay), o4 = orient(cx, cy, dx, dy, bx, by);
      if (((o1 > 0) != (o2 > 0)) && ((o3 > 0) != (o4 > 0))) return 0.f;
      float t;
      return std::min(std::min(sa::segDistance2D(ax, ay, cx, cy, dx, dy, t), sa::segDistance2D(bx, by, cx, cy, dx, dy, t)),
                      std::min(sa::segDistance2D(cx, cy, ax, ay, bx, by, t), sa::segDistance2D(dx, dy, ax, ay, bx, by, t)));
    };
    auto danger = [&](float x, float y, float z, float angle, float speed) {
      float sp = std::fabs(speed);
      if (sp < 0.7f || std::fabs(z - c.az) > 6.f) return false;
      float fx = -std::sin(angle), fy = std::cos(angle);
      if (speed < 0) fx = -fx, fy = -fy;
      float reach = light ? std::max(10.f, sp * 1.5f) : std::max(25.f, sp * 3.f);
      float ex = x + fx * reach, ey = y + fy * reach;
      if (std::fabs(x - c.ax) > reach + c.len + 5 || std::fabs(y - c.ay) > reach + c.len + 5) return false;
      return segSeg(x - fx * 2.f, y - fy * 2.f, ex, ey, c.ax, c.ay, c.bx, c.by) < 3.f;
    };
    for (auto& tc : traffic)
      if (danger(tc.car.pos[0], tc.car.pos[1], tc.car.pos[2], tc.car.angle, tc.speed)) return true;
    if ((driving || coasting) && danger(activeCar.pos.x, activeCar.pos.y, activeCar.pos.z, activeCar.angle, activeCar.speed))
      return true;
    return false;
  }
  // Reached the end node of the walked segment: wait at the kerb, turn back at a dead end, or go on.
  void arriveNode(Ped& pd, bool kerbAhead) {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    if (pd.nav == Ped::NavCross) pedLog.crossings++, pd.logCross++;
    pd.stuckHits = 0;
    if (kerbAhead) {
      pd.nav = Ped::NavKerb;
      pd.navT = 0, pd.navLeft = 0;
      pd.idle = pd.kerbClip, pd.idleOnce = true, pd.idleT = 0;
      pedLog.kerbWaits++;
      if ((pd.navNextCross & sa::kPedCrossLight) && !sa::RoadPaths::pedsMayCross(timeSeconds)) pedLog.lightWaits++;
      return;
    }
    if (!pd.navNext.valid() || pd.navNext == pd.navFrom) {  // dead end: stand a moment, then go back
      sa::PedNodeRef back = pd.navFrom;
      beginSegment(pd, pd.navTo, back, pd.navCross);
      pd.nav = Ped::NavPause;
      pd.navLeft = 1.5f + 2.5f * U(rng);
      pd.idle = U(rng) < 0.5f ? ifp.find("flee_lkaround_01") : ifp.find("XPRESSscratch");
      pd.idleOnce = true, pd.idleT = 0;
      pedLog.pauses++;
      return;
    }
    beginSegment(pd, pd.navTo, pd.navNext, pd.navNextCross);
    pd.nav = (pd.navCross & sa::kPedCrossRoad) ? Ped::NavCross : Ped::NavWalk;
  }
  void endChat(Ped& pd) {
    static const char* bye[] = {"endchat_01", "endchat_02", "endchat_03"};
    pd.nav = Ped::NavPause;
    pd.idle = ifp.find(bye[rng() % 3]);
    pd.idleOnce = true, pd.idleT = 0;
    pd.navLeft = pd.idle ? pd.idle->duration : 0.5f;
    pd.chatWith = 0;
    pd.chatCool = 40.f + 20.f * std::uniform_real_distribution<float>(0.f, 1.f)(rng);
    pd.shift = pd.obsShift = 0.75f, pd.holdT = 3.f;  // the two walk off keeping right, past each other
  }
  // Wandering on the ped network: walk segment to segment with smooth steering, wait at kerbs,
  // pause, chat. Returns false for a ped that is off the network (the caller roams the pavement).
  bool wanderStep(Ped& pd, float dt, sa::PlayerInput& in) {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    const sa::V3 pos = pd.body.pos;
    pd.navT += dt, pd.idleT += dt, pd.scanT -= dt, pd.chatCool -= dt;
    if (!pedNav.ready() || pedNavOff) return false;
    if (pd.nav == Ped::NavFree) {
      if (pd.scanT > 0) return false;
      pd.scanT = 2.f;
      if (!joinNet(pd, 25.f)) return false;
    }
    auto faceTo = [&](float yaw, float rate) {
      float diff = std::remainder(yaw - pd.body.heading, 6.2831853f);
      pd.body.heading += std::clamp(diff, -rate * dt, rate * dt);
      pd.yaw = pd.body.heading;
    };
    in.forward = 0;
    if (pd.nav == Ped::NavPause) {
      pd.navLeft -= dt;
      if (pd.navTo.valid() && pd.navLeft < 0.8f && !pd.rejoin) {  // turn to the way on before walking off
        NavSeg s = navSeg(pd.navFrom, pd.navTo);
        faceTo(std::atan2(s.dy, s.dx), 3.f);
      }
      if (pd.navLeft > 0) return true;
      if (pd.rejoin || !pd.navTo.valid()) {
        pd.rejoin = false;
        if (!joinNet(pd, 40.f)) {
          pd.nav = Ped::NavFree;
          pd.scanT = 2.f;
          return false;
        }
      }
      pd.nav = (pd.navCross & sa::kPedCrossRoad) ? Ped::NavCross : Ped::NavWalk;
      pd.navT = 0;
      return true;
    }
    if (pd.nav == Ped::NavChat) {
      Ped* o = pedByUid(pd.chatWith);
      if (!o || o->state != Ped::Wander || o->nav != Ped::NavChat || o->chatWith != pd.uid) {
        endChat(pd);
        return true;
      }
      faceTo(std::atan2(o->body.pos.y - pos.y, o->body.pos.x - pos.x), 4.f);
      pd.navLeft -= dt, pd.roleT -= dt;
      if (pd.talker && pd.roleT <= 0) {  // take turns talking
        pd.talker = false, o->talker = true;
        o->roleT = 2.5f + 2.5f * U(rng);
      }
      pd.idle = pd.talker ? ifp.find("IDLE_chat") : nullptr;
      pd.idleOnce = false;
      if (pd.navLeft <= 0) endChat(*o), endChat(pd);
      return true;
    }
    if (pd.nav == Ped::NavKerb) {
      NavSeg c = navSeg(pd.navTo, pd.navNext);
      faceTo(std::atan2(c.dy, c.dx), 3.f);
      if (pd.idleT > 6.f + 3.f * U(rng)) pd.idle = pd.kerbClip, pd.idleOnce = true, pd.idleT = 0;  // look again
      pd.navLeft -= dt;
      if (pd.navLeft > 0) return true;
      pd.navLeft = 0.25f;
      bool light = pd.navNextCross & sa::kPedCrossLight;
      double cyc = timeSeconds - sa::RoadPaths::kLightCycle * std::floor(timeSeconds / sa::RoadPaths::kLightCycle);
      bool lightOk = !light || (sa::RoadPaths::pedsMayCross(timeSeconds) && sa::RoadPaths::kLightCycle - cyc > 2.0);
      bool fromCrossing = pd.navCross & sa::kPedCrossRoad;
      float minLook = fromCrossing ? 0.f : 0.8f;  // straight on from a traffic island
      // Halfway over (a crossing chain with no island): only a car about to arrive holds it up.
      bool midRoad = fromCrossing && roadish(pos);
      if (pd.navT >= minLook && (midRoad ? !carDanger(c, true) : lightOk && !carDanger(c, light))) {
        beginSegment(pd, pd.navTo, pd.navNext, pd.navNextCross);
        pd.nav = Ped::NavCross;
        pd.navT = 0;
        return true;
      }
      if (!light && pd.navT > 25.f) {  // traffic never clears: walk on along the kerb instead
        sa::PedNeighbour nb[16];
        int n = pedNav.neighbours(pd.navTo, nb, 16);
        for (int k = 0; k < n; k++)
          if (!(nb[k].cross & sa::kPedCrossRoad) && (nb[k].n != pd.navFrom || k == n - 1)) {
            beginSegment(pd, pd.navTo, nb[k].n, nb[k].cross);
            pd.nav = Ped::NavWalk;
            pd.navT = 0;
            break;
          }
      }
      return true;
    }
    // NavWalk / NavCross: follow this ped's own line along the segment (pure pursuit).
    bool crossing = pd.nav == Ped::NavCross;
    NavSeg s = navSeg(pd.navFrom, pd.navTo);  // the node line (heights, end of the network)
    // This ped's line: from where its last one ended to its own point at the end node.
    float ex, ey;
    lanePoint(pd, pd.navFrom, pd.navTo, pd.navNext, ex, ey);
    float ldx = ex - pd.segAx, ldy = ey - pd.segAy, len = std::hypot(ldx, ldy);
    if (len < 0.05f) ldx = s.dx, ldy = s.dy, len = 0.05f;
    else ldx /= len, ldy /= len;
    float rx = ldy, ry = -ldx;  // right of the walking direction
    float off = pd.shift;       // passing people and obstacles
    float p0x = pd.segAx + rx * off, p0y = pd.segAy + ry * off;
    float along = (pos.x - p0x) * ldx + (pos.y - p0y) * ldy;
    float lat = (pos.x - p0x) * rx + (pos.y - p0y) * ry;
    float remaining = len - along;
    auto pathZAt = [&](float x, float y) {  // height of the node line next to (x, y)
      float t = std::clamp(((x - s.ax) * s.dx + (y - s.ay) * s.dy) / s.len, 0.f, 1.f);
      return s.az + (s.bz - s.az) * t;
    };
    float pathZ = pathZAt(pos.x, pos.y);
    if (pd.navT > 1.f && (std::fabs(lat) > 8.f || along < -8.f || remaining < -8.f || std::fabs(pos.z - pathZ) > 4.f)) {
      // Shoved, teleported or lost: back onto the nearest segment.
      if (!joinNet(pd, 40.f)) {
        pd.nav = Ped::NavFree;
        pd.scanT = 2.f;
        return false;
      }
      return true;
    }
    bool haveNext = pd.navNext.valid();
    bool deadEnd = !haveNext || pd.navNext == pd.navFrom;
    bool kerbAhead = haveNext && !deadEnd && (pd.navNextCross & sa::kPedCrossRoad);
    bool stopAtEnd = kerbAhead || deadEnd;
    const float L = crossing ? 1.2f : 1.5f;
    NavSeg n2{};
    float cornerCos = -1, n2x = 0, n2y = 0;
    if (!stopAtEnd) {  // direction of the next part of this ped's line (its far end approximated)
      n2 = navSeg(pd.navTo, pd.navNext);
      float o2 = pd.lane * pedNav.node(pd.navNext).width;
      n2x = n2.bx + n2.dy * o2 - ex, n2y = n2.by - n2.dx * o2 - ey;
      float l2 = std::hypot(n2x, n2y);
      if (l2 > 0.05f) n2x /= l2, n2y /= l2;
      else n2x = n2.dx, n2y = n2.dy;
      cornerCos = ldx * n2x + ldy * n2y;
    }
    bool blend = !stopAtEnd && cornerCos > -0.3f;
    float aimX, aimY;
    if (blend && remaining < L) {  // cut the corner onto the next part of the line
      float k = L - std::max(remaining, 0.f);
      aimX = ex + n2y * off + n2x * k, aimY = ey - n2x * off + n2y * k;
    } else {
      float a = std::clamp(along + L, 0.f, len);
      aimX = p0x + ldx * a, aimY = p0y + ldy * a;
    }
    float endD = std::hypot(p0x + ldx * len - pos.x, p0y + ldy * len - pos.y);
    float queue = 0;  // others already waiting at this kerb: stop a little behind them
    if (kerbAhead && remaining < 3.f)
      for (auto& op : peds)
        if (op.get() != &pd && op->nav == Ped::NavKerb && op->navTo == pd.navTo &&
            std::hypot(op->body.pos.x - pos.x, op->body.pos.y - pos.y) < 1.6f)
          queue = 0.8f;
    bool arrived = stopAtEnd ? (remaining < 0.3f + queue || endD < 0.35f) : blend ? (remaining < 0.6f || endD < 0.8f)
                                                                                 : (remaining < 0.35f || endD < 0.45f);
    if (arrived) {
      arriveNode(pd, kerbAhead);
      if (pd.nav != Ped::NavWalk && pd.nav != Ped::NavCross) return true;
    }
    // Scans a few times a second: walls and parked cars on the line ahead, chats, pauses.
    if (pd.scanT <= 0) {
      pd.scanT = 0.35f + 0.1f * U(rng);
      static const float cands[] = {0.f, 0.8f, -0.8f, 1.5f, -1.5f};
      auto clear = [&](float c) {  // is this ped's line moved c to the right free ahead?
        for (float ahead : {0.4f, 1.3f, 2.6f}) {
          float x = pd.segAx + rx * c + ldx * (along + ahead), y = pd.segAy + ry * c + ldy * (along + ahead);
          if (carBoxHit(x, y, pos.z + 0.5f, 0.45f)) return false;
        }
        float a2 = along + 2.6f;
        float x = pd.segAx + rx * c + ldx * a2, y = pd.segAy + ry * c + ldy * a2;
        float z = pos.z + pathZAt(x, y) - pathZ;  // follow the path's slope from the ped's own height
        sa::Hit h = collision.raycast({pos.x, pos.y, pos.z + 0.9f}, {x, y, std::max(z, pos.z) + 0.9f});
        return !h.hit || std::fabs(h.normal.z) > 0.6f;  // walls block; slopes and steps don't
      };
      if (pd.holdT > 0) {
      } else if (clear(0.f)) pd.obsShift = 0;
      else if (!clear(pd.obsShift))
        for (float c : cands)
          if (c != 0.f && clear(c)) {
            pd.obsShift = c;
            break;
          }
      if (!crossing && pd.chatCool <= 0 && pd.life > 4.f) {  // two people meeting may stop for a chat
        int chatting = 0;
        for (auto& op : peds) chatting += op->nav == Ped::NavChat;
        for (auto& op : peds) {
          Ped& o = *op;
          if (&o == &pd || o.state != Ped::Wander || o.nav != Ped::NavWalk || o.chatCool > 0 || o.life < 4.f) continue;
          float dx = o.body.pos.x - pos.x, dy = o.body.pos.y - pos.y, d2 = dx * dx + dy * dy;
          if (d2 < 0.9f * 0.9f || d2 > 2.8f * 2.8f || std::fabs(o.body.pos.z - pos.z) > 0.8f) continue;
          if ((chatting + 2) * 3 > (int)peds.size() + 3 || U(rng) > 0.5f || roadish(pos) || roadish(o.body.pos)) {
            pd.chatCool = 8.f;  // not now: ask again a bit later
            break;
          }
          pd.nav = o.nav = Ped::NavChat;
          pd.chatWith = o.uid, o.chatWith = pd.uid;
          pd.navLeft = o.navLeft = 6.f + 7.f * U(rng);
          pd.talker = true, o.talker = false;
          pd.roleT = 2.f + 2.5f * U(rng);
          pd.idleT = o.idleT = 0;
          pd.navT = o.navT = 0;
          pedLog.chats++;
          return true;
        }
      }
      if (!crossing && remaining > 2.5f && along > 1.f && U(rng) < 0.4f / 70.f && !roadish(pos)) {  // stop a few seconds
        pd.nav = Ped::NavPause;
        pd.navLeft = 2.5f + 3.5f * U(rng);
        float r = U(rng);
        pd.idle = r < 0.35f ? ifp.find("XPRESSscratch") : r < 0.65f ? ifp.find("flee_lkaround_01") : nullptr;
        pd.idleOnce = true, pd.idleT = 0;
        pedLog.pauses++;
        return true;
      }
    }
    // People ahead: drift sideways, passing on the right when head-on.
    float fx = std::cos(pd.yaw), fy = std::sin(pd.yaw), mySp = pd.body.speed2d;
    float want = 0;
    auto avoid = [&](const sa::V3& op, const sa::V3& ov, float radius) {
      float dx = op.x - pos.x, dy = op.y - pos.y;
      float f = dx * fx + dy * fy;
      float l = -dx * fy + dy * fx;  // + = on my left
      if (f > -0.6f && f < 0.2f && std::fabs(l) < 0.9f && std::fabs(op.z - pos.z) < 1.5f) {  // beside me: make room
        want += (l > 0 ? 1.f : -1.f) * (0.9f - std::fabs(l)) * 1.2f;
        return;
      }
      if (f < 0.2f || f > 4.f || std::fabs(op.z - pos.z) > 1.5f) return;
      float closing = mySp - (ov.x * fx + ov.y * fy);
      if (closing < 0.25f && f > 1.f) return;  // walking away at my pace
      float need = 0.75f + radius;
      if (std::fabs(l) > need) return;
      float side = l < -0.15f ? -1.f : 1.f;  // obstacle on my right: go left; else go right
      want += side * (need - std::fabs(l)) * (1.f - f / 4.f) * 1.6f;
    };
    for (auto& op : peds)
      if (op.get() != &pd) avoid(op->body.pos, op->body.vel, 0.35f);
    if (!driving) avoid(player.pos, player.vel, 0.4f);
    want = std::clamp(want, -1.4f, 1.4f);
    pd.shift += (std::clamp(want + pd.obsShift, -1.6f, 1.6f) - pd.shift) * std::min(1.f, 3.f * dt);
    // Stuck against something the scans can't see (thin poles): step right, then left, then go
    // back; just short of a kerb or dead end, simply stop there.
    pd.holdT -= dt;
    if (pd.stuck > 0.6f) {
      pd.stuck = 0;
      if (stopAtEnd && remaining < 2.5f) {
        arriveNode(pd, kerbAhead);
        return true;
      }
      if (++pd.stuckHits >= 3) {
        beginSegment(pd, pd.navTo, pd.navFrom, pd.navCross, true);
        pd.stuckHits = 0;
      } else {
        pd.obsShift = (pd.stuckHits == 1 ? 1.f : -1.f) * (0.7f + 0.5f * U(rng));
        pd.holdT = 2.5f;
      }
    }
    // Turn-rate limited steering towards the aim point; slower through sharp turns and when stopping.
    float diff = std::remainder(std::atan2(aimY - pos.y, aimX - pos.x) - pd.yaw, 6.2831853f);
    pd.yaw = std::remainder(pd.yaw + std::clamp(diff, -3.2f * dt, 3.2f * dt), 6.2831853f);
    float k = 1.f - std::clamp((std::fabs(diff) - 0.35f) / 1.5f, 0.f, 0.4f);
    if (stopAtEnd && remaining < 0.8f) k *= 0.75f;
    k *= pd.pace * (crossing ? 1.3f : 1.f);
    in.forward = 1;
    in.camYaw = pd.yaw;
    in.walkSpeedOverride = pd.walkSpeed * std::clamp(k, 0.6f, 1.4f);
    return true;
  }
  // A spawn point on the ped network between rMin and rMax from the player (out of the camera's
  // view when closer than 50 m), weighted by segment length and the nodes' spawn rates. netNear
  // tells whether any ped segment exists nearby at all (else the caller uses the pavement method).
  std::vector<int> spawnSegs;
  std::vector<float> spawnCum;
  bool spawnSpotOnNet(bool initial, float rMin, float rMax, float& x, float& y, float& gz, int& si, float& st, bool& netNear) {
    std::uniform_real_distribution<float> U(0.f, 1.f);
    netNear = false;
    if (!pedNav.ready() || pedNavOff) return false;
    pedNav.segmentsNear(player.pos.x, player.pos.y, rMax, spawnSegs);
    spawnCum.clear();
    size_t w = 0;
    float total = 0;
    for (int i : spawnSegs) {
      const sa::PedSeg& s = pedNav.seg(i);
      const sa::PathNode &a = pedNav.node(s.a), &b = pedNav.node(s.b);
      if (std::fabs(0.5f * (a.z + b.z) - player.pos.z) > 25.f) continue;
      float t, d = sa::segDistance2D(player.pos.x, player.pos.y, a.x, a.y, b.x, b.y, t);
      if (d > rMax) continue;
      netNear = true;
      if ((s.cross & sa::kPedCrossRoad) || s.spawn <= 0) continue;
      if (std::max(std::hypot(a.x - player.pos.x, a.y - player.pos.y), std::hypot(b.x - player.pos.x, b.y - player.pos.y)) < rMin)
        continue;
      total += s.len * s.spawn;
      spawnSegs[w++] = i;
      spawnCum.push_back(total);
    }
    spawnSegs.resize(w);
    if (spawnSegs.empty()) return false;
    float f[3], r[3], u[3];
    cam.basis(f, r, u);
    float fl = std::max(1e-3f, std::hypot(f[0], f[1]));
    for (int attempt = 0; attempt < 6; attempt++) {
      size_t k = std::lower_bound(spawnCum.begin(), spawnCum.end(), U(rng) * total) - spawnCum.begin();
      k = std::min(k, spawnSegs.size() - 1);
      const sa::PedSeg& s = pedNav.seg(spawnSegs[k]);
      const sa::PathNode &a = pedNav.node(s.a), &b = pedNav.node(s.b);
      float t = U(rng), side = (U(rng) - 0.5f) * std::min(a.width, b.width);
      float dx = (b.x - a.x) / s.len, dy = (b.y - a.y) / s.len;
      float px = a.x + (b.x - a.x) * t + dy * side, py = a.y + (b.y - a.y) * t - dx * side, pz = a.z + (b.z - a.z) * t;
      float dist = std::hypot(px - player.pos.x, py - player.pos.y);
      if (dist < rMin || dist > rMax) continue;
      if (!initial && dist < 50.f) {
        float vx = px - cam.pos[0], vy = py - cam.pos[1], vl = std::max(1e-3f, std::hypot(vx, vy));
        if ((vx * f[0] + vy * f[1]) / (vl * fl) > std::cos(1.0f)) continue;  // in view
      }
      bool crowded = false;
      for (auto& op : peds)
        if (std::fabs(op->body.pos.x - px) < 1.5f && std::fabs(op->body.pos.y - py) < 1.5f) crowded = true;
      if (crowded || carBoxHit(px, py, pz + 0.5f, 0.5f)) continue;
      sa::Hit h;
      if (!groundAt(px, py, pz + 2.f, pz - 3.f, h, gz) || h.normal.z < 0.7f) continue;
      if (!pedSurf[h.material] && pedNav.roadDistance(px, py, gz, 6.f) < 6.f) continue;  // not in the road
      x = px, y = py, si = spawnSegs[k], st = t;
      return true;
    }
    return false;
  }
  void updatePeds(float dt) {
    auto tSpawn = std::chrono::steady_clock::now();
    // Despawn far peds.
    for (size_t i = 0; i < peds.size();) {
      float dx = peds[i]->body.pos.x - player.pos.x, dy = peds[i]->body.pos.y - player.pos.y;
      if (!pedsOn || dx * dx + dy * dy > 85.f * 85.f || peds[i]->body.pos.z < player.pos.z - 60) {
        peds[i] = std::move(peds.back());
        peds.pop_back();
      } else {
        i++;
      }
    }
    if (!pedsOn) return;
    if (!pedNavBuilt) pedNav.build(roadPaths), pedNavBuilt = true;
    sa::Atmos now;  // from the clock: `atmos` is only refreshed when a frame is drawn
    atmosphere.evaluate(clockHours, now);
    float day = std::clamp(now.day, 0.f, 1.f);
    size_t maxPeds = (size_t)(6 + 10 * day);
    pedSpawnTimer -= dt;
    int tries = populateNow ? 400 : 6;
    std::uniform_real_distribution<float> U(0.f, 1.f);
    while (peds.size() < maxPeds && (populateNow || pedSpawnTimer <= 0) && tries-- > 0) {
      std::vector<std::string> pool = pedPool();
      if (pool.empty()) break;
      // On the ped path network when there is one nearby, else on a random pavement spot.
      float rMin = populateNow ? 6.f : 30.f, rMax = populateNow ? 56.f : 62.f;
      float x = 0, y = 0, gz = 0, segT = 0;
      int seg = -1;
      bool netNear = false;
      if (!spawnSpotOnNet(populateNow, rMin, rMax, x, y, gz, seg, segT, netNear)) {
        if (netNear) continue;
        float ang = U(rng) * 6.2831853f, dist = rMin + U(rng) * (rMax - rMin);
        x = player.pos.x + std::cos(ang) * dist, y = player.pos.y + std::sin(ang) * dist;
        sa::Hit h;
        if (!groundAt(x, y, player.pos.z + 25.f, player.pos.z - 25.f, h, gz)) continue;
        if (!pedSurf[h.material] || h.normal.z < 0.85f) continue;
      }
      std::string model = pool[rng() % pool.size()];
      CharTemplate* t = requestPedTemplate(model, populateNow);
      if (t->state != 1) {
        pedSpawnTimer = 0.1f;
        break;
      }
      auto make = [&](const std::string& model, const CharTemplate* t, float x, float y, float gz) {
        auto pd = std::make_unique<Ped>();
        pd->model = model;
        initInstance(pd->ch, *t);
        pd->body.pos = {x, y, gz + 0.05f};
        pd->yaw = U(rng) * 6.2831853f;
        pd->body.heading = pd->yaw;
        pd->think = U(rng) * 0.3f;
        pd->walk = walkAnimFor(t->animGroup);
        float ns = sa::naturalSpeed(pd->walk);
        if (ns > 0.1f) pd->walkSpeed = ns;  // else keep the walk_player fallback above
        pd->run = runAnimFor(t->animGroup);
        float rs = sa::naturalSpeed(pd->run);
        if (rs > 0.5f) pd->runSpeed = rs;
        const std::string& ptype = pop.peds[pop.pedByName[model]].pedType;
        pd->gang = ptype.rfind("GANG", 0) == 0;
        pd->female = ptype == "CIVFEMALE" || ptype == "PROSTITUTE";
        pd->uid = nextPedUid++;
        pd->stance = stanceFor(t->animGroup);
        pd->kerbClip = kerbClipFor(t->animGroup);
        pd->pace = 0.92f + 0.16f * U(rng);
        pd->lane = U(rng) - 0.5f;
        pd->chatCool = 5.f + 20.f * U(rng);
        peds.push_back(std::move(pd));
        return peds.back().get();
      };
      Ped* pd = make(model, t, x, y, gz);
      if (seg >= 0) {
        const sa::PedSeg& s = pedNav.seg(seg);
        bool fwd = U(rng) < 0.5f;
        beginSegment(*pd, fwd ? s.a : s.b, fwd ? s.b : s.a, s.cross);
        NavSeg g = navSeg(pd->navFrom, pd->navTo);
        pd->yaw = pd->body.heading = std::atan2(g.dy, g.dx);
        float side = (x - g.ax) * g.dy - (y - g.ay) * g.dx;  // spawned this far right of the line
        if (g.w > 0.05f) pd->lane = std::clamp(side / g.w, -0.5f, 0.5f);
        pd->nav = Ped::NavWalk;
        pedLog.spawnNode++;
        // Now and then two people stand chatting where they appear.
        bool pair = peds.size() < maxPeds && U(rng) < 0.2f;
        std::string m2 = pool[rng() % pool.size()];
        const CharTemplate* t2 = pair ? requestPedTemplate(m2, populateNow) : nullptr;
        float px = x + g.dx * 1.2f, py = y + g.dy * 1.2f;
        sa::Hit h2;
        float gz2;
        if (pair && t2->state == 1 && !roadish(pd->body.pos) &&
            groundAt(px, py, gz + 1.f, gz - 1.f, h2, gz2) && std::fabs(gz2 - gz) < 0.3f && !carBoxHit(px, py, gz + 0.5f, 0.4f) &&
            !collision.raycast({x, y, gz + 0.9f}, {px, py, gz2 + 0.9f}).hit) {
          Ped* o = make(m2, t2, px, py, gz2);
          o->lane = pd->lane;
          beginSegment(*o, pd->navTo, pd->navFrom, s.cross, true);
          o->yaw = o->body.heading = pd->yaw + 3.14159265f;
          pd->nav = o->nav = Ped::NavChat;
          pd->chatWith = o->uid, o->chatWith = pd->uid;
          pd->navLeft = o->navLeft = 6.f + 12.f * U(rng);
          pd->talker = true, o->talker = false;
          pd->roleT = 2.f + 2.5f * U(rng);
          pedLog.spawnNode++, pedLog.chats++;
        }
      } else {
        pd->scanT = 2.f;  // roams the pavement, looking for the ped network now and then
        pedLog.spawnPave++;
      }
      pedSpawnTimer = 0.35f;
    }
    auto tStep = std::chrono::steady_clock::now();
    reactToPlayer();
    for (auto& pp : peds) stepPed(*pp, dt);
    separatePeds();
    if (pedLog.on) {
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStep).count();
      pedLog.stepMs.push_back((float)ms);
      pedLog.spawnMs.push_back((float)std::chrono::duration<double, std::milli>(tStep - tSpawn).count());
      pedLog.pedCount += peds.size();
      pedLogSample(dt);
    }
    populateNow = false;
  }
  // Parked cars from the map's car generators (random models from cargrp.dat where the map says -1).
  void updateParkedCars(float dt) {
    carScanTimer -= dt;
    if (carScanTimer > 0 && !populateNow) return;
    carScanTimer = 0.5f;
    const float inR = 130.f, outR = 170.f;
    for (auto it = parked.begin(); it != parked.end();) {
      float dx = it->second.pos[0] - player.pos.x, dy = it->second.pos[1] - player.pos.y;
      if (!carsOn || dx * dx + dy * dy > outR * outR) it = parked.erase(it);
      else ++it;
    }
    if (!carsOn) return;
    for (size_t gi = 0; gi < pop.carGens.size(); gi++) {
      const sa::CarGen& g = pop.carGens[gi];
      float dx = g.pos[0] - player.pos.x, dy = g.pos[1] - player.pos.y;
      if (dx * dx + dy * dy > inR * inR || parked.count((int)gi)) continue;
      uint64_t h = (uint64_t)gi * 0x9E3779B97F4A7C15ULL;
      h ^= h >> 29;
      int id = g.model;
      if (id < 0) {
        auto names = pop.groupNames(pop.carGroups, "CASUAL_POOR", std::max(1, pop.cityAt(g.pos[0], g.pos[1])));
        if (names.empty()) continue;
        auto f = pop.vehicleByName.find(names[h % names.size()]);
        if (f == pop.vehicleByName.end()) continue;
        id = f->second;
      }
      auto v = pop.vehicles.find(id);
      if (v == pop.vehicles.end() || v->second.type != "car") continue;
      ParkedCar pc;
      pc.id = id;
      std::copy(g.pos, g.pos + 3, pc.pos);
      pc.angle = g.angle;  // radians; vehicle models face +Y
      int c1 = g.col1, c2 = g.col2;
      auto cc = pop.carColours.find(v->second.model);
      if ((c1 < 0 || c2 < 0) && cc != pop.carColours.end() && !cc->second.empty()) {
        auto& pr = cc->second[(h >> 8) % cc->second.size()];
        if (c1 < 0) c1 = pr[0];
        if (c2 < 0) c2 = pr[1];
      }
      for (int k = 0; k < 2; k++) {
        int ci = k == 0 ? c1 : c2;
        auto c = ci >= 0 && ci < (int)pop.palette.size() ? pop.palette[ci] : std::array<uint8_t, 3>{200, 200, 200};
        for (int j = 0; j < 3; j++) pc.col[k][j] = c[j] / 255.f;
        pc.col[k][3] = 1;
      }
      parked[(int)gi] = pc;
    }
  }
  // Places a parked car on the ground once its model (and so its height) is known.
  void settleCar(ParkedCar& pc, const GpuModel& gm) {
    sa::Hit h;
    float gz;
    if (groundAt(pc.pos[0], pc.pos[1], pc.pos[2] + 3.f, pc.pos[2] - 8.f, h, gz)) pc.pos[2] = gz - gm.minZ;
    else pc.pos[2] -= gm.minZ;
    pc.placed = true;
  }
  void pickCarColours(int id, uint64_t seed, float col[2][4]) const {
    int c1 = -1, c2 = -1;
    auto v = pop.vehicles.find(id);
    if (v != pop.vehicles.end()) {
      auto cc = pop.carColours.find(v->second.model);
      if (cc != pop.carColours.end() && !cc->second.empty()) {
        auto& pr = cc->second[seed % cc->second.size()];
        c1 = pr[0], c2 = pr[1];
      }
    }
    for (int k = 0; k < 2; k++) {
      int ci = k == 0 ? c1 : c2;
      auto c = ci >= 0 && ci < (int)pop.palette.size() ? pop.palette[ci] : std::array<uint8_t, 3>{200, 200, 200};
      for (int j = 0; j < 3; j++) col[k][j] = c[j] / 255.f;
      col[k][3] = 1;
    }
  }
  // ---- AI traffic (src/traffic.*): this side picks models, gathers obstacles, syncs the cars.
  sa::TrafficSim trafficSim;
  std::vector<sa::TrafficObstacle> trafficObst;
  std::vector<sa::TrafficAgent*> trafficPtrs;
  sa::TrafficView trafficView() const {
    sa::TrafficView v;
    float f[3];
    cam.forward(f);
    v.cx = cam.pos[0], v.cy = cam.pos[1], v.cz = cam.pos[2];
    v.fx = f[0], v.fy = f[1], v.fz = f[2];
    v.px = player.pos.x, v.py = player.pos.y;
    return v;
  }
  // Half footprint of a car model once it is loaded (keeps the defaults before that).
  void trafficSize(int defId, float& halfW, float& halfL) const {
    auto it = models.find(defId);
    if (it == models.end() || it->second.state != 1) return;
    halfW = std::max(0.6f, 0.5f * (it->second.bmax[0] - it->second.bmin[0]));
    halfL = std::max(1.2f, 0.5f * (it->second.bmax[1] - it->second.bmin[1]));
  }
  void updateTraffic(float dt) {
    auto tStart = Clock::now();
    if (!trafficSim.ready()) trafficSim.init(&roadPaths, [this](float x, float y) { return pop.cityAt(x, y); });
    sa::TrafficView view = trafficView();
    for (size_t i = 0; i < traffic.size();) {
      if (!carsOn || trafficSim.shouldDespawn(traffic[i].ai, view)) {
        trafficSim.forget(traffic[i].ai);
        traffic[i] = std::move(traffic.back());
        traffic.pop_back();
      } else {
        i++;
      }
    }
    if (!carsOn || roadPaths.totalVehNodes() == 0) return;
    // What traffic must not drive into: parked cars, the player's car, the player and peds.
    trafficObst.clear();
    auto addCar = [&](int defId, float x, float y, float z, float ang, float vx, float vy, uint8_t kind) {
      sa::TrafficObstacle o{x, y, z, 1.0f, 2.4f, ang, vx, vy, kind};
      auto it = models.find(defId);
      if (it != models.end() && it->second.state == 1) o.z += it->second.minZ;  // origin -> wheels
      trafficSize(defId, o.halfW, o.halfL);
      trafficObst.push_back(o);
    };
    for (auto& kv : parked) addCar(kv.second.id, kv.second.pos[0], kv.second.pos[1], kv.second.pos[2], kv.second.angle, 0, 0, 0);
    if (driving || coasting) {
      sa::TrafficObstacle o{activeCar.pos.x, activeCar.pos.y, activeCar.pos.z + activeCar.minZ, activeCar.halfW, activeCar.halfL, activeCar.angle,
                            activeCar.vel.x, activeCar.vel.y, 1};
      trafficObst.push_back(o);
    }
    if (!driving) trafficObst.push_back({player.pos.x, player.pos.y, player.pos.z, 0.4f, 0.4f, 0, player.vel.x, player.vel.y, 2});
    for (auto& pp : peds)
      trafficObst.push_back({pp->body.pos.x, pp->body.pos.y, pp->body.pos.z, 0.4f, 0.4f, 0, pp->body.vel.x, pp->body.vel.y, 2});
    // Pick up shoves from collisions (position, heading, lost speed) and model sizes.
    auto syncPtrs = [&]() {
      trafficPtrs.clear();
      for (auto& tc : traffic) trafficPtrs.push_back(&tc.ai);
    };
    for (auto& tc : traffic) {
      sa::TrafficAgent& a = tc.ai;
      a.x = tc.car.pos[0], a.y = tc.car.pos[1], a.angle = tc.car.angle;
      a.speed = std::min(a.speed, std::max(0.f, tc.speed));
      trafficSize(tc.car.id, a.halfW, a.halfL);
      a.wheelbase = std::clamp(1.16f * a.halfL, 2.2f, 4.6f);
    }
    syncPtrs();
    int target = trafficSim.targetCount(clockHours, player.pos.x, player.pos.y), near = 0;
    for (auto& tc : traffic)  // cars driving off into the distance in view don't count
      near += (tc.car.pos[0] - player.pos.x) * (tc.car.pos[0] - player.pos.x) + (tc.car.pos[1] - player.pos.y) * (tc.car.pos[1] - player.pos.y) <
              160.f * 160.f;
    trafficSpawnTimer -= dt;
    int tries = populateNow ? 80 : 3;
    while (near < target && (int)traffic.size() < target + 6 && (populateNow || trafficSpawnTimer <= 0) && tries-- > 0) {
      sa::TrafficAgent a;
      if (!trafficSim.trySpawn(view, populateNow, trafficPtrs, trafficObst, timeSeconds, a)) continue;
      auto names = pop.groupNames(pop.carGroups, "CASUAL_POOR", std::max(1, pop.cityAt(a.x, a.y)));
      if (names.empty()) break;
      auto f = pop.vehicleByName.find(names[rng() % names.size()]);
      if (f == pop.vehicleByName.end()) continue;
      auto v = pop.vehicles.find(f->second);
      if (v == pop.vehicles.end() || v->second.type != "car") continue;
      TrafficCar tc;
      tc.car.id = f->second;
      tc.car.pos[0] = a.x, tc.car.pos[1] = a.y, tc.car.pos[2] = a.groundZ;
      tc.car.angle = a.angle;
      pickCarColours(tc.car.id, rng(), tc.car.col);
      tc.uid = nextTrafficUid++;
      a.uid = tc.uid;
      trafficSize(tc.car.id, a.halfW, a.halfL);
      a.wheelbase = std::clamp(1.16f * a.halfL, 2.2f, 4.6f);
      tc.speed = a.speed;
      tc.ai = std::move(a);
      traffic.push_back(std::move(tc));
      trafficSim.stats.spawns++, near++;
      syncPtrs();
      trafficSpawnTimer = 0.3f;
    }
    auto tStep = Clock::now();
    trafficSim.step(trafficPtrs, trafficObst, timeSeconds, dt, [this](float x, float y, float zt, float zb, float& gz) {
      sa::Hit h;
      return groundAt(x, y, zt, zb, h, gz);
    });
    trafficSim.lastMs = std::chrono::duration<float, std::milli>(Clock::now() - tStep).count();
    for (auto& tc : traffic) {
      const sa::TrafficAgent& a = tc.ai;
      tc.car.pos[0] = a.x, tc.car.pos[1] = a.y, tc.car.angle = a.angle;
      tc.speed = a.speed, tc.steer = a.steer;
      if (a.route.size() >= 2) {
        tc.curArea = a.route[0].area, tc.curNode = a.route[0].node;
        tc.nextArea = a.route[1].area, tc.nextNode = a.route[1].node;
        tc.laneOffset = a.route[0].laneOff, tc.targetSpeed = a.route[0].cruise * a.speedFactor;
      }
      // Offline runs have no loader threads: load the model now, or the car keeps the
      // unloaded-model height (body on the road) until the next step.
      if (!async && models[tc.car.id].state == 0) loadModel(tc.car.id);
      auto it = models.find(tc.car.id);
      if (it != models.end() && it->second.state == 1) {
        tc.car.pos[2] = a.groundZ - it->second.minZ;
        tc.car.placed = true;
      } else {
        tc.car.pos[2] = a.groundZ;
      }
    }
    float ms = std::chrono::duration<float, std::milli>(Clock::now() - tStart).count();
    if (trafficSim.logOn && ms > 1.f)
      std::fprintf(stderr, "traffic slow frame: %.2f ms (step %.2f), cars %zu, populate %d\n", ms, trafficSim.lastMs, traffic.size(), (int)populateNow);
    trafficSim.stats.msSum += ms, trafficSim.stats.costFrames++, trafficSim.stats.slowFrames += ms > 0.5f;
    trafficSim.stats.msMax = std::max(trafficSim.stats.msMax, ms);
  }
  // Keeps a character's feet point outside parked and traffic cars' boxes.
  void pushOutOfCars(sa::V3& p, float radius) {
    auto pushOne = [&](const ParkedCar& pc) {
      if (!pc.placed) return;
      auto it = models.find(pc.id);
      if (it == models.end() || it->second.state != 1) return;
      const GpuModel& gm = it->second;
      float dx = p.x - pc.pos[0], dy = p.y - pc.pos[1];
      if (dx * dx + dy * dy > 64.f) return;
      float c = std::cos(pc.angle), s = std::sin(pc.angle);
      float lx = dx * c + dy * s, ly = -dx * s + dy * c, lz = p.z - pc.pos[2];
      if (lz < gm.bmin[2] - 0.5f || lz > gm.bmax[2] - 0.2f) return;
      float x0 = gm.bmin[0] - radius, x1 = gm.bmax[0] + radius, y0 = gm.bmin[1] - radius, y1 = gm.bmax[1] + radius;
      if (lx <= x0 || lx >= x1 || ly <= y0 || ly >= y1) return;
      float pushes[4] = {lx - x0, x1 - lx, ly - y0, y1 - ly};
      int m = (int)(std::min_element(pushes, pushes + 4) - pushes);
      if (m == 0) lx = x0;
      else if (m == 1) lx = x1;
      else if (m == 2) ly = y0;
      else ly = y1;
      p.x = pc.pos[0] + lx * c - ly * s;
      p.y = pc.pos[1] + lx * s + ly * c;
    };
    for (auto& kv : parked) pushOne(kv.second);
    for (auto& tc : traffic) pushOne(tc.car);
    if (coasting) {
      ParkedCar pc;
      pc.id = activeCar.defId;
      pc.pos[0] = activeCar.pos.x, pc.pos[1] = activeCar.pos.y, pc.pos[2] = activeCar.pos.z;
      pc.angle = activeCar.angle;
      pc.placed = true;
      pushOne(pc);
    }
  }
  void updateZone(float dt) {
    const sa::Zone* z = pop.zoneAt(player.pos.x, player.pos.y, player.pos.z);
    std::string label = z ? z->label : "";
    if (label != zoneLabel) {
      zoneLabel = label;
      std::string t = label.empty() ? "" : pop.text.get(label);
      if (!t.empty() && t != zoneText) zoneTimer = 4.5f;
      if (!t.empty()) zoneText = t;
    }
    zoneTimer = std::max(0.f, zoneTimer - dt);
    vehTimer = std::max(0.f, vehTimer - dt);
  }
  const sa::HandlingData& handlingFor(int defId) const {
    static const sa::HandlingData kDefault;
    auto vit = pop.vehicles.find(defId);
    if (vit == pop.vehicles.end()) return kDefault;
    auto hit = pop.handling.find(vit->second.handlingId);
    return hit == pop.handling.end() ? kDefault : hit->second;
  }
  // ---- vehicle visuals: separately drawn wheels and lights ----
  // How one car's wheels and lamps are drawn this frame.
  struct CarPose {
    float steer = 0;                  // front wheel angle (radians, + = left)
    float spin[4] = {0, 0, 0, 0};     // rolling angle per slot (0 FL, 1 FR, 2 RL, 3 RR), grows driving forward
    float lift[4] = {0, 0, 0, 0};     // suspension travel per slot (m, + = up)
    uint8_t lights = 0;               // bit 0 head + tail lamps on, bit 1 braking
  };
  // Wheel animation state the traffic AI doesn't keep (by TrafficCar::uid).
  struct TrafficWheels {
    float prevSpeed = 0, prevAngle = 0, spinF = 0, spinR = 0, brakeHold = 0;
    bool seen = false, init = false;
    CarPose pose;
  };
  std::unordered_map<uint32_t, TrafficWheels> trafficWheels;
  CarPose activePose;
  float activeSpinF = 0, activeSpinR = 0, activePhysSpin[4] = {0, 0, 0, 0};
  bool activePhysSpinLive = false, trafficSteerLive = false;
  static bool headlightHours(float h) { return h < 6.5f || h > 19.5f; }
  // Rolling radius of the front (or rear) wheels of a loaded model.
  static float wheelRadius(const GpuModel& gm, bool front) {
    for (const sa::WheelPart& w : gm.wheels)
      if (w.front == front) return std::max(0.1f, w.radius);
    return 0.35f;
  }
  // Car-space transform of one wheel: pivot, suspension lift, steer (front wheels), spin about the axle (X).
  static Mat4 wheelMatrix(const sa::WheelPart& w, const CarPose& p) {
    float a = w.front ? p.steer : 0.f, b = -p.spin[w.slot & 3];  // forward roll turns the top towards +Y
    float ca = std::cos(a), sa_ = std::sin(a), cb = std::cos(b), sb = std::sin(b);
    Mat4 m = {{ca, sa_, 0, 0, -sa_ * cb, ca * cb, sb, 0, sa_ * sb, -ca * sb, cb, 0, w.pivot[0], w.pivot[1],
               w.pivot[2] + p.lift[w.slot & 3], 1}};
    return m;
  }
  // Fills the wheel and lamp tables of a vehicle model (txdMutex held by the caller).
  void finishVehicleModel(const sa::ModelData& md, const std::string& txd, GpuModel& gm) {
    gm.wheels = md.wheels;
    for (size_t wi = 0; wi < md.wheels.size(); wi++)
      for (uint32_t s = md.wheels[wi].firstSub; s < md.wheels[wi].firstSub + md.wheels[wi].subCount && s < gm.subs.size(); s++)
        gm.subs[s].wheel = (int8_t)wi;
    const GpuTex* on = findTextureLocked(txd, "vehiclelightson128");
    for (size_t s = 0; s < gm.subs.size() && s < md.subs.size(); s++) {
      GpuSub& g = gm.subs[s];
      if (!g.light) continue;
      g.texOn = on && md.subs[s].texture == "vehiclelights128" ? on->tex : g.tex;
      // Lamp centres and sizes: the light material's triangles grouped by distance (one material key can
      // cover lamps on both sides of the car).
      struct Box {
        float mn[3], mx[3];
      };
      std::vector<Box> boxes;
      const sa::SubMesh& sm = md.subs[s];
      for (uint32_t i = sm.firstIndex; i + 2 < sm.firstIndex + sm.indexCount && i + 2 < md.indices.size(); i += 3) {
        Box t = {{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}};
        for (int c = 0; c < 3; c++) {
          const sa::Vertex& v = md.verts[md.indices[i + c]];
          float p[3] = {v.px, v.py, v.pz};
          for (int k = 0; k < 3; k++) t.mn[k] = std::min(t.mn[k], p[k]), t.mx[k] = std::max(t.mx[k], p[k]);
        }
        Box* into = nullptr;
        for (Box& b : boxes) {
          bool near = true;
          for (int k = 0; k < 3; k++) near = near && t.mn[k] < b.mx[k] + 0.2f && t.mx[k] > b.mn[k] - 0.2f;
          if (near) {
            into = &b;
            break;
          }
        }
        if (!into) boxes.push_back(t);
        else
          for (int k = 0; k < 3; k++) into->mn[k] = std::min(into->mn[k], t.mn[k]), into->mx[k] = std::max(into->mx[k], t.mx[k]);
      }
      for (const Box& b : boxes) {
        GpuModel::Lamp lp;
        for (int k = 0; k < 3; k++) lp.pos[k] = 0.5f * (b.mn[k] + b.mx[k]);
        lp.size = std::clamp(std::max(b.mx[0] - b.mn[0], b.mx[2] - b.mn[2]), 0.12f, 0.45f);
        lp.type = g.light;
        bool merged = false;
        for (auto& o : gm.lamps)
          if (o.type == lp.type && std::fabs(o.pos[0] - lp.pos[0]) < 0.25f && std::fabs(o.pos[1] - lp.pos[1]) < 0.4f &&
              std::fabs(o.pos[2] - lp.pos[2]) < 0.25f) {
            merged = true;
            break;
          }
        if (!merged && gm.lamps.size() < 16) gm.lamps.push_back(lp);
      }
    }
  }
  // Soft round sprite for lamp glow (white, alpha falls off from the centre), made on first use.
  __strong id<MTLTexture> glowTex;
  id<MTLTexture> glowTexture() {
    if (glowTex) return glowTex;
    const int n = 64;
    std::vector<uint8_t> px((size_t)n * n * 4);
    for (int y = 0; y < n; y++)
      for (int x = 0; x < n; x++) {
        float dx = (x + 0.5f) / n * 2 - 1, dy = (y + 0.5f) / n * 2 - 1, r = std::sqrt(dx * dx + dy * dy);
        float core = std::max(0.f, 1.f - r * 3.f), halo = std::max(0.f, 1.f - r);
        float a = std::min(1.f, core * 0.9f + halo * halo * 0.55f);
        uint8_t* p = &px[((size_t)y * n + x) * 4];
        p[0] = p[1] = p[2] = 255, p[3] = (uint8_t)std::lround(a * 255);
      }
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:n
                                                                                height:n
                                                                             mipmapped:NO];
    glowTex = [device newTextureWithDescriptor:d];
    [glowTex replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:0 withBytes:px.data() bytesPerRow:n * 4];
    return glowTex;
  }
  const CarPose& trafficPose(const TrafficCar& tc) const {
    static const CarPose kRest;
    auto it = trafficWheels.find(tc.uid);
    return it == trafficWheels.end() ? kRest : it->second.pose;
  }
  // Wheel spin, steering, suspension and lights for traffic and the player's car (parked cars stay at rest).
  void animateWheels(float dt) {
    if (dt <= 0) return;
    bool night = headlightHours(clockHours);
    for (auto& kv : trafficWheels) kv.second.seen = false;
    for (TrafficCar& tc : traffic) {
      TrafficWheels& tw = trafficWheels[tc.uid];
      tw.seen = true;
      auto mit = models.find(tc.car.id);
      const GpuModel* gm = mit != models.end() && mit->second.state == 1 ? &mit->second : nullptr;
      float rf = gm ? wheelRadius(*gm, true) : 0.35f, rr = gm ? wheelRadius(*gm, false) : 0.35f;
      if (!tw.init) tw.prevSpeed = tc.speed, tw.prevAngle = tc.car.angle, tw.init = true;
      tw.spinF = std::remainder(tw.spinF + tc.speed * dt / rf, 6.2831853f);
      tw.spinR = std::remainder(tw.spinR + tc.speed * dt / rr, 6.2831853f);
      tc.wheelSpin = tw.spinR;
      CarPose& p = tw.pose;
      p.spin[0] = p.spin[1] = tw.spinF, p.spin[2] = p.spin[3] = tw.spinR;
      // Steering: the AI's own wheel angle when it sets one, else from the yaw rate (bicycle model).
      if (tc.steer != 0) trafficSteerLive = true;
      float want = tc.steer;
      if (!trafficSteerLive) {
        float yawRate = std::remainder(tc.car.angle - tw.prevAngle, 6.2831853f) / dt;
        float wb = 2.7f;
        if (gm && gm->wheels.size() >= 2) {
          float yf = -1e9f, yr = 1e9f;
          for (const sa::WheelPart& w : gm->wheels) yf = std::max(yf, w.pivot[1]), yr = std::min(yr, w.pivot[1]);
          wb = std::max(1.f, yf - yr);
        }
        want = std::fabs(tc.speed) > 0.5f ? std::atan(wb * yawRate / tc.speed) : p.steer;
        want = std::clamp(want, -0.6f, 0.6f);
        p.steer += (want - p.steer) * std::min(1.f, 8.f * dt);
      } else {
        p.steer = std::clamp(want, -0.7f, 0.7f);
      }
      // Brake lights while slowing down or standing (a driver holds the brake at a stop).
      float accel = (tc.speed - tw.prevSpeed) / dt;
      if (accel < -1.5f || std::fabs(tc.speed) < 0.3f) tw.brakeHold = 0.3f;
      else tw.brakeHold = std::max(0.f, tw.brakeHold - dt);
      p.lights = (night ? 1 : 0) | (tw.brakeHold > 0 ? 2 : 0);
      tw.prevSpeed = tc.speed, tw.prevAngle = tc.car.angle;
    }
    for (auto it = trafficWheels.begin(); it != trafficWheels.end();)
      if (!it->second.seen) it = trafficWheels.erase(it);
      else ++it;
    // The player's car (also while it rolls on after the player got out).
    if (driving || coasting) {
      auto mit = models.find(activeCar.defId);
      const GpuModel* gm = mit != models.end() && mit->second.state == 1 ? &mit->second : nullptr;
      float rf = gm ? wheelRadius(*gm, true) : 0.35f, rr = gm ? wheelRadius(*gm, false) : 0.35f;
      for (int k = 0; k < 4; k++)
        if (activeCar.wheelSpin[k] != activePhysSpin[k]) activePhysSpinLive = true;
      std::copy(activeCar.wheelSpin, activeCar.wheelSpin + 4, activePhysSpin);
      activeSpinF = std::remainder(activeSpinF + activeCar.speed * dt / rf, 6.2831853f);
      activeSpinR = std::remainder(activeSpinR + activeCar.speed * dt / rr, 6.2831853f);
      CarPose& p = activePose;
      for (int k = 0; k < 4; k++) {
        p.spin[k] = activePhysSpinLive ? activeCar.wheelSpin[k] : (k < 2 ? activeSpinF : activeSpinR);
        p.lift[k] = std::clamp(activeCar.wheelOffset[k], -0.3f, 0.3f);
      }
      p.steer = activeCar.steerAngle;
      p.lights = 0;
      if (driving) {
        bool braking = (lastVehIn.throttle < -0.05f && activeCar.speed > 0.5f) || lastVehIn.handbrake;
        p.lights = (night ? 1 : 0) | (braking ? 2 : 0);
      }
    } else {
      activePose = CarPose{};
      activeSpinF = activeSpinR = 0;
    }
  }
  // Turns the driverless activeCar back into an ordinary parked car.
  void parkActiveCar() {
    ParkedCar pc;
    pc.id = activeCar.defId;
    pc.pos[0] = activeCar.pos.x, pc.pos[1] = activeCar.pos.y, pc.pos[2] = activeCar.pos.z;
    pc.angle = activeCar.angle;
    std::memcpy(pc.col, activeCar.col, sizeof pc.col);
    pc.placed = true;
    parked[nextDrivenKey--] = pc;
    coasting = false;
  }
  void updateCoastingCar(float dt) {
    updateShovedCars(dt);
    if (!coasting || driving) return;
    activeCar.update(collision, handlingFor(activeCar.defId), sa::VehicleInput{}, dt);
    collideActiveCar();
    if ((activeCar.grounded || activeCar.atRest) && std::fabs(activeCar.speed) < 0.3f) parkActiveCar();
  }
  // ---------------------------------------------------------------- car-vs-car collision
  // Parked and traffic cars have no physics of their own; when the player's (or the rolling) car
  // hits one it gets a slide velocity here that friction then takes away.
  struct CarShove {
    float vx = 0, vy = 0, w = 0;
  };
  std::unordered_map<int, CarShove> parkedShove;          // parked key -> slide
  std::unordered_map<uint32_t, CarShove> trafficShove;    // traffic uid -> slide
  std::unordered_map<uint32_t, float> trafficStun;        // traffic uid -> seconds since it was hit
  sa::CarBox carBoxOf(const ParkedCar& pc, const GpuModel& gm, const CarShove* sh, float fwdSpeed) const {
    sa::CarBox b;
    float c = std::cos(pc.angle), s = std::sin(pc.angle);
    float lx = 0.5f * (gm.bmin[0] + gm.bmax[0]), ly = 0.5f * (gm.bmin[1] + gm.bmax[1]);
    b.centre = {pc.pos[0] + lx * c - ly * s, pc.pos[1] + lx * s + ly * c, pc.pos[2] + 0.5f * (gm.bmin[2] + gm.bmax[2])};
    b.yaw = pc.angle;
    for (int k = 0; k < 3; k++) b.half[k] = std::max(0.3f, 0.5f * (gm.bmax[k] - gm.bmin[k]));
    const sa::HandlingData& hd = handlingFor(pc.id);
    b.mass = std::max(200.f, hd.mass);
    b.inertia = std::max(hd.turnMass, b.mass * 0.8f);
    b.vel = {-s * fwdSpeed + (sh ? sh->vx : 0.f), c * fwdSpeed + (sh ? sh->vy : 0.f), 0};
    b.angVel = sh ? sh->w : 0.f;
    return b;
  }
  // Called right after activeCar.update (driving or rolling driverless).
  void collideActiveCar() {
    const sa::HandlingData& hd = handlingFor(activeCar.defId);
    float reach = activeCar.halfL + 7.f;
    auto near = [&](const ParkedCar& pc) {
      float dx = pc.pos[0] - activeCar.pos.x, dy = pc.pos[1] - activeCar.pos.y;
      return dx * dx + dy * dy < reach * reach && std::fabs(pc.pos[2] - activeCar.pos.z) < 6.f;
    };
    for (auto& kv : parked) {
      ParkedCar& pc = kv.second;
      if (!near(pc)) continue;
      auto it = models.find(pc.id);
      if (it == models.end() || it->second.state != 1) continue;
      if (!pc.placed) settleCar(pc, it->second);  // normally done when it is first drawn
      if (std::fabs(pc.pos[2] - activeCar.pos.z) > 4.f) continue;
      auto sit = parkedShove.find(kv.first);
      sa::CarBox b = carBoxOf(pc, it->second, sit == parkedShove.end() ? nullptr : &sit->second, 0.f);
      sa::CarHit hit = activeCar.collideBox(hd, b);
      if (!hit.hit) continue;
      CarShove& sh = parkedShove[kv.first];
      sh.vx += hit.impulse.x / b.mass, sh.vy += hit.impulse.y / b.mass, sh.w += hit.yawImpulse / b.inertia;
      pc.pos[0] += hit.push.x, pc.pos[1] += hit.push.y;
      if (physLog())
        std::fprintf(stderr, "car hit parked %d: depth %.2f m, impulse %.0f N s, my speed %.1f, it now at %.1f %.1f sliding %.1f m/s\n",
                     kv.first, hit.depth, std::hypot(hit.impulse.x, hit.impulse.y), activeCar.speed, pc.pos[0], pc.pos[1],
                     std::hypot(sh.vx, sh.vy));
    }
    for (auto& tc : traffic) {
      if (!tc.car.placed || !near(tc.car) || std::fabs(tc.car.pos[2] - activeCar.pos.z) > 4.f) continue;
      auto it = models.find(tc.car.id);
      if (it == models.end() || it->second.state != 1) continue;
      auto sit = trafficShove.find(tc.uid);
      sa::CarBox b = carBoxOf(tc.car, it->second, sit == trafficShove.end() ? nullptr : &sit->second, tc.speed);
      sa::CarHit hit = activeCar.collideBox(hd, b);
      if (!hit.hit) continue;
      // The AI's own speed stops; the knock carries on as a slide.
      float fx = -std::sin(tc.car.angle), fy = std::cos(tc.car.angle);
      float vx = b.vel.x + hit.impulse.x / b.mass, vy = b.vel.y + hit.impulse.y / b.mass;
      CarShove& sh = trafficShove[tc.uid];
      tc.speed = std::clamp(vx * fx + vy * fy, 0.f, tc.speed) * 0.5f;
      sh.vx = vx - fx * tc.speed, sh.vy = vy - fy * tc.speed;
      sh.w += hit.yawImpulse / b.inertia;
      trafficStun[tc.uid] = 0;
      tc.car.pos[0] += hit.push.x, tc.car.pos[1] += hit.push.y;
      if (physLog())
        std::fprintf(stderr, "car hit traffic %u: depth %.2f m, impulse %.0f N s, my speed %.1f, its speed %.1f slide %.1f m/s\n", tc.uid,
                     hit.depth, std::hypot(hit.impulse.x, hit.impulse.y), activeCar.speed, tc.speed, std::hypot(sh.vx, sh.vy));
    }
  }
  static bool physLog() {  // SA_PHYSLOG=1: print car-vs-car contacts (test runs)
    static const bool on = std::getenv("SA_PHYSLOG") != nullptr;
    return on;
  }
  // Moves knocked parked/traffic cars until friction stops them, and holds hit traffic cars back.
  void updateShovedCars(float dt) {
    auto slide = [&](ParkedCar& pc, CarShove& sh) {
      float sp = std::hypot(sh.vx, sh.vy);
      if (sp > 0.01f) {
        float nx = pc.pos[0] + sh.vx * dt, ny = pc.pos[1] + sh.vy * dt, z = pc.pos[2];
        auto it = models.find(pc.id);
        float half = it != models.end() ? 0.5f * (it->second.bmax[0] - it->second.bmin[0]) : 1.f;
        float ex = sh.vx / sp * half, ey = sh.vy / sp * half;
        if (collision.raycast({pc.pos[0], pc.pos[1], z}, {nx + ex, ny + ey, z}).hit) {
          sh.vx = sh.vy = 0;  // stopped by a wall
        } else {
          pc.pos[0] = nx, pc.pos[1] = ny;
          sa::Hit h;
          float gz;
          if (it != models.end() && it->second.state == 1 && groundAt(nx, ny, z + 1.5f, z - 4.f, h, gz))
            pc.pos[2] = gz - it->second.minZ;
        }
        float dec = std::min(sp, 5.5f * dt) / sp;  // tyres scrubbing sideways / brakes on
        sh.vx -= sh.vx * dec, sh.vy -= sh.vy * dec;
      }
      pc.angle = std::remainder(pc.angle + sh.w * dt, 6.2831853f);
      sh.w *= std::exp(-2.5f * dt);
      if (std::fabs(sh.w) < 0.01f) sh.w = 0;
      return std::hypot(sh.vx, sh.vy) > 0.01f || sh.w != 0;
    };
    for (auto it = parkedShove.begin(); it != parkedShove.end();) {
      auto pit = parked.find(it->first);
      if (pit == parked.end() || !slide(pit->second, it->second)) it = parkedShove.erase(it);
      else ++it;
    }
    auto findTraffic = [&](uint32_t uid) -> TrafficCar* {
      for (auto& tc : traffic)
        if (tc.uid == uid) return &tc;
      return nullptr;
    };
    for (auto it = trafficShove.begin(); it != trafficShove.end();) {
      TrafficCar* tc = findTraffic(it->first);
      if (!tc || !slide(tc->car, it->second)) it = trafficShove.erase(it);
      else ++it;
    }
    for (auto it = trafficStun.begin(); it != trafficStun.end();) {
      TrafficCar* tc = findTraffic(it->first);
      it->second += dt;
      if (!tc || it->second > 2.5f) {
        it = trafficStun.erase(it);
        continue;
      }
      float cap = it->second < 1.5f ? 0.f : (it->second - 1.5f) * 8.f;  // stands still, then pulls away
      tc->speed = std::min(tc->speed, cap);
      ++it;
    }
  }
  // Horizontal gap between the player and a car's footprint (0 when touching or inside).
  float carGap(const ParkedCar& pc) const {
    auto it = models.find(pc.id);
    if (it == models.end() || it->second.state != 1) return 1e9f;
    const GpuModel& gm = it->second;
    float dx = player.pos.x - pc.pos[0], dy = player.pos.y - pc.pos[1];
    if (std::fabs(player.pos.z - pc.pos[2]) > 2.5f) return 1e9f;
    float c = std::cos(pc.angle), s = std::sin(pc.angle);
    float lx = dx * c + dy * s, ly = -dx * s + dy * c;
    float ox = std::max({gm.bmin[0] - lx, 0.f, lx - gm.bmax[0]});
    float oy = std::max({gm.bmin[1] - ly, 0.f, ly - gm.bmax[1]});
    return std::sqrt(ox * ox + oy * oy);
  }
  // Car the player can get into with F/Enter: footprint within 2 m, like standing by a door.
  // -2 = the car the player just stepped out of (still rolling), INT_MIN = none.
  static constexpr float kEnterGap = 2.0f;
  int nearestEnterableCar() const {
    int best = INT_MIN;
    float bestGap = kEnterGap;
    if (coasting) {
      ParkedCar pc;
      pc.id = activeCar.defId;
      pc.pos[0] = activeCar.pos.x, pc.pos[1] = activeCar.pos.y, pc.pos[2] = activeCar.pos.z;
      pc.angle = activeCar.angle;
      float g = carGap(pc);
      if (g < bestGap) bestGap = g, best = -2;
    }
    for (auto& kv : parked)
      if (kv.second.placed) {
        float g = carGap(kv.second);
        if (g < bestGap) bestGap = g, best = kv.first;
      }
    for (size_t i = 0; i < traffic.size(); i++)
      if (traffic[i].car.placed) {
        float g = carGap(traffic[i].car);
        if (g < bestGap) bestGap = g, best = 1000000 + (int)i;
      }
    return best;
  }
  void toggleVehicle() {
    if (!walkMode) return;
    if (driving) {
      // Driver's door is on the car's left (-X); use the right side when the left is
      // blocked by a wall or has no ground under it.
      float rx = std::cos(activeCar.angle), ry = std::sin(activeCar.angle);
      float off = activeCar.halfW + 0.65f, cz = activeCar.pos.z + 0.6f;
      float ex = 0, ey = 0, gz = 0;
      bool found = false;
      for (float side : {-1.f, 1.f}) {
        float x = activeCar.pos.x + side * rx * off, y = activeCar.pos.y + side * ry * off;
        if (collision.raycast({activeCar.pos.x, activeCar.pos.y, cz}, {x, y, cz}).hit) continue;
        sa::Hit h;
        float z;
        if (!groundAt(x, y, activeCar.pos.z + 2.f, activeCar.pos.z - 5.f, h, z)) continue;
        ex = x, ey = y, gz = z, found = true;
        break;
      }
      if (!found) return;  // boxed in on both sides: stay in the car
      carDoor(activeCar.defId, {ex, ey, gz + 1.f}, 0.5f);
      player.pos = {ex, ey, gz + 0.05f};
      player.vel = {0, 0, 0};
      player.heading = activeCar.angle + 1.5707963f;
      player.grounded = true;
      driving = false;
      if (std::fabs(activeCar.speed) > 1.0f) coasting = true;  // the car rolls on without you
      else parkActiveCar();
      return;
    }
    int key = nearestEnterableCar();
    if (key == INT_MIN) return;
    if (key == -2) {  // back into the car that is still rolling
      coasting = false;
      driving = true;
      carDoor(activeCar.defId, {activeCar.pos.x, activeCar.pos.y, activeCar.pos.z + 0.5f}, 0.45f);
      return;
    }
    if (coasting) parkActiveCar();  // activeCar is about to be reused
    bool fromTraffic = key >= 1000000;
    ParkedCar pc = fromTraffic ? traffic[(size_t)(key - 1000000)].car : parked[key];
    auto it = models.find(pc.id);
    if (it == models.end() || it->second.state != 1) return;
    const GpuModel& gm = it->second;
    activeCar = sa::VehicleState();
    activeCar.defId = pc.id;
    activeCar.pos = {pc.pos[0], pc.pos[1], pc.pos[2]};
    activeCar.angle = pc.angle;
    activeCar.minZ = gm.minZ;
    activeCar.halfW = std::max(0.6f, 0.5f * (gm.bmax[0] - gm.bmin[0]));
    activeCar.halfL = std::max(1.2f, 0.5f * (gm.bmax[1] - gm.bmin[1]));
    std::copy(gm.bmin, gm.bmin + 3, activeCar.bmin);
    std::copy(gm.bmax, gm.bmax + 3, activeCar.bmax);
    if (auto vd = pop.vehicles.find(pc.id); vd != pop.vehicles.end())
      activeCar.wheelRadius = std::max(0.25f, 0.5f * vd->second.wheelScaleR);
    std::memcpy(activeCar.col, pc.col, sizeof activeCar.col);
    activeCar.grounded = true;
    if (fromTraffic) {
      size_t idx = (size_t)(key - 1000000);
      traffic[idx] = std::move(traffic.back());
      traffic.pop_back();
    } else {
      parked.erase(key);
    }
    driving = true;
    carDoor(activeCar.defId, {activeCar.pos.x, activeCar.pos.y, activeCar.pos.z + 0.5f}, 0.45f);
    cam.yaw = activeCar.angle + 1.5707963f;
    cam.pitch = -0.18f;
    auto vit = pop.vehicles.find(activeCar.defId);
    if (vit != pop.vehicles.end()) {
      std::string name = pop.text.get(vit->second.gameName);
      if (name.empty()) name = vit->second.gameName;
      if (!name.empty()) vehText = name, vehTimer = 3.5f;
    }
  }
  // ---------------------------------------------------------------- sound
  // Declaration order matters: the mixer is destroyed first, so its device callback stops
  // before the music stream and banks it reads from go away.
  sa::SfxLibrary sfx;
  sa::MusicStream music;
  sa::Radio radio;
  sa::Mixer mixer;
  bool audioReady = false, radioReady = false;
  double audioSumMs = 0, audioMaxMs = 0;  // bench
  float sfxVolume = 0.8f, radioVolume = 0.7f;  // Audio Setup sliders, 0..1
  uint32_t nextTrafficUid = 1;
  struct AudioStats {
    int ui = 0, feet = 0, pedFeet = 0, engines = 0, horn = 0, crash = 0, pain = 0, doors = 0, skid = 0, tunes = 0;
  } astats;
  sa::VehicleInput lastVehIn;
  float landedAir = 0;  // set when the player lands; seconds spent in the air
  int loadTune[2] = {0, 0}, cityAmb = 0, windVoice[2] = {0, 0}, retuneVoice = 0;
  float tuneLevel = 0, cityLevel = 0, windLevel = 0, retuneT = 0, radioCooldown = 0;
  int engIdle = 0, engRev = 0, roadVoice = 0, skidVoice = 0, hornVoice = 0, skidBank = -1, skidSound = -1;
  int carAudioModel = -1, gear = 1;
  float engRpm = 0, engLoad = 0, engStart = 0, crashCooldown = 0, skidLevel = 0;
  bool liftArmed = false;
  sa::V3 prevCarVel;
  struct DelayedSfx {
    float t;
    int bank, sound;
    float vol;
    sa::V3 pos;
  };
  std::vector<DelayedSfx> delayedSfx;  // e.g. a door shutting a moment after it opened
  struct TrafficVoice {
    int idle = 0, rev = 0;
    bool seen = false;
  };
  std::unordered_map<uint32_t, TrafficVoice> trafficVoices;
  std::unordered_map<int, int> stationByModel;  // the player's radio choice per car model
  std::string radioText;
  float radioTimer = 0;

  const VehAudio* vehAudio(int defId) const {
    int i = defId - 400;
    if (i < 0 || i >= (int)(sizeof kVehAudio / sizeof kVehAudio[0])) return nullptr;
    return &kVehAudio[i];
  }
  void initAudio(const std::string& dataDir, bool device) {
    std::string err;
    if (!sfx.open(dataDir, err)) {
      std::fprintf(stderr, "warning: no sound: %s\n", err.c_str());
      return;
    }
    radioReady = radio.open(dataDir, music, err);
    if (!radioReady) std::fprintf(stderr, "warning: no radio: %s\n", err.c_str());
    mixer.music = &music;
    bool dev = device && mixer.startDevice();
    if (device && !dev) std::fprintf(stderr, "warning: no audio output device\n");
    for (int b : {0, 1, 2, 3, 4, 5, 6, 39, 51, 59, 60, 74, 82, 138, 144, 145, 146}) sfx.count(b);
    audioReady = true;
    if (!device && radioReady) {  // offline test runs: make the radio deterministic
      auto t0 = Clock::now();
      while (!radio.probed() && Clock::now() - t0 < std::chrono::seconds(10)) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (radio.probed())
      std::fprintf(stderr, "radio: %d tracks with audio, %d placeholders%s\n", radio.realTracks(), radio.placeholderTracks(),
                   radio.hasOwnMusic(1) ? "" : " (station music missing from this copy: stations play the BEATS songs)");
    std::fprintf(stderr, "audio: %d sound banks, %.1f MB preloaded, output %s\n", sfx.banks(), sfx.bytesLoaded() / 1048576.0,
                 dev ? "CoreAudio" : "offline");
  }
  int rndi(int lo, int hi) { return hi <= lo ? lo : lo + (int)(rng() % (uint32_t)(hi - lo + 1)); }
  float rndf(float lo, float hi) {
    std::uniform_real_distribution<float> U(lo, hi);
    return U(rng);
  }
  static float smooth01(float a, float b, float x) {
    float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
    return t * t * (3 - 2 * t);
  }
  int sfxPlay(int bank, int sound, float vol, float pitch = 1, int bus = sa::kBusGame, float pan = 0, bool loop = false) {
    if (!audioReady) return 0;
    sa::PlayDesc d;
    d.snd = sfx.get(bank, sound);
    d.volume = vol, d.pitch = pitch, d.bus = bus, d.pan = pan, d.loop = loop;
    return mixer.play(d);
  }
  int sfxAt(int bank, int sound, const sa::V3& p, float vol, float pitch = 1, float ref = 4, float maxd = 60, bool loop = false) {
    if (!audioReady) return 0;
    sa::PlayDesc d;
    d.snd = sfx.get(bank, sound);
    d.volume = vol, d.pitch = pitch, d.loop = loop;
    d.positional = true;
    d.pos[0] = p.x, d.pos[1] = p.y, d.pos[2] = p.z;
    d.refDist = ref, d.maxDist = maxd;
    return mixer.play(d);
  }
  void moveVoice(int h, const sa::V3& p) {
    float q[3] = {p.x, p.y, p.z};
    mixer.setPos(h, q);
  }
  void stopVoice(int& h) {
    if (h) mixer.stop(h);
    h = 0;
  }
  // Frontend sounds are stereo pairs (left, right). GENRL bank 60: 0 back, 2 error,
  // 4 highlight, 6 select. Bank 59: 14 info, 23 radio click.
  void uiSound(int first, int bank = 60, float vol = 0.5f) {
    if (!audioReady) return;
    sfxPlay(bank, first, vol, 1, sa::kBusFrontend, -1);
    sfxPlay(bank, first + 1, vol, 1, sa::kBusFrontend, 1);
    astats.ui++;
  }
  // FEET banks: 0 generic (sounds 1-5), 1 grass, 2 gravel, 3 metal, 4 sand, 5 tile, 6 wood.
  int footBankFor(const sa::Hit& h, float x, float y) const {
    if (!h.hit) return 0;
    if (h.material == 0) return radarGreen(x, y) ? 1 : 0;  // untyped lawns, as for the grass
    const std::string& n = h.material < surfNames.size() ? surfNames[h.material] : std::string();
    auto has = [&](const char* k) { return n.find(k) != std::string::npos; };
    if (has("SAND")) return 4;
    if (has("GRASS") || has("MEADOW") || has("FLOWERBED") || has("VEGETATION") || has("HEDGE") || has("BUSHY") ||
        has("WOODLAND") || has("WOODDENSE") || has("FOREST") || has("FORREST") || has("CORNFIELD") || has("MARSH"))
      return 1;
    if (has("GRAVEL") || has("DIRT") || has("MUD") || has("WASTEGROUND") || has("RUBBLE") || has("ROCK") ||
        has("MOUNTAIN") || has("RAILTRACK") || has("BUILDINGSITE") || has("JUNKYARD") || has("DUMP"))
      return 2;
    if (has("METAL") || has("GIRDER") || has("CONTAINER") || has("SCAFFOLD") || has("GARAGE_DOOR")) return 3;
    if (has("WOOD") || has("FLOORBOARD") || has("CRATES")) return 6;
    if (has("TILE") || has("KIRCHENFLOOR") || has("711FLOOR") || has("FASTFOODFLOOR") || has("GLASS")) return 5;
    return 0;
  }
  void footstep(const sa::V3& p, float vol, bool isPlayer) {
    sa::Hit h = collision.raycast({p.x, p.y, p.z + 0.4f}, {p.x, p.y, p.z - 1.2f});
    int bank = footBankFor(h, p.x, p.y);
    int n = sfx.count(bank);
    if (n <= 0) return;
    int snd = bank == 0 ? rndi(1, std::min(5, n - 1)) : rndi(0, std::min(bank == 4 ? 3 : 4, n - 1));
    float v = vol * std::pow(10.f, rndf(-3.f, 3.f) / 20.f);
    sfxAt(bank, snd, p, v, rndf(0.94f, 1.06f), isPlayer ? 3.f : 2.5f, isPlayer ? 40.f : 25.f);
    (isPlayer ? astats.feet : astats.pedFeet)++;
  }
  // PAIN_A: 144 CJ, 145 female, 146 male (groans first, screams at the end of each bank).
  void pedPain(const Ped& pd, bool scream) {
    int bank = pd.female ? 145 : 146;
    int lo = pd.female ? (scream ? 88 : 25) : (scream ? 69 : 7);
    int hi = pd.female ? (scream ? 130 : 87) : (scream ? 100 : 68);
    sa::V3 p = pd.body.pos;
    p.z += 1.0f;
    sfxAt(bank, rndi(lo, hi), p, 0.65f, rndf(0.95f, 1.05f), 4.f, 45.f);
    astats.pain++;
  }
  // GENRL 138 (vehicle general): doors open 39-43, shut 32-36 by door type (light, old, new, truck, van).
  void carDoor(int defId, const sa::V3& p, float delayShut) {
    const VehAudio* va = vehAudio(defId);
    static const int open[5] = {39, 41, 40, 43, 42}, shut[5] = {32, 34, 33, 36, 35};
    int t = va && va->door >= 0 && va->door < 5 ? va->door : 2;
    sfxAt(138, open[t], p, 0.55f, rndf(0.97f, 1.03f), 3.f, 35.f);
    delayedSfx.push_back({delayShut, 138, shut[t], 0.6f, p});
    astats.doors++;
  }
  std::string stationName(int st) {
    if (st <= 0) return gxt("FEA_NON", "RADIO OFF");
    std::string key = "FEA_R" + std::to_string(st - 1);
    return gxt(key.c_str(), "RADIO");
  }
  void tuneRadio(int st, bool show) {
    if (!radioReady) return;
    radio.tune(st);
    if (driving) stationByModel[activeCar.defId] = st;
    if (show) radioText = stationName(st), radioTimer = 2.5f;
    astats.tunes++;
  }
  // R / mouse wheel in a car: next or previous station, with the original's retune noise.
  void nextStation(int dir) {
    if (!driving || !radioReady || radioCooldown > 0) return;
    radioCooldown = 0.2f;
    tuneRadio((radio.station() + dir + sa::Radio::kStations + 1) % (sa::Radio::kStations + 1), true);
    sfxPlay(59, 23, 0.35f);
    retuneT = 0.45f;
    if (!retuneVoice) retuneVoice = sfxPlay(59, 2, 0.18f, 1, sa::kBusGame, 0, true);
  }
  void stopCarLoops() {
    stopVoice(engIdle), stopVoice(engRev), stopVoice(roadVoice), stopVoice(skidVoice), stopVoice(hornVoice);
    carAudioModel = -1;
  }
  void updatePlayerCarAudio(float dt) {
    if (!driving) {
      if (carAudioModel >= 0) stopCarLoops();
      if (radio.station() != 0) radio.tune(0);
      return;
    }
    const VehAudio* va = vehAudio(activeCar.defId);
    if (!va || va->dummyBank < 0) return;
    const sa::HandlingData& hd = handlingFor(activeCar.defId);
    float maxV = std::max(10.f, hd.maxVelocity / 3.6f), sp = std::fabs(activeCar.speed);
    sa::V3 cp = activeCar.pos;
    if (carAudioModel != activeCar.defId) {  // just got in: ignition, then the engine
      stopCarLoops();
      carAudioModel = activeCar.defId;
      engStart = 0.5f, engRpm = 0, engLoad = 0, gear = 1;
      prevCarVel = activeCar.vel;
      sfxAt(138, 37, cp, 0.55f, 1.f, 4.f, 40.f);
      auto it = stationByModel.find(activeCar.defId);
      int st = it != stationByModel.end() ? it->second : (va->radio >= 1 && va->radio <= sa::Radio::kStations ? va->radio : 0);
      tuneRadio(st, true);
      astats.engines++;
    }
    if (radioReady) radio.update();
    // Engine: idle and rev loops from the car's engine bank, pitched by a 5-gear rpm model.
    engStart -= dt;
    bool reversing = activeCar.speed < -0.5f;
    float thr = std::clamp(reversing ? -lastVehIn.throttle : lastVehIn.throttle, 0.f, 1.f);
    static const float tops[5] = {0.20f, 0.38f, 0.56f, 0.76f, 1.0f};
    if (reversing) gear = 1;
    else {
      while (gear < 5 && sp > tops[gear - 1] * maxV) gear++;
      while (gear > 1 && sp < tops[gear - 2] * maxV * 0.85f) gear--;
    }
    float lo = gear == 1 ? 0.f : tops[gear - 2] * maxV * 0.85f, hi = tops[gear - 1] * maxV;
    float rpmT = std::clamp((sp - lo) / std::max(1.f, hi - lo), 0.f, 1.f);
    if (sp < 1.5f && thr > 0.1f) rpmT = std::max(rpmT, 0.45f * thr);  // revving off the line
    if (!activeCar.grounded && thr > 0.1f) rpmT = std::min(1.f, rpmT + 0.3f);
    engRpm += (rpmT - engRpm) * std::min(1.f, dt * (rpmT > engRpm ? 6.f : 4.f));
    float prevLoad = engLoad;
    engLoad += (thr - engLoad) * std::min(1.f, dt * 5.f);
    float on = engStart > 0 ? 0.f : std::min(1.f, -engStart * 4.f);
    float vs = 0.6f * std::pow(10.f, va->volOffset / 20.f);
    float idleW = 1.f - smooth01(0.05f, 0.3f, engRpm + (sp > 2.f ? 0.3f : 0.f));
    if (!engIdle) engIdle = sfxAt(va->dummyBank, 1, cp, 0.f, 1.f, 5.f, 70.f, true);
    if (!engRev) engRev = sfxAt(va->dummyBank, 0, cp, 0.f, 1.f, 5.f, 70.f, true);
    mixer.set(engIdle, on * vs * idleW * (0.75f + 0.25f * engLoad), va->enginePitch * (1.f + 0.25f * engRpm));
    mixer.set(engRev, on * vs * (1.f - idleW) * (0.45f + 0.55f * engLoad), va->enginePitch * (0.8f + 0.9f * engRpm));
    moveVoice(engIdle, cp), moveVoice(engRev, cp);
    // Lifting off at high revs: the bank's deceleration sound.
    if (engLoad > 0.6f) liftArmed = true;
    if (liftArmed && prevLoad >= 0.25f && engLoad < 0.25f && engRpm > 0.5f && va->playerBank >= 0) {
      sfxAt(va->playerBank, 2, cp, 0.35f * vs, va->enginePitch * (0.85f + 0.3f * engRpm), 5.f, 60.f);
      liftArmed = false;
    }
    // Tyres on the road, and skids (sideways slide, handbrake or locked brakes).
    if (!roadVoice) roadVoice = sfxAt(138, 21, cp, 0.f, 1.f, 4.f, 40.f, true);
    float road = activeCar.grounded ? std::min(1.f, sp / 25.f) : 0.f;
    mixer.set(roadVoice, 0.28f * road, 0.6f + sp / 35.f);
    moveVoice(roadVoice, cp);
    float rx = std::cos(activeCar.angle), ry = std::sin(activeCar.angle);
    float lat = std::fabs(activeCar.vel.x * rx + activeCar.vel.y * ry);
    float skid = 0;
    if (activeCar.grounded) {
      skid = std::clamp((lat - 2.5f) / 6.f, 0.f, 1.f);
      if (lastVehIn.handbrake && sp > 4.f) skid = std::max(skid, std::min(1.f, sp / 15.f));
      if (!reversing && lastVehIn.throttle < -0.5f && activeCar.speed > 9.f) skid = std::max(skid, 0.6f);
    }
    skidLevel += (skid - skidLevel) * std::min(1.f, dt * 12.f);
    if (skidLevel > 0.02f) {
      sa::Hit g = collision.raycast({cp.x, cp.y, cp.z + 1.f}, {cp.x, cp.y, cp.z - 2.f});
      int fb = footBankFor(g, cp.x, cp.y);
      int want = fb == 1 || fb == 4 ? 6 : fb == 2 ? 8 : 24;  // grass/sand, gravel/dirt, tarmac
      if (want != skidSound) stopVoice(skidVoice), skidSound = want;
      if (!skidVoice) skidVoice = sfxAt(138, want, cp, 0.f, 1.f, 5.f, 60.f, true), astats.skid++;
      mixer.set(skidVoice, 0.5f * skidLevel, 0.9f + 0.2f * std::min(1.f, sp / 30.f));
      moveVoice(skidVoice, cp);
    } else if (skidVoice) {
      stopVoice(skidVoice);
    }
    // Horn while H is held: the car's horn sample at its pitch, looping its sustain.
    if (hornHeld && !hornVoice && va->horn >= 0) {
      hornVoice = sfxAt(74, va->horn, cp, 0.7f, va->hornPitch, 6.f, 90.f, true);
      astats.horn++;
    } else if (!hornHeld && hornVoice) {
      stopVoice(hornVoice);
    }
    if (hornVoice) moveVoice(hornVoice, cp);
    // Crashes: a jump in velocity no brake can produce.
    crashCooldown -= dt;
    float dvx = activeCar.vel.x - prevCarVel.x, dvy = activeCar.vel.y - prevCarVel.y, dvz = activeCar.vel.z - prevCarVel.z;
    float dv = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
    if (dt > 0 && dv / dt > 70.f && dv > 1.5f && crashCooldown <= 0) {
      sfxAt(39, rndi(0x14, 0x1C), cp, std::clamp(dv / 8.f, 0.3f, 1.f), rndf(0.9f, 1.1f), 6.f, 80.f);
      crashCooldown = 0.25f;
      astats.crash++;
    }
    prevCarVel = activeCar.vel;
  }
  // Engines of the nearest moving traffic (the AI-car loops of each car's own bank).
  void updateTrafficAudio() {
    for (auto& kv : trafficVoices) kv.second.seen = false;
    std::vector<std::pair<float, size_t>> near;
    for (size_t i = 0; i < traffic.size(); i++) {
      const ParkedCar& c = traffic[i].car;
      float dx = c.pos[0] - cam.pos[0], dy = c.pos[1] - cam.pos[1], dz = c.pos[2] - cam.pos[2];
      float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < 60.f * 60.f) near.push_back({d2, i});
    }
    std::sort(near.begin(), near.end());
    if (near.size() > 6) near.resize(6);
    for (auto& n : near) {
      const TrafficCar& tc = traffic[n.second];
      const VehAudio* va = vehAudio(tc.car.id);
      if (!va || va->dummyBank < 0) continue;
      TrafficVoice& tv = trafficVoices[tc.uid];
      tv.seen = true;
      sa::V3 p{tc.car.pos[0], tc.car.pos[1], tc.car.pos[2]};
      if (!tv.rev) tv.rev = sfxAt(va->dummyBank, 0, p, 0.f, 1.f, 5.f, 60.f, true);
      if (!tv.idle) tv.idle = sfxAt(va->dummyBank, 1, p, 0.f, 1.f, 5.f, 60.f, true);
      float maxV = std::max(10.f, handlingFor(tc.car.id).maxVelocity / 3.6f);
      float f = std::clamp(tc.speed / (maxV * 0.6f), 0.f, 1.f), mv = smooth01(0.5f, 2.5f, tc.speed);
      float vs = 0.4f * std::pow(10.f, va->volOffset / 20.f);
      mixer.set(tv.rev, vs * mv, va->enginePitch * (0.8f + 0.6f * f));
      mixer.set(tv.idle, vs * (1.f - mv) * 0.8f, va->enginePitch);
      moveVoice(tv.rev, p), moveVoice(tv.idle, p);
    }
    for (auto it = trafficVoices.begin(); it != trafficVoices.end();) {
      if (it->second.seen) {
        ++it;
        continue;
      }
      stopVoice(it->second.rev), stopVoice(it->second.idle);
      it = trafficVoices.erase(it);
    }
  }
  void stopWorldLoops() {
    stopCarLoops();
    for (auto& kv : trafficVoices) stopVoice(kv.second.rev), stopVoice(kv.second.idle);
    trafficVoices.clear();
    stopVoice(cityAmb), stopVoice(windVoice[0]), stopVoice(windVoice[1]);
    cityLevel = windLevel = 0;
  }
  // Called once per frame (also in menus).
  void updateAudio(float dt) {
    if (!audioReady) return;
    mixer.setBusVolumes(sfxVolume, radioVolume);
    bool paused = inMenu && gameStarted;
    mixer.setPaused(paused);
    mixer.setMusicGain(driving ? 1.f : 0.f);
    float f[3], rt[3], up[3];
    cam.basis(f, rt, up);
    mixer.setListener(cam.pos, rt);
    // Loading tune (GENRL 82: four stereo pairs) on the title screen and menus before a game runs.
    float tt = inMenu && !gameStarted ? 0.45f : 0.f;
    tuneLevel += (tt - tuneLevel) * std::min(1.f, dt * (tt > tuneLevel ? 3.f : 1.5f));
    if (tuneLevel > 0.005f && !loadTune[0]) {
      int seed = rndi(0, 3);
      loadTune[0] = sfxPlay(82, 2 * seed, 0, 1, sa::kBusFrontend, -1, true);
      loadTune[1] = sfxPlay(82, 2 * seed + 1, 0, 1, sa::kBusFrontend, 1, true);
    }
    if (loadTune[0]) {
      if (tt == 0 && tuneLevel < 0.005f) stopVoice(loadTune[0]), stopVoice(loadTune[1]);
      else mixer.set(loadTune[0], tuneLevel, 1), mixer.set(loadTune[1], tuneLevel, 1);
    }
    radioTimer = std::max(0.f, radioTimer - dt);
    radioCooldown = std::max(0.f, radioCooldown - dt);
    if (paused) return;
    if (!walkMode || !gameStarted) {
      stopWorldLoops();
      if (radio.station() != 0) radio.tune(0);
      return;
    }
    // Delayed one-shots (door shutting).
    for (size_t i = 0; i < delayedSfx.size();) {
      delayedSfx[i].t -= dt;
      if (delayedSfx[i].t > 0) {
        i++;
        continue;
      }
      sfxAt(delayedSfx[i].bank, delayedSfx[i].sound, delayedSfx[i].pos, delayedSfx[i].vol, rndf(0.97f, 1.03f), 3.f, 35.f);
      delayedSfx.erase(delayedSfx.begin() + (long)i);
    }
    // City background (frontend game bank: CITY_NOISE loop), quieter at night and out of town.
    if (!cityAmb) cityAmb = sfxPlay(59, 0, 0, 1, sa::kBusGame, 0, true);
    bool night = clockHours < 6.f || clockHours > 21.f;
    float ct = (pop.cityAt(player.pos.x, player.pos.y) ? 0.1f : 0.03f) * (night ? 0.6f : 1.f) * (driving ? 0.6f : 1.f);
    cityLevel += (ct - cityLevel) * std::min(1.f, dt * 0.7f);
    mixer.set(cityAmb, cityLevel, 1);
    // Wind high up or in a long fall (bank 59: 29/30 stereo loop).
    float wt = std::clamp((player.pos.z - 120.f) / 250.f, 0.f, 0.35f);
    if (!driving && !player.grounded) wt = std::max(wt, std::clamp((-player.vel.z - 8.f) / 25.f, 0.f, 0.5f));
    windLevel += (wt - windLevel) * std::min(1.f, dt * 2.f);
    if (windLevel > 0.005f) {
      if (!windVoice[0]) windVoice[0] = sfxPlay(59, 29, 0, 1, sa::kBusGame, -1, true), windVoice[1] = sfxPlay(59, 30, 0, 1, sa::kBusGame, 1, true);
      mixer.set(windVoice[0], windLevel, 1), mixer.set(windVoice[1], windLevel, 1);
    } else if (windVoice[0]) {
      stopVoice(windVoice[0]), stopVoice(windVoice[1]);
    }
    // Footsteps from the animations; a thump (and a groan after a long fall) on landing.
    if (!driving && playerChar.steps && player.grounded)
      footstep(player.pos, player.speed2d > 7.f ? 0.65f : player.speed2d > 3.5f ? 0.55f : 0.42f, true);
    playerChar.steps = 0;
    if (landedAir > 0) {
      if (landedAir > 0.3f) footstep(player.pos, std::min(0.8f, 0.4f + landedAir * 0.3f), true);
      if (landedAir > 1.2f) {
        sa::V3 p = player.pos;
        p.z += 1.f;
        sfxAt(144, rndi(25, 33), p, 0.6f, 1.f, 4.f, 40.f), astats.pain++;
      }
      landedAir = 0;
    }
    for (auto& pp : peds) {
      Ped& pd = *pp;
      if (!pd.ch.steps) continue;
      pd.ch.steps = 0;
      float dx = pd.body.pos.x - cam.pos[0], dy = pd.body.pos.y - cam.pos[1];
      if (dx * dx + dy * dy > 30.f * 30.f || !pd.body.grounded) continue;
      footstep(pd.body.pos, pd.state == Ped::Flee ? 0.38f : 0.24f, false);
    }
    updatePlayerCarAudio(dt);
    updateTrafficAudio();
    if (retuneVoice) {
      retuneT -= dt;
      if (retuneT <= 0) stopVoice(retuneVoice);
    }
  }
  ~Renderer() { stopWorkers(); }

  void startWorkers(int n) {
    async = true;
    for (int i = 0; i < n; i++)
      workers.emplace_back([this] {
        pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        for (;;) {
          LoadJob job;
          {
            std::unique_lock<std::mutex> lk(jobMutex);
            jobCv.wait(lk, [&] { return quitting || !jobs.empty(); });
            if (quitting) return;
            job = std::move(jobs.front());
            jobs.pop_front();
          }
          if (job.fn) {
            @autoreleasepool {
              job.fn();
            }
            continue;
          }
          @autoreleasepool {
            LoadDone d;
            d.defId = job.defId;
            buildModel(job.model, job.txd, d.model, d.mips);
            std::lock_guard<std::mutex> lk(doneMutex);
            done.push_back(std::move(d));
          }
        }
      });
  }

  void stopWorkers() {
    {
      std::lock_guard<std::mutex> lk(jobMutex);
      quitting = true;
    }
    jobCv.notify_all();
    for (auto& t : workers) t.join();
    workers.clear();
  }

  // Main thread: collect finished loads, then queue the nearest missing models (re-prioritised every frame).
  void pumpStreaming(const std::vector<std::pair<float, int>>& pending) {
    std::vector<LoadDone> finished;
    {
      std::lock_guard<std::mutex> lk(doneMutex);
      finished.swap(done);
    }
    for (auto& d : finished) {
      if (d.defId < 0) {  // character template finished on a worker
        needMips.insert(needMips.end(), d.mips.begin(), d.mips.end());
        continue;
      }
      GpuModel& gm = models[d.defId];
      uint32_t req = gm.requestedFrame;
      gm = std::move(d.model);
      gm.requestedFrame = req;
      if (gm.state == 1) loadedModels++;
      needMips.insert(needMips.end(), d.mips.begin(), d.mips.end());
      inFlight--;
    }
    std::lock_guard<std::mutex> lk(jobMutex);
    std::deque<LoadJob> keep;
    for (auto& j : jobs) {  // drop stale requests so the nearest objects always load first
      if (j.fn) {
        keep.push_back(std::move(j));
        continue;
      }
      models[j.defId].state = 0;
      inFlight--;
    }
    jobs.swap(keep);
    for (auto& p : pending) {
      if (inFlight >= 96) break;
      GpuModel& gm = models[p.second];
      if (gm.state != 0) continue;
      auto d = world.defs.find(p.second);
      if (d == world.defs.end()) {
        gm.state = 2;
        continue;
      }
      gm.state = 3;
      inFlight++;
      jobs.push_back({p.second, d->second.model, d->second.txd});
    }
    jobCv.notify_all();
  }

  void buildWater() {
    std::vector<sa::Vertex> v;
    std::vector<uint32_t> idx;
    for (auto& w : world.water) {
      uint32_t b = (uint32_t)v.size();
      for (int i = 0; i < w.count; i++) {
        sa::Vertex x{w.v[i][0], w.v[i][1], w.v[i][2], 0, 0, 1, w.v[i][0] / 32.f, w.v[i][1] / 32.f, 255, 255, 255, 255};
        v.push_back(x);
      }
      idx.insert(idx.end(), {b, b + 1, b + 2});
      if (w.count == 4) idx.insert(idx.end(), {b + 2, b + 1, b + 3});
    }
    if (idx.empty()) return;
    waterVB = [device newBufferWithBytes:v.data() length:v.size() * sizeof(sa::Vertex) options:0];
    waterIB = [device newBufferWithBytes:idx.data() length:idx.size() * 4 options:0];
    waterIndexCount = (uint32_t)idx.size();
  }

  static int samplerIndex(int u, int v) {
    auto c = [](int a) { return a == 2 ? 1 : a == 3 ? 2 : 0; };
    return c(u) * 3 + c(v);
  }

  // Caller holds txdMutex.
  void loadTxdLocked(const std::string& name, std::vector<id<MTLTexture>>& mips, int depth = 0) {
    if (name.empty() || depth > 8) return;
    TxdCache& tc = txds[name];
    if (tc.loaded) return;
    tc.loaded = true;
    sa::Span s;
    std::vector<sa::TextureData> list;
    if (name.rfind("pimg:", 0) == 0) {  // clothing textures from player.img
      if (playerImg.find(name.substr(5) + ".txd", s)) sa::parseTxd(s, list, bcSupported);
    } else if (world.img.find(name + ".txd", s)) {
      sa::parseTxd(s, list, bcSupported);
    } else if (name == "vehicle") {  // shared vehicle textures live in a loose file
      std::string d;
      if (sa::readFile(sa::resolvePath(world.root, "models/generic/vehicle.txd"), d))
        sa::parseTxd({(const uint8_t*)d.data(), d.size()}, list, bcSupported);
    }
    for (auto& t : list) {
      MTLPixelFormat fmt = t.format == sa::TexFormat::BC1   ? MTLPixelFormatBC1_RGBA
                           : t.format == sa::TexFormat::BC2 ? MTLPixelFormatBC2_RGBA
                           : t.format == sa::TexFormat::BC3 ? MTLPixelFormatBC3_RGBA
                                                            : MTLPixelFormatBGRA8Unorm;
      bool genMips = t.format == sa::TexFormat::BGRA8 && t.levels.size() == 1 && (t.widths[0] > 1 || t.heights[0] > 1);
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                   width:t.widths[0]
                                                                                  height:t.heights[0]
                                                                               mipmapped:genMips];
      if (!genMips) d.mipmapLevelCount = t.levels.size();
      d.usage = MTLTextureUsageShaderRead;
      d.storageMode = MTLStorageModeShared;
      id<MTLTexture> tex = [device newTextureWithDescriptor:d];
      if (!tex) continue;
      for (size_t i = 0; i < t.levels.size(); i++) {
        uint32_t w = t.widths[i], h = t.heights[i];
        NSUInteger bpr = fmt == MTLPixelFormatBGRA8Unorm ? w * 4
                         : fmt == MTLPixelFormatBC1_RGBA ? std::max(1u, (w + 3) / 4) * 8
                                                         : std::max(1u, (w + 3) / 4) * 16;
        NSUInteger rows = fmt == MTLPixelFormatBGRA8Unorm ? h : std::max(1u, (h + 3) / 4);
        if (t.levels[i].size() < bpr * rows) break;
        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:i withBytes:t.levels[i].data() bytesPerRow:bpr];
      }
      if (genMips) mips.push_back(tex);
      tc.tex[t.name] = GpuTex{tex, t.alpha, samplerIndex(t.addrU, t.addrV)};
    }
    auto p = world.txdParent.find(name);
    if (p != world.txdParent.end()) loadTxdLocked(p->second, mips, depth + 1);
  }

  // Caller holds txdMutex.
  const GpuTex* findTextureLocked(const std::string& txd, const std::string& name) {
    std::string cur = txd;
    for (int d = 0; d < 8 && !cur.empty(); d++) {
      auto it = txds.find(cur);
      if (it != txds.end()) {
        auto t = it->second.tex.find(name);
        if (t != it->second.tex.end()) return &t->second;
      }
      auto p = world.txdParent.find(cur);
      cur = p == world.txdParent.end() ? "" : p->second;
    }
    return nullptr;
  }

  // Thread-safe: parses a model and its textures and creates the GPU resources.
  // mdOut/skinOut: also return the CPU-side mesh and skeleton (characters). Vehicles are recognised by name.
  bool buildModel(const std::string& model, const std::string& txd, GpuModel& gm, std::vector<id<MTLTexture>>& mips,
                  sa::ModelData* mdOut = nullptr, sa::SkinData* skinOut = nullptr) {
    gm.state = 2;
    sa::Span s;
    sa::ModelData md;
    auto vo = vehOpts.find(model);
    const sa::VehicleOpts* veh = vo == vehOpts.end() ? nullptr : &vo->second;
    if (!world.img.find(model + ".dff", s) || !sa::parseDff(s, md, false, skinOut, veh)) return false;
    gm.vb = [device newBufferWithBytes:md.verts.data() length:md.verts.size() * sizeof(sa::Vertex) options:0];
    gm.ib = [device newBufferWithBytes:md.indices.data() length:md.indices.size() * 4 options:0];
    std::copy(md.center, md.center + 3, gm.center);
    gm.radius = md.radius;
    gm.minZ = md.mn[2];
    std::copy(md.mn, md.mn + 3, gm.bmin);
    std::copy(md.mx, md.mx + 3, gm.bmax);
    gm.prelit = md.prelit;
    std::lock_guard<std::mutex> lk(txdMutex);
    loadTxdLocked(txd, mips);
    for (auto& sm : md.subs) {
      GpuSub g;
      g.first = sm.firstIndex;
      g.count = sm.indexCount;
      const GpuTex* t = sm.texture.empty() ? nullptr : findTextureLocked(txd, sm.texture);
      g.tex = t ? t->tex : white;
      g.sampler = t ? t->sampler : 0;
      g.alphaTest = t && t->alpha;
      g.blend = sm.color[3] < 250;
      for (int k = 0; k < 4; k++) g.color[k] = sm.color[k] / 255.f;
      if (veh) {
        // Vehicle material colour keys: paint slots get the car's colours, light keys render white.
        int r = sm.color[0], gg = sm.color[1], b = sm.color[2];
        auto is = [&](int R, int G, int B) { return r == R && gg == G && b == B; };
        if (is(60, 255, 0) || is(0, 255, 255)) g.role = 1;
        else if (is(255, 0, 175) || is(255, 0, 255)) g.role = 2;
        else if (is(255, 175, 0) || is(0, 255, 200) || is(185, 255, 0) || is(255, 60, 0)) {
          g.color[0] = g.color[1] = g.color[2] = 1;
          g.light = is(255, 175, 0) || is(0, 255, 200) ? 1 : 2;
        }
      }
      gm.subs.push_back(g);
    }
    if (veh) finishVehicleModel(md, txd, gm);
    if (mdOut) *mdOut = std::move(md);
    gm.state = 1;
    return true;
  }

  void loadModel(int defId) {
    GpuModel& gm = models[defId];
    if (gm.state != 0) return;
    gm.state = 2;
    auto d = world.defs.find(defId);
    if (d == world.defs.end()) return;
    uint32_t req = gm.requestedFrame;
    if (buildModel(d->second.model, d->second.txd, gm, needMips)) loadedModels++;
    gm.requestedFrame = req;
  }

  bool childrenReady(const sa::Instance& lod) {
    for (int c : lod.children) {
      const sa::Instance& ch = world.instances[c];
      auto it = models.find(ch.defId);
      if (it == models.end() || it->second.state == 0 || it->second.state == 3) {
        if (world.timeVisible(world.defs[ch.defId])) return false;
      }
    }
    return true;
  }

  struct Visible {
    int inst;
    float dist;
  };

  // Decides what to draw this frame and which models still need loading.
  void cull(float aspect, std::vector<Visible>& out, std::vector<std::pair<float, int>>& pending) {
    frameNo++;
    out.clear();
    pending.clear();
    Mat4 view = cam.view();
    float ty = std::tan(cam.fovy * 0.5f), tx = ty * aspect;
    float lx = 1 / std::sqrt(1 + tx * tx), ly = 1 / std::sqrt(1 + ty * ty);
    for (int i = 0; i < (int)world.instances.size(); i++) {
      const sa::Instance& in = world.instances[i];
      float dx = in.pos[0] - cam.pos[0], dy = in.pos[1] - cam.pos[1], dz = in.pos[2] - cam.pos[2];
      float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (dist > in.drawDist * drawScale) continue;
      const sa::ObjDef& def = world.defs[in.defId];
      if (!world.timeVisible(def)) continue;
      if (in.isLod && dist < in.lodHideDist * drawScale && childrenReady(in)) continue;
      GpuModel& gm = models[in.defId];
      if (gm.state == 0) {
        if (gm.requestedFrame != frameNo) {
          gm.requestedFrame = frameNo;
          pending.push_back({dist, in.defId});
        }
        continue;
      }
      if (gm.state != 1) continue;
      // Sphere vs frustum, in view space.
      float c[3];
      for (int k = 0; k < 3; k++)
        c[k] = in.pos[k] + in.rot[k] * gm.center[0] + in.rot[3 + k] * gm.center[1] + in.rot[6 + k] * gm.center[2];
      float vx = view.m[0] * c[0] + view.m[4] * c[1] + view.m[8] * c[2] + view.m[12];
      float vy = view.m[1] * c[0] + view.m[5] * c[1] + view.m[9] * c[2] + view.m[13];
      float vz = view.m[2] * c[0] + view.m[6] * c[1] + view.m[10] * c[2] + view.m[14];
      float r = gm.radius;
      if (-vz + r < cam.nearZ || -vz - r > cam.farZ) continue;
      if ((-vx - tx * vz) * lx < -r || (vx - tx * vz) * lx < -r) continue;
      if ((-vy - ty * vz) * ly < -r || (vy - ty * vz) * ly < -r) continue;
      out.push_back({i, dist});
    }
    std::sort(pending.begin(), pending.end());
  }

  void loadPending(std::vector<std::pair<float, int>>& pending, double budgetMs) {
    auto t0 = Clock::now();
    for (auto& p : pending) {
      loadModel(p.second);
      if (budgetMs > 0 && std::chrono::duration<double, std::milli>(Clock::now() - t0).count() > budgetMs) break;
    }
  }

  // Encodes one frame into the given pass. Returns the number of models still waiting to load.
  // Sun shadow map: an orthographic depth render from the sun, centred on the player and snapped to whole
  // texels so the edges don't crawl as he moves. Fills fu.lightViewProj / fu.shadowParams.
  void encodeShadowMap(id<MTLCommandBuffer> cb, FrameU& fu) {
    fu.lightViewProj = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    fu.shadowParams[0] = fu.shadowParams[1] = fu.shadowParams[2] = fu.shadowParams[3] = 0;
    float L[3] = {atmos.sunDir[0], atmos.sunDir[1], atmos.sunDir[2]};
    float strength = 0.55f * std::clamp((L[2] - 0.05f) / 0.15f, 0.f, 1.f);
    if (!shadowsOn || !walkMode || strength <= 0) return;
    float ll = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
    for (float& v : L) v /= ll;
    float f[3] = {-L[0], -L[1], -L[2]};  // light travel direction
    float rx = f[1], ry = -f[0], rl = std::sqrt(rx * rx + ry * ry);  // right = f x Z
    if (rl < 1e-3f) rx = 1, ry = 0, rl = 1;
    rx /= rl, ry /= rl;
    float r[3] = {rx, ry, 0};
    float u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
    const float ext = kShadowExtent, range = 240.f, texel = 2 * ext / kShadowRes;
    sa::V3 c = driving ? activeCar.pos : player.pos;
    float cr = std::round((r[0] * c.x + r[1] * c.y + r[2] * c.z) / texel) * texel;
    float cu = std::round((u[0] * c.x + u[1] * c.y + u[2] * c.z) / texel) * texel;
    float cf = f[0] * c.x + f[1] * c.y + f[2] * c.z;
    Mat4 m{};
    for (int k = 0; k < 3; k++) {
      m.m[k * 4 + 0] = r[k] / ext;
      m.m[k * 4 + 1] = u[k] / ext;
      m.m[k * 4 + 2] = f[k] / range;
    }
    m.m[12] = -cr / ext, m.m[13] = -cu / ext, m.m[14] = 0.5f - cf / range, m.m[15] = 1;
    fu.lightViewProj = m;
    fu.shadowParams[0] = strength;
    fu.shadowParams[1] = 1.0f / kShadowRes;

    MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
    sp.depthAttachment.texture = shadowMap;
    sp.depthAttachment.loadAction = MTLLoadActionClear;
    sp.depthAttachment.storeAction = MTLStoreActionStore;
    sp.depthAttachment.clearDepth = 1.0;
    id<MTLRenderCommandEncoder> se = [cb renderCommandEncoderWithDescriptor:sp];
    [se setDepthStencilState:shadowDepth];
    [se setCullMode:MTLCullModeNone];
    [se setDepthBias:0.0002f slopeScale:2.0f clamp:0.004f];
    [se setVertexBytes:&m length:sizeof m atIndex:1];
    id<MTLRenderPipelineState> curPso = nil;
    auto cast = [&](const GpuModel& gm, const Mat4& model, id<MTLBuffer> vb) {
      DrawU du;
      du.model = model;
      [se setVertexBuffer:vb offset:0 atIndex:0];
      [se setVertexBytes:&du length:sizeof du atIndex:2];
      for (const GpuSub& sub : gm.subs) {
        if (sub.blend) continue;
        id<MTLRenderPipelineState> want = sub.alphaTest ? shadowCastAlphaPso : shadowCastPso;
        if (want != curPso) [se setRenderPipelineState:want], curPso = want;
        if (sub.alphaTest) {
          [se setFragmentTexture:sub.tex atIndex:0];
          [se setFragmentSamplerState:samplers[sub.sampler] atIndex:0];
        }
        [se drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:sub.count
                        indexType:MTLIndexTypeUInt32
                      indexBuffer:gm.ib
                indexBufferOffset:(NSUInteger)sub.first * 4];
      }
    };
    // Anything whose bounding sphere reaches the map's footprint (with slack for tall casters).
    auto inFootprint = [&](float x, float y, float z, float rad) {
      float pr = r[0] * x + r[1] * y + r[2] * z - cr, pu = u[0] * x + u[1] * y + u[2] * z - cu;
      return std::fabs(pr) < ext + rad && std::fabs(pu) < ext + rad;
    };
    for (size_t i = 0; i < world.instances.size(); i++) {
      const sa::Instance& in = world.instances[i];
      if (in.drawDist <= 0 || in.isLod) continue;
      float dx = in.pos[0] - c.x, dy = in.pos[1] - c.y;
      if (dx * dx + dy * dy > 250.f * 250.f) continue;
      auto it = models.find(in.defId);
      if (it == models.end() || it->second.state != 1) continue;
      const GpuModel& gm = it->second;
      if (!world.timeVisible(world.defs[in.defId])) continue;
      float wc[3];
      for (int k = 0; k < 3; k++) wc[k] = in.pos[k] + in.rot[k] * gm.center[0] + in.rot[3 + k] * gm.center[1] + in.rot[6 + k] * gm.center[2];
      if (!inFootprint(wc[0], wc[1], wc[2], gm.radius * 1.8f)) continue;
      Mat4 mm = {{in.rot[0], in.rot[1], in.rot[2], 0, in.rot[3], in.rot[4], in.rot[5], 0, in.rot[6], in.rot[7], in.rot[8], 0,
                  in.pos[0], in.pos[1], in.pos[2], 1}};
      cast(gm, mm, gm.vb);
    }
    // Cars: like cast(), but each wheel sub uses its wheel's transform.
    auto castCar = [&](const GpuModel& gm, const Mat4& carM, const CarPose& pose) {
      DrawU du;
      du.model = carM;
      int curWheel = -1;
      [se setVertexBuffer:gm.vb offset:0 atIndex:0];
      [se setVertexBytes:&du length:sizeof du atIndex:2];
      for (const GpuSub& sub : gm.subs) {
        if (sub.blend) continue;
        int w = sub.wheel >= 0 && sub.wheel < (int)gm.wheels.size() ? sub.wheel : -1;
        if (w != curWheel) {
          du.model = w >= 0 ? mul(carM, wheelMatrix(gm.wheels[w], pose)) : carM;
          [se setVertexBytes:&du length:sizeof du atIndex:2];
          curWheel = w;
        }
        id<MTLRenderPipelineState> want = sub.alphaTest ? shadowCastAlphaPso : shadowCastPso;
        if (want != curPso) [se setRenderPipelineState:want], curPso = want;
        if (sub.alphaTest) {
          [se setFragmentTexture:sub.tex atIndex:0];
          [se setFragmentSamplerState:samplers[sub.sampler] atIndex:0];
        }
        [se drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:sub.count
                        indexType:MTLIndexTypeUInt32
                      indexBuffer:gm.ib
                indexBufferOffset:(NSUInteger)sub.first * 4];
      }
    };
    static const CarPose kRestPose;
    auto carCast = [&](const ParkedCar& pc, const CarPose& pose) {
      auto it = models.find(pc.id);
      if (it == models.end() || it->second.state != 1 || !inFootprint(pc.pos[0], pc.pos[1], pc.pos[2], 4.f)) return;
      float cc = std::cos(pc.angle), ss = std::sin(pc.angle);
      Mat4 mm = {{cc, ss, 0, 0, -ss, cc, 0, 0, 0, 0, 1, 0, pc.pos[0], pc.pos[1], pc.pos[2], 1}};
      castCar(it->second, mm, pose);
    };
    for (auto& kv : parked) carCast(kv.second, kRestPose);
    for (auto& tc : traffic) carCast(tc.car, trafficPose(tc));
    if (driving || coasting) {
      auto it = models.find(activeCar.defId);
      if (it != models.end() && it->second.state == 1) {
        Mat4 mm;
        activeCar.modelMatrix(mm.m);
        castCar(it->second, mm, activePose);
      }
    }
    auto charCast = [&](const CharInstance& ci, const sa::V3& pos, float heading) {
      if (!ci.tpl || !inFootprint(pos.x, pos.y, pos.z, 2.f)) return;
      float a = heading - 1.5707963f, cc = std::cos(a), ss = std::sin(a);
      Mat4 mm = {{cc, ss, 0, 0, -ss, cc, 0, 0, 0, 0, 1, 0, pos.x, pos.y, pos.z - ci.minZ, 1}};
      for (size_t i = 0; i < ci.tpl->parts.size(); i++) cast(ci.tpl->parts[i]->gpu, mm, ci.vb[i][ci.ring]);
    };
    if (!driving) charCast(playerChar, player.pos, player.heading);
    for (auto& pp : peds) charCast(pp->ch, pp->body.pos, pp->body.heading);
    [se endEncoding];
  }
  void encode(id<MTLCommandBuffer> cb, MTLRenderPassDescriptor* rp, float aspect, double loadBudgetMs) {
    if (inMenu) {
      encodeMenu(cb, rp);
      return;
    }
    auto stamp = Clock::now();
    auto lap = [&](int slot) {
      auto n = Clock::now();
      prof[slot] = std::chrono::duration<double, std::milli>(n - stamp).count();
      stamp = n;
    };
    std::vector<Visible> vis;
    std::vector<std::pair<float, int>> pending;
    cull(aspect, vis, pending);
    if (walkMode) {
      auto queueCar = [&](int id, const float* pos) {
        GpuModel& gm = models[id];
        if (gm.state != 0 || gm.requestedFrame == frameNo) return;
        gm.requestedFrame = frameNo;
        float dx = pos[0] - cam.pos[0], dy = pos[1] - cam.pos[1];
        pending.push_back({std::sqrt(dx * dx + dy * dy), id});
      };
      for (auto& kv : parked) queueCar(kv.second.id, kv.second.pos);
      for (auto& tc : traffic) queueCar(tc.car.id, tc.car.pos);
    }
    std::sort(pending.begin(), pending.end());
    lap(1);
    if (async) pumpStreaming(pending);
    else loadPending(pending, loadBudgetMs);
    lap(2);
    lastPending = (int)pending.size();
    lastVisible = (int)vis.size();

    if (!needMips.empty()) {
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      for (auto& t : needMips) [bl generateMipmapsForTexture:t];
      [bl endEncoding];
      needMips.clear();
    }

    lap(3);
    FrameU fu;
    fu.viewProj = mul(cam.proj(aspect), cam.view());
    for (int k = 0; k < 3; k++) fu.camPos[k] = cam.pos[k];
    fu.camPos[3] = 1;
    atmosphere.evaluate(clockHours, atmos);
    world.hour = ((int)std::floor(clockHours)) % 24;
    for (int k = 0; k < 3; k++) {
      fu.fogColor[k] = atmos.horizon[k];
      fu.skyTop[k] = atmos.skyTop[k];
      fu.skyHorizon[k] = atmos.horizon[k];
      fu.lightScale[k] = atmos.lightScale[k];
      fu.sunDir[k] = atmos.sunDir[k];
      fu.waterCol[k] = atmos.water[k];
    }
    fu.fogColor[3] = fu.skyTop[3] = fu.skyHorizon[3] = fu.sunDir[3] = 1;
    for (int k = 0; k < 3; k++) fu.lightScale[k] *= brightness;
    fu.lightScale[3] = atmos.day;
    fu.waterCol[3] = std::clamp(atmos.water[3], 0.6f, 0.95f);
    fu.fogRange[0] = cam.farZ * 0.35f, fu.fogRange[1] = cam.farZ * 0.95f;
    fu.fogRange[2] = (float)std::fmod(timeSeconds, 3600.0), fu.fogRange[3] = clockHours;
    {
      float fw[3], rt[3], up[3];
      cam.basis(fw, rt, up);
      float ty = std::tan(cam.fovy * 0.5f), tx = ty * aspect;
      for (int k = 0; k < 3; k++) {
        fu.camFwd[k] = fw[k];
        fu.camRight[k] = rt[k] * tx;
        fu.camUp[k] = up[k] * ty;
      }
      fu.camFwd[3] = fu.camRight[3] = fu.camUp[3] = 0;
    }

    encodeShadowMap(cb, fu);
    lastShadowStrength = fu.shadowParams[0];
    attachSceneDist(rp);
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.clearDepth = 0.0;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setFragmentTexture:shadowMap atIndex:1];

    [enc setRenderPipelineState:skyPso];
    [enc setDepthStencilState:depthOff];
    [enc setFragmentBytes:&fu length:sizeof fu atIndex:1];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:&fu length:sizeof fu atIndex:1];
    [enc setFragmentBytes:&fu length:sizeof fu atIndex:1];
    int draws = 0;
    struct Deferred {
      int inst;
      size_t sub;
      float dist;
    };
    std::vector<Deferred> blended;

    auto modelMatrix = [&](const sa::Instance& in) {
      Mat4 m = {{in.rot[0], in.rot[1], in.rot[2], 0, in.rot[3], in.rot[4], in.rot[5], 0, in.rot[6], in.rot[7],
                 in.rot[8], 0, in.pos[0], in.pos[1], in.pos[2], 1}};
      return m;
    };
    auto drawSub = [&](const GpuModel& gm, const GpuSub& s, DrawU& du, bool blend) {
      std::copy(s.color, s.color + 4, du.matColor);
      du.flags[0] = gm.prelit;
      du.flags[1] = (!blend && s.alphaTest) ? 1 : 0;
      [enc setVertexBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentTexture:s.tex atIndex:0];
      [enc setFragmentSamplerState:samplers[s.sampler] atIndex:0];
      [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:s.count
                       indexType:MTLIndexTypeUInt32
                     indexBuffer:gm.ib
               indexBufferOffset:(NSUInteger)s.first * 4];
      draws++;
    };

    [enc setRenderPipelineState:opaquePso];
    [enc setDepthStencilState:depthWrite];
    for (auto& v : vis) {
      const sa::Instance& in = world.instances[v.inst];
      GpuModel& gm = models[in.defId];
      DrawU du;
      du.model = modelMatrix(in);
      du.flags[2] = du.flags[3] = 0;
      [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
      for (size_t s = 0; s < gm.subs.size(); s++) {
        if (gm.subs[s].blend) {
          blended.push_back({v.inst, s, v.dist});
          continue;
        }
        drawSub(gm, gm.subs[s], du, false);
      }
    }

    // Characters: ped models face +Y, so rotate local +Y onto the heading.
    std::vector<std::pair<sa::V3, bool>> shadows;  // feet position, grounded
    auto drawChar = [&](const CharInstance& ci, const sa::V3& pos, float heading) {
      if (!ci.tpl) return;
      float a = heading - 1.5707963f, c = std::cos(a), s = std::sin(a);
      DrawU du;
      du.model = {{c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, pos.x, pos.y, pos.z - ci.minZ, 1}};
      du.flags[2] = du.flags[3] = 0;
      for (size_t i = 0; i < ci.tpl->parts.size(); i++) {
        const GpuModel& gm = ci.tpl->parts[i]->gpu;
        [enc setVertexBuffer:ci.vb[i][ci.ring] offset:0 atIndex:0];
        for (auto& sub : gm.subs) drawSub(gm, sub, du, false);
      }
    };
    if (walkMode && !driving && playerChar.tpl) {
      drawChar(playerChar, player.pos, player.heading);
      shadows.push_back({player.pos, player.grounded});
    }
    if (walkMode) {
      float fw[3];
      cam.forward(fw);
      for (auto& pp : peds) {
        const sa::V3& q = pp->body.pos;
        float dx = q.x - cam.pos[0], dy = q.y - cam.pos[1], dz = q.z - cam.pos[2];
        if (dx * fw[0] + dy * fw[1] + dz * fw[2] < -3.f) continue;  // behind the camera
        drawChar(pp->ch, q, pp->body.heading);
        if (dx * dx + dy * dy < 50.f * 50.f) shadows.push_back({q, true});
      }
    }
    // Parked cars.
    struct CarBlend {
      const ParkedCar* car;
      size_t sub;
      float dist;
      const CarPose* pose;
    };
    std::vector<CarBlend> carBlended;
    auto carMatrix = [](const ParkedCar& pc) {
      float c = std::cos(pc.angle), s = std::sin(pc.angle);
      Mat4 m = {{c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, pc.pos[0], pc.pos[1], pc.pos[2], 1}};
      return m;
    };
    static const CarPose kRestPose;
    // One sub of a car: wheels get their own transform, lamps glow (lit texture, no shading) when on.
    auto drawVehSub = [&](const Mat4& carM, const float (*col)[4], const CarPose& pose, const GpuModel& gm, const GpuSub& sub,
                          bool blend) {
      DrawU du;
      du.model = sub.wheel >= 0 && sub.wheel < (int)gm.wheels.size() ? mul(carM, wheelMatrix(gm.wheels[sub.wheel], pose)) : carM;
      du.flags[2] = 1, du.flags[3] = 0;  // vehicle paint shading
      GpuSub tinted = sub;
      if (sub.role) std::copy(col[sub.role - 1], col[sub.role - 1] + 3, tinted.color);
      bool lit = sub.light == 1 ? (pose.lights & 1) : sub.light == 2 ? (pose.lights & 3) : false;
      if (lit) {
        float k = sub.light == 2 ? ((pose.lights & 2) ? 1.0f : 0.72f) : 1.0f;  // brake lamps outshine tail lamps
        tinted.tex = sub.texOn ? sub.texOn : sub.tex;
        tinted.color[0] *= k, tinted.color[1] *= k, tinted.color[2] *= k;
        du.flags[2] = 0, du.flags[3] = 1;  // emissive
      }
      drawSub(gm, tinted, du, blend);
    };
    auto drawCarSub = [&](const ParkedCar& pc, const CarPose& pose, const GpuModel& gm, const GpuSub& sub, bool blend) {
      drawVehSub(carMatrix(pc), pc.col, pose, gm, sub, blend);
    };
    // Night glow sprites at lit lamps, gathered while drawing and drawn with the blended geometry.
    std::vector<sa::Vertex> lampGlow;
    auto addLampGlow = [&](const Mat4& carM, const GpuModel& gm, const CarPose& pose) {
      if (!(pose.lights & 3) || gm.lamps.empty()) return;
      float rt[3], up[3], fw[3];
      cam.basis(fw, rt, up);
      for (const GpuModel::Lamp& lp : gm.lamps) {
        bool head = lp.type == 1;
        if (head && !(pose.lights & 1)) continue;
        bool brake = !head && (pose.lights & 2);
        float w[3], dir[3];
        for (int k = 0; k < 3; k++) {
          w[k] = carM.m[k] * lp.pos[0] + carM.m[4 + k] * lp.pos[1] + carM.m[8 + k] * lp.pos[2] + carM.m[12 + k];
          dir[k] = carM.m[4 + k] * (head ? 1.f : -1.f);
        }
        float tc[3] = {cam.pos[0] - w[0], cam.pos[1] - w[1], cam.pos[2] - w[2]};
        float d = std::sqrt(tc[0] * tc[0] + tc[1] * tc[1] + tc[2] * tc[2]);
        if (d < 0.5f || d > 120.f) continue;
        float facing = (tc[0] * dir[0] + tc[1] * dir[1] + tc[2] * dir[2]) / d;
        float vis = std::clamp((facing + 0.15f) / 0.6f, 0.f, 1.f);
        if (vis <= 0.01f) continue;
        float night = std::clamp(1.2f - atmos.day * 1.5f, 0.f, 1.f);  // only a faint flare by day (brakes)
        float a = vis * std::max(night, brake ? 0.25f : 0.f) * (brake ? 0.75f : head ? 0.8f : 0.45f);
        if (a <= 0.01f) continue;
        float rad = lp.size * (head ? 2.0f : 1.5f) * (brake ? 1.2f : 1.f);
        uint8_t r = 255, g = head ? 244 : 30, b = head ? 214 : 18, al = (uint8_t)std::lround(a * 255);
        for (int k = 0; k < 3; k++) w[k] += tc[k] / d * 0.15f;  // pull towards the camera out of the lens
        sa::Vertex q[4];
        for (int i = 0; i < 4; i++) {
          float sx = (i & 1) ? 1.f : -1.f, sy = (i & 2) ? 1.f : -1.f;
          q[i] = sa::Vertex{w[0] + (rt[0] * sx + up[0] * sy) * rad, w[1] + (rt[1] * sx + up[1] * sy) * rad,
                            w[2] + (rt[2] * sx + up[2] * sy) * rad, 0, 0, 1, (i & 1) ? 1.f : 0.f, (i & 2) ? 1.f : 0.f, r, g, b, al};
        }
        const int tri[6] = {0, 1, 2, 2, 1, 3};
        for (int t : tri) lampGlow.push_back(q[t]);
      }
    };
    if (walkMode) {
      auto drawCar = [&](const ParkedCar& pc, const CarPose& pose) {
        GpuModel& gm = models[pc.id];
        if (gm.state != 1) return;
        float dx = pc.pos[0] - cam.pos[0], dy = pc.pos[1] - cam.pos[1];
        float dist = std::sqrt(dx * dx + dy * dy);
        float fw[3];
        cam.forward(fw);
        if (dx * fw[0] + dy * fw[1] < -6.f) return;
        [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
        for (size_t si = 0; si < gm.subs.size(); si++) {
          if (gm.subs[si].blend) carBlended.push_back({&pc, si, dist, &pose});
          else drawCarSub(pc, pose, gm, gm.subs[si], false);
        }
        addLampGlow(carMatrix(pc), gm, pose);
      };
      for (auto& kv : parked) {
        if (!kv.second.placed && models[kv.second.id].state == 1) settleCar(kv.second, models[kv.second.id]);
        drawCar(kv.second, kRestPose);
      }
      for (auto& tc : traffic) drawCar(tc.car, trafficPose(tc));
      if (driving || coasting) {
        auto it = models.find(activeCar.defId);
        if (it != models.end() && it->second.state == 1) {
          const GpuModel& gm = it->second;
          Mat4 m;
          activeCar.modelMatrix(m.m);
          [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
          for (size_t si = 0; si < gm.subs.size(); si++) {
            const GpuSub& sub = gm.subs[si];
            if (sub.blend) continue;
            drawVehSub(m, activeCar.col, activePose, gm, sub, false);
          }
          addLampGlow(m, gm, activePose);
        }
      }
    }

    if (walkMode && saveZKnown) {  // spinning save pickup
      auto it = models.find(1277);
      if (it != models.end() && it->second.state == 1) {
        const GpuModel& gm = it->second;
        float c = std::cos(saveSpin), sn = std::sin(saveSpin), z = saveZ + 0.7f + 0.08f * std::sin(saveSpin * 1.5f);
        Mat4 m = {{c, sn, 0, 0, -sn, c, 0, 0, 0, 0, 1, 0, kSaveX, kSaveY, z, 1}};
        [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
        for (const GpuSub& sub : gm.subs) {
          DrawU du;
          du.model = m;
          du.flags[2] = du.flags[3] = 0;
          drawSub(gm, sub, du, false);
        }
      }
    }
    lap(5);
    buildGrass();
    lap(4);
    if (grassIndexCount) {
      DrawU du;
      du.model = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
      float tint[4] = {0.78f, 0.92f, 0.62f, 1.f};
      std::copy(tint, tint + 4, du.matColor);
      du.flags[0] = 1, du.flags[1] = 1, du.flags[2] = du.flags[3] = 0;  // prelit: vertex colour carries the shade
      [enc setRenderPipelineState:opaquePso];
      [enc setDepthStencilState:depthWrite];
      [enc setVertexBuffer:grassVB[grassRing] offset:0 atIndex:0];
      for (int g = 0; g < 9; g++) {
        if (!grassGroupCount[g]) continue;
        if (g < 8) du.matColor[0] = du.matColor[1] = du.matColor[2] = 1.f;  // colour is in the vertices
        else std::copy(tint, tint + 3, du.matColor);
        [enc setVertexBytes:&du length:sizeof du atIndex:2];
        [enc setFragmentBytes:&du length:sizeof du atIndex:2];
        [enc setFragmentTexture:g < 8 ? plantTex[g] : grassTex atIndex:0];
        [enc setFragmentSamplerState:samplers[g < 8 ? plantSampler[g] : grassSampler] atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:grassGroupCount[g]
                         indexType:MTLIndexTypeUInt32
                       indexBuffer:grassIB[grassRing]
                 indexBufferOffset:grassGroupFirst[g] * 4];
        draws++;
      }
    }
    [enc setRenderPipelineState:waterPso];
    [enc setDepthStencilState:depthRead];
    if (waterIndexCount) {
      DrawU du;
      du.model = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
      float wc[4] = {0.20f, 0.36f, 0.42f, 0.80f};
      std::copy(wc, wc + 4, du.matColor);
      du.flags[0] = 1, du.flags[1] = 0, du.flags[2] = du.flags[3] = 0;
      [enc setVertexBuffer:waterVB offset:0 atIndex:0];
      [enc setVertexBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentTexture:white atIndex:0];
      [enc setFragmentSamplerState:samplers[0] atIndex:0];
      [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                      indexCount:waterIndexCount
                       indexType:MTLIndexTypeUInt32
                     indexBuffer:waterIB
               indexBufferOffset:0];
      draws++;
    }
    for (auto& sh : shadows) {
      // Blob shadow on the ground below a character; fades and shrinks with height above the ground.
      const sa::V3& cp = sh.first;
      float gz = cp.z;
      if (!sh.second) {
        sa::Hit g = collision.raycast({cp.x, cp.y, cp.z + 0.3f}, {cp.x, cp.y, cp.z - 30.f});
        gz = g.hit ? cp.z + 0.3f - g.t * 30.3f : cp.z - 30.f;
      }
      float height = std::max(0.f, cp.z - gz);
      float rad = 0.9f * (1.f - std::min(height, 8.f) * 0.05f);
      float alpha = (0.28f + 0.42f * atmos.day) * (1.f - std::min(height, 8.f) / 10.f);
      if (lastShadowStrength > 0) alpha *= 0.45f;  // the shadow map draws the body's shadow; keep a soft contact blob
      sa::Vertex q[4];
      for (int i = 0; i < 4; i++) {
        float sx = (i & 1) ? 1.f : -1.f, sy = (i & 2) ? 1.f : -1.f;
        q[i] = sa::Vertex{cp.x + sx * rad, cp.y + sy * rad, gz + 0.06f, 0, 0, 1,
                          (i & 1) ? 1.f : 0.f, (i & 2) ? 1.f : 0.f, 255, 255, 255, 255};
      }
      DrawU du;
      du.model = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
      du.matColor[0] = du.matColor[1] = du.matColor[2] = 0, du.matColor[3] = alpha;
      du.flags[0] = du.flags[1] = du.flags[2] = du.flags[3] = 0;
      [enc setRenderPipelineState:shadowPso];
      [enc setVertexBytes:q length:sizeof q atIndex:0];
      [enc setVertexBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentBytes:&du length:sizeof du atIndex:2];
      [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
      draws++;
    }
    [enc setRenderPipelineState:blendPso];
    std::sort(blended.begin(), blended.end(), [](const Deferred& a, const Deferred& b) { return a.dist > b.dist; });
    for (auto& b : blended) {
      const sa::Instance& in = world.instances[b.inst];
      GpuModel& gm = models[in.defId];
      DrawU du;
      du.model = modelMatrix(in);
      du.flags[2] = du.flags[3] = 0;
      [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
      drawSub(gm, gm.subs[b.sub], du, true);
    }
    std::sort(carBlended.begin(), carBlended.end(), [](const CarBlend& a, const CarBlend& b) { return a.dist > b.dist; });
    for (auto& b : carBlended) {
      const GpuModel& gm = models[b.car->id];
      [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
      drawCarSub(*b.car, *b.pose, gm, gm.subs[b.sub], true);
    }
    if (walkMode && (driving || coasting)) {
      auto it = models.find(activeCar.defId);
      if (it != models.end() && it->second.state == 1) {
        const GpuModel& gm = it->second;
        Mat4 m;
        activeCar.modelMatrix(m.m);
        [enc setVertexBuffer:gm.vb offset:0 atIndex:0];
        for (size_t si = 0; si < gm.subs.size(); si++) {
          const GpuSub& sub = gm.subs[si];
          if (!sub.blend) continue;
          drawVehSub(m, activeCar.col, activePose, gm, sub, true);
        }
      }
    }
    if (!lampGlow.empty()) {
      DrawU du;
      du.model = {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
      du.matColor[0] = du.matColor[1] = du.matColor[2] = du.matColor[3] = 1;
      du.flags[0] = du.flags[1] = du.flags[2] = 0, du.flags[3] = 2;  // glow sprite: texture alpha x vertex colour
      [enc setVertexBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentBytes:&du length:sizeof du atIndex:2];
      [enc setFragmentTexture:glowTexture() atIndex:0];
      [enc setFragmentSamplerState:samplers[0] atIndex:0];
      const size_t perDraw = 4096 / (sizeof(sa::Vertex) * 6) * 6;  // setVertexBytes takes up to 4 KB
      for (size_t i = 0; i < lampGlow.size(); i += perDraw) {
        size_t n = std::min(perDraw, lampGlow.size() - i);
        [enc setVertexBytes:lampGlow.data() + i length:n * sizeof(sa::Vertex) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n];
        draws++;
      }
    }
    lap(5);
    if (hudOn)
      drawHud(enc, (float)rp.colorAttachments[0].texture.width, (float)rp.colorAttachments[0].texture.height);
    lap(6);
    [enc endEncoding];
    lastDraws = draws;
  }
};

// ---------------------------------------------------------------- gameplay glue

// Drops the player onto the highest walkable surface at (x, y).
static void placePlayer(Renderer& r, float x, float y) {
  sa::Hit h = r.collision.raycast({x, y, 1200}, {x, y, -100});
  float z = h.hit ? 1200 - h.t * 1300 + 0.05f : 20;
  r.player.pos = {x, y, z};
  r.player.vel = {};
  r.player.grounded = false;
}

// Third-person camera orbiting the player or driven car, pulled in when a wall is in the way.
static void followCamera(Renderer& r) {
  Camera& c = r.cam;
  float f[3];
  c.forward(f);
  sa::V3 target = r.driving ? sa::V3{r.activeCar.pos.x, r.activeCar.pos.y, r.activeCar.pos.z + r.activeCar.minZ + 1.5f}
                            : sa::V3{r.player.pos.x, r.player.pos.y, r.player.pos.z + 1.55f};
  float dist = r.driving ? 6.2f : 4.6f;
  sa::V3 want{target.x - f[0] * dist, target.y - f[1] * dist, target.z - f[2] * dist};
  sa::Hit h = r.collision.raycast(target, want);
  float t = h.hit ? std::max(0.08f, h.t - 0.25f / dist) : 1.0f;
  c.pos[0] = target.x + (want.x - target.x) * t;
  c.pos[1] = target.y + (want.y - target.y) * t;
  c.pos[2] = target.z + (want.z - target.z) * t;
}

static void tickClock(Renderer& r, float dt) {
  r.timeSeconds += dt;
  if (r.clockRunning) r.clockHours = std::fmod(r.clockHours + dt / 60.0f, 24.0f);
}

static void stepGame(Renderer& r, const sa::PlayerInput& in, float dt, const sa::VehicleInput* vehIn = nullptr) {
  auto t0 = Clock::now();
  struct Stop {
    Renderer& r;
    Clock::time_point t0;
    ~Stop() { r.prof[0] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
  } stop{r, t0};
  tickClock(r, dt);
  if (!r.walkMode) return;
  auto ms = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
  auto ta = Clock::now();
  if (r.driving) {
    sa::VehicleInput vi = vehIn ? *vehIn : sa::VehicleInput{};
    r.lastVehIn = vi;
    r.activeCar.update(r.collision, r.handlingFor(r.activeCar.defId), vi, dt);
    r.collideActiveCar();
    r.updateShovedCars(dt);
    r.player.pos = r.activeCar.pos;
    if (std::fabs(r.activeCar.speed) > 1.5f) {
      float wantYaw = r.activeCar.angle + (r.activeCar.speed >= 0 ? 1.5707963f : -1.5707963f);
      float diff = std::remainder(wantYaw - r.cam.yaw, 6.2831853f);
      r.cam.yaw += diff * std::min(1.0f, 2.2f * dt);
    }
  } else {
    r.updateCoastingCar(dt);
    r.player.update(r.collision, in, dt);
    r.pushOutOfCars(r.player.pos, 0.35f);
    r.updateCharacter(dt);
  }
  r.stepProf[0] = ms(ta), ta = Clock::now();
  r.updateZone(dt);
  r.updateSavePoint(dt);
  r.updateParkedCars(dt);
  r.updateTraffic(dt);
  r.animateWheels(dt);
  r.stepProf[1] = ms(ta), ta = Clock::now();
  r.updatePeds(dt);
  r.stepProf[2] = ms(ta);
  auto tg = Clock::now();
  r.updateGrass(220);
  double gms = ms(tg);
  tg = Clock::now();
  r.updateProcObjs(r.populateNow ? 1 << 20 : 100);
  double pms = ms(tg);
  r.scatterMaxMs = std::max(r.scatterMaxMs, gms);
  r.procMaxMs = std::max(r.procMaxMs, pms);
  r.scatterSumMs += gms + pms;
  if (gms + pms > 8) std::fprintf(stderr, "slow scatter: grass %.2f procobj %.2f ms (tufts %zu, cells %zu)\n", gms, pms, r.tufts.size(), r.procCells.size());
  if (r.player.pos.z < -60) {
    r.driving = r.coasting = false;
    placePlayer(r, 2495, -1687);
  }
  followCamera(r);
}

// New Game / Load Game loading screen, one call per frame while r.loading. The game itself is frozen:
// frame 0 only shows the picture, frame 1 places the camera and fills the start area (peds, cars,
// procedural objects, all grass), then every frame runs one streaming pass until nothing is missing.
static void tickLoading(Renderer& r, float dt, float aspect) {
  if (!r.loading) return;
  r.loadT += dt;
  if (r.loadStep == 0) {
    r.loadStep = 1;
    return;
  }
  if (r.loadStep == 1) {
    followCamera(r);  // peds and traffic spawn around the player, models are culled from the camera
    sa::PlayerInput idle;
    idle.camYaw = r.cam.yaw;
    r.populateNow = true;
    stepGame(r, idle, 1 / 60.f);
    r.updateGrass(1 << 20);
    r.loadStep = 2;
    return;
  }
  if (r.loadStep == 2) {
    bool idle = r.streamAround(aspect);
    int got = r.loadedModels - r.loadBase;
    float frac = got + r.loadLeft > 0 ? (float)got / (float)(got + r.loadLeft) : 1.f;
    if (idle) frac = 1;
    r.loadBar = std::max(r.loadBar, std::min(frac, r.loadT / Renderer::kLoadMin));
    if ((idle && r.loadT >= Renderer::kLoadMin) || r.loadT > Renderer::kLoadMax) {
      if (!idle) std::fprintf(stderr, "loading: gave up waiting after %.0f s (%d models still missing)\n", r.loadT, r.loadLeft);
      r.loadBar = 1;
      r.loadStep = 3;
    }
    return;
  }
  r.loadOut += dt;  // fade the picture to black, then the game fades in from black
  if (r.loadOut >= Renderer::kLoadOut) {
    r.loading = false;
    r.gameFade = 1;
    r.resumeGame();
  }
}

// ---------------------------------------------------------------- helpers

static std::string exeDir() {
  char buf[4096];
  uint32_t n = sizeof buf;
  if (_NSGetExecutablePath(buf, &n) != 0) return ".";
  std::string p = [[@(buf) stringByResolvingSymlinksInPath] UTF8String];
  return p.substr(0, p.find_last_of('/'));
}

static std::string findDataDir(const std::string& start) {
  std::string dir = start;
  for (int i = 0; i < 8; i++) {
    for (const char* name : {"GTA San Andreas", "data/GTA San Andreas", "game"}) {
      std::string c = dir + "/" + name;
      if (!sa::resolvePath(c, "models/gta3.img").empty()) return c;
    }
    size_t s = dir.find_last_of('/');
    if (s == std::string::npos || s == 0) break;
    dir = dir.substr(0, s);
  }
  return "";
}

struct Spot {
  float x, y, z, yaw, pitch;  // fly camera
  float wx, wy;               // walking spawn
};
static const Spot kSpots[] = {
    {2440, -1665, 45, 0.0f, -0.25f, 2495, -1687},     // Grove Street, Los Santos
    {1480, -1700, 160, 0.5f, -0.35f, 1480, -1740},    // Downtown Los Santos (Pershing Square)
    {-2250, 700, 260, -0.4f, -0.45f, -2027, 640},     // San Fierro
    {2030, 1100, 110, 1.57f, -0.30f, 2040, 1160},     // Las Venturas strip
    {-2300, -1650, 600, 0.3f, -0.35f, -2320, -1630},  // Mount Chiliad
};

static void teleport(Camera& c, int slot) {
  if (slot < 0 || slot >= (int)(sizeof kSpots / sizeof kSpots[0])) return;
  const Spot& s = kSpots[slot];
  c.pos[0] = s.x, c.pos[1] = s.y, c.pos[2] = s.z;
  c.yaw = s.yaw, c.pitch = s.pitch;
}

// F / Enter: get into the nearest car or out of the current one, as in the original.
// Away from any car it does nothing.
static void pressF(Renderer& r) { r.toggleVehicle(); }
// Debug free camera (0): leave the player and fly, or land on foot under the camera.
static void toggleFly(Renderer& r) {
  if (r.driving) return;
  if (r.coasting) r.parkActiveCar();
  r.walkMode = !r.walkMode;
  if (r.walkMode) {
    placePlayer(r, r.cam.pos[0], r.cam.pos[1]);
    r.cam.pitch = -0.2f;
  }
}
static void teleportAny(Renderer& r, int slot) {
  if (slot < 0 || slot >= (int)(sizeof kSpots / sizeof kSpots[0])) return;
  if (r.driving || r.coasting) r.parkActiveCar();  // leave the car where it was
  r.driving = false;
  if (r.walkMode) {
    placePlayer(r, kSpots[slot].wx, kSpots[slot].wy);
    r.cam.pitch = -0.2f;
    followCamera(r);
  } else {
    teleport(r.cam, slot);
  }
}

// ---------------------------------------------------------------- loading screens
// The original's loading screen: a loadsc picture (4:3 art, letterboxed here so it keeps its shape) and
// a light grey progress bar with a black border at (50, 448 - 40) in the game's 640 x 448 space, 180 x 10
// units, which sits under the logo. Own tiny pipeline (colour only, no depth), so it can draw while the
// Renderer is still being initialised on the loader thread.
static const char* kLoadShader = R"(
#include <metal_stdlib>
using namespace metal;
struct LV { float2 p; float2 uv; float4 c; };
struct LO { float4 p [[position]]; float2 uv; float4 c; };
vertex LO lvert(uint i [[vertex_id]], constant LV* v [[buffer(0)]]) {
  LO o;
  o.p = float4(v[i].p, 0, 1);
  o.uv = v[i].uv;
  o.c = v[i].c;
  return o;
}
fragment float4 lfrag(LO i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
  return t.sample(s, i.uv) * i.c;
}
)";
struct LoadScreen {
  struct V {
    float p[2], uv[2], c[4];
  };
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;  // own queue: the Renderer's is created on the loader thread
  id<MTLRenderPipelineState> pso;
  id<MTLSamplerState> samp;
  id<MTLTexture> white, pic;  // pic: the start-up picture, read before the Renderer has its textures
  bool init(id<MTLDevice> d, MTLPixelFormat fmt) {
    if (pso) return true;
    dev = d;
    queue = [dev newCommandQueue];
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kLoadShader) options:nil error:&e];
    if (!lib) return false;
    MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"lvert"];
    pd.fragmentFunction = [lib newFunctionWithName:@"lfrag"];
    pd.colorAttachments[0].pixelFormat = fmt;
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pso = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    samp = [dev newSamplerStateWithDescriptor:sd];
    MTLTextureDescriptor* wd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:1
                                                                                 height:1
                                                                              mipmapped:NO];
    white = [dev newTextureWithDescriptor:wd];
    uint32_t px = 0xFFFFFFFF;
    [white replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&px bytesPerRow:4];
    return pso != nil;
  }
  // One picture straight from models/txd/loadscs.txd (start-up, before the Renderer has loaded feTex).
  bool loadPicture(const std::string& dataDir, const std::string& name) {
    std::string d;
    std::vector<sa::TextureData> list;
    if (!sa::readFile(sa::resolvePath(dataDir, "models/txd/loadscs.txd"), d) ||
        !sa::parseTxd({(const uint8_t*)d.data(), d.size()}, list, false))
      return false;
    for (auto& t : list) {
      if (t.name != name || t.levels.empty()) continue;
      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:t.widths[0]
                                                                                   height:t.heights[0]
                                                                                mipmapped:NO];
      pic = [dev newTextureWithDescriptor:td];
      [pic replaceRegion:MTLRegionMake2D(0, 0, t.widths[0], t.heights[0])
             mipmapLevel:0
               withBytes:t.levels[0].data()
             bytesPerRow:t.widths[0] * 4];
      return true;
    }
    return false;
  }
  static void quad(std::vector<V>& o, float W, float H, float x0, float y0, float x1, float y1, const float* c) {
    auto nx = [&](float x) { return x / W * 2 - 1; };
    auto ny = [&](float y) { return 1 - y / H * 2; };
    V a{{nx(x0), ny(y0)}, {0, 0}, {c[0], c[1], c[2], c[3]}}, b{{nx(x1), ny(y0)}, {1, 0}, {c[0], c[1], c[2], c[3]}},
        cc{{nx(x1), ny(y1)}, {1, 1}, {c[0], c[1], c[2], c[3]}}, dd{{nx(x0), ny(y1)}, {0, 1}, {c[0], c[1], c[2], c[3]}};
    o.insert(o.end(), {a, b, cc, a, cc, dd});
  }
  void batch(id<MTLRenderCommandEncoder> enc, std::vector<V>& v, id<MTLTexture> tex) {
    if (v.empty()) return;
    [enc setVertexBytes:v.data() length:v.size() * sizeof(V) atIndex:0];  // a few quads, well under 4 KB
    [enc setFragmentTexture:tex ? tex : white atIndex:0];
    [enc setFragmentSamplerState:samp atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:v.size()];
    v.clear();
  }
  static id<MTLRenderCommandEncoder> blackPass(id<MTLCommandBuffer> cb, id<MTLTexture> target) {
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = target;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    return [cb renderCommandEncoderWithDescriptor:rp];
  }
  static void clear(id<MTLCommandBuffer> cb, id<MTLTexture> target) { [blackPass(cb, target) endEncoding]; }
  // The full screen: black, the picture faded by `alpha`, and the bar at `bar` (0..1; < 0 hides it).
  void draw(id<MTLCommandBuffer> cb, id<MTLTexture> target, id<MTLTexture> picture, float alpha, float bar) {
    id<MTLRenderCommandEncoder> enc = blackPass(cb, target);
    if (!pso) {  // pipeline failed to build: plain black
      [enc endEncoding];
      return;
    }
    [enc setRenderPipelineState:pso];
    float W = (float)target.width, H = (float)target.height;
    float side = std::min(W, H * 4.f / 3.f), ph = side * 0.75f, x0 = (W - side) / 2, y0 = (H - ph) / 2;
    float a = std::clamp(alpha, 0.f, 1.f);
    std::vector<V> v;
    if (picture) {
      const float c[4] = {1, 1, 1, a};
      quad(v, W, H, x0, y0, x0 + side, y0 + ph, c);
      batch(enc, v, picture);
    }
    if (bar >= 0) {
      float sx = side / 640.f, sy = ph / 448.f;
      float bx = x0 + 50.f * sx, by = y0 + ph - 40.f * sy, bw = 180.f * sx, bh = 10.f * sy, b = std::max(1.f, 1.5f * sy);
      const float black[4] = {0, 0, 0, a}, back[4] = {0.30f, 0.30f, 0.30f, a}, grey[4] = {0.882f, 0.882f, 0.882f, a};
      quad(v, W, H, bx - b, by - b, bx + bw + b, by + bh + b, black);
      quad(v, W, H, bx, by, bx + bw, by + bh, back);
      quad(v, W, H, bx, by, bx + bw * std::clamp(bar, 0.f, 1.f), by + bh, grey);
      batch(enc, v, white);
    }
    [enc endEncoding];
  }
  // Black over an already drawn frame (the game fading in after loading).
  void fade(id<MTLCommandBuffer> cb, id<MTLTexture> target, float black) {
    if (!pso) return;
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = target;
    rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:pso];
    std::vector<V> v;
    const float c[4] = {0, 0, 0, std::clamp(black, 0.f, 1.f)};
    quad(v, 1, 1, 0, 0, 1, 1, c);
    batch(enc, v, white);
    [enc endEncoding];
  }
  // Alpha of the New Game / Load Game screen: fade in from black, out to black when streaming is done.
  static float loadingAlpha(const Renderer& r) {
    return std::min(1.f, r.loadT / Renderer::kLoadFadeIn) * (1.f - std::min(1.f, r.loadOut / Renderer::kLoadOut));
  }
};
static LoadScreen gLoadScreen;

// App start: the window opens at once and shows the loading screen while a loader thread runs
// initAudio() and Renderer::init(). The main thread touches only the atomics until `done`.
struct Boot {
  bool active = false;
  std::atomic<bool> done{false}, audioUp{false}, screenUp{false};  // screenUp: gLoadScreen is ready
  bool ok = false;  // written by the loader thread before `done`
  std::string err;
  std::thread thread;
  float t = 0, out = 0, bar = 0, tune = 0;
  int tuneVoice[2] = {0, 0};
  bool skipMenu = false;
  std::function<void()> place;  // start position from the command line, needs the loaded world
  id<MTLDevice> dev;            // set on the main thread before the loader starts
  id<MTLCommandQueue> queue;
  Clock::time_point start;      // process start
  double windowMs = 0;          // first loading screen frame, after process start
  static constexpr float kFadeIn = 0.5f, kFadeOut = 0.5f, kMinShow = 1.2f, kTune = 0.45f;
};
static Boot& gBoot = *new Boot();  // never destroyed: quitting during start-up leaves the loader thread detached

static bool writePng(const std::string& path, const uint8_t* bgra, int w, int h) {
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGContextRef ctx = CGBitmapContextCreate((void*)bgra, w, h, 8, (size_t)w * 4, cs,
                                           kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
  CGImageRef img = CGBitmapContextCreateImage(ctx);
  CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:@(path.c_str())];
  CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
  bool ok = false;
  if (dst) {
    CGImageDestinationAddImage(dst, img, nullptr);
    ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
  }
  CGImageRelease(img);
  CGContextRelease(ctx);
  CGColorSpaceRelease(cs);
  return ok;
}

// Renders one fully-streamed frame offscreen and saves it as PNG (used for automated checks).
static float gSnapFwd = 0, gSnapStrafe = 0;
static int gSnapSteps = 120;
static bool gSnapSprint = false, gSnapWalk = false;
static bool gSnapCrowd = false, gSnapDrive = false;
static std::vector<int> gSnapKeyF;
static std::string gAudioOut;  // test hook: write the sound of the scripted run to this WAV
static bool gSnapHorn = false;  // hold the horn from step 150 (with --drivetest)
static std::string gPedCam;     // --pedcam kerb|chat|cross|pause|walk: frame a ped doing that
// Vehicle visuals test hooks (with --drivetest): car model, held throttle/steer, brake from a step,
// camera turned around the car and pitched (the follow camera only swings behind above 1.5 m/s).
static std::string gSnapDriveModel;
static float gSnapThrottle = 1, gSnapSteer = 0, gSnapCamOrbit = 0, gSnapPitch = -100;
static int gSnapBrakeAt = -1;
static bool gSnapCamTraffic = false;  // --camtraffic: frame the traffic car steering hardest
static void writeWav(const std::string& path, const std::vector<float>& st, int rate) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  uint32_t n = (uint32_t)(st.size() / 2), bytes = n * 4, r32 = (uint32_t)rate, br = r32 * 4, v32;
  uint16_t v16;
  std::fwrite("RIFF", 1, 4, f), v32 = 36 + bytes, std::fwrite(&v32, 4, 1, f), std::fwrite("WAVEfmt ", 1, 8, f);
  v32 = 16, std::fwrite(&v32, 4, 1, f), v16 = 1, std::fwrite(&v16, 2, 1, f), v16 = 2, std::fwrite(&v16, 2, 1, f);
  std::fwrite(&r32, 4, 1, f), std::fwrite(&br, 4, 1, f), v16 = 4, std::fwrite(&v16, 2, 1, f), v16 = 16, std::fwrite(&v16, 2, 1, f);
  std::fwrite("data", 1, 4, f), std::fwrite(&bytes, 4, 1, f);
  for (float x : st) {
    int16_t sm = (int16_t)std::lround(std::clamp(x, -1.f, 1.f) * 32767);
    std::fwrite(&sm, 2, 1, f);
  }
  std::fclose(f);
}  // test hook: steps at which F is pressed
static bool gTrafficLog = false;  // test hook: traffic statistics over the snapshot steps
static bool gViewCamSet = false;  // test hook: render from this camera after the steps
static float gViewCam[5] = {0, 0, 0, 0, 0};
static int gSaveTest = -1;  // test hook: save to this slot after the steps, move away, load it back  // test hooks: peds lined up ahead; start in a car at full throttle
static int runSnapshot(Renderer& r, const std::string& out, int w, int h) {
  MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  cd.usage = MTLTextureUsageRenderTarget;
  cd.storageMode = MTLStorageModeShared;
  id<MTLTexture> color = [r.device newTextureWithDescriptor:cd];
  MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  dd.usage = MTLTextureUsageRenderTarget;
  dd.storageMode = MTLStorageModePrivate;
  id<MTLTexture> depth = [r.device newTextureWithDescriptor:dd];
  float aspect = (float)w / h;
  std::vector<float> wav, blk(sa::Mixer::kRate / 60 * 2);
  bool audio = !gAudioOut.empty() && r.audioReady;
  if (audio) r.gameStarted = r.gameStarted || !r.inMenu, r.mixer.offlineWait = true;
  if (audio && r.inMenu) {  // menu sound check: 2 s of the page with Down, Down, Up, Enter, Esc pressed
    const unsigned short keys[] = {125, 125, 126, 36, 53};
    for (int i = 0; i < 120; i++) {
      if (i % 20 == 10 && i / 20 < 5) r.menuKey(keys[i / 20]);
      r.tickMenu(1 / 60.f);
      r.updateAudio(1 / 60.f);
      r.mixer.render(blk.data(), (int)blk.size() / 2);
      wav.insert(wav.end(), blk.begin(), blk.end());
    }
  }
  if (r.walkMode) {
    sa::PlayerInput idle;
    idle.camYaw = r.cam.yaw;
    r.populateNow = true;
    for (int i = 0; i < gSnapSteps; i++) {
      idle.camYaw = r.cam.yaw;
      if (i >= 120) idle.forward = gSnapFwd, idle.strafe = gSnapStrafe, idle.sprint = gSnapSprint, idle.walk = gSnapWalk;
      if (i == 120 && gSnapDrive) {
        for (auto& kv : r.parked) {
          auto it = r.models.find(kv.second.id);
          if (it == r.models.end() || it->second.state != 1) continue;
          const GpuModel& gm = it->second;
          r.activeCar = sa::VehicleState();
          r.activeCar.defId = kv.second.id;
          r.activeCar.pos = r.player.pos;
          r.activeCar.angle = r.cam.yaw - 1.5707963f;
          r.activeCar.minZ = gm.minZ;
          r.activeCar.halfW = std::max(0.6f, 0.5f * (gm.bmax[0] - gm.bmin[0]));
          r.activeCar.halfL = std::max(1.2f, 0.5f * (gm.bmax[1] - gm.bmin[1]));
          std::copy(gm.bmin, gm.bmin + 3, r.activeCar.bmin);
          std::copy(gm.bmax, gm.bmax + 3, r.activeCar.bmax);
          if (auto vd = r.pop.vehicles.find(kv.second.id); vd != r.pop.vehicles.end())
            r.activeCar.wheelRadius = std::max(0.25f, 0.5f * vd->second.wheelScaleR);
          r.activeCar.grounded = true;
          r.driving = true;
          break;
        }
      }
      if (i == 120 && gSnapDrive && !gSnapDriveModel.empty()) {  // --drivemodel: drive this car instead
        auto f = r.pop.vehicleByName.find(gSnapDriveModel);
        if (f != r.pop.vehicleByName.end()) {
          r.loadModel(f->second);
          const GpuModel& gm = r.models[f->second];
          if (gm.state == 1) {
            r.activeCar = sa::VehicleState();
            r.activeCar.defId = f->second;
            r.activeCar.pos = r.player.pos;
            r.activeCar.angle = r.cam.yaw - 1.5707963f;
            r.activeCar.minZ = gm.minZ;
            r.activeCar.halfW = std::max(0.6f, 0.5f * (gm.bmax[0] - gm.bmin[0]));
            r.activeCar.halfL = std::max(1.2f, 0.5f * (gm.bmax[1] - gm.bmin[1]));
            r.activeCar.grounded = true;
            r.pickCarColours(f->second, 7, r.activeCar.col);
            r.driving = true;
          }
        }
        std::fprintf(stderr, "drivemodel %s: %s\n", gSnapDriveModel.c_str(), r.driving && r.activeCar.defId == (f == r.pop.vehicleByName.end() ? -1 : f->second) ? "driving" : "NOT FOUND");
      }
      if (i == 120 && gSnapDrive) {
        r.cam.yaw += gSnapCamOrbit;
        if (gSnapPitch > -50) r.cam.pitch = gSnapPitch;
      }
      if (i == 120 && gSnapCrowd) {  // line peds up on the player's path, facing him
        float fx = std::cos(r.cam.yaw), fy = std::sin(r.cam.yaw), d0 = gSnapDrive ? 14.f : 4.f;
        for (size_t k = 0; k < r.peds.size() && k < 4; k++) {
          Ped& pd = *r.peds[k];
          float d = d0 + 4.f * k, x = r.player.pos.x + fx * d + (k & 1 ? 0.3f : -0.3f), y = r.player.pos.y + fy * d;
          sa::Hit h;
          float gz;
          if (!r.groundAt(x, y, r.player.pos.z + 5.f, r.player.pos.z - 5.f, h, gz)) continue;
          pd.body.pos = {x, y, gz + 0.05f};
          pd.body.vel = {0, 0, 0};
          pd.yaw = pd.body.heading = r.cam.yaw + 3.14159265f;
          pd.state = Ped::Wander;
          pd.nav = Ped::NavFree, pd.scanT = 3.f;  // walk straight at him for a while (no path following)
        }
      }
      for (int ks : gSnapKeyF)
        if (i == ks) {
          int near = r.driving ? INT_MIN : r.nearestEnterableCar();
          pressF(r);
          std::fprintf(stderr, "F at step %d: near car %s -> %s, player %.1f %.1f %.1f, car %.1f %.1f %.1f speed %.1f\n", i,
                       near == INT_MIN ? "none" : "yes", r.driving ? "driving" : (r.walkMode ? "on foot" : "FLYING"), r.player.pos.x,
                       r.player.pos.y, r.player.pos.z, r.activeCar.pos.x, r.activeCar.pos.y, r.activeCar.pos.z, r.activeCar.speed);
        }
      sa::VehicleInput full;
      full.throttle = gSnapBrakeAt >= 0 && i >= gSnapBrakeAt ? -1.f : gSnapThrottle;
      full.steer = gSnapSteer;
      r.hornHeld = gSnapHorn && r.driving && i >= 150 && i < 200;
      stepGame(r, idle, 1 / 60.f, r.driving && gSnapDrive ? &full : nullptr);
      if (audio) {
        r.updateAudio(1 / 60.f);
        r.mixer.render(blk.data(), (int)blk.size() / 2);
        wav.insert(wav.end(), blk.begin(), blk.end());
      }
      if (i == 1) {  // load the parked and traffic cars' models before the peds start walking about
        for (auto& kv : r.parked) r.loadModel(kv.second.id);
        for (auto& tc : r.traffic) r.loadModel(tc.car.id);
      }
    }
  }
  if (audio) {
    writeWav(gAudioOut, wav, sa::Mixer::kRate);
    double sum = 0;
    float pk = 0;
    for (float x : wav) sum += x * x, pk = std::max(pk, std::fabs(x));
    auto& a = r.astats;
    std::fprintf(stderr,
                 "audio: %.1f s to %s, rms %.3f peak %.3f; ui %d, CJ steps %d, ped steps %d, engines %d, horn %d, crash %d, "
                 "pain %d, doors %d, skids %d, radio tunes %d (station %d, %s, %.1f s of radio mixed), voices now %d\n",
                 wav.size() / 2.0 / sa::Mixer::kRate, gAudioOut.c_str(), std::sqrt(sum / std::max<size_t>(1, wav.size())), pk, a.ui,
                 a.feet, a.pedFeet, a.engines, a.horn, a.crash, a.pain, a.doors, a.skid, a.tunes, r.radio.station(),
                 r.radio.hasOwnMusic(r.radio.station()) ? "own music" : "BEATS fallback", r.mixer.musicSeconds(),
                 r.mixer.activeVoices());
  }
  if (r.walkMode && gSnapCamTraffic && !r.traffic.empty()) {
    // --camtraffic: look at the traffic car steering hardest (front-left quarter, 7 m away).
    const TrafficCar* best = nullptr;
    for (auto& tc : r.traffic)
      if (!best || std::fabs(r.trafficPose(tc).steer) > std::fabs(r.trafficPose(*best).steer)) best = &tc;
    float a = best->car.angle, c = std::cos(a), s = std::sin(a), lx = -4.5f, ly = 5.f;
    float px = best->car.pos[0] + c * lx - s * ly, py = best->car.pos[1] + s * lx + c * ly;
    float dx = best->car.pos[0] - px, dy = best->car.pos[1] - py;
    r.cam.pos[0] = px, r.cam.pos[1] = py, r.cam.pos[2] = best->car.pos[2] + 2.0f;
    r.cam.yaw = std::atan2(dy, dx);
    r.cam.pitch = -std::atan2(2.0f, std::sqrt(dx * dx + dy * dy));
    std::fprintf(stderr, "camtraffic: car %u model %d speed %.1f steer %.2f lights %d\n", best->uid, best->car.id, best->speed,
                 r.trafficPose(*best).steer, r.trafficPose(*best).lights);
  }
  if (r.walkMode) {
    int braking = 0, steering = 0, lit = 0;
    float maxSteer = 0;
    for (auto& tc : r.traffic) {
      const Renderer::CarPose& p = r.trafficPose(tc);
      braking += (p.lights & 2) != 0, steering += std::fabs(p.steer) > 0.05f, lit += (p.lights & 1) != 0;
      maxSteer = std::max(maxSteer, std::fabs(p.steer));
    }
    const Renderer::CarPose& ap = r.activePose;
    std::fprintf(stderr,
                 "car visuals: traffic %zu (%d braking, %d steering up to %.2f rad%s, %d lamps on); player car %s speed %.1f steer %.2f "
                 "spin %.2f/%.2f lift %.2f lights %d (%s spin)\n",
                 r.traffic.size(), braking, steering, maxSteer, r.trafficSteerLive ? " from AI" : " from yaw rate", lit,
                 r.driving ? "driven" : (r.coasting ? "coasting" : "none"), r.activeCar.speed, ap.steer, ap.spin[0], ap.spin[2], ap.lift[0],
                 ap.lights, r.activePhysSpinLive ? "physics" : "display");
  }
  if (gTrafficLog) r.trafficSim.report();
  if (r.trafficSim.trace) std::fclose(r.trafficSim.trace), r.trafficSim.trace = nullptr;
  if (gViewCamSet) {
    for (int k = 0; k < 3; k++) r.cam.pos[k] = gViewCam[k];
    r.cam.yaw = gViewCam[3], r.cam.pitch = gViewCam[4];
  }
  if (!gSnapKeyF.empty())
    std::fprintf(stderr, "vehicle: %s, car %.1f %.1f speed %.1f, parked %zu, player %.1f %.1f\n",
                 r.driving ? "driving" : (r.coasting ? "coasting" : (r.walkMode ? "on foot" : "FLYING")), r.activeCar.pos.x,
                 r.activeCar.pos.y, r.activeCar.speed, r.parked.size(), r.player.pos.x, r.player.pos.y);
  if (r.walkMode)
    std::fprintf(stderr, "save point: %s z %.2f, model state %d size %.2f x %.2f x %.2f, menu %s\n", r.saveZKnown ? "placed" : "missing", r.saveZ,
                 r.models[1277].state, r.models[1277].bmax[0] - r.models[1277].bmin[0], r.models[1277].bmax[1] - r.models[1277].bmin[1],
                 r.models[1277].bmax[2] - r.models[1277].bmin[2],
                 r.inMenu ? (r.page == Renderer::Page::SaveGame ? "SAVE GAME open" : "other page open") : "closed");
  if (gSaveTest >= 0) {
    sa::V3 before = r.player.pos;
    float hrs = r.clockHours;
    r.stats.money = 1234;
    bool w = r.writeSlot(gSaveTest);
    r.player.pos = {0, 0, 50};
    r.stats.money = 0;
    r.clockHours = 3;
    r.loadSlot(gSaveTest);
    std::fprintf(stderr, "savetest: write %s, saved %.2f %.2f %.2f h %.2f, loaded %.2f %.2f %.2f h %.2f money %d\n",
                 w ? "ok" : "FAILED", before.x, before.y, before.z, hrs, r.player.pos.x, r.player.pos.y, r.player.pos.z,
                 r.clockHours, r.stats.money);
  }
  if (!gPedCam.empty() && r.walkMode) {  // test hook: look at a ped that is waiting, chatting, crossing...
    static const char* modes[] = {"free", "walk", "kerb", "cross", "pause", "chat"};
    const Ped* pick = nullptr;
    for (int extra = 0; extra <= 1800 && !pick; extra++) {  // run on (up to 30 s) until one does
      for (auto& pp : r.peds)
        if (pp->state == Ped::Wander && gPedCam == modes[pp->nav] && pp->navT > 1.f && (!pick || pp->navT > pick->navT))
          pick = pp.get();
      if (pick) break;
      sa::PlayerInput still;
      still.camYaw = r.cam.yaw;
      stepGame(r, still, 1 / 60.f);
    }
    if (!pick && !r.peds.empty()) pick = r.peds[0].get();
    if (pick) {
      float yaw = pick->body.heading + 0.6f;  // in front of it, a little to one side
      r.cam.pos[0] = pick->body.pos.x + std::cos(yaw) * 6.5f, r.cam.pos[1] = pick->body.pos.y + std::sin(yaw) * 6.5f;
      r.cam.pos[2] = pick->body.pos.z + 2.6f;
      r.cam.yaw = yaw + 3.14159265f, r.cam.pitch = -0.28f;
      std::fprintf(stderr, "pedcam: %s ped %s at %.1f %.1f (nav %s for %.1f s)\n", gPedCam.c_str(), pick->model.c_str(),
                   pick->body.pos.x, pick->body.pos.y, modes[pick->nav], pick->navT);
    }
  }
  auto t0 = Clock::now();
  // Stream until nothing visible is missing.
  for (int pass = 0; pass < 20; pass++) {
    std::vector<Renderer::Visible> vis;
    std::vector<std::pair<float, int>> pending;
    r.cull(aspect, vis, pending);
    if (pending.empty()) break;
    r.loadPending(pending, 0);
  }
  double loadMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = color;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
  rp.depthAttachment.texture = depth;
  id<MTLCommandBuffer> cb = [r.queue commandBuffer];
  auto t1 = Clock::now();
  r.encode(cb, rp, aspect, 0);
  [cb commit];
  [cb waitUntilCompleted];
  double frameMs = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
  std::vector<uint8_t> px((size_t)w * h * 4);
  [color getBytes:px.data() bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
  bool ok = writePng(out, px.data(), w, h);
  {
    int cars = 0;
    for (auto& kv : r.parked) cars += kv.second.placed;
    std::fprintf(stderr, "population: %zu peds, %d parked cars, %zu traffic cars, player %s, zone \"%s\"\n", r.peds.size(), cars,
                 r.traffic.size(), r.playerIsCJ ? "CJ" : "fam1", r.zoneText.c_str());
    std::fprintf(stderr, "procobj: %d placed\n", Renderer::kProcSlots - (int)r.procFree.size());
    std::fprintf(stderr, "ped reactions: %d staggers, %d falls, %d dives, %d fleeing starts, closest ped gap %.2f m\n",
                 r.statStagger, r.statFalls, r.statDives, r.statFlee, r.statMinGap > 1e8f ? -1.f : r.statMinGap);
    if (r.pedLog.on) r.printPedLog();
  }
  std::fprintf(stderr, "snapshot %s: %d instances, %d draws, %d models loaded (%.0f ms load, %.1f ms frame)\n",
               ok ? "saved" : "FAILED", r.lastVisible, r.lastDraws, r.loadedModels, loadMs, frameMs);
  return ok ? 0 : 1;
}

// Test hook `--menu loading`: starts a new game behind the loading screen exactly like the app does
// (background streaming, 60 Hz pacing), saves the screen once the bar is half full, then plays 90 game
// frames and reports how much was still streaming in after the fade (world popping in).
static int runLoadingSnapshot(Renderer& r, const std::string& out, int w, int h) {
  MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  cd.usage = MTLTextureUsageRenderTarget;
  cd.storageMode = MTLStorageModeShared;
  id<MTLTexture> color = [r.device newTextureWithDescriptor:cd];
  MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  dd.usage = MTLTextureUsageRenderTarget;
  dd.storageMode = MTLStorageModePrivate;
  id<MTLTexture> depth = [r.device newTextureWithDescriptor:dd];
  if (!gLoadScreen.init(r.device, MTLPixelFormatBGRA8Unorm)) {
    std::fprintf(stderr, "loading screen pipeline failed\n");
    return 1;
  }
  float aspect = (float)w / h;
  r.startWorkers(3);
  r.newGame();
  bool saved = false, ok = false;
  float shotBar = 0;
  int frames = 0;
  auto t0 = Clock::now();
  while (r.loading && frames < 60 * 30) {
    auto f0 = Clock::now();
    @autoreleasepool {
      tickLoading(r, 1 / 60.f, aspect);
      id<MTLCommandBuffer> cb = [r.queue commandBuffer];
      r.flushMips(cb);
      bool shoot = !saved && r.loadBar >= 0.5f;
      gLoadScreen.draw(cb, color, r.feTex[r.loadPic], LoadScreen::loadingAlpha(r), r.loadBar);
      [cb commit];
      if (shoot) {
        [cb waitUntilCompleted];
        std::vector<uint8_t> px((size_t)w * h * 4);
        [color getBytes:px.data() bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        ok = writePng(out, px.data(), w, h);
        saved = true, shotBar = r.loadBar;
      }
    }
    frames++;
    double spent = std::chrono::duration<double, std::milli>(Clock::now() - f0).count();
    if (spent < 1000.0 / 60) std::this_thread::sleep_for(std::chrono::microseconds((long)((1000.0 / 60 - spent) * 1000)));
  }
  double loadS = std::chrono::duration<double>(Clock::now() - t0).count();
  int streamed = r.loadedModels - r.loadBase;
  // The first 1.5 s of gameplay, standing still: anything still loading now would pop in on screen.
  int busyFrames = 0, maxPending = 0, before = r.loadedModels;
  std::set<int> had;
  for (auto& kv : r.models)
    if (kv.second.state == 1) had.insert(kv.first);
  for (int i = 0; i < 90; i++) {
    @autoreleasepool {
      sa::PlayerInput idle;
      idle.camYaw = r.cam.yaw;
      stepGame(r, idle, 1 / 60.f);
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = color;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
      rp.depthAttachment.texture = depth;
      id<MTLCommandBuffer> cb = [r.queue commandBuffer];
      r.encode(cb, rp, aspect, 0);
      [cb commit];
      [cb waitUntilCompleted];
      if (r.lastPending > 0 || r.inFlight > 0) busyFrames++;
      maxPending = std::max(maxPending, r.lastPending + (int)r.inFlight);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
  }
  int lateMap = 0, lateCars = 0;  // models that arrived after the fade: map objects would be visible pop-in
  for (auto& kv : r.models) {
    if (kv.second.state != 1 || had.count(kv.first)) continue;
    bool car = false;
    for (auto& tc : r.traffic) car |= tc.car.id == kv.first;
    for (auto& p : r.parked) car |= p.second.id == kv.first;
    (car ? lateCars : lateMap)++;
  }
  std::fprintf(stderr,
               "loading: %s %.2f s (%d frames, picture %s, bar %.2f in the snapshot), %d models streamed, %zu peds, %zu "
               "traffic cars; first 1.5 s of play: %d models loaded (%d map, %d newly spawned cars), %d frames streaming "
               "(max %d pending)\n",
               saved ? "screen saved," : "NO SNAPSHOT,", loadS, frames, r.loadPic.c_str(), shotBar, streamed, r.peds.size(),
               r.traffic.size(), r.loadedModels - before, lateMap, lateCars, busyFrames, maxPending);
  r.stopWorkers();
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------- interactive app

@interface SAView : MTKView
@property(nonatomic) Renderer* renderer;
@end

@interface SADelegate : NSObject <NSApplicationDelegate, MTKViewDelegate, NSWindowDelegate>
@property(nonatomic, strong) NSWindow* window;
@property(nonatomic, strong) SAView* view;
@property(nonatomic) Renderer* renderer;
@end

static std::set<unsigned short> gKeys;
static bool gShift = false, gAlt = false, gCaptured = false;
static bool gCursorHidden = false;  // our one NSCursor hide is in effect
static __weak SAView* gView = nil;

// The only place that hides or shows the macOS cursor. [NSCursor hide]/[NSCursor unhide] nest (every
// hide needs its own unhide), so the state lives here and a call is made only when it changes; calling
// this again is harmless. Hidden while gameplay has captured the mouse, and while a menu or a loading
// screen is up with the mouse over the game view of the active app: menus draw the game's own pointer
// instead. Shown when the mouse is outside the view (title bar, other windows, desktop), when the app is
// not active, and when the window is minimised. Also keeps the game pointer at the real mouse position.
static void syncCursor() {
  SAView* v = gView;
  NSWindow* w = v.window;
  bool over = false;
  NSPoint p = NSZeroPoint;
  if (v && w && NSApp.active && w.visible && !w.miniaturized) {
    p = [v convertPoint:[w mouseLocationOutsideOfEventStream] fromView:nil];
    over = NSPointInRect(p, v.bounds) &&
           [NSWindow windowNumberAtPoint:[NSEvent mouseLocation] belowWindowWithWindowNumber:0] == w.windowNumber;
  }
  Renderer* r = gBoot.active ? nullptr : v.renderer;  // nothing of the Renderer is touched while it loads
  bool frontend = gBoot.active || (r && (r->inMenu || r->loading));
  if (r && r->inMenu) {
    double sc = v.drawableSize.width / std::max(1.0, v.bounds.size.width);
    r->mouseX = over ? (float)(p.x * sc) : -1.f;
    r->mouseY = over ? (float)((v.bounds.size.height - p.y) * sc) : -1.f;
  }
  // wantCapture: a menu has just closed and the next frame captures the mouse, so don't flash it in between.
  bool hide = gCaptured || (over && (frontend || (r && r->wantCapture)));
  if (hide == gCursorHidden) return;
  gCursorHidden = hide;
  if (hide) [NSCursor hide];
  else [NSCursor unhide];
}

// Gameplay mouse look: the cursor is detached from the mouse (and hidden by syncCursor).
static void setCapture(bool on) {
  // Never capture in the background (e.g. a loading screen finishing after Cmd-Tab): click to capture.
  if (on && !(NSApp.active && gView.window.keyWindow)) on = false;
  if (on != gCaptured) {
    gCaptured = on;
    CGAssociateMouseAndMouseCursorPosition(on ? false : true);
  }
  syncCursor();
}

@implementation SAView
- (BOOL)acceptsFirstResponder {
  return YES;
}
- (void)keyDown:(NSEvent*)e {
  unsigned short k = e.keyCode;
  if (gBoot.active) return;  // still loading
  Renderer& r = *self.renderer;
  if (r.loading) return;
  if (r.inMenu) {
    r.menuKey(k);
    return;
  }
  if (k == 53) {  // Esc: pause menu, as in the original
    r.openMenu(Renderer::Page::Pause);  // first, so releasing the mouse keeps the cursor hidden over the menu
    gKeys.clear();
    setCapture(false);
    return;
  }
  bool ctrl = (e.modifierFlags & NSEventModifierFlagControl) != 0;
  if (!e.isARepeat) {
    // Debug toggles: F5-F10 (fn + key on Mac keyboards) or Control + the old letter, so that plain
    // letters and digits only do what they do in the original game.
    if (k == 96 || (ctrl && k == 4)) r.hudOn = !r.hudOn;                // F5  / Ctrl+H  HUD on / off
    if (k == 97 || (ctrl && k == 5)) r.grassOn = !r.grassOn;            // F6  / Ctrl+G  grass on / off
    if (k == 98 || (ctrl && k == 35)) r.pedsOn = !r.pedsOn;             // F7  / Ctrl+P  pedestrians on / off
    if (k == 100 || (ctrl && k == 9)) r.carsOn = !r.carsOn;             // F8  / Ctrl+V  parked cars on / off
    if (k == 101 || (ctrl && k == 17)) r.clockRunning = !r.clockRunning;  // F9  / Ctrl+T  freeze / resume time
    if (k == 109 || (ctrl && k == 29)) toggleFly(r);                     // F10 / Ctrl+0  free camera
    if (ctrl) {
      static const unsigned short digits[] = {18, 19, 20, 21, 23};  // Ctrl+1..5: teleport
      for (int i = 0; i < 5; i++)
        if (k == digits[i]) teleportAny(r, i);
      if (k == 33) r.drawScale = std::max(0.4f, r.drawScale - 0.2f);      // Ctrl+[  draw distance
      if (k == 30) r.drawScale = std::min(3.0f, r.drawScale + 0.2f);      // Ctrl+]
      if (k == 47) r.clockHours = std::fmod(r.clockHours + 1.0f, 24.0f);   // Ctrl+.  +1 hour
      if (k == 43) r.clockHours = std::fmod(r.clockHours + 23.0f, 24.0f);  // Ctrl+,  -1 hour
    } else {
      if (k == 15 && r.driving) r.nextStation(1);   // R  next radio station
      if (k == 36 || k == 76 || k == 3) pressF(r);  // Enter / F: enter or exit car
    }
  }
  if (!ctrl) gKeys.insert(k);  // held keys for movement (Ctrl+H must not sound the horn)
}
- (void)keyUp:(NSEvent*)e {
  gKeys.erase(e.keyCode);
}
- (void)flagsChanged:(NSEvent*)e {
  gShift = (e.modifierFlags & NSEventModifierFlagShift) != 0;
  gAlt = (e.modifierFlags & NSEventModifierFlagOption) != 0;
}
- (void)menuPointer:(NSEvent*)e {
  NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
  double sc = self.drawableSize.width / std::max(1.0, self.bounds.size.width);
  self.renderer->mouseX = (float)(p.x * sc);
  self.renderer->mouseY = (float)((self.bounds.size.height - p.y) * sc);
}
// Tracking area (whole view, NSTrackingInVisibleRect): the cursor shows again as soon as the mouse
// leaves the game view and hides when it comes back over a menu.
- (void)mouseEntered:(NSEvent*)e {
  syncCursor();
}
- (void)mouseExited:(NSEvent*)e {
  syncCursor();
}
- (void)mouseDown:(NSEvent*)e {
  if (gBoot.active) return;
  Renderer& r = *self.renderer;
  if (r.loading) return;
  if (r.inMenu) {
    [self menuPointer:e];
    r.menuClick();
    syncCursor();  // the click may have closed the menu (Resume, New Game)
    return;
  }
  setCapture(true);
}
- (void)scrollWheel:(NSEvent*)e {
  if (gBoot.active) return;
  Renderer& r = *self.renderer;
  if (r.inMenu && r.page == Renderer::Page::Map)
    r.mapZoom = std::clamp(r.mapZoom * (e.scrollingDeltaY > 0 ? 1.1f : 1 / 1.1f), 1.f, 6.f);
  else if (!r.inMenu && r.driving && std::fabs(e.scrollingDeltaY) > 0.5)
    r.nextStation(e.scrollingDeltaY > 0 ? -1 : 1);  // wheel: previous / next station
}
- (void)look:(NSEvent*)e {
  if (!gCaptured) return;
  Camera& c = self.renderer->cam;
  c.yaw -= (float)e.deltaX * 0.0025f;
  float lo = self.renderer->walkMode ? -1.2f : -1.55f, hi = self.renderer->walkMode ? 0.9f : 1.55f;
  c.pitch = std::clamp(c.pitch - (float)e.deltaY * 0.0025f, lo, hi);
}
- (void)mouseMoved:(NSEvent*)e {
  if (gBoot.active) return;
  if (self.renderer->inMenu) {
    [self menuPointer:e];
    self.renderer->menuHover();
    return;
  }
  [self look:e];
}
- (void)mouseDragged:(NSEvent*)e {
  [self look:e];
}
@end

@implementation SADelegate {
  Clock::time_point _last, _titleAt;
  int _frames;
  double _worstMs;
}

- (void)applicationDidFinishLaunching:(NSNotification*)n {
  NSRect frame = NSMakeRect(0, 0, 1600, 900);
  self.window = [[NSWindow alloc]
      initWithContentRect:frame
                styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable |
                          NSWindowStyleMaskMiniaturizable
                  backing:NSBackingStoreBuffered
                    defer:NO];
  self.window.title = @"SA Native";
  self.window.delegate = self;
  self.window.acceptsMouseMovedEvents = YES;
  self.view = [[SAView alloc] initWithFrame:frame device:gBoot.dev];  // the Renderer may still be loading
  self.view.renderer = self.renderer;
  gView = self.view;
  [self.view addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect
                                                          options:NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways |
                                                                  NSTrackingInVisibleRect
                                                            owner:self.view
                                                         userInfo:nil]];
  self.view.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
  self.view.depthStencilPixelFormat = MTLPixelFormatDepth32Float;
  self.view.clearDepth = 0.0;
  self.view.preferredFramesPerSecond = 60;
  self.view.delegate = self;
  self.window.contentView = self.view;
  [self.window center];
  [self.window makeKeyAndOrderFront:nil];
  [self.window makeFirstResponder:self.view];
  [NSApp activateIgnoringOtherApps:YES];
  _last = _titleAt = Clock::now();
  _frames = 0;
  _worstMs = 0;
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)a {
  return YES;
}
- (void)windowDidResignKey:(NSNotification*)n {
  setCapture(false);
  gKeys.clear();
}
- (void)windowDidBecomeKey:(NSNotification*)n {
  syncCursor();
}
// App activation (Cmd-Tab, clicking another app): give the cursor back while inactive.
- (void)applicationDidResignActive:(NSNotification*)n {
  setCapture(false);
  gKeys.clear();
  syncCursor();
}
- (void)applicationDidBecomeActive:(NSNotification*)n {
  syncCursor();
}
- (void)applicationWillTerminate:(NSNotification*)n {
  gCaptured = false;
  CGAssociateMouseAndMouseCursorPosition(true);
  if (gCursorHidden) [NSCursor unhide], gCursorHidden = false;
  if (gBoot.thread.joinable()) gBoot.thread.detach();  // quit during start-up: don't wait for the loader
}

// Start-up loading screen, one frame. Only gBoot and the Renderer's boot atomics are read until the
// loader thread is done; then the rest of the start-up runs here on the main thread.
- (void)bootFrame:(MTKView*)v dt:(float)dt {
  Renderer& r = *self.renderer;
  bool screen = gBoot.screenUp.load();
  if (screen && gBoot.windowMs == 0) {
    gBoot.windowMs = std::chrono::duration<double, std::milli>(Clock::now() - gBoot.start).count();
    dt = 0;  // the first frame with the picture starts the fade-in
  }
  if (screen) gBoot.t += dt;
  syncCursor();
  bool ready = gBoot.done.load();
  if (ready && gBoot.t >= Boot::kMinShow) gBoot.out += dt;
  float alpha = std::min(1.f, gBoot.t / Boot::kFadeIn) * (1.f - std::min(1.f, gBoot.out / Boot::kFadeOut));
  // The loading tune (GENRL bank 82, one of four stereo pairs) as in the original, following the fades
  // until the frontend takes it over. initAudio() has finished once audioUp is set.
  if (gBoot.audioUp.load() && r.audioReady) {
    if (!gBoot.tuneVoice[0]) {
      int seed = (int)(std::chrono::steady_clock::now().time_since_epoch().count() % 4);
      gBoot.tuneVoice[0] = r.sfxPlay(82, 2 * seed, 0, 1, sa::kBusFrontend, -1, true);
      gBoot.tuneVoice[1] = r.sfxPlay(82, 2 * seed + 1, 0, 1, sa::kBusFrontend, 1, true);
    }
    gBoot.tune = Boot::kTune * std::min(1.f, gBoot.t / Boot::kFadeIn);
    for (int h : gBoot.tuneVoice)
      if (h) r.mixer.set(h, gBoot.tune, 1);
  }
  gBoot.bar = std::max(gBoot.bar, ready ? 1.f : r.bootProgress());
  if (id<CAMetalDrawable> drawable = v.currentDrawable) {
    id<MTLCommandBuffer> cb = [gBoot.queue commandBuffer];
    if (gBoot.screenUp.load()) gLoadScreen.draw(cb, drawable.texture, gLoadScreen.pic, alpha, gBoot.bar);
    else LoadScreen::clear(cb, drawable.texture);  // black until the loading screen's pipeline is built
    [cb presentDrawable:drawable];
    [cb commit];
  }
  if (gBoot.out >= Boot::kFadeOut) [self finishBoot];
}
- (void)finishBoot {
  Renderer& r = *self.renderer;
  gBoot.thread.join();
  if (!gBoot.ok) {
    std::fprintf(stderr, "init failed: %s\n", gBoot.err.c_str());
    gBoot.active = false;
    [NSApp terminate:nil];
    return;
  }
  std::fprintf(stderr, "startup: %s; loading screen shown %.0f ms after launch, for %.2f s\n", r.bootReport().c_str(),
               gBoot.windowMs, gBoot.t);
  if (gBoot.place) gBoot.place();
  r.startWorkers(3);
  r.loadTune[0] = gBoot.tuneVoice[0], r.loadTune[1] = gBoot.tuneVoice[1];  // the frontend keeps the tune going
  r.tuneLevel = gBoot.tune;
  if (!gBoot.skipMenu) r.openMenu(Renderer::Page::Title);
  else r.gameStarted = true;
  gBoot.active = false;
  _last = Clock::now();
  syncCursor();
}
- (void)mtkView:(MTKView*)v drawableSizeWillChange:(CGSize)size {
}

- (void)drawInMTKView:(MTKView*)v {
  auto now = Clock::now();
  float dt = std::min(0.1f, std::chrono::duration<float>(now - _last).count());
  _worstMs = std::max(_worstMs, dt * 1000.0);
  _last = now;
  if (gBoot.active) {  // start-up loading screen; the Renderer is still being built on the loader thread
    [self bootFrame:v dt:dt];
    return;
  }
  Renderer& r = *self.renderer;
  Camera& c = r.cam;
  auto has = [](unsigned short k) { return gKeys.count(k) > 0; };
  NSInteger fps = r.frameLimit ? 60 : 120;
  if (v.preferredFramesPerSecond != fps) v.preferredFramesPerSecond = fps;
  if (r.wantQuit) {
    [NSApp terminate:nil];
    return;
  }
  if ((r.inMenu || r.loading) && gCaptured) {  // a menu opened from gameplay (e.g. the save point)
    setCapture(false);
    gKeys.clear();
  }
  if (r.wantCapture) {
    r.wantCapture = false;
    gKeys.clear();
    setCapture(true);
  }
  syncCursor();  // menus open and close from many places; this catches every change of state
  if (r.loading) {  // New Game / Load Game: the loading screen while the start area streams in
    tickLoading(r, dt, (float)(v.drawableSize.width / std::max(1.0, v.drawableSize.height)));
    if (id<CAMetalDrawable> drawable = v.currentDrawable) {
      id<MTLCommandBuffer> cb = [r.queue commandBuffer];
      r.flushMips(cb);
      gLoadScreen.draw(cb, drawable.texture, r.feTex[r.loadPic], LoadScreen::loadingAlpha(r), r.loadBar);
      [cb presentDrawable:drawable];
      [cb commit];
    }
    return;
  }
  if (r.inMenu) {
    r.tickMenu(dt);
  } else if (r.walkMode && r.driving) {
    sa::PlayerInput unused;
    sa::VehicleInput vi;
    vi.throttle = (has(13) || has(126) ? 1.f : 0.f) - (has(1) || has(125) ? 1.f : 0.f);
    vi.steer = (has(0) || has(123) ? 1.f : 0.f) - (has(2) || has(124) ? 1.f : 0.f);
    vi.handbrake = has(49);
    r.hornHeld = has(4);
    stepGame(r, unused, dt, &vi);
  } else if (r.walkMode) {
    sa::PlayerInput in;
    in.forward = (has(13) || has(126) ? 1.f : 0.f) - (has(1) || has(125) ? 1.f : 0.f);
    in.strafe = (has(2) || has(124) ? 1.f : 0.f) - (has(0) || has(123) ? 1.f : 0.f);
    in.camYaw = c.yaw;
    in.sprint = gShift;
    in.walk = gAlt;
    in.jump = has(49);
    stepGame(r, in, dt);
  } else {
    tickClock(r, dt);
    float f[3], rt[3], up[3];
    c.basis(f, rt, up);
    float speed = (gShift ? 180.f : 35.f) * dt, mv[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) {
      if (has(13) || has(126)) mv[k] += f[k];  // W / Up
      if (has(1) || has(125)) mv[k] -= f[k];   // S / Down
      if (has(2) || has(124)) mv[k] += rt[k];  // D / Right
      if (has(0) || has(123)) mv[k] -= rt[k];  // A / Left
    }
    if (has(14) || has(49)) mv[2] += 1;  // E / Space
    if (has(12) || has(8)) mv[2] -= 1;   // Q / C
    for (int k = 0; k < 3; k++) c.pos[k] += mv[k] * speed;
  }
  if (!r.driving) r.hornHeld = false;
  r.updateAudio(dt);
  static bool audioLogged = false;
  if (!audioLogged && r.audioReady && r.mixer.renderedSeconds() > 3.0) {
    audioLogged = true;
    std::fprintf(stderr, "audio: output running (%.1f s rendered, %d voices, peak %.2f)\n", r.mixer.renderedSeconds(),
                 r.mixer.activeVoices(), r.mixer.peak());
  }

  MTLRenderPassDescriptor* rp = v.currentRenderPassDescriptor;
  id<CAMetalDrawable> drawable = v.currentDrawable;
  if (!rp || !drawable) return;
  id<MTLCommandBuffer> cb = [r.queue commandBuffer];
  CGSize sz = v.drawableSize;
  r.encode(cb, rp, (float)(sz.width / std::max(1.0, sz.height)), 0);
  if (r.gameFade > 0) {  // fading in from black after the loading screen
    if (!r.inMenu) gLoadScreen.fade(cb, drawable.texture, r.gameFade);
    r.gameFade -= dt / Renderer::kGameFadeIn;
  }
  [cb presentDrawable:drawable];
  [cb commit];

  _frames++;
  double since = std::chrono::duration<double>(now - _titleAt).count();
  if (since > 0.5) {
    self.window.title = [NSString
        stringWithFormat:@"SA Native  |  %.0f fps (worst %.0f ms)  |  %s  |  pos %.0f %.0f %.0f  |  %d objects, %d "
                         @"draws  |  %d streaming  |  %02d:%02d  |  F/Enter: car, Ctrl+1-5: teleport, Ctrl+,/.: time",
                         _frames / since, _worstMs,
                         r.driving ? "driving" : (r.walkMode ? "on foot" : "flying"),
                         r.walkMode ? r.player.pos.x : c.pos[0], r.walkMode ? r.player.pos.y : c.pos[1],
                         r.walkMode ? r.player.pos.z : c.pos[2], r.lastVisible, r.lastDraws, r.lastPending, (int)r.clockHours,
                         (int)((r.clockHours - std::floor(r.clockHours)) * 60)];
    _frames = 0;
    _worstMs = 0;
    _titleAt = now;
  }
}
@end

// Plays a scripted run offscreen at a paced 60 Hz with background streaming and reports frame times.
static int runBench(Renderer& r, int frames, int w, int h, const std::string& shot) {
  MTLTextureDescriptor* cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  cd.usage = MTLTextureUsageRenderTarget;
  cd.storageMode = MTLStorageModeShared;
  id<MTLTexture> color = [r.device newTextureWithDescriptor:cd];
  MTLTextureDescriptor* dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  dd.usage = MTLTextureUsageRenderTarget;
  dd.storageMode = MTLStorageModePrivate;
  id<MTLTexture> depth = [r.device newTextureWithDescriptor:dd];
  r.startWorkers(3);
  if (r.audioReady) r.gameStarted = true;
  std::vector<double> cpu, gpu;
  struct Spike { double ms; int frame, pending, visible, tufts; double prof[7]; double step[3]; };
  std::vector<Spike> spikes;
  const double period = 1000.0 / 60.0;
  for (int i = 0; i < frames; i++) {
    auto t0 = Clock::now();
    @autoreleasepool {
      if (r.walkMode) {
        sa::PlayerInput in;
        in.forward = 1;
        in.sprint = true;
        in.jump = (i % 150) == 75;
        r.cam.yaw += 0.004f;  // slowly curve around the neighbourhood
        in.camYaw = r.cam.yaw;
        stepGame(r, in, 1 / 60.f);
        if (r.audioReady) {  // --audio: game-side sound update plus one frame of mixing (normally on the audio thread)
          auto ta = Clock::now();
          r.updateAudio(1 / 60.f);
          static std::vector<float> blk(sa::Mixer::kRate / 60 * 2);
          r.mixer.render(blk.data(), (int)blk.size() / 2);
          double ams = std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
          r.audioSumMs += ams, r.audioMaxMs = std::max(r.audioMaxMs, ams);
        }
      } else {
        float f[3];
        r.cam.forward(f);
        for (int k = 0; k < 3; k++) r.cam.pos[k] += f[k] * 80.f / 60.f;  // 80 m/s flight
        r.cam.yaw += 0.002f;
      }
      MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = color;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
      rp.depthAttachment.texture = depth;
      id<MTLCommandBuffer> cb = [r.queue commandBuffer];
      r.encode(cb, rp, (float)w / h, 0);
      [cb commit];
      double c = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      [cb waitUntilCompleted];
      cpu.push_back(c);
      gpu.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
      Spike sp{std::max(c, gpu.back()), i, r.lastPending, r.lastVisible, (int)(r.grassIndexCount / 90), {0}, {0}};
      for (int k = 0; k < 7; k++) sp.prof[k] = r.prof[k];
      for (int k = 0; k < 3; k++) sp.step[k] = r.stepProf[k];
      spikes.push_back(sp);
    }
    double spent = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (spent < period) std::this_thread::sleep_for(std::chrono::microseconds((long)((period - spent) * 1000)));
  }
  auto report = [](const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    int over = (int)std::count_if(v.begin(), v.end(), [](double x) { return x > 16.6; });
    std::printf("%s ms: avg %.2f  p95 %.2f  p99 %.2f  max %.2f  frames over 16.6 ms: %d/%zu\n", name, sum / v.size(),
                v[v.size() * 95 / 100], v[v.size() * 99 / 100], v.back(), over, v.size());
  };
  std::printf("bench (%s, %dx%d, %d frames):\n", r.walkMode ? "on foot" : "flying", w, h, frames);
  report("cpu", cpu);
  report("gpu", gpu);
  std::sort(spikes.begin(), spikes.end(), [](const Spike& a, const Spike& b) { return a.ms > b.ms; });
  for (int k = 0; k < 5 && k < (int)spikes.size(); k++)
    std::printf("  slowest #%d: frame %d  %.2f ms  (streaming %d, visible %d, ~%d tufts)  stages ms: step %.2f cull %.2f "
                "pump %.2f mips %.2f grass %.2f draw %.2f hud %.2f  [player %.2f cars %.2f peds %.2f]\n",
                k + 1, spikes[k].frame, spikes[k].ms, spikes[k].pending, spikes[k].visible, spikes[k].tufts,
                spikes[k].prof[0], spikes[k].prof[1], spikes[k].prof[2], spikes[k].prof[3], spikes[k].prof[4],
                spikes[k].prof[5], spikes[k].prof[6], spikes[k].step[0], spikes[k].step[1], spikes[k].step[2]);
  std::printf("grass+procobj update ms: avg %.3f, max grass %.2f procobj %.2f\n", r.scatterSumMs / std::max(1, frames), r.scatterMaxMs, r.procMaxMs);
  {
    const auto& ts = r.trafficSim.stats;
    std::printf("traffic update ms: avg %.3f, max %.3f (%zu cars at the end)\n", ts.costFrames ? ts.msSum / ts.costFrames : 0.0,
                ts.msMax, r.traffic.size());
  }
  if (r.audioReady)
    std::printf("audio update+mix ms: avg %.3f, max %.2f (%d CJ steps, %d ped steps)\n", r.audioSumMs / std::max(1, frames), r.audioMaxMs,
                r.astats.feet, r.astats.pedFeet);
  std::printf("end: player %.1f %.1f %.1f grounded=%d, %d models loaded\n", r.player.pos.x, r.player.pos.y,
              r.player.pos.z, r.player.grounded, r.loadedModels);
  if (!shot.empty()) {
    std::vector<uint8_t> px((size_t)w * h * 4);
    [color getBytes:px.data() bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    writePng(shot, px.data(), w, h);
  }
  r.stopWorkers();
  return 0;
}

int main(int argc, const char** argv) {
  auto procStart = Clock::now();
  @autoreleasepool {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    // Keep the process out of App Nap and timer coalescing so frames are paced evenly.
    static id activity = [[NSProcessInfo processInfo]
        beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                          reason:@"Real-time rendering"];
    (void)activity;
    std::string dataDir, snapshot;
    int snapW = 1600, snapH = 900, spot = 0, bench = 0;
    int mode = -1;  // -1 default, 0 fly, 1 walk
    float playerX = 0, playerY = 0, yawArg = 0;
    bool playerSet = false, yawSet = false, skipMenu = false;
    std::string menuArg;
    Renderer* r = new Renderer();
    bool camSet = false;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--data" && i + 1 < argc) dataDir = argv[++i];
      else if (a == "--snapshot" && i + 1 < argc) snapshot = argv[++i];
      else if (a == "--spot" && i + 1 < argc) spot = std::atoi(argv[++i]) - 1;
      else if (a == "--hour" && i + 1 < argc) r->clockHours = (float)std::atof(argv[++i]), r->clockRunning = false;
      else if (a == "--nohud") r->hudOn = false;
      else if (a == "--nograss") r->grassOn = false;
      else if (a == "--nopeds") r->pedsOn = false;
      else if (a == "--nocars") r->carsOn = false;
      else if (a == "--menu" && i + 1 < argc) menuArg = argv[++i];
      else if (a == "--nomenu") skipMenu = true;
      else if (a == "--input" && i + 2 < argc) gSnapFwd = (float)std::atof(argv[++i]), gSnapStrafe = (float)std::atof(argv[++i]);
      else if (a == "--steps" && i + 1 < argc) gSnapSteps = std::atoi(argv[++i]);
      else if (a == "--sprint") gSnapSprint = true;
      else if (a == "--crowd") gSnapCrowd = true;
      else if (a == "--pedlog") r->pedLog.on = true;
      else if (a == "--pedsold") r->pedNavOff = true;
      else if (a == "--pedcam" && i + 1 < argc) gPedCam = argv[++i];
      else if (a == "--savetest" && i + 1 < argc) gSaveTest = std::atoi(argv[++i]) - 1;
      else if (a == "--drivetest") gSnapDrive = true;
      else if (a == "--trafficlog") gTrafficLog = true, r->trafficSim.logOn = true;
      else if (a == "--traffictrace" && i + 1 < argc) r->trafficSim.trace = std::fopen(argv[++i], "w");
      else if (a == "--viewcam" && i + 5 < argc) {
        for (int k = 0; k < 5; k++) gViewCam[k] = (float)std::atof(argv[++i]);
        gViewCamSet = true;
      }
      else if (a == "--keyf" && i + 1 < argc) gSnapKeyF.push_back(std::atoi(argv[++i]));
      else if (a == "--audio" && i + 1 < argc) gAudioOut = argv[++i];
      else if (a == "--horn") gSnapHorn = true;
      else if (a == "--drivemodel" && i + 1 < argc) gSnapDriveModel = sa::lower(argv[++i]);
      else if (a == "--throttle" && i + 1 < argc) gSnapThrottle = (float)std::atof(argv[++i]);
      else if (a == "--steer" && i + 1 < argc) gSnapSteer = (float)std::atof(argv[++i]);
      else if (a == "--brakeat" && i + 1 < argc) gSnapBrakeAt = std::atoi(argv[++i]);
      else if (a == "--camorbit" && i + 1 < argc) gSnapCamOrbit = (float)std::atof(argv[++i]);
      else if (a == "--pitch" && i + 1 < argc) gSnapPitch = (float)std::atof(argv[++i]);
      else if (a == "--camtraffic") gSnapCamTraffic = true;
      else if (a == "--walkslow") gSnapWalk = true;
      else if (a == "--player" && i + 2 < argc) playerX = (float)std::atof(argv[++i]), playerY = (float)std::atof(argv[++i]), playerSet = true;
      else if (a == "--yaw" && i + 1 < argc) yawArg = (float)std::atof(argv[++i]), yawSet = true;
      else if (a == "--walk") mode = 1;
      else if (a == "--fly") mode = 0;
      else if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
      else if (a == "--cam" && i + 5 < argc) {
        for (int k = 0; k < 3; k++) r->cam.pos[k] = (float)std::atof(argv[++i]);
        r->cam.yaw = (float)std::atof(argv[++i]);
        r->cam.pitch = (float)std::atof(argv[++i]);
        camSet = true;
      } else if (a == "--size" && i + 2 < argc) {
        snapW = std::atoi(argv[++i]);
        snapH = std::atoi(argv[++i]);
      }
    }
    if (dataDir.empty()) dataDir = findDataDir(exeDir());
    if (dataDir.empty()) {
      std::fprintf(stderr, "Could not find the game folder. Pass --data \"/path/to/GTA San Andreas\".\n");
      return 1;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "No Metal device.\n");
      return 1;
    }
    std::string err;
    bool offscreen = !snapshot.empty() || bench > 0;
    // Start position from the command line; needs the loaded world (the app runs it after start-up).
    auto place = [=] {
      r->walkMode = mode == -1 ? !(offscreen && !bench) : mode == 1;
      if (r->walkMode) {
        r->cam.yaw = kSpots[spot].yaw;
        teleportAny(*r, spot);
        if (playerSet) placePlayer(*r, playerX, playerY);
        if (yawSet) r->cam.yaw = yawArg;
      } else if (!camSet) {
        teleport(r->cam, spot);
      }
    };
    if (offscreen) {  // test renders and benchmarks load synchronously
      r->bootBegin();
      if (!r->init(dev, MTLPixelFormatBGRA8Unorm, dataDir, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
      }
      place();
    }
    if (offscreen && !gAudioOut.empty()) r->initAudio(dataDir, false);
    if (bench) return runBench(*r, bench, snapW, snapH, snapshot);
    if (!menuArg.empty()) {
      static const std::pair<const char*, Renderer::Page> pages[] = {
          {"title", Renderer::Page::Title},     {"main", Renderer::Page::Main},       {"pause", Renderer::Page::Pause}, {"load", Renderer::Page::LoadGame}, {"save", Renderer::Page::SaveGame},
          {"start", Renderer::Page::StartGame}, {"options", Renderer::Page::Options}, {"display", Renderer::Page::Display},
          {"controls", Renderer::Page::Controls}, {"map", Renderer::Page::Map},       {"quit", Renderer::Page::ConfirmQuit},
          {"audio", Renderer::Page::Audio}};
      for (auto& pg : pages)
        if (menuArg == pg.first) r->openMenu(pg.second), r->pageTime = 1.5f;
    }
    if (!snapshot.empty() && menuArg == "loading") return runLoadingSnapshot(*r, snapshot, snapW, snapH);
    if (!snapshot.empty()) return runSnapshot(*r, snapshot, snapW, snapH);
    // Interactive: the window opens at once with the loading screen; a loader thread runs initAudio()
    // and Renderer::init(); the delegate finishes the start-up (workers, title screen) when it is done.
    gBoot.start = procStart;
    gBoot.dev = dev;
    gBoot.queue = [dev newCommandQueue];
    gBoot.active = true;
    gBoot.skipMenu = skipMenu;
    gBoot.place = place;
    gBoot.thread = std::thread([r, dev, dataDir] {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
      @autoreleasepool {
        // The loading screen itself first (its shader compile takes a few hundred ms, so it runs here
        // while AppKit opens the window), then audio so the loading tune plays while the world loads.
        std::mt19937 pick{std::random_device{}()};
        if (gLoadScreen.init(dev, MTLPixelFormatBGRA8Unorm))
          gLoadScreen.loadPicture(dataDir, "loadsc" + std::to_string(1 + (int)(pick() % 14)));
        gBoot.screenUp = true;
        r->bootBegin();
        r->initAudio(dataDir, true);
        r->bootMark(0);
        gBoot.audioUp = true;
        std::string e;
        gBoot.ok = r->init(dev, MTLPixelFormatBGRA8Unorm, dataDir, e);
        gBoot.err = e;
      }
      gBoot.done = true;
    });

    NSApplication* app = [NSApplication sharedApplication];
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    NSMenu* bar = [NSMenu new];
    NSMenuItem* appItem = [NSMenuItem new];
    [bar addItem:appItem];
    NSMenu* appMenu = [NSMenu new];
    [appMenu addItemWithTitle:@"Quit SA Native" action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    app.mainMenu = bar;
    SADelegate* d = [SADelegate new];
    d.renderer = r;
    app.delegate = d;
    [app run];
  }
  return 0;
}
