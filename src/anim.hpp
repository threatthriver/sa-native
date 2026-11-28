// Skeletal animation: IFP (ANP3) loader, pose sampling and blending, CPU skinning.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "formats.hpp"

namespace sa {

struct IfpTrack {
  int boneId = 0;
  bool hasT = false;
  std::vector<float> time;  // seconds
  std::vector<float> q;     // 4 per key: x y z w
  std::vector<float> t;     // 3 per key (only when hasT)
};

struct IfpAnim {
  std::string name;
  float duration = 0;
  std::vector<IfpTrack> tracks;
};

class IfpLibrary {
 public:
  bool load(const std::string& path);
  const IfpAnim* find(const std::string& name) const;  // case-insensitive
  size_t count() const { return anims_.size(); }
 private:
  std::unordered_map<std::string, IfpAnim> anims_;
};

// Ground speed (m/s) implied by an anim's own root-bone displacement over its cycle, or 0
// if it has no root translation track (e.g. idle). Namespace-scope since it takes no
// library state.
float naturalSpeed(const IfpAnim* a);

struct BonePose {
  float q[4] = {0, 0, 0, 1};
  float t[3] = {0, 0, 0};
};

class Animator {
 public:
  bool conjugate = false;  // verified against the bind pose: IFP quaternions use the same convention as frames
  void init(const SkinData& skin);
  // Starts an animation with a cross-fade from the current pose. No-op if it is already playing.
  void play(const IfpAnim* a, float fadeSeconds, bool loop);
  void setSpeed(float s) { speed_ = s; }
  void advance(float dt);
  bool finished() const { return finished_; }
  const IfpAnim* current() const { return cur_; }
  float time() const { return time_; }
  // Writes numBones * 16 floats: final skinning matrices (column-major).
  void skinMatrices(std::vector<float>& out);
  // Local transform of each bone for the current pose (used by tests).
  void currentLocals(std::vector<float>& out);

 private:
  const SkinData* skin_ = nullptr;
  std::vector<BonePose> bind_, prev_, tmpA_;
  const IfpAnim* cur_ = nullptr;
  float time_ = 0, speed_ = 1, fade_ = 0.2f, fadeT_ = 1;
  bool loop_ = true, finished_ = false;
  std::unordered_map<const IfpAnim*, std::vector<int>> trackBone_;
  const std::vector<int>& mapping(const IfpAnim* a);
  void sample(const IfpAnim* a, float t, std::vector<BonePose>& out);
  void blended(std::vector<BonePose>& out);
  void toLocals(const std::vector<BonePose>& p, std::vector<float>& locals) const;
};

// out gets one vertex per input vertex; positions and normals are skinned, other fields copied.
void skinVertices(const ModelData& md, const SkinData& sk, const std::vector<float>& mats,
                  std::vector<Vertex>& out);

}  // namespace sa
