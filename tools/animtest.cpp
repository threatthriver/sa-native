// Checks skeleton parsing and which quaternion convention reproduces the model's bind pose.
#include <cmath>
#include <cstdio>

#include "../src/anim.hpp"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::string root = argv[1];
  sa::ImgSet img;
  img.add(sa::resolvePath(root, "models/gta3.img"));
  sa::IfpLibrary lib;
  if (!lib.load(sa::resolvePath(root, "anim/ped.ifp"))) {
    std::printf("ifp load failed\n");
    return 1;
  }
  std::printf("ifp: %zu animations\n", lib.count());
  sa::Span s;
  if (!img.find("fam1.dff", s)) return 1;
  sa::ModelData md;
  sa::SkinData sk;
  if (!sa::parseDff(s, md, false, &sk)) {
    std::printf("dff failed\n");
    return 1;
  }
  std::printf("model: %zu verts, %zu bones, skin valid=%d\n", md.verts.size(), sk.bones.size(), sk.valid());
  if (!sk.valid()) return 1;
  float wsum = 0;
  for (size_t i = 0; i < md.verts.size(); i++) wsum += sk.wgt[i * 4] + sk.wgt[i * 4 + 1] + sk.wgt[i * 4 + 2] + sk.wgt[i * 4 + 3];
  std::printf("avg weight sum %.3f\n", wsum / md.verts.size());
  for (size_t i = 0; i < sk.bones.size(); i++)
    std::printf("  bone %zu id %d parent %d t=(%.2f %.2f %.2f)\n", i, sk.bones[i].nodeId, sk.bones[i].parent,
                sk.bones[i].local[12], sk.bones[i].local[13], sk.bones[i].local[14]);

  {
    sa::Animator bindOnly;
    bindOnly.init(sk);
    std::vector<float> m;
    bindOnly.skinMatrices(m);
    double worst = 0;
    int worstBone = 0;
    for (size_t b = 0; b < sk.bones.size(); b++) {
      double dev = 0;
      for (int k = 0; k < 16; k++) dev = std::fmax(dev, std::fabs(m[b * 16 + k] - ((k % 5 == 0) ? 1.0 : 0.0)));
      if (dev > worst) worst = dev, worstBone = (int)b;
    }
    std::printf("bind pose skin matrices: worst deviation from identity %.4f (bone %d)\n", worst, worstBone);
    const float* a = &m[worstBone * 16];
    const float* iv = sk.bones[worstBone].invBind;
    std::printf("  skin: ");
    for (int k = 0; k < 16; k++) std::printf("%.2f ", a[k]);
    std::printf("\n  invBind: ");
    for (int k = 0; k < 16; k++) std::printf("%.2f ", iv[k]);
    std::printf("\n  base: ");
    for (int k = 0; k < 16; k++) std::printf("%.2f ", sk.base[k]);
    std::printf("\n");
    sa::ModelData tmp = md;
    float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
    for (auto& v : md.verts) {
      float p[3] = {v.px, v.py, v.pz};
      for (int k = 0; k < 3; k++) mn[k] = std::fmin(mn[k], p[k]), mx[k] = std::fmax(mx[k], p[k]);
    }
    std::printf("raw bind verts bounds x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f\n", mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]);
  }
  const sa::IfpAnim* idle = lib.find("idle_stance");
  for (int conj = 0; conj < 2; conj++) {
    sa::Animator an;
    an.conjugate = conj;
    an.init(sk);
    an.play(idle, 0.001f, true);
    an.advance(0.01f);
    std::vector<float> locals, mats;
    an.currentLocals(locals);
    // Compare each bone's animated rotation to the bind rotation (frame 0 of idle should be close to bind).
    double err = 0;
    int n = 0;
    for (size_t b = 1; b < sk.bones.size(); b++) {
      for (int k = 0; k < 9; k++) {
        int c = k / 3, r = k % 3;
        double d = locals[b * 16 + c * 4 + r] - sk.bones[b].local[c * 4 + r];
        err += d * d;
      }
      n++;
    }
    an.skinMatrices(mats);
    std::vector<sa::Vertex> out;
    sa::skinVertices(md, sk, mats, out);
    float mn[3] = {1e9f, 1e9f, 1e9f}, mx[3] = {-1e9f, -1e9f, -1e9f};
    for (auto& v : out) {
      float p[3] = {v.px, v.py, v.pz};
      for (int k = 0; k < 3; k++) mn[k] = std::fmin(mn[k], p[k]), mx[k] = std::fmax(mx[k], p[k]);
    }
    std::printf("conjugate=%d: mean sq rotation error vs bind %.4f | skinned bounds x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f\n",
                conj, err / n, mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]);
  }
  return 0;
}
