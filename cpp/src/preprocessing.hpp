// Re-implementation of src/data/preprocessing.py for the C++ inference port.
//
// This decodes images with stb_image (a different JPEG/PNG decoder than
// Pillow, which the Python pipeline uses) and resizes with a standard
// bilinear filter, so pixel values will NOT be bit-identical to the Python
// path -- see cpp/README.md for why an exact byte-for-byte port is not a
// meaningful goal here, and how parity is actually checked (predicted
// label + probability agreement on real validation images, not raw pixels).
#pragma once
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

// main.cpp defines STB_IMAGE_IMPLEMENTATION before this include, exactly
// once, so stb_image's implementation is compiled into this single-TU build.
#include "../third_party/stb_image.h"

namespace basira {

constexpr int kImageSize = 128;

struct GrayImage {
  std::vector<float> pixels;  // row-major, size*size, values in [0, 1]
  int size = kImageSize;

  float at(int y, int x) const { return pixels[y * size + x]; }
};

// Mirrors PIL's "L" (luma) conversion weights: ITU-R 601-2.
inline float rgbToGray(unsigned char r, unsigned char g, unsigned char b) {
  return 0.299f * r + 0.587f * g + 0.114f * b;
}

inline std::vector<std::vector<float>> loadGrayscale(const std::string& path, int& outW, int& outH) {
  int channels_in_file;
  unsigned char* data = stbi_load(path.c_str(), &outW, &outH, &channels_in_file, 3);
  if (!data) {
    throw std::runtime_error("Failed to load image: " + path + " (" + stbi_failure_reason() + ")");
  }
  std::vector<std::vector<float>> gray(outH, std::vector<float>(outW));
  for (int y = 0; y < outH; ++y) {
    for (int x = 0; x < outW; ++x) {
      int idx = (y * outW + x) * 3;
      gray[y][x] = rgbToGray(data[idx], data[idx + 1], data[idx + 2]);
    }
  }
  stbi_image_free(data);
  return gray;
}

// Separable triangle-filter resize matching Pillow's BILINEAR resampling
// algorithm (PIL/src/libImaging/Resample.c): unlike a naive point-sampled
// bilinear resize, PIL widens the filter support by the downscale factor
// when shrinking an image, so every output pixel is a properly weighted
// average of ALL the source pixels in its footprint rather than just its
// two nearest neighbours. For the 512x512 -> 128x128 (4x) downscale this
// dataset's images need, that widened support is NOT optional -- a naive
// point-sampled bilinear resize was verified (during development of this
// port) to diverge from Pillow by up to ~0.24 in normalized intensity on
// real dataset images, enough to flip predictions. This implementation
// matches Pillow's algorithm and was verified to bring that divergence
// down to float32-rounding-sized noise (see cpp/README.md).
inline float triangleFilter(float x) {
  if (x < 0.0f) x = -x;
  return (x < 1.0f) ? (1.0f - x) : 0.0f;
}

struct ResampleWeights {
  std::vector<int> xmin;
  std::vector<std::vector<float>> weights;  // weights[i] sums to 1
};

inline ResampleWeights precomputeWeights(int srcSize, int dstSize) {
  ResampleWeights result;
  result.xmin.resize(dstSize);
  result.weights.resize(dstSize);

  float scale = static_cast<float>(srcSize) / dstSize;
  float filterscale = std::max(scale, 1.0f);
  float support = filterscale;  // bilinear filter support == 1.0

  for (int i = 0; i < dstSize; ++i) {
    float center = (i + 0.5f) * scale;
    int xmin = static_cast<int>(center - support + 0.5f);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5f);
    if (xmax > srcSize) xmax = srcSize;

    std::vector<float> w;
    float wsum = 0.0f;
    for (int x = xmin; x < xmax; ++x) {
      float weight = triangleFilter((x - center + 0.5f) / filterscale);
      w.push_back(weight);
      wsum += weight;
    }
    if (wsum > 0.0f) {
      for (float& v : w) v /= wsum;
    }
    result.xmin[i] = xmin;
    result.weights[i] = std::move(w);
  }
  return result;
}

inline std::vector<std::vector<float>> resizeBilinear(
    const std::vector<std::vector<float>>& src, int srcW, int srcH, int dstSize) {
  // Horizontal pass: srcH x srcW -> srcH x dstSize.
  ResampleWeights wx = precomputeWeights(srcW, dstSize);
  std::vector<std::vector<float>> horiz(srcH, std::vector<float>(dstSize));
  for (int y = 0; y < srcH; ++y) {
    for (int dx = 0; dx < dstSize; ++dx) {
      float acc = 0.0f;
      const auto& w = wx.weights[dx];
      int xmin = wx.xmin[dx];
      for (size_t k = 0; k < w.size(); ++k) acc += src[y][xmin + k] * w[k];
      horiz[y][dx] = acc;
    }
  }

  // Vertical pass: srcH x dstSize -> dstSize x dstSize.
  ResampleWeights wy = precomputeWeights(srcH, dstSize);
  std::vector<std::vector<float>> dst(dstSize, std::vector<float>(dstSize));
  for (int dy = 0; dy < dstSize; ++dy) {
    const auto& w = wy.weights[dy];
    int ymin = wy.xmin[dy];
    for (int dx = 0; dx < dstSize; ++dx) {
      float acc = 0.0f;
      for (size_t k = 0; k < w.size(); ++k) acc += horiz[ymin + k][dx] * w[k];
      dst[dy][dx] = acc;
    }
  }
  return dst;
}

// Resize to kImageSize x kImageSize and min-max normalize to [0, 1],
// matching src/data/preprocessing.py's preprocess_image().
inline GrayImage loadAndPreprocess(const std::string& path) {
  int w, h;
  auto gray = loadGrayscale(path, w, h);
  auto resized = resizeBilinear(gray, w, h, kImageSize);

  GrayImage out;
  out.size = kImageSize;
  out.pixels.resize(kImageSize * kImageSize);

  float minVal = resized[0][0], maxVal = resized[0][0];
  for (int y = 0; y < kImageSize; ++y)
    for (int x = 0; x < kImageSize; ++x) {
      float v = resized[y][x];
      minVal = std::min(minVal, v);
      maxVal = std::max(maxVal, v);
    }

  for (int y = 0; y < kImageSize; ++y) {
    for (int x = 0; x < kImageSize; ++x) {
      float v = resized[y][x];
      float norm = (maxVal > minVal) ? (v - minVal) / (maxVal - minVal) : 0.0f;
      out.pixels[y * kImageSize + x] = norm;
    }
  }
  return out;
}

}  // namespace basira
