// Re-implementation of src/data/feature_extraction.py for the C++ inference
// port. Produces the same 12 named features, in the same order, from a
// preprocessed (resized + [0,1]-normalized) grayscale image.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

#include "preprocessing.hpp"

namespace basira {

inline const std::array<std::string, 12> kFeatureNames = {
    "intensity_mean", "intensity_std", "intensity_p10", "intensity_p50", "intensity_p90",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "foreground_area_fraction", "centroid_offset_x", "centroid_offset_y",
};

// numpy.percentile default (linear interpolation) on a flat, unsorted vector.
inline double percentileLinear(std::vector<float> values, double p) {
  std::sort(values.begin(), values.end());
  double rank = p / 100.0 * (values.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(rank));
  size_t hi = static_cast<size_t>(std::ceil(rank));
  if (lo == hi) return values[lo];
  double frac = rank - lo;
  return values[lo] * (1.0 - frac) + values[hi] * frac;
}

struct GlcmProps {
  double contrast, homogeneity, energy, correlation;
};

// graycomatrix(distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
// followed by graycoprops for contrast/homogeneity/energy/correlation,
// matching skimage.feature.graycomatrix / graycoprops.
inline GlcmProps computeGlcm(const std::vector<uint8_t>& grayU8, int size) {
  static constexpr int kLevels = 256;
  std::vector<double> P(static_cast<size_t>(kLevels) * kLevels, 0.0);

  // angle 0, distance 1 -> offset (dx=1, dy=0); only pairs within bounds.
  for (int y = 0; y < size; ++y) {
    for (int x = 0; x < size - 1; ++x) {
      int i = grayU8[y * size + x];
      int j = grayU8[y * size + x + 1];
      P[static_cast<size_t>(i) * kLevels + j] += 1.0;
    }
  }
  // symmetric=True: P += P.T
  for (int i = 0; i < kLevels; ++i) {
    for (int j = i + 1; j < kLevels; ++j) {
      double sum = P[static_cast<size_t>(i) * kLevels + j] + P[static_cast<size_t>(j) * kLevels + i];
      P[static_cast<size_t>(i) * kLevels + j] = sum;
      P[static_cast<size_t>(j) * kLevels + i] = sum;
    }
    P[static_cast<size_t>(i) * kLevels + i] *= 2.0;
  }
  // normed=True
  double total = std::accumulate(P.begin(), P.end(), 0.0);
  if (total > 0) {
    for (auto& v : P) v /= total;
  }

  GlcmProps props{0, 0, 0, 0};
  double muI = 0, muJ = 0;
  for (int i = 0; i < kLevels; ++i) {
    for (int j = 0; j < kLevels; ++j) {
      double p = P[static_cast<size_t>(i) * kLevels + j];
      double diff = i - j;
      props.contrast += p * diff * diff;
      props.homogeneity += p / (1.0 + diff * diff);
      props.energy += p * p;
      muI += i * p;
      muJ += j * p;
    }
  }
  props.energy = std::sqrt(props.energy);

  double varI = 0, varJ = 0, cov = 0;
  for (int i = 0; i < kLevels; ++i) {
    for (int j = 0; j < kLevels; ++j) {
      double p = P[static_cast<size_t>(i) * kLevels + j];
      double di = i - muI, dj = j - muJ;
      varI += p * di * di;
      varJ += p * dj * dj;
      cov += p * di * dj;
    }
  }
  double stdI = std::sqrt(varI), stdJ = std::sqrt(varJ);
  if (stdI < 1e-15 || stdJ < 1e-15) {
    props.correlation = 1.0;
  } else {
    props.correlation = cov / (stdI * stdJ);
  }
  return props;
}

// threshold_otsu on the float [0,1] image, replicating skimage's histogram
// (256 bins over [min, max]) + between-class-variance maximization.
inline double thresholdOtsu(const std::vector<float>& flat, bool& ok) {
  float lo = *std::min_element(flat.begin(), flat.end());
  float hi = *std::max_element(flat.begin(), flat.end());
  if (hi <= lo) {
    ok = false;
    return 0.0;
  }
  ok = true;
  constexpr int nbins = 256;
  std::vector<double> counts(nbins, 0.0);
  std::vector<double> binCenters(nbins);
  double binWidth = (hi - lo) / nbins;
  for (int i = 0; i < nbins; ++i) {
    binCenters[i] = lo + binWidth * (i + 0.5);
  }
  for (float v : flat) {
    int idx = static_cast<int>((v - lo) / (hi - lo) * nbins);
    if (idx >= nbins) idx = nbins - 1;
    if (idx < 0) idx = 0;
    counts[idx] += 1.0;
  }

  std::vector<double> weight1(nbins), weight2(nbins);
  double running = 0.0;
  for (int i = 0; i < nbins; ++i) { running += counts[i]; weight1[i] = running; }
  running = 0.0;
  for (int i = nbins - 1; i >= 0; --i) { running += counts[i]; weight2[i] = running; }

  std::vector<double> cum_pc(nbins);  // cumsum(counts * bin_centers)
  running = 0.0;
  for (int i = 0; i < nbins; ++i) { running += counts[i] * binCenters[i]; cum_pc[i] = running; }
  std::vector<double> mean1(nbins);
  for (int i = 0; i < nbins; ++i) mean1[i] = (weight1[i] > 0) ? cum_pc[i] / weight1[i] : 0.0;

  std::vector<double> cum_pc_rev(nbins);  // cumsum from the right of counts*bin_centers
  running = 0.0;
  for (int i = nbins - 1; i >= 0; --i) { running += counts[i] * binCenters[i]; cum_pc_rev[i] = running; }
  std::vector<double> mean2(nbins);
  for (int i = 0; i < nbins; ++i) mean2[i] = (weight2[i] > 0) ? cum_pc_rev[i] / weight2[i] : 0.0;

  double bestVariance = -1.0;
  int bestIdx = 0;
  for (int i = 0; i < nbins - 1; ++i) {
    double diff = mean1[i] - mean2[i + 1];
    double variance = weight1[i] * weight2[i + 1] * diff * diff;
    if (variance > bestVariance) {
      bestVariance = variance;
      bestIdx = i;
    }
  }
  return binCenters[bestIdx];
}

inline std::array<double, 12> extractFeatures(const GrayImage& image) {
  const int size = image.size;
  const std::vector<float>& flat = image.pixels;

  double mean = std::accumulate(flat.begin(), flat.end(), 0.0) / flat.size();
  double variance = 0.0;
  for (float v : flat) variance += (v - mean) * (v - mean);
  variance /= flat.size();
  double stddev = std::sqrt(variance);

  double p10 = percentileLinear(flat, 10);
  double p50 = percentileLinear(flat, 50);
  double p90 = percentileLinear(flat, 90);

  std::vector<uint8_t> grayU8(flat.size());
  for (size_t i = 0; i < flat.size(); ++i) {
    int v = static_cast<int>(flat[i] * 255.0f);  // truncation, matching numpy astype(uint8)
    grayU8[i] = static_cast<uint8_t>(std::clamp(v, 0, 255));
  }
  GlcmProps glcm = computeGlcm(grayU8, size);

  bool otsuOk = false;
  double thresh = thresholdOtsu(flat, otsuOk);
  std::vector<uint8_t> mask(flat.size());
  if (!otsuOk) thresh = mean;
  for (size_t i = 0; i < flat.size(); ++i) mask[i] = flat[i] > thresh ? 1 : 0;

  double areaFraction = std::accumulate(mask.begin(), mask.end(), 0.0) / mask.size();

  double centroidY = size / 2.0, centroidX = size / 2.0;
  bool any = std::any_of(mask.begin(), mask.end(), [](uint8_t m) { return m != 0; });
  if (any) {
    double sumY = 0, sumX = 0, n = 0;
    for (int y = 0; y < size; ++y) {
      for (int x = 0; x < size; ++x) {
        if (mask[y * size + x]) { sumY += y; sumX += x; n += 1; }
      }
    }
    centroidY = sumY / n;
    centroidX = sumX / n;
  }
  double centroidOffsetX = (centroidX - size / 2.0) / size;
  double centroidOffsetY = (centroidY - size / 2.0) / size;

  return {mean, stddev, p10, p50, p90, glcm.contrast, glcm.homogeneity, glcm.energy,
          glcm.correlation, areaFraction, centroidOffsetX, centroidOffsetY};
}

}  // namespace basira
