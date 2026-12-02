// Loads the JSON export of a trained sklearn RandomForestClassifier
// (src/models/export_cpp_model.py) and re-implements prediction: walk each
// tree to a leaf, read its per-class sample-count vector, normalize to a
// probability distribution, then average over all trees -- this is exactly
// what sklearn's RandomForestClassifier.predict_proba does internally.
// Training happens only in Python; this is inference-only, by design (see
// cpp/README.md).
#pragma once
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_lite.hpp"

namespace basira {

struct Tree {
  std::vector<int> feature;
  std::vector<double> threshold;
  std::vector<int> childLeft;
  std::vector<int> childRight;
  std::vector<std::vector<double>> value;  // [node][class] = sample count

  std::vector<double> predictProba(const std::vector<double>& x, size_t numClasses) const {
    int node = 0;
    while (childLeft[node] != -1) {  // -1 marks a leaf (sklearn's TREE_LEAF)
      node = (x[feature[node]] <= threshold[node]) ? childLeft[node] : childRight[node];
    }
    const std::vector<double>& counts = value[node];
    double total = 0.0;
    for (double c : counts) total += c;
    std::vector<double> proba(numClasses, 0.0);
    if (total > 0) {
      for (size_t c = 0; c < numClasses; ++c) proba[c] = counts[c] / total;
    }
    return proba;
  }
};

struct RandomForestModel {
  std::vector<std::string> featureNames;
  std::vector<std::string> classes;
  std::vector<double> scalerMean;
  std::vector<double> scalerScale;
  std::vector<Tree> trees;

  std::vector<double> scale(const std::vector<double>& x) const {
    std::vector<double> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = (x[i] - scalerMean[i]) / scalerScale[i];
    return out;
  }

  // Returns class probabilities, averaged over all trees.
  std::vector<double> predictProba(const std::vector<double>& xScaled) const {
    std::vector<double> avg(classes.size(), 0.0);
    for (const Tree& tree : trees) {
      std::vector<double> p = tree.predictProba(xScaled, classes.size());
      for (size_t c = 0; c < classes.size(); ++c) avg[c] += p[c];
    }
    for (double& v : avg) v /= trees.size();
    return avg;
  }

  std::string predictLabel(const std::vector<double>& proba) const {
    size_t best = 0;
    for (size_t c = 1; c < proba.size(); ++c) {
      if (proba[c] > proba[best]) best = c;
    }
    return classes[best];
  }
};

inline std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

inline RandomForestModel loadModel(const std::string& path) {
  jsonlite::Value root = jsonlite::parse(readFile(path));

  RandomForestModel model;
  for (const auto& v : root["feature_names"].asArray()) model.featureNames.push_back(v.asString());
  for (const auto& v : root["classes"].asArray()) model.classes.push_back(v.asString());
  for (const auto& v : root["scaler_mean"].asArray()) model.scalerMean.push_back(v.asDouble());
  for (const auto& v : root["scaler_scale"].asArray()) model.scalerScale.push_back(v.asDouble());

  for (const auto& treeVal : root["trees"].asArray()) {
    Tree tree;
    for (const auto& v : treeVal["feature"].asArray()) tree.feature.push_back(v.asInt());
    for (const auto& v : treeVal["threshold"].asArray()) tree.threshold.push_back(v.asDouble());
    for (const auto& v : treeVal["children_left"].asArray()) tree.childLeft.push_back(v.asInt());
    for (const auto& v : treeVal["children_right"].asArray()) tree.childRight.push_back(v.asInt());
    for (const auto& rowVal : treeVal["value"].asArray()) {
      std::vector<double> row;
      for (const auto& v : rowVal.asArray()) row.push_back(v.asDouble());
      tree.value.push_back(std::move(row));
    }
    model.trees.push_back(std::move(tree));
  }
  return model;
}

}  // namespace basira
