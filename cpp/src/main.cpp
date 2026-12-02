// Basira AI -- C++ inference port of the educational baseline classifier.
//
// This is NOT a from-scratch re-implementation of training: the Random
// Forest is trained in Python (src/models/train.py) on the real dataset,
// exported by src/models/export_cpp_model.py, and this program only
// re-implements PREDICTION: image preprocessing, the 12 hand-engineered
// features, and walking the exported decision trees. See cpp/README.md
// for the full rationale and known precision caveats.
//
// Modes:
//   predict <image_path> [model_json]
//       Run the full pipeline on one image, print the predicted class and
//       per-class probabilities.
//   verify-rf <parity_json>
//       Feed the Python-computed feature vectors in parity_check_cases.json
//       through this program's Random Forest code and compare predictions
//       and probabilities against the Python model's own outputs.
//   verify-features <val_features_csv> <model_json> [N]
//       Re-run this program's preprocessing + feature extraction on the
//       first N real images listed in val_features.csv and compare every
//       extracted feature against the value Python computed for that same
//       image, reporting the maximum absolute difference per feature.
//   benchmark <val_features_csv> [N]
//       Time this program's preprocessing + feature extraction on N real
//       images, for an honest Python-vs-C++ speed comparison.
#define STB_IMAGE_IMPLEMENTATION
#include "preprocessing.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "feature_extraction.hpp"
#include "json_lite.hpp"
#include "random_forest.hpp"

using namespace basira;

namespace {

std::vector<std::string> splitCsvLine(const std::string& line) {
  std::vector<std::string> fields;
  std::string cur;
  for (char c : line) {
    if (c == ',') {
      fields.push_back(cur);
      cur.clear();
    } else if (c != '\r') {
      cur += c;
    }
  }
  fields.push_back(cur);
  return fields;
}

void printProba(const RandomForestModel& model, const std::vector<double>& proba) {
  for (size_t i = 0; i < model.classes.size(); ++i) {
    std::cout << "  " << model.classes[i] << ": " << std::fixed << std::setprecision(4) << proba[i]
              << "\n";
  }
}

int runPredict(const std::string& imagePath, const std::string& modelPath) {
  std::cout << "Loading model from " << modelPath << " ...\n";
  RandomForestModel model = loadModel(modelPath);

  GrayImage image = loadAndPreprocess(imagePath);
  auto feats = extractFeatures(image);

  std::vector<double> x(feats.begin(), feats.end());
  auto xScaled = model.scale(x);
  auto proba = model.predictProba(xScaled);
  std::string label = model.predictLabel(proba);

  std::cout << "\nFeatures:\n";
  for (size_t i = 0; i < kFeatureNames.size(); ++i) {
    std::cout << "  " << kFeatureNames[i] << " = " << x[i] << "\n";
  }
  std::cout << "\nPredicted label: " << label << "\n";
  std::cout << "Class probabilities:\n";
  printProba(model, proba);
  std::cout << "\nReminder: educational baseline demo -- classifies a CURRENTLY VISIBLE\n"
               "tumor type, NOT future tumor risk. Not a medical device.\n";
  return 0;
}

int runVerifyRf(const std::string& parityPath, const std::string& modelPath) {
  RandomForestModel model = loadModel(modelPath);
  jsonlite::Value cases = jsonlite::parse(readFile(parityPath));

  int total = 0, labelMatches = 0;
  double maxProbDiff = 0.0;
  for (const auto& caseVal : cases.asArray()) {
    std::vector<double> x(model.featureNames.size());
    for (size_t i = 0; i < model.featureNames.size(); ++i) {
      x[i] = caseVal["features"][model.featureNames[i]].asDouble();
    }
    auto xScaled = model.scale(x);
    auto proba = model.predictProba(xScaled);
    std::string label = model.predictLabel(proba);

    std::string pyLabel = caseVal["python_predicted_label"].asString();
    total++;
    if (label == pyLabel) labelMatches++;

    for (size_t c = 0; c < model.classes.size(); ++c) {
      double pyProb = caseVal["python_class_probabilities"][model.classes[c]].asDouble();
      maxProbDiff = std::max(maxProbDiff, std::abs(proba[c] - pyProb));
    }
  }

  std::cout << "RF parity check: " << labelMatches << "/" << total << " predicted labels match Python.\n";
  std::cout << "Max |probability difference| across all cases/classes: " << std::scientific
            << maxProbDiff << "\n";
  return (labelMatches == total) ? 0 : 1;
}

int runVerifyFeatures(const std::string& csvPath, int limit) {
  std::ifstream f(csvPath);
  if (!f) throw std::runtime_error("Cannot open " + csvPath);
  std::string headerLine;
  std::getline(f, headerLine);
  auto headers = splitCsvLine(headerLine);

  std::vector<double> maxDiff(kFeatureNames.size(), 0.0);
  int count = 0;
  std::string line;
  while (count < limit && std::getline(f, line)) {
    auto fields = splitCsvLine(line);
    std::string path, label;
    std::vector<double> pyFeats(kFeatureNames.size());
    for (size_t h = 0; h < headers.size(); ++h) {
      if (headers[h] == "path") path = fields[h];
      else if (headers[h] == "label") label = fields[h];
      else {
        for (size_t fi = 0; fi < kFeatureNames.size(); ++fi) {
          if (headers[h] == kFeatureNames[fi]) pyFeats[fi] = std::stod(fields[h]);
        }
      }
    }
    if (path.empty()) continue;

    GrayImage image = loadAndPreprocess(path);
    auto cppFeats = extractFeatures(image);
    for (size_t fi = 0; fi < kFeatureNames.size(); ++fi) {
      maxDiff[fi] = std::max(maxDiff[fi], std::abs(cppFeats[fi] - pyFeats[fi]));
    }
    count++;
  }

  std::cout << "Compared " << count << " real validation images (C++ pipeline vs Python pipeline).\n";
  std::cout << "Max absolute difference per feature:\n";
  for (size_t fi = 0; fi < kFeatureNames.size(); ++fi) {
    std::cout << "  " << kFeatureNames[fi] << ": " << std::scientific << maxDiff[fi] << "\n";
  }
  std::cout << "\nNote: small nonzero differences are expected -- stb_image's JPEG decoder\n"
               "and this program's bilinear resize are not bit-identical to Pillow's, which\n"
               "the Python pipeline uses (see cpp/README.md). What matters for the demo is\n"
               "whether predictions still agree -- checked separately via verify-rf and by\n"
               "running predict on the same images through both pipelines.\n";
  return 0;
}

int runBenchmark(const std::string& csvPath, int limit) {
  std::ifstream f(csvPath);
  if (!f) throw std::runtime_error("Cannot open " + csvPath);
  std::string headerLine;
  std::getline(f, headerLine);
  auto headers = splitCsvLine(headerLine);
  int pathCol = -1;
  for (size_t h = 0; h < headers.size(); ++h) if (headers[h] == "path") pathCol = static_cast<int>(h);

  std::vector<std::string> paths;
  std::string line;
  while (static_cast<int>(paths.size()) < limit && std::getline(f, line)) {
    auto fields = splitCsvLine(line);
    paths.push_back(fields[pathCol]);
  }

  double sink = 0.0;
  auto start = std::chrono::high_resolution_clock::now();
  for (const auto& p : paths) {
    GrayImage image = loadAndPreprocess(p);
    auto feats = extractFeatures(image);
    sink += feats[0];
  }
  auto end = std::chrono::high_resolution_clock::now();
  if (sink == -1.0) std::cerr << "unreachable\n";  // keeps the loop from being optimized away
  double seconds = std::chrono::duration<double>(end - start).count();

  std::cout << "Preprocessed + extracted features for " << paths.size() << " images in "
            << std::fixed << std::setprecision(3) << seconds << "s ("
            << (seconds / paths.size() * 1000.0) << " ms/image).\n";
  return 0;
}

int runPredictBatch(const std::string& csvPath, const std::string& modelPath, const std::string& outPath) {
  RandomForestModel model = loadModel(modelPath);

  std::ifstream f(csvPath);
  if (!f) throw std::runtime_error("Cannot open " + csvPath);
  std::string headerLine;
  std::getline(f, headerLine);
  auto headers = splitCsvLine(headerLine);
  int pathCol = -1, labelCol = -1;
  for (size_t h = 0; h < headers.size(); ++h) {
    if (headers[h] == "path") pathCol = static_cast<int>(h);
    if (headers[h] == "label") labelCol = static_cast<int>(h);
  }

  std::ofstream out(outPath);
  out << "path,true_label,cpp_pred\n";
  std::string line;
  int n = 0;
  while (std::getline(f, line)) {
    auto fields = splitCsvLine(line);
    std::string path = fields[pathCol];
    std::string trueLabel = (labelCol >= 0) ? fields[labelCol] : "";

    GrayImage image = loadAndPreprocess(path);
    auto feats = extractFeatures(image);
    std::vector<double> x(feats.begin(), feats.end());
    auto proba = model.predictProba(model.scale(x));
    std::string pred = model.predictLabel(proba);

    out << path << "," << trueLabel << "," << pred << "\n";
    n++;
  }
  std::cout << "Predicted " << n << " images -> " << outPath << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage:\n"
                   "  basira predict <image_path> [model_json]\n"
                   "  basira verify-rf <parity_json> [model_json]\n"
                   "  basira verify-features <val_features_csv> [N]\n"
                   "  basira benchmark <val_features_csv> [N]\n";
      return 1;
    }
    std::string mode = argv[1];
    std::string defaultModel = "model/random_forest_model.json";

    if (mode == "predict") {
      if (argc < 3) { std::cerr << "predict needs an image path\n"; return 1; }
      std::string modelPath = (argc >= 4) ? argv[3] : defaultModel;
      return runPredict(argv[2], modelPath);
    }
    if (mode == "verify-rf") {
      if (argc < 3) { std::cerr << "verify-rf needs a parity_check_cases.json path\n"; return 1; }
      std::string modelPath = (argc >= 4) ? argv[3] : defaultModel;
      return runVerifyRf(argv[2], modelPath);
    }
    if (mode == "verify-features") {
      if (argc < 3) { std::cerr << "verify-features needs a val_features.csv path\n"; return 1; }
      int limit = (argc >= 4) ? std::stoi(argv[3]) : 25;
      return runVerifyFeatures(argv[2], limit);
    }
    if (mode == "dump") {
      GrayImage image = loadAndPreprocess(argv[2]);
      std::ofstream out(argv[3], std::ios::binary);
      out.write(reinterpret_cast<const char*>(image.pixels.data()), image.pixels.size() * sizeof(float));
      std::cerr << "wrote " << image.pixels.size() << " floats, min/max: ";
      float lo = *std::min_element(image.pixels.begin(), image.pixels.end());
      float hi = *std::max_element(image.pixels.begin(), image.pixels.end());
      std::cerr << lo << " " << hi << "\n";
      return 0;
    }
    if (mode == "benchmark") {
      if (argc < 3) { std::cerr << "benchmark needs a val_features.csv path\n"; return 1; }
      int limit = (argc >= 4) ? std::stoi(argv[3]) : 200;
      return runBenchmark(argv[2], limit);
    }
    if (mode == "predict-batch") {
      if (argc < 5) { std::cerr << "predict-batch needs <csv> <model_json> <out_csv>\n"; return 1; }
      return runPredictBatch(argv[2], argv[3], argv[4]);
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
