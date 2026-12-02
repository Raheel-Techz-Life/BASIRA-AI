// Minimal recursive-descent JSON reader, scoped only to what this project's
// exported model/parity files actually contain: objects, arrays, numbers,
// strings, and booleans (no unicode escapes, no comments). Written by hand
// instead of pulling in a third-party JSON library, since the schema this
// program needs to read is small and fixed (see export_cpp_model.py).
#pragma once
#include <cctype>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace jsonlite {

class Value {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool bool_value = false;
  double num_value = 0.0;
  std::string str_value;
  std::vector<Value> array_value;
  std::map<std::string, Value> object_value;

  double asDouble() const { return num_value; }
  int asInt() const { return static_cast<int>(num_value); }
  const std::string& asString() const { return str_value; }
  const std::vector<Value>& asArray() const { return array_value; }

  const Value& operator[](const std::string& key) const {
    auto it = object_value.find(key);
    if (it == object_value.end()) {
      throw std::runtime_error("JSON key not found: " + key);
    }
    return it->second;
  }

  const Value& operator[](size_t index) const { return array_value.at(index); }
  size_t size() const { return array_value.size(); }
};

class Parser {
 public:
  explicit Parser(const std::string& text) : text_(text), pos_(0) {}

  Value parse() {
    skipWhitespace();
    Value v = parseValue();
    return v;
  }

 private:
  const std::string& text_;
  size_t pos_;

  char peek() {
    if (pos_ >= text_.size()) throw std::runtime_error("Unexpected end of JSON");
    return text_[pos_];
  }

  char next() { return text_[pos_++]; }

  void skipWhitespace() {
    while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) pos_++;
  }

  Value parseValue() {
    skipWhitespace();
    char c = peek();
    if (c == '{') return parseObject();
    if (c == '[') return parseArray();
    if (c == '"') return parseString();
    if (c == 't' || c == 'f') return parseBool();
    if (c == 'n') { pos_ += 4; return Value(); }  // "null"
    return parseNumber();
  }

  Value parseObject() {
    Value v;
    v.type = Value::Type::Object;
    next();  // '{'
    skipWhitespace();
    if (peek() == '}') { next(); return v; }
    while (true) {
      skipWhitespace();
      Value key = parseString();
      skipWhitespace();
      if (next() != ':') throw std::runtime_error("Expected ':' in JSON object");
      Value val = parseValue();
      v.object_value[key.str_value] = std::move(val);
      skipWhitespace();
      char c = next();
      if (c == '}') break;
      if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
    }
    return v;
  }

  Value parseArray() {
    Value v;
    v.type = Value::Type::Array;
    next();  // '['
    skipWhitespace();
    if (peek() == ']') { next(); return v; }
    while (true) {
      Value val = parseValue();
      v.array_value.push_back(std::move(val));
      skipWhitespace();
      char c = next();
      if (c == ']') break;
      if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
    }
    return v;
  }

  Value parseString() {
    Value v;
    v.type = Value::Type::String;
    if (next() != '"') throw std::runtime_error("Expected '\"'");
    std::string out;
    while (true) {
      char c = next();
      if (c == '"') break;
      if (c == '\\') {
        char esc = next();
        switch (esc) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          default: out += esc; break;
        }
      } else {
        out += c;
      }
    }
    v.str_value = out;
    return v;
  }

  Value parseBool() {
    Value v;
    v.type = Value::Type::Bool;
    if (text_.compare(pos_, 4, "true") == 0) {
      v.bool_value = true;
      pos_ += 4;
    } else {
      v.bool_value = false;
      pos_ += 5;
    }
    return v;
  }

  Value parseNumber() {
    Value v;
    v.type = Value::Type::Number;
    size_t start = pos_;
    if (peek() == '-') next();
    while (pos_ < text_.size() &&
           (std::isdigit(static_cast<unsigned char>(text_[pos_])) || text_[pos_] == '.' ||
            text_[pos_] == 'e' || text_[pos_] == 'E' || text_[pos_] == '+' || text_[pos_] == '-')) {
      pos_++;
    }
    v.num_value = std::stod(text_.substr(start, pos_ - start));
    return v;
  }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace jsonlite
