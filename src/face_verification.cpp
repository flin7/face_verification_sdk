#include "face_verification.h"

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <datareader.h>
#include <net.h>

namespace {
constexpr int kDetectionSize = 320;
constexpr int kEmbeddingSize = 128;
constexpr float kUnknown = std::numeric_limits<float>::quiet_NaN();
enum Model { yunet, sface, fas1, fas2, mesh, model_count };

struct Image {
    const uint8_t* rgb;
    int width;
    int height;
};
struct Point { float x, y; };
struct Face {
    float x, y, w, h, score;
    std::array<Point, 5> landmarks;
};
struct Engine {
    std::array<std::unique_ptr<ncnn::Net>, model_count> models;
};

class WeightReader final : public ncnn::DataReader {
public:
    WeightReader(const uint8_t* data, size_t size) : data_(data), remaining_(size) {}

    size_t read(void* dst, size_t requested) const override {
        const size_t count = std::min(requested, remaining_);
        std::memcpy(dst, data_, count);
        data_ += count;
        remaining_ -= count;
        return count;
    }
private:
    mutable const uint8_t* data_;
    mutable size_t remaining_;
};

float distance(Point a, Point b) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

float overlap(const Face& a, const Face& b) {
    const float w = std::max(0.f, std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x));
    const float h = std::max(0.f, std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y));
    return w * h / (a.w * a.h + b.w * b.h - w * h);
}

std::array<float, 3> sample(const Image& image, float x, float y) {
    if (x < 0 || y < 0 || x > image.width - 1 || y > image.height - 1) {
        return {0, 0, 0};
    }
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const float dx = x - x0;
    const float dy = y - y0;
    std::array<float, 3> value{};
    for (int c = 0; c < 3; ++c) {
        const float upper = image.rgb[(y0 * image.width + x0) * 3 + c] * (1 - dx)
            + image.rgb[(y0 * image.width + x1) * 3 + c] * dx;
        const float lower = image.rgb[(y1 * image.width + x0) * 3 + c] * (1 - dx)
            + image.rgb[(y1 * image.width + x1) * 3 + c] * dx;
        value[c] = upper * (1 - dy) + lower * dy;
    }
    return value;
}

template<class Mapping>
ncnn::Mat tensor(const Image& image, int size, bool bgr, float multiplier, Mapping map) {
    ncnn::Mat output(size, size, 3);
    if (output.empty()) throw std::bad_alloc();
    float* plane[] = {output.channel(0), output.channel(1), output.channel(2)};
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const Point point = map(x, y);
            const auto rgb = sample(image, point.x, point.y);
            for (int c = 0; c < 3; ++c) {
                plane[c][y * size + x] = rgb[bgr ? 2 - c : c] * multiplier;
            }
        }
    }
    return output;
}

ncnn::Mat extract(ncnn::Extractor& extractor, const char* key, int count) {
    ncnn::Mat data;
    if (extractor.extract(key, data) != 0 || data.empty() ||
        data.elempack != 1 || data.w * data.h * data.d * data.c != count) {
        throw std::runtime_error("Unexpected inference output.");
    }
    auto flat = data.reshape(count);
    if (flat.empty()) throw std::runtime_error("Cannot flatten inference output.");
    return flat;
}

ncnn::Extractor start(const Engine& engine, Model model, const ncnn::Mat& input) {
    auto extractor = engine.models[model]->create_extractor();
    if (extractor.input("input", input) != 0) throw std::runtime_error("Invalid model input.");
    return extractor;
}

std::vector<Face> detect(const Engine& engine, const Image& image) {
    const float scale = static_cast<float>(kDetectionSize) / std::max(image.width, image.height);
    const int scaled_width = std::max(1, static_cast<int>(std::round(scale * image.width)));
    const int scaled_height = std::max(1, static_cast<int>(std::round(scale * image.height)));
    const float sx = static_cast<float>(image.width) / scaled_width;
    const float sy = static_cast<float>(image.height) / scaled_height;
    const auto input = tensor(image, kDetectionSize, true, 1.f, [&](int x, int y) {
        if (x >= scaled_width || y >= scaled_height) return Point{-1, -1};
        return Point{std::clamp((x + .5f) * sx - .5f, 0.f, image.width - 1.f),
                     std::clamp((y + .5f) * sy - .5f, 0.f, image.height - 1.f)};
    });
    auto ex = start(engine, yunet, input);
    std::vector<Face> candidates;
    for (int stride : {8, 16, 32}) {
        const int side = kDetectionSize / stride;
        const int cells = side * side;
        const std::string suffix = std::to_string(stride);
        const auto cls = extract(ex, ("cls_" + suffix).c_str(), cells);
        const auto obj = extract(ex, ("obj_" + suffix).c_str(), cells);
        const auto box = extract(ex, ("bbox_" + suffix).c_str(), cells * 4);
        const auto kps = extract(ex, ("kps_" + suffix).c_str(), cells * 10);
        for (int i = 0; i < cells; ++i) {
            const float score = std::sqrt(std::clamp(cls[i], 0.f, 1.f) * std::clamp(obj[i], 0.f, 1.f));
            if (!(score >= .65f)) continue;
            const int col = i % side;
            const int row = i / side;
            const float cx = (col + box[4 * i]) * stride;
            const float cy = (row + box[4 * i + 1]) * stride;
            const float w = std::exp(box[4 * i + 2]) * stride;
            const float h = std::exp(box[4 * i + 3]) * stride;
            if (cx < 0 || cy < 0 || cx >= scaled_width || cy >= scaled_height ||
                !(w > 0 && w <= 2 * kDetectionSize && h > 0 && h <= 2 * kDetectionSize)) {
                continue;
            }
            Face face{(cx - w / 2) * sx, (cy - h / 2) * sy, w * sx, h * sy, score, {}};
            bool valid = true;
            for (int j = 0; j < 5; ++j) {
                face.landmarks[j] = {(col + kps[10 * i + 2 * j]) * stride * sx,
                                     (row + kps[10 * i + 2 * j + 1]) * stride * sy};
                valid = valid && std::isfinite(face.landmarks[j].x) && std::isfinite(face.landmarks[j].y);
            }
            if (valid) candidates.push_back(face);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Face& a, const Face& b) {
        return a.score > b.score;
    });
    std::vector<Face> faces;
    for (const auto& candidate : candidates) {
        if (faces.empty() || overlap(candidate, faces.front()) <= .30f) {
            faces.push_back(candidate);
            if (faces.size() == 2) break;
        }
    }
    return faces;
}

float quality(const Image& image, const Face& face, bool reference) {
    if (std::min(face.w, face.h) < (reference ? 36 : 72) ||
        face.x < 0 || face.y < 0 || face.x + face.w > image.width ||
        face.y + face.h > image.height) return 0;
    const auto left = face.landmarks[0];
    const auto right = face.landmarks[1];
    const auto nose = face.landmarks[2];
    const float eyes = distance(left, right);
    const float near_eye = std::min(distance(nose, left), distance(nose, right));
    const float far_eye = std::max(distance(nose, left), distance(nose, right));
    if (eyes < .20f * face.w || near_eye < .38f * far_eye ||
        std::abs(right.y - left.y) > .65f * std::abs(right.x - left.x)) return 0;
    const auto patch = tensor(image, 40, false, 1.f, [&](int x, int y) {
        return Point{face.x + (x + .5f) * face.w / 40, face.y + (y + .5f) * face.h / 40};
    });
    const float* green = patch.channel(1);
    float light = 0;
    float sharpness = 0;
    for (int y = 1; y < 39; ++y) {
        for (int x = 1; x < 39; ++x) {
            const int i = y * 40 + x;
            light += green[i];
            sharpness += std::abs(4 * green[i] - green[i-1] - green[i+1] - green[i-40] - green[i+40]);
        }
    }
    light /= 38 * 38;
    sharpness /= 38 * 38;
    if (light < 30 || light > 231 || sharpness < 3) return 0;
    return face.score + .008f * std::min(sharpness, 48.f)
        + .002f * (100 - std::min(std::abs(light - 128), 100.f));
}

void embedding(const Engine& engine, const Image& image, const Face& face, float* output) {
    constexpr std::array<Point, 5> anchor{{
        {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
        {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
    }};
    Point source{}, target{};
    for (size_t i = 0; i < anchor.size(); ++i) {
        source.x += face.landmarks[i].x / 5;
        source.y += face.landmarks[i].y / 5;
        target.x += anchor[i].x / 5;
        target.y += anchor[i].y / 5;
    }
    float a = 0, b = 0, denominator = 0;
    for (size_t i = 0; i < anchor.size(); ++i) {
        const float tx = anchor[i].x - target.x;
        const float ty = anchor[i].y - target.y;
        const float sx = face.landmarks[i].x - source.x;
        const float sy = face.landmarks[i].y - source.y;
        a += tx * sx + ty * sy;
        b += tx * sy - ty * sx;
        denominator += tx * tx + ty * ty;
    }
    a /= denominator;
    b /= denominator;
    const auto input = tensor(image, 112, false, 1.f, [&](int x, int y) {
        const float dx = x - target.x, dy = y - target.y;
        return Point{source.x + a * dx - b * dy, source.y + b * dx + a * dy};
    });
    auto ex = start(engine, sface, input);
    const auto data = extract(ex, "embedding", kEmbeddingSize);
    float norm = 0;
    for (int i = 0; i < kEmbeddingSize; ++i) norm += data[i] * data[i];
    if (!std::isfinite(norm) || norm <= 1e-12f) throw std::runtime_error("Invalid embedding.");
    norm = std::sqrt(norm);
    for (int i = 0; i < kEmbeddingSize; ++i) output[i] = data[i] / norm;
}

float live_score(const Engine& engine, const Image& image, const Face& face, Model model, float multiplier) {
    const float scale = std::min({multiplier, (image.width - 1.f) / face.w, (image.height - 1.f) / face.h});
    const int crop_width = std::max(1, static_cast<int>(face.w * scale));
    const int crop_height = std::max(1, static_cast<int>(face.h * scale));
    const int left = std::clamp(static_cast<int>(face.x + (face.w - crop_width) / 2), 0,
                                image.width - crop_width - 1);
    const int top = std::clamp(static_cast<int>(face.y + (face.h - crop_height) / 2), 0,
                               image.height - crop_height - 1);
    const auto input = tensor(image, 80, true, 1.f, [&](int x, int y) {
        return Point{left + std::clamp((x + .5f) * (crop_width + 1) / 80 - .5f, 0.f, float(crop_width)),
                     top + std::clamp((y + .5f) * (crop_height + 1) / 80 - .5f, 0.f, float(crop_height))};
    });
    auto ex = start(engine, model, input);
    const auto logits = extract(ex, "logits", 3);
    const float peak = std::max({logits[0], logits[1], logits[2]});
    const float p0 = std::exp(logits[0] - peak), p1 = std::exp(logits[1] - peak),
        p2 = std::exp(logits[2] - peak);
    return p1 / (p0 + p1 + p2);
}

void eyes(const Engine& engine, const Image& image, const Face& face, float& left, float& right) {
    const auto first = face.landmarks[0], second = face.landmarks[1];
    const float angle = std::atan2(second.y - first.y, second.x - first.x);
    const float cosine = std::cos(angle), sine = std::sin(angle);
    const float scale = 1.5f * std::max(face.w, face.h) / 256.f;
    const float cx = face.x + face.w / 2, cy = face.y + face.h / 2;
    const auto map = [&](float x, float y) {
        const float dx = (x - 127.5f) * scale;
        const float dy = (y - 127.5f) * scale;
        return Point{cx + dx * cosine - dy * sine, cy + dy * cosine + dx * sine};
    };
    const auto input = tensor(image, 256, false, 1.f / 255.f, map);
    auto ex = start(engine, mesh, input);
    const auto presence = extract(ex, "presence", 1);
    if (!(presence[0] > 0.f)) return;
    const auto points = extract(ex, "landmarks", 478 * 3);
    const auto ratio = [&](const std::array<int, 6>& indices) {
        std::array<Point, 6> eye{};
        for (size_t i = 0; i < eye.size(); ++i) {
            const int index = indices[i];
            eye[i] = {points[3 * index], points[3 * index + 1]};
            const auto p = map(eye[i].x, eye[i].y);
            if (!(p.x >= 0 && p.x < image.width && p.y >= 0 && p.y < image.height)) return kUnknown;
        }
        const float width = distance(eye[0], eye[3]);
        if (!(width > 10.f)) return kUnknown;
        return (distance(eye[1], eye[5]) + distance(eye[2], eye[4])) / (2 * width);
    };
    left = ratio({362, 385, 387, 263, 373, 380});
    right = ratio({33, 160, 158, 133, 153, 144});
}
} // namespace

uint32_t fv_abi_version() { return 1; }

void* fv_create() {
    try { return new Engine; }
    catch (...) { return nullptr; }
}

void fv_destroy(void* engine) { delete static_cast<Engine*>(engine); }

int32_t fv_load(void* handle, int32_t model, const uint8_t* param, uint32_t param_size,
    const uint8_t* weights, uint32_t weights_size) {
    if (!handle || model < 0 || model >= model_count || !param || !param_size || !weights || !weights_size) return -1;
    try {
        auto net = std::make_unique<ncnn::Net>();
        net->opt.num_threads = 2;
        net->opt.use_vulkan_compute = false;
        net->opt.use_packing_layout = false;
        net->opt.use_fp16_packed = false;
        net->opt.use_fp16_storage = false;
        net->opt.use_fp16_arithmetic = false;
        const std::string param_text(reinterpret_cast<const char*>(param), param_size);
        WeightReader reader(weights, weights_size);
        if (net->load_param_mem(param_text.c_str()) != 0 || net->load_model(reader) != 0) return -1;
        static_cast<Engine*>(handle)->models[model] = std::move(net);
        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t fv_analyze(void* handle, const uint8_t* rgb, int32_t width, int32_t height,
    int32_t reference, fv_observation* result) {
    if (!handle || !rgb || !result || width <= 0 || height <= 0 ||
        int64_t(width) * height > 16 * 1024 * 1024) return -1;
    try {
        const auto& engine = *static_cast<Engine*>(handle);
        for (const auto& model : engine.models) {
            if (!model) return -1;
        }
        *result = {};
        result->live_score = result->left_ratio = result->right_ratio = kUnknown;
        const Image image{rgb, width, height};
        const auto faces = detect(engine, image);
        result->faces = static_cast<int32_t>(faces.size());
        if (faces.size() != 1) return 0;
        const auto& face = faces.front();
        result->quality = quality(image, face, reference != 0);
        if (!(result->quality > 0)) return 0;
        result->box[0] = face.x / width;
        result->box[1] = face.y / height;
        result->box[2] = (face.x + face.w) / width;
        result->box[3] = (face.y + face.h) / height;
        embedding(engine, image, face, result->embedding);
        if (!reference) {
            const float one = live_score(engine, image, face, fas1, 4.f);
            const float two = live_score(engine, image, face, fas2, 2.7f);
            result->live_score = (one + two) / 2;
            eyes(engine, image, face, result->left_ratio, result->right_ratio);
        }
        result->usable = 1;
        return 0;
    } catch (...) {
        return -1;
    }
}
