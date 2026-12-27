#pragma once

#include <tiny-cuda-nn/config.h>
#include <tiny-cuda-nn/network_with_input_encoding.h>
#include <tiny-cuda-nn/trainer.h>
#include <cmath>
#include <memory>

namespace lesson {
using Precision = tcnn::network_precision_t;
using Model = tcnn::NetworkWithInputEncoding<Precision>;
using Trainer = tcnn::Trainer<float, Precision, Precision>;
constexpr unsigned Inputs = 14, Colors = 3, Batch = 16384, Steps = 4;
constexpr unsigned Records = Batch * Steps;
static_assert(sizeof(Precision) == 2, "This lesson requires an FP16 tiny-cuda-nn build.");
static_assert(Records % tcnn::BATCH_SIZE_GRANULARITY == 0);

inline std::shared_ptr<Model> make_model(bool hash) {
    using tcnn::json;
    // 位置占 3 列，角度和粗糙度占 5 列，反射率占 6 列。
    json position = hash ? json{
        {"otype", "HashGrid"}, {"n_dims_to_encode", 3}, {"n_levels", 16},
        {"n_features_per_level", 2}, {"log2_hashmap_size", 13}, {"base_resolution", 4},
        {"per_level_scale", std::pow(32.0f, 1.0f / 15.0f)}
    } : json{{"otype", "TriangleWave"}, {"n_dims_to_encode", 3}, {"n_frequencies", 12}};
    json appearance = {{"otype", "OneBlob"}, {"n_dims_to_encode", 5}, {"n_bins", 4}};
    json encoding = {{"otype", "Composite"},
                     {"nested", json::array({position, appearance, json{{"otype", "Identity"}}})}};
    json network = {{"otype", "FullyFusedMLP"}, {"activation", "ReLU"},
                    {"output_activation", "None"}, {"n_neurons", 64}, {"n_hidden_layers", 5}};
    return std::make_shared<Model>(Inputs, Colors, encoding, network);
}

inline std::shared_ptr<tcnn::Optimizer<Precision>> make_optimizer() {
    tcnn::json adam = {{"otype", "Adam"}, {"learning_rate", 0.003f}};
    tcnn::json average = {{"otype", "EMA"}, {"decay", 0.99f}, {"nested", adam}};
    return std::shared_ptr<tcnn::Optimizer<Precision>>(tcnn::create_optimizer<Precision>(average));
}

struct Stamp {
    cudaEvent_t event{};
    Stamp() { CUDA_CHECK_THROW(cudaEventCreate(&event)); }
    Stamp(const Stamp&) = delete;
    ~Stamp() { cudaEventDestroy(event); }
    void record(cudaStream_t s) { CUDA_CHECK_THROW(cudaEventRecord(event, s)); }
    float since(const Stamp& previous) const {
        float ms = 0;
        CUDA_CHECK_THROW(cudaEventElapsedTime(&ms, previous.event, event));
        return ms;
    }
};
} // namespace lesson
