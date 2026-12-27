// 教学用网络计时器：读取真实的表面记录，重放固定输入。这里不做光线求交。
#include "network.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace tcnn;
using namespace lesson;
constexpr unsigned Queries = 1920 * 1080;
constexpr int Warmup = 5, Frames = 31;
static_assert(Queries % BATCH_SIZE_GRANULARITY == 0);

__global__ void repeat_inputs(const float* training, float* query) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Queries * Inputs) {
        query[i] = training[i % (Records * Inputs)];
    }
}

void load(std::ifstream& file, GPUMatrix<float>& dst) {
    std::vector<float> src(dst.n_elements());
    const auto bytes = src.size() * sizeof(float);
    if (!file.read(reinterpret_cast<char*>(src.data()), bytes)) {
        throw std::runtime_error("Short input: use python lab.py 9 --prepare-only");
    }
    CUDA_CHECK_THROW(cudaMemcpy(dst.data(), src.data(), bytes, cudaMemcpyHostToDevice));
}

float median(std::array<float, Frames> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[Frames / 2];
}

void measure(const char* path, bool hash, bool jit) {
    auto model = make_model(hash);
    if (jit && !tcnn::supports_jit_fusion()) throw std::runtime_error("JIT not supported");
    model->set_jit_fusion(jit);
    auto opt = make_optimizer();
    auto loss = std::shared_ptr<Loss<Precision>>(create_loss<Precision>({{"otype", "RelativeL2Luminance"}}));
    lesson::Trainer trainer(model, opt, loss);

    GPUMatrix<float> input(Inputs, Records), target(Colors, Records);
    GPUMatrix<float> query(Inputs, Queries), output(Colors, Queries);
    std::ifstream file(path, std::ios::binary);
    load(file, input);
    load(file, target);
    if (file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("Unexpected extra input bytes");
    }
    cudaStream_t stream;
    CUDA_CHECK_THROW(cudaStreamCreate(&stream));
    repeat_inputs<<<(Inputs * Queries + 255) / 256, 256, 0, stream>>>(input.data(), query.data());
    CUDA_CHECK_THROW(cudaGetLastError());
    std::array<Stamp, Frames> begin, mid, end;
    // 先预热；计时段只发射 GPU 工作和事件，不读取损失、不拷回图像。
    for (int frame = -Warmup; frame < Frames; ++frame) {
        if (frame >= 0) begin[frame].record(stream);
        model->inference(stream, query, output);
        if (frame >= 0) mid[frame].record(stream);
        for (unsigned step = 0; step < Steps; ++step) {
            trainer.training_step(stream, input.slice_cols(step * Batch, Batch),
                                  target.slice_cols(step * Batch, Batch));
        }
        if (frame >= 0) end[frame].record(stream);
    }
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
    std::array<float, Frames> inference, train, total;
    for (int i = 0; i < Frames; ++i) {
        inference[i] = mid[i].since(begin[i]);
        train[i] = end[i].since(mid[i]);
        total[i] = end[i].since(begin[i]);
    }
    std::vector<float> result(output.n_elements());
    CUDA_CHECK_THROW(cudaMemcpy(result.data(), output.data(), result.size() * sizeof(float),
                                cudaMemcpyDeviceToHost));
    CUDA_CHECK_THROW(cudaStreamDestroy(stream));
    for (float x : result) {
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite prediction");
    }
    if (model->jit_fusion() != jit) throw std::runtime_error("JIT fallback; discard this timing");
    std::cout << "RESULT " << (hash ? "hash" : "triangle") << " " << sizeof(Precision)
              << " " << median(inference) << " " << median(train) << " " << median(total)
              << " " << result[0] << "\n";
}
} // namespace

int main(int argc, char** argv) {
    if ((argc != 3 && argc != 4) || (argc == 4 && std::string(argv[3]) != "--jit") ||
        (std::string(argv[2]) != "hash" && std::string(argv[2]) != "triangle")) {
        std::cerr << "cache_bench records.bin hash|triangle [--jit]\n";
        return 2;
    }
    try {
        measure(argv[1], std::string(argv[2]) == "hash", argc == 4);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
