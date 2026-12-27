// 原生在线实验。图像、顶点、训练批次、参数和权重平均全部驻留显存。
#include "paths.cuh"
#include <array>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace room {
using tcnn::GPUMatrix;
using tcnn::GPUMemory;
using lesson::Stamp;
using lesson::Records;
using lesson::Batch;

struct Settings {
    unsigned width, height, frames, move, reference;
    bool hash, jit;
};

struct Events { Stamp start, traced, queried, prepared, trained, done; };

__global__ void add_sample(unsigned pixels, V* reference, const V* sample, float weight) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pixels) reference[i] = reference[i] + sample[i] * weight;
}

void write_image(std::ofstream& file, const V* gpu, unsigned count) {
    std::vector<V> host(count);
    CUDA_CHECK_THROW(cudaMemcpy(host.data(), gpu, count * sizeof(V), cudaMemcpyDeviceToHost));
    if (!file.write(reinterpret_cast<const char*>(host.data()), count * sizeof(V)))
        throw std::runtime_error("Could not save linear RGB");
}

void render(const Settings& cfg) {
    unsigned pixels = cfg.width * cfg.height;
    unsigned n = tcnn::next_multiple(pixels, tcnn::BATCH_SIZE_GRANULARITY);
    std::cout << "CUDA: " << pixels << " pixels, " << n << " query slots, "
              << Updates << " training paths, " << sizeof(Precision) << " bytes/component\n";
    auto model = lesson::make_model(cfg.hash);
    if (cfg.jit && !tcnn::supports_jit_fusion()) throw std::runtime_error("JIT not supported");
    auto loss = std::make_shared<RadianceLoss>();
    lesson::Trainer trainer(model, lesson::make_optimizer(), loss);
    GPUMemory<Input> display(n), endpoints(Updates), inputs(Records);
    GPUMemory<V> answers(n), estimates(Updates), targets(Records);
    GPUMemory<Prefix> prefixes(pixels);
    GPUMemory<Vertex> vertices(Updates * Slots);
    GPUMemory<Path> paths(Updates);
    GPUMemory<unsigned> counts(cfg.frames);
    GPUMemory<V> image(pixels), snapshots(3 * pixels);
    // 零拷贝矩阵视图。每列是一条记录，维度与字节布局由 room.cuh 静态断言检查。
    GPUMatrix<float> qx(reinterpret_cast<float*>(display.data()), lesson::Inputs, n);
    GPUMatrix<float> qy(reinterpret_cast<float*>(answers.data()), 3, n);
    GPUMatrix<float> tx(reinterpret_cast<float*>(endpoints.data()), lesson::Inputs, Updates);
    GPUMatrix<float> ty(reinterpret_cast<float*>(estimates.data()), 3, Updates);
    GPUMatrix<float> x(reinterpret_cast<float*>(inputs.data()), lesson::Inputs, Records);
    GPUMatrix<float> y(reinterpret_cast<float*>(targets.data()), 3, Records);
    display.memset(0); // 补齐的尾槽为零，resolve 只处理实际像素。
    counts.memset(0);
    std::vector<Events> events(cfg.frames);
    std::array<unsigned, 3> keep{cfg.move - 1, cfg.move, cfg.frames - 1};
    cudaStream_t stream;
    CUDA_CHECK_THROW(cudaStreamCreate(&stream));

    for (unsigned frame = 0; frame < cfg.frames; ++frame) {
        auto& e = events[frame];
        float light = frame < cfg.move ? -0.35f : 0.35f;
        Training records{vertices.data(), paths.data(), counts.data() + frame};
        e.start.record(stream);
        trace<Update><<<blocks(Updates), Threads, 0, stream>>>(
            cfg.width, cfg.height, 100000 + frame, light, endpoints.data(), nullptr, records, nullptr);
        trace<Query><<<blocks(pixels), Threads, 0, stream>>>(
            cfg.width, cfg.height, 1000 + frame, light, display.data(), prefixes.data(), {}, nullptr);
        e.traced.record(stream);

        // 先冻结本帧的两个推理结果。JIT 只用于推理；自定义损失用普通训练接口。
        model->set_jit_fusion(cfg.jit);
        model->inference(stream, qx, qy);
        model->inference(stream, tx, ty);
        if (cfg.jit && !model->jit_fusion()) throw std::runtime_error("JIT fallback");
        model->set_jit_fusion(false);
        e.queried.record(stream);
        propagate<<<blocks(Updates), Threads, 0, stream>>>(
            records, endpoints.data(), estimates.data(), frame, inputs.data(), targets.data());
        e.prepared.record(stream);
        for (unsigned step = 0; step < lesson::Steps; ++step) {
            unsigned first = step * Batch;
            loss->batch = inputs.data() + first;
            trainer.training_step(stream, x.slice_cols(first, Batch), y.slice_cols(first, Batch));
        }
        e.trained.record(stream);
        resolve<<<blocks(pixels), Threads, 0, stream>>>(
            pixels, prefixes.data(), display.data(), answers.data(), image.data());
        e.done.record(stream);
        for (int k = 0; k < 3; ++k) {
            if (frame == keep[k])
                CUDA_CHECK_THROW(cudaMemcpyAsync(snapshots.data() + k * pixels, image.data(),
                    pixels * sizeof(V), cudaMemcpyDeviceToDevice, stream));
        }
    }
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));

    // 计时结束。另做同一种子 1 spp 完整追踪的基线，也先预热，避免影响在线阶段。
    std::vector<Stamp> base_start(cfg.frames), base_end(cfg.frames);
    GPUMemory<V> baseline(3 * pixels);
    for (unsigned frame = 0; frame < cfg.frames; ++frame) {
        float light = frame < cfg.move ? -0.35f : 0.35f;
        base_start[frame].record(stream);
        trace<Full><<<blocks(pixels), Threads, 0, stream>>>(
            cfg.width, cfg.height, 1000 + frame, light, nullptr, nullptr, {}, image.data());
        base_end[frame].record(stream);
        for (int k = 0; k < 3; ++k) {
            if (frame == keep[k])
                CUDA_CHECK_THROW(cudaMemcpyAsync(baseline.data() + k * pixels, image.data(),
                    pixels * sizeof(V), cudaMemcpyDeviceToDevice, stream));
        }
    }
    CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
    std::vector<unsigned> actual(cfg.frames);
    counts.copy_to_host(actual.data(), actual.size());
    std::ofstream csv("frames.csv");
    csv << "frame,available,trace_ms,query_ms,propagate_ms,train_ms,resolve_ms,network_ms,total_ms,full_ms\n";
    for (unsigned f = 0; f < cfg.frames; ++f) {
        if (!actual[f]) throw std::runtime_error("No training vertices");
        const auto& e = events[f];
        float query = e.queried.since(e.traced), update = e.trained.since(e.prepared);
        csv << f << ',' << actual[f] << ',' << e.traced.since(e.start) << ',' << query << ','
            << e.prepared.since(e.queried) << ',' << update << ',' << e.done.since(e.trained)
            << ',' << query + update << ',' << e.done.since(e.start) << ','
            << base_end[f].since(base_start[f]) << '\n';
    }
    if (!csv) throw std::runtime_error("Could not write frames.csv");

    std::ofstream file("rgb.bin", std::ios::binary);
    write_image(file, snapshots.data(), 3 * pixels);
    write_image(file, baseline.data(), 3 * pixels);
    // 参考图只用于独立评估，绝不喂给训练网络。两个灯位分别用不同的随机序列。
    if (cfg.reference) {
        GPUMemory<V> reference(pixels);
        for (unsigned side = 0; side < 2; ++side) {
            CUDA_CHECK_THROW(cudaMemsetAsync(reference.data(), 0, pixels * sizeof(V), stream));
            for (unsigned s = 0; s < cfg.reference; ++s) {
                trace<Full><<<blocks(pixels), Threads, 0, stream>>>(cfg.width, cfg.height,
                    200000 + side * cfg.reference + s, side ? 0.35f : -0.35f,
                    nullptr, nullptr, {}, image.data());
                add_sample<<<blocks(pixels), Threads, 0, stream>>>(
                    pixels, reference.data(), image.data(), 1.0f / cfg.reference);
            }
            CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
            write_image(file, reference.data(), pixels);
        }
    }
    CUDA_CHECK_THROW(cudaStreamDestroy(stream));
}
} // namespace room

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "room_render width height frames move reference_spp triangle|hash jit|plain\n";
        return 2;
    }
    try {
        room::Settings cfg{unsigned(std::stoul(argv[1])), unsigned(std::stoul(argv[2])),
            unsigned(std::stoul(argv[3])), unsigned(std::stoul(argv[4])),
            unsigned(std::stoul(argv[5])), std::string(argv[6]) == "hash", std::string(argv[7]) == "jit"};
        if (!cfg.height || cfg.width < cfg.height || cfg.width > 4096 || cfg.frames < 8 ||
            cfg.frames > 10000 || !cfg.move || cfg.move >= cfg.frames - 1 ||
            cfg.reference > 65536 || (!cfg.hash && std::string(argv[6]) != "triangle") ||
            (!cfg.jit && std::string(argv[7]) != "plain"))
            throw std::invalid_argument("Invalid arguments");
        room::render(cfg);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
