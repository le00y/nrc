#pragma once

#include "network.cuh"
#include "room.cuh"

namespace room {
using lesson::Precision;
constexpr unsigned Updates = 40960, Slots = 8, Threads = 128;
constexpr unsigned blocks(unsigned n) { return (n + Threads - 1) / Threads; }
enum Pass { Full, Query, Update };

struct Vertex { Input x; V local, weight; };
struct Prefix { V color, weight; };
struct Path { unsigned count, first; bool bootstrap; };
struct Training {
    Vertex* vertices;
    Path* paths;
    unsigned* total;
};

// 每个线程追一条路径。显示查询、训练后缀和完整参考使用相同的材质与采样器。
template<Pass pass>
__global__ void trace(unsigned width, unsigned height, unsigned seed, float light,
                      Input* inputs, Prefix* prefixes, Training training, V* full) {
    unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned pixels = width * height;
    if (lane >= (pass == Update ? Updates : pixels)) return;
    Random rng(lane, seed);
    unsigned pixel = lane;
    [[maybe_unused]] bool unbiased = false;
    if constexpr (pass == Update) {
        pixel = min(pixels - 1, unsigned(rng.next() * pixels));
        unbiased = rng.next() < 1.0f / 16;
    }
    Ray ray = camera(pixel, width, height);
    [[maybe_unused]] V beta = all(1), color{};
    [[maybe_unused]] float a0 = 0, radius = 0, prev_pdf = 1;
    [[maybe_unused]] bool suffix = false, boot = false;
    [[maybe_unused]] unsigned count = 0;
    [[maybe_unused]] Input endpoint{};
    for (unsigned depth = 0; ; ++depth) {
        Hit hit = intersect(ray);
        if (hit.material < 0) break;
        Surface s = material(ray, hit);
        if (hit.n.y < 0 && fabsf(s.p.x - light) < 0.30f && fabsf(s.p.z + 0.1f) < 0.24f) {
            if (depth == 0) color = emission();
            break;
        }
        if constexpr (pass != Full) {
            float cosine = fmaxf(1.e-6f, dot(s.wo, s.n));
            if (depth == 0) {
                a0 = hit.t * hit.t / (4 * Pi * cosine);
            } else {
                radius += hit.t * rsqrtf(prev_pdf * cosine);
                if (radius * radius > 0.01f * a0) {
                    if (pass == Query || (suffix && !unbiased)) {
                        endpoint = pack(s);
                        boot = true;
                        break;
                    }
                    suffix = true;
                    radius = 0;
                }
            }
        }

        V local = direct(s, light, rng);
        float survival = depth >= 2 ? 0.72f : 1.0f;
        V w{}, wi{};
        float pdf = 0;
        if (survival == 1 || rng.next() < survival) {
            wi = sample(s, rng);
            Evaluation e = eval(s, wi);
            pdf = e.pdf;
            if (pdf > 0) w = e.f * (dot(s.n, wi) / (pdf * survival));
        }
        if constexpr (pass == Update) {
            if (count < Slots) {
                training.vertices[count * Updates + lane] = {pack(s), local, w};
                ++count;
            } else {
                // 超过八个顶点时将剩余贡献折入最后一个槽。继续追踪，不截掉能量。
                Vertex& tail = training.vertices[(Slots-1) * Updates + lane];
                tail.local = tail.local + tail.weight * local;
                tail.weight = tail.weight * w;
            }
        } else {
            color = color + beta * local;
            beta = beta * w;
        }
        if (pdf <= 0) break;
        prev_pdf = pdf;
        ray = {s.p + s.n * Eps, wi};
    }
    if constexpr (pass == Full) {
        full[lane] = color;
    } else {
        inputs[lane] = endpoint;
        if constexpr (pass == Query) {
            prefixes[lane] = {color, boot ? beta : V{}};
        } else {
            unsigned first = atomicAdd(training.total, count);
            training.paths[lane] = {count, first, boot};
        }
    }
}

__global__ void resolve(unsigned pixels, const Prefix* prefixes, const Input* inputs,
                        const V* output, V* image) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    image[i] = prefixes[i].color + prefixes[i].weight * positive(output[i]) * inputs[i].factor();
}

__global__ void propagate(Training data, const Input* tail_x, const V* tail_y,
                          unsigned frame, Input* x, V* y) {
    unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= Updates) return;
    Path path = data.paths[lane];
    V tail = path.bootstrap ? positive(tail_y[lane]) * tail_x[lane].factor() : V{};
    unsigned available = *data.total;
    for (int i = int(path.count) - 1; i >= 0; --i) {
        Vertex v = data.vertices[i * Updates + lane];
        tail = v.local + v.weight * tail;
        // 将全部有效记录等距重采样到固定预算。余数决定哪些记录参与本帧更新。
        // 乘以奇数并取模，对 65536 个批内槽是一一映射。
        auto boundary = [=] __device__ (unsigned j) {
            return unsigned((static_cast<unsigned long long>(j) * lesson::Records +
                             (frame * 3623u) % available) / available);
        };
        unsigned begin = boundary(path.first + i), end = boundary(path.first + i + 1);
        for (unsigned j = begin; j < end; ++j) {
            unsigned dst = (j * 40503u + frame * 79u) % lesson::Records;
            x[dst] = v.x;
            y[dst] = tail;
        }
    }
}

// 网络给出去反射率的三个数。先乘回反射率，再比较线性 RGB；反向再乘一次链式因子。
__global__ void factored_loss(unsigned n, unsigned stride, float scale, const Input* inputs,
                              const Precision* raw, const V* targets, float* loss, Precision* grad) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned base = i * stride;
    V factor = inputs[i].factor();
    V p = V{float(raw[base]),float(raw[base+1]),float(raw[base+2])} * factor;
    float lum = dot(p, {0.299f, 0.587f, 0.114f});
    float inv_d = 1.0f / (3 * n * (lum * lum + 0.01f));
    V delta = p - targets[i];
    V values = delta * delta * inv_d;
    V g = delta * factor * (2 * scale * inv_d);
    loss[base] = values.x; loss[base+1] = values.y; loss[base+2] = values.z;
    grad[base] = Precision(g.x); grad[base+1] = Precision(g.y); grad[base+2] = Precision(g.z);
    for (unsigned c = 3; c < stride; ++c) {
        loss[base+c] = 0;
        grad[base+c] = Precision(0.0f);
    }
}

class RadianceLoss final : public tcnn::Loss<Precision> {
public:
    const Input* batch = nullptr;

    void evaluate(cudaStream_t stream, float scale, const tcnn::GPUMatrix<Precision>& raw,
                  const tcnn::GPUMatrix<float>& target, tcnn::GPUMatrix<float>& values,
                  tcnn::GPUMatrix<Precision>& grad, const tcnn::GPUMatrix<float>* pdf) const override {
        if (!batch || pdf || target.m() != 3 || raw.n() != target.n())
            throw std::runtime_error("Expected one aligned RGB target per input");
        factored_loss<<<blocks(raw.n()), Threads, 0, stream>>>(raw.n(), raw.m(), scale, batch,
            raw.data(), reinterpret_cast<const V*>(target.data()), values.data(), grad.data());
    }
    void update_hyperparams(const tcnn::json&) override {}
    tcnn::json hyperparams() const override { return {{"otype", "RadianceLoss"}}; }
};
} // namespace room
