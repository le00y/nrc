#pragma once

// 与阶段 6 的 cornell 场景对应。这里的五面墙和两个箱子可直接做解析求交。
#include <cuda_runtime.h>
#include <cmath>

namespace room {
constexpr float Pi = 3.141592653589793f, Eps = 1.e-4f;
using V = float3;
__device__ V all(float a) { return {a, a, a}; }
__device__ V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ V operator*(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
__device__ float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ V unit(V a) { return a * rsqrtf(dot(a, a)); }
__device__ V positive(V a) { return {fmaxf(0, a.x), fmaxf(0, a.y), fmaxf(0, a.z)}; }
__device__ V emission() { return {14, 13, 11}; }

// 每条路径有独立状态。先混合像素编号和帧号，再用 xorshift32 取样。
struct Random {
    unsigned state;
    __device__ Random(unsigned id, unsigned frame) {
        unsigned s = id + frame * 0x9e3779b9u;
        s = (s ^ (s >> 16)) * 0x7feb352du;
        s = (s ^ (s >> 15)) * 0x846ca68bu;
        state = s ^ (s >> 16);
        if (!state) state = 1;
    }
    __device__ float next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (state >> 8) * (1.0f / 16777216.0f);
    }
};

struct Ray { V origin, dir; };
struct Hit { float t; V n; int material; };
struct Surface { V p, n, wo, kd; float f0, roughness; };

__device__ Ray camera(unsigned pixel, unsigned width, unsigned height) {
    // 以宽度为基准。宽屏时取正方形画面的中央区域，保持像素是正方形。
    float x = (float(pixel % width) + 0.5f - 0.5f * width) * 1.96f / width;
    float y = (0.5f * height - float(pixel / width) - 0.5f) * 1.96f / width;
    return {{0.003f, 0, 3.3f}, unit({x, y, -2.3f})};
}

__device__ float inv(float d) { return copysignf(1.0f / fmaxf(1.e-18f, fabsf(d)), d); }
__device__ V reciprocal(V d) { return {inv(d.x), inv(d.y), inv(d.z)}; }

__device__ V face(float t, V times, V d) {
    if (t == times.x) return {-copysignf(1, d.x), 0, 0};
    if (t == times.y) return {0, -copysignf(1, d.y), 0};
    return {0, 0, -copysignf(1, d.z)};
}

__device__ void box(V o, V id, V lo, V hi, int material, Hit& hit) {
    V a = (lo - o) * id, b = (hi - o) * id;
    V near_t = {fminf(a.x,b.x), fminf(a.y,b.y), fminf(a.z,b.z)};
    float enter = fmaxf(near_t.x, fmaxf(near_t.y, near_t.z));
    float exit = fminf(fmaxf(a.x,b.x), fminf(fmaxf(a.y,b.y), fmaxf(a.z,b.z)));
    if (enter > 0 && enter < hit.t && enter <= exit)
        hit = {enter, face(enter, near_t, id), material};
}

__device__ void boxes(V o, V id, Hit& hit) {
    box(o, id, {-0.75f,-1,-0.15f}, {-0.09f,-0.35f,0.52f}, 0, hit);
    box(o, id, {0.12f,-1,-0.68f}, {0.78f,0.28f,0.04f}, 3, hit);
}

__device__ Hit intersect(Ray r) {
    V id = reciprocal(r.dir);
    V ends = {copysignf(1, id.x), copysignf(1, id.y), copysignf(1, id.z)};
    V dist = (ends - r.origin) * id;
    float t = fminf(dist.x, fminf(dist.y, dist.z));
    V n = face(t, dist, id);
    int mat = n.x > 0 ? 1 : (n.x < 0 ? 2 : 0);
    Hit hit{t, n, n.z < 0 ? -1 : mat};  // 经过开口，进入黑色环境。
    boxes(r.origin, id, hit);
    return hit;
}

__device__ Surface material(Ray r, Hit hit) {
    V kd = all(0.68f);
    if (hit.material == 1) kd = {0.72f, 0.11f, 0.09f};
    if (hit.material == 2) kd = {0.10f, 0.60f, 0.16f};
    if (hit.material == 3) kd = {0.35f, 0.39f, 0.45f};
    return {r.origin + r.dir * hit.t, hit.n, r.dir * -1.0f, kd,
            hit.material == 3 ? 0.18f : 0.0f, hit.material == 3 ? 0.40f : 1.0f};
}

__device__ float smith(float cos_theta, float a2) {
    return 2 * cos_theta / (cos_theta + sqrtf(a2 + (1 - a2) * cos_theta * cos_theta));
}

struct Evaluation { V f; float pdf; };
__device__ Evaluation eval(Surface s, V wi) {
    float ci = dot(s.n, wi), co = dot(s.n, s.wo);
    if (ci <= 0 || co <= 0) return {};
    Evaluation e{s.kd * (1 / Pi), ci / Pi};
    if (s.f0 > 0) {
        V h = unit(s.wo + wi);
        float ch = fmaxf(0, dot(s.n, h)), oh = fmaxf(1.e-6f, fminf(1, dot(s.wo, h)));
        float a = s.roughness * s.roughness, a2 = a * a;
        float denom = ch * ch * (a2 - 1) + 1;
        float d = a2 / (Pi * denom * denom);
        float fresnel = s.f0 + (1 - s.f0) * powf(1 - oh, 5);
        e.f = e.f + all(fresnel * d * smith(ci,a2) * smith(co,a2) / (4 * ci * co));
        e.pdf = 0.5f * (e.pdf + d * ch / (4 * oh));
    }
    return e;
}

__device__ V sample(Surface s, Random& rng) {
    bool spec = s.f0 > 0 && rng.next() < 0.5f;
    float u = rng.next(), phi = 2 * Pi * rng.next(), a = s.roughness * s.roughness;
    float c = spec ? sqrtf((1 - u) / (1 + (a * a - 1) * u)) : sqrtf(1 - u);
    float sine = sqrtf(fmaxf(0, 1 - c * c));
    V up = fabsf(s.n.y) < 0.99f ? V{0,1,0} : V{1,0,0};
    V t = unit(cross(up, s.n)), b = cross(s.n, t);
    V v = (t * cosf(phi) + b * sinf(phi)) * sine + s.n * c;
    return unit(spec ? v * (2 * dot(s.wo, v)) - s.wo : v);
}

__device__ V direct(Surface s, float light, Random& rng) {
    V point = {light + (rng.next() - 0.5f) * 0.60f, 1, -0.1f + (rng.next() - 0.5f) * 0.48f};
    V delta = point - s.p;
    float d2 = dot(delta, delta);
    if (d2 < Eps * Eps) return {};
    V wi = delta * rsqrtf(d2);
    float ci = dot(s.n, wi);
    if (ci <= 0 || wi.y <= 0) return {};
    V start = s.p + s.n * Eps;
    // 阴影线段以灯为参数 1 的端点。房间为凸体，只有箱子可能遮住灯。
    Hit shadow{1.0f, {}, -1};
    boxes(start, reciprocal(point - start), shadow);
    if (shadow.material >= 0) return {};
    return emission() * eval(s, wi).f * (0.60f * 0.48f * ci * wi.y / d2);
}

// 每个结构连续占 14 个 float，对应一列 GPUMatrix。不得额外插入对齐字节。
struct Input {
    V p;
    float azimuth, polar, n_azimuth, n_polar, rough;
    V kd, ks;
    __device__ V factor() const { return kd + ks; }
};
static_assert(sizeof(Input) == 14 * sizeof(float));
static_assert(sizeof(V) == 3 * sizeof(float));

__device__ float az(V v) {
    return (v.x == 0 && v.y == 0) ? 0.5f : atan2f(v.y, v.x) / (2 * Pi) + 0.5f;
}
__device__ float polar(V v) { return acosf(fminf(1, fmaxf(-1, v.z))) / Pi; }
__device__ Input pack(Surface s) {
    V p = (s.p + all(1)) * 0.5f;
    return {{__saturatef(p.x), __saturatef(p.y), __saturatef(p.z)},
            az(s.wo), polar(s.wo), az(s.n), polar(s.n), 1 - expf(-s.roughness), s.kd, all(s.f0)};
}
} // namespace room
