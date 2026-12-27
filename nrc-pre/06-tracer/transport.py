"""Warp 设备函数。漫反射采用余弦采样；光泽材质混合采样 Lambert 和 GGX。"""

import warp as wp

PI = wp.constant(3.141592653589793)
EPS = wp.constant(0.0001)
WHITE = wp.constant(wp.vec3(1.0, 1.0, 1.0))
LAMP = wp.constant(wp.vec3(14.0, 13.0, 11.0))
HALF_WIDTH = wp.constant(0.30)
HALF_LENGTH = wp.constant(0.24)


@wp.func
def distribution(cos_h: float, alpha: float):
    a2 = alpha * alpha
    d = cos_h * cos_h * (a2 - 1.0) + 1.0
    return a2 / (PI * d * d)


@wp.func
def smith(cosine: float, alpha: float):
    a2 = alpha * alpha
    return 2.0 * cosine / (cosine + wp.sqrt(a2 + (1.0 - a2) * cosine * cosine))


@wp.func
def bsdf(n: wp.vec3, wo: wp.vec3, wi: wp.vec3, kd: wp.vec3, f0: wp.vec3, rough: float):
    """返回完整 BRDF 和当前方向在混合采样策略下的立体角密度。"""
    co = wp.dot(wo, n)
    ci = wp.dot(wi, n)
    if co <= 0.0 or ci <= 0.0:
        return wp.vec3(0.0), 0.0
    f = kd / PI
    pdf = ci / PI
    if f0[0] > 0.0:
        h = wp.normalize(wo + wi)
        ch = wp.max(wp.dot(h, n), 0.0)
        oh = wp.clamp(wp.dot(wo, h), 0.000001, 1.0)
        alpha = rough * rough
        d = distribution(ch, alpha)
        g = smith(ci, alpha) * smith(co, alpha)
        fresnel = f0 + (WHITE - f0) * wp.pow(1.0 - oh, 5.0)
        f = f + fresnel * (d * g / (4.0 * ci * co))
        pdf = 0.5 * pdf + 0.5 * d * ch / (4.0 * oh)
    return f, pdf


@wp.func
def sample_direction(n: wp.vec3, wo: wp.vec3, rough: float, specular: bool,
                     u: float, v: float):
    # 构造一组与法线正交的切线轴。在极点附近换参考向量。
    up = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.99:
        up = wp.vec3(1.0, 0.0, 0.0)
    tangent = wp.normalize(wp.cross(up, n))
    bitangent = wp.cross(n, tangent)
    cosine = wp.sqrt(1.0 - u)
    if specular:
        alpha = rough * rough
        cosine = wp.sqrt((1.0 - u) / (1.0 + (alpha * alpha - 1.0) * u))
    sine = wp.sqrt(wp.max(0.0, 1.0 - cosine * cosine))
    phi = 2.0 * PI * v
    direction = (wp.cos(phi) * tangent + wp.sin(phi) * bitangent) * sine + n * cosine
    if specular:
        # 采到的是微表面法线。把观察方向关于它反射，才是下一条射线。
        direction = 2.0 * wp.dot(wo, direction) * direction - wo
    return wp.normalize(direction)


@wp.func
def sample_lamp(mesh: wp.uint64, p: wp.vec3, n: wp.vec3, wo: wp.vec3,
                kd: wp.vec3, f0: wp.vec3, rough: float, point: wp.vec3):
    to_light = point - p
    dist = wp.length(to_light)
    if dist <= EPS:
        return wp.vec3(0.0)
    wi = to_light / dist
    ci = wp.dot(n, wi)
    cl = wi[1]  # 灯的法线朝下，灯指向顶点的方向是 -wi
    if ci <= 0.0 or cl <= 0.0:
        return wp.vec3(0.0)
    start = p + n * EPS
    segment = point - start
    shadow = wp.mesh_query_ray(mesh, start, wp.normalize(segment), wp.length(segment) - EPS)
    if shadow.result:
        return wp.vec3(0.0)
    f, pdf_unused = bsdf(n, wo, wi, kd, f0, rough)
    area = 4.0 * HALF_WIDTH * HALF_LENGTH
    return wp.cw_mul(f, LAMP) * (area * ci * cl / (dist * dist))


@wp.func
def can_query(p: wp.vec3, support: wp.array3d(dtype=wp.int32), size: int):
    # 可选对照实验：没从真实路径观测到正贡献的格子继续追踪。
    if size == 0:
        return True
    cell = (p + WHITE) * (0.5 * float(size))
    x = wp.clamp(int(cell[0]), 0, size - 1)
    y = wp.clamp(int(cell[1]), 0, size - 1)
    z = wp.clamp(int(cell[2]), 0, size - 1)
    return support[x, y, z] != 0


@wp.kernel(enable_backward=False)
def walk(mesh: wp.uint64, materials: wp.array(dtype=wp.int32), size: int, seed: int,
         light_x: float, light_z: float, mode: int, threshold: float, capacity: int,
         support: wp.array3d(dtype=wp.int32), support_size: int,
         train: wp.array(dtype=wp.int32), rows: wp.array3d(dtype=wp.float32),
         indices: wp.array2d(dtype=wp.int32), prefix: wp.array2d(dtype=wp.float32)):
    # 模式 0 只积分，1 全路径录制，2 在线按散布终止，3 固定追一次反射。
    ray = wp.tid()
    rng = wp.rand_init(seed, ray)
    pixel = ray % (size * size)
    sx = 1.96 * ((float(pixel % size) + 0.5) / float(size) - 0.5)
    sy = 1.96 * (0.5 - (float(pixel // size) + 0.5) / float(size))
    # 相机横移 3 毫米，避免整条像素对角线恰好打在两面墙的共边上。
    origin = wp.vec3(0.003, 0.0, 3.3)
    rd = wp.normalize(wp.vec3(sx, sy, -2.3))
    beta = wp.vec3(1.0)
    color = wp.vec3(0.0)
    prefix_color = wp.vec3(0.0)
    prefix_weight = wp.vec3(0.0)
    depth = int(0)
    query = int(-1)
    bootstrap = int(-1)
    primary_area = float(0.0)
    radius = float(0.0)
    last_pdf = float(1.0)

    while True:
        hit = wp.mesh_query_ray(mesh, origin, rd, 100.0)
        if not hit.result:
            break  # 黑色环境
        p = origin + hit.t * rd
        n = wp.normalize(hit.normal)
        wo = -rd
        if wp.dot(n, wo) < 0.0:
            n = -n
        if p[1] > 0.99999 and wp.abs(p[0] - light_x) < HALF_WIDTH and wp.abs(p[2] - light_z) < HALF_LENGTH:
            # 所有非镜面顶点已采灯一次。再次命中同一光源时不能重复加发光。
            if depth == 0:
                color = LAMP
            break

        material = materials[hit.face]
        kd = wp.vec3(0.68, 0.68, 0.68)
        f0 = wp.vec3(0.0)
        rough = float(1.0)
        if material == 1:
            kd = wp.vec3(0.72, 0.11, 0.09)
        if material == 2:
            kd = wp.vec3(0.10, 0.60, 0.16)
        if material == 3:
            kd = wp.vec3(0.35, 0.39, 0.45)
            f0 = wp.vec3(0.18, 0.18, 0.18)
            rough = 0.40

        # 特征属于命中顶点，不含相机前缀权重。保存入段长度和上一点的采样密度。
        if depth < capacity:
            for c in range(3):
                rows[depth, ray, c] = wp.clamp((p[c] + 1.0) * 0.5, 0.0, 1.0)
                rows[depth, ray, 3 + c] = wo[c]
                rows[depth, ray, 6 + c] = n[c]
                rows[depth, ray, 10 + c] = kd[c]
                rows[depth, ray, 13 + c] = f0[c]
            rows[depth, ray, 9] = rough
            rows[depth, ray, 22] = hit.t
            rows[depth, ray, 23] = last_pdf

        if mode >= 2:
            cosine = wp.max(0.000001, wp.dot(n, wo))
            if depth == 0:
                primary_area = hit.t * hit.t / (4.0 * PI * cosine)
            else:
                radius = radius + hit.t / wp.sqrt(last_pdf * cosine)
                if mode == 3 or (radius * radius > threshold * primary_area and
                                 can_query(p, support, support_size)):
                    if query < 0:
                        query = depth
                        prefix_color = color
                        prefix_weight = beta
                        radius = 0.0
                        if train[ray] == 0:
                            depth += 1
                            break
                    elif train[ray] == 1:
                        # 此处只预测尾部，不把自己的预测作为此处的标签。
                        bootstrap = depth
                        depth += 1
                        break

        point = wp.vec3(light_x + (2.0 * wp.randf(rng) - 1.0) * HALF_WIDTH, 1.0,
                        light_z + (2.0 * wp.randf(rng) - 1.0) * HALF_LENGTH)
        direct = sample_lamp(mesh, p, n, wo, kd, f0, rough, point)
        color = color + wp.cw_mul(beta, direct)
        if depth < capacity:
            for c in range(3):
                rows[depth, ray, 16 + c] = direct[c]
        depth += 1
        # 俄罗斯轮盘赌：不限制无偏路径的反射次数。存储不足时由主机重放。
        survival = float(1.0)
        if depth >= 3:
            survival = 0.72
            if wp.randf(rng) >= survival:
                break
        glossy = material == 3 and wp.randf(rng) < 0.5
        wi = sample_direction(n, wo, rough, glossy, wp.randf(rng), wp.randf(rng))
        f, pdf = bsdf(n, wo, wi, kd, f0, rough)
        if pdf <= 0.0:
            break
        weight = f * (wp.dot(n, wi) / (pdf * survival))
        if depth <= capacity:
            for c in range(3):
                rows[depth - 1, ray, 19 + c] = weight[c]
        beta = wp.cw_mul(beta, weight)
        origin = p + n * EPS
        rd = wi
        last_pdf = pdf

    if query < 0:
        prefix_color = color
    for c in range(3):
        prefix[ray, c] = prefix_color[c]
        prefix[ray, c + 3] = prefix_weight[c]
    indices[ray, 0] = depth
    indices[ray, 1] = query
    indices[ray, 2] = bootstrap
