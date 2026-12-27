"""只有三角形的测试场景。坐标范围为 [-1, 1]，Y 向上，前面敞开。"""

import numpy as np
import warp as wp


def make_room(device, scene="cornell"):
    vertices, faces, materials = [], [], []

    def quad(a, b, c, d, material=0):
        i = len(vertices)
        vertices.extend((a, b, c, d))
        faces.extend((i, i + 1, i + 2, i, i + 2, i + 3))
        materials.extend((material, material))

    def box(x0, x1, y0, y1, z0, z1, material):
        for x in (x0, x1):
            quad((x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1), material)
        for y in (y0, y1):
            quad((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), material)
        for z in (z0, z1):
            quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), material)

    quad((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1))
    for y in (-1, 1):
        quad((-1, y, 1), (1, y, 1), (1, y, -1), (-1, y, -1))
    for x, wall in ((-1, 1), (1, 2)):
        quad((x, -1, 1), (x, -1, -1), (x, 1, -1), (x, 1, 1), wall)
    if scene == "door":
        # 额外的隔墙：灯在门后，前室主要靠间接光照亮。
        for x0, x1, y0 in ((-1, -0.32, -1), (0.32, 1, -1), (-0.32, 0.32, 0.32)):
            quad((x0, y0, 0), (x1, y0, 0), (x1, 1, 0), (x0, 1, 0))
        box(-0.84, -0.46, -1, -0.42, 0.35, 0.83, 3)
    elif scene == "split":
        # 2 厘米厚的隔墙嵌入顶、底、后墙。单张薄片恰好贴边时会有浮点求交缝隙。
        # 矩形灯完全在其中一侧，另一侧的真值应为零。
        box(-0.01, 0.01, -1.001, 1.001, -1.001, 1, 0)
    elif scene == "cornell":
        box(-0.75, -0.09, -1, -0.35, -0.15, 0.52, 0)
        box(0.12, 0.78, -1, 0.28, -0.68, 0.04, 3)
    else:
        raise ValueError(f"未知场景：{scene}")

    mesh = wp.Mesh(points=wp.array(np.array(vertices, np.float32), dtype=wp.vec3, device=device),
                   indices=wp.array(np.array(faces, np.int32), dtype=wp.int32, device=device))
    ids = wp.array(np.array(materials, np.int32), dtype=wp.int32, device=device)
    wp.synchronize_device(device)
    return mesh, ids
