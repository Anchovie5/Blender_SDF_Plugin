# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Directional face shadow bake. NumPy is part of Blender; no render or SciPy needed.

Coordinates in this module: screen right, up, depth towards the viewer.
The output is the last lit azimuth divided by pi, for light from screen right.
"""
from dataclasses import dataclass

import numpy as np


def _pixels(tri, n):
    """Yield flat indices, triangle numbers and barycentrics, in bounded batches.

    Continuous input coordinates span [0,n]; sample at pixel centers. Overdraw
    is intentional: depth and conflicting UV values are resolved by the caller.
    """
    tri = np.asarray(tri, dtype=np.float64) - 0.5
    a, b, c = tri.transpose(1, 2, 0)
    ex, ey = b - a
    fx, fy = c - a
    det = ex * fy - ey * fx
    lo = np.ceil(tri.min(axis=1)).clip(0, n).astype(np.int32)
    hi = (np.floor(tri.max(axis=1)) + 1).clip(0, n).astype(np.int32)
    size = (hi - lo).clip(0)
    area = size[:, 0] * size[:, 1]
    area[np.abs(det) < 1e-10] = 0
    ends = area.cumsum(dtype=np.int64)
    if not len(ends):
        return
    chunk = 196608
    for base in range(0, int(ends[-1]), chunk):
        idx = np.arange(base, min(base + chunk, ends[-1]), dtype=np.int64)
        t = np.searchsorted(ends, idx, side='right')
        rel = idx - ends[t] + area[t]
        x = lo[t, 0] + rel % size[t, 0]
        y = lo[t, 1] + rel // size[t, 0]
        dx, dy = x - a[0, t], y - a[1, t]
        u = (dx * fy[t] - dy * fx[t]) / det[t]
        v = (dy * ex[t] - dx * ey[t]) / det[t]
        keep = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
        yield (y * n + x)[keep], t[keep], u[keep], v[keep]


def _interp(values, t, u, v):
    return (1 - u - v) * values[t, 0] + u * values[t, 1] + v * values[t, 2]


# The original U interval is packed into two separate, mirror-related ranges.
# Keep 1% padding at the seam and borders even if the face touches U=0/1.
HALF_WIDTH = 0.48
HALF_OFFSET = 0.51


def half_center(xyz, uv, mode='AUTO'):
    """Return the local left/right split plane, or None for ordinary UVs.

    Inspect the surface positions sharing UV samples, not the size or location
    of the island. A single face occupying half an atlas is NOT a folded face.
    Ignore coincident edge hits, and never accept unrelated overlapping parts
    merely because their lighting thresholds happen to differ.
    """
    if mode == 'DIRECT' or not len(xyz):
        return None
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
        raise ValueError('面部坐标或 UV 存在无效数值。')
    x = xyz[:, :, 0]
    span = np.ptp(xyz.reshape(-1, 3), axis=0)
    center = (x.max() + x.min()) * 0.5
    if span[:2].min() < 1e-8:
        return None
    if mode == 'AUTO':
        # Normalize only the detection grid so even a small atlas island gets
        # enough samples. The actual bake uses unmodified source UVs below.
        bounds = uv.reshape(-1, 2)
        extent = np.ptp(bounds, axis=0)
        if extent.min() < 1e-8:
            return None
        n = 160
        grid = (uv - bounds.min(axis=0)) / extent * n
        lo = np.full((n*n, 3), np.inf)
        hi = -lo
        for idx, t, u, v in _pixels(grid, n):
            points = np.column_stack([_interp(xyz[:, :, i], t, u, v) for i in range(3)])
            np.minimum.at(lo, idx, points)
            np.maximum.at(hi, idx, points)
        used = int(np.isfinite(lo[:, 0]).sum())
        paired = (hi[:, 0] - lo[:, 0]) > 0.02 * span[0]
        if used < 32 or paired.sum() < 0.60 * used:
            return None
        left, right = lo[paired], hi[paired]
        mid = (left[:, 0] + right[:, 0]) * 0.5
        estimate = float(np.median(mid))
        matched = ((np.abs(mid - estimate) < 0.015 * span[0]) &
                   (right[:, 1] - left[:, 1] < 0.025 * span[1]) &
                   (right[:, 2] - left[:, 2] < 0.025 * span[0]))
        if matched.mean() < 0.90 or abs(estimate - center) > 0.08 * span[0]:
            return None
        if abs(estimate - center) > span[0] * 1e-5:
            center = estimate
    return float(center)


def split_crossings(xyz, uv, center):
    """Clip only the bake buffers, keeping the per-loop UV interpolation.

    The material already chooses a chart per shading point using the rest
    plane. A triangle spanning that plane needs samples in BOTH charts.
    """
    x = xyz[:, :, 0]
    # Preserve the existing tolerance for welded seams (0.031% on the PMX
    # fixture), so small numerical drift doesn't introduce new sliver charts.
    eps = 0.001 * np.ptp(x)
    crossed = (x.min(axis=1) < center - eps) & (x.max(axis=1) > center + eps)
    count = int(crossed.sum())
    if not count:
        return xyz, uv, 0

    # Clip in a single 5D buffer: XYZ and UV use the same edge parameter.
    # Work per corner, not per vertex: adjacent UV islands can share a vertex.
    triangles = np.concatenate((xyz[crossed], uv[crossed]), axis=2).astype(np.float64, copy=False)
    pieces = []
    for tri in triangles:
        left, right = [], []
        a = tri[-1]
        for b in tri:
            if a[0] < center < b[0] or b[0] < center < a[0]:
                # Always interpolate from left to right to get the same hit
                # on a shared edge even when its winding is reversed.
                lo, hi = (a, b) if a[0] < b[0] else (b, a)
                hit = lo + (hi - lo) * ((center - lo[0]) / (hi[0] - lo[0]))
                hit[0] = center
                left.append(hit)
                right.append(hit)
            if b[0] <= center:
                left.append(b)
            if b[0] >= center:
                right.append(b)
            a = b
        # An on-plane corner belongs to both polygons, exactly once. Fan
        # triangulation keeps the input winding for triangles and quads.
        for polygon in (left, right):
            for i in range(1, len(polygon) - 1):
                pieces.append((polygon[0], polygon[i], polygon[i + 1]))
    cut = np.asarray(pieces)
    return (np.concatenate((xyz[~crossed], cut[:, :, :3])),
            np.concatenate((uv[~crossed], cut[:, :, 3:])), count)


def pack_halves(xyz, uv, center):
    """Unfold per triangle, never per vertex: a seam vertex belongs to both sides."""
    right = xyz[:, :, 0].mean(axis=1) >= center
    packed = uv.copy()
    positive = HALF_OFFSET + HALF_WIDTH * uv[:, :, 0]
    packed[:, :, 0] = np.where(right[:, None], positive, 1 - positive)
    return packed


def _blur(data, radius, passes=3):
    """Separable box filters approximating a Gaussian, with extended edges."""
    r = max(1, int(radius))
    w = 2 * r + 1
    for _ in range(passes):
        for _axis in range(data.ndim):
            pad = [(0, 0)] * data.ndim
            pad[-1] = (r + 1, r)
            s = np.pad(data, pad, mode='edge').cumsum(axis=-1, dtype=np.float64)
            data = ((s[..., w:] - s[..., :-w]) / w).T
    return data


@dataclass(frozen=True)
class Face:
    width: float
    height: float
    bottom: float
    center_x: float
    nose_y: float
    detected: bool
    gain: float
    nose_depth: float = 0.0
    wing_depth: float | None = None
    wing_slope: float = 0.0


def _nose_tip(depth, valid, width, bottom, height):
    """Locate paired, outward-facing nose flanks BEFORE replacing normals.

    Normals of the front depth graph are (-dx,-dy,1). They come from the
    undeformed triangle positions, not from possibly edited MMD split normals.
    Look for a central convex ridge with a tip, not just the tallest vertex
    (a forehead/chin can project farther forward on a tilted or stylized head).
    """
    mid = depth.shape[1] / 2
    expected = bottom + 0.35 * height
    fine = _blur(depth, width * 0.005, passes=2)
    dy, dx = np.gradient(fine)
    norm = np.sqrt(dx * dx + dy * dy + 1)
    nx, ny = -dx / norm, -dy / norm
    yy, xx = np.ogrid[int(bottom + height * 0.18):int(bottom + height * 0.61),
                      int(mid - width * 0.07):int(mid + width * 0.07)]
    flank = max(1, round(width * 0.029))
    outer = max(2, round(width * 0.054))
    step = max(1, round(height * 0.035))
    sides = np.minimum(nx[yy, xx + flank], -nx[yy, xx - flank]).clip(0, 1)
    turn = (ny[yy + step, xx] - ny[yy - step, xx]).clip(0, 1)
    relief = fine[yy, xx] - np.maximum(fine[yy, xx - outer], fine[yy, xx + outer])
    prior = np.exp(-0.5 * (((xx + 0.5 - mid) / (0.05 * width)) ** 2 +
                           ((yy + 0.5 - expected) / (0.14 * height)) ** 2))
    visible = valid[yy, xx] & valid[yy, xx - outer] & valid[yy, xx + outer]
    score = visible * prior * sides * (0.35 + 0.65 * turn) * (relief / (0.035 * width)).clip(0, 1)
    if not score.size or score.max() < 0.105:
        return mid, expected, False
    row, col = np.unravel_index(score.argmax(), score.shape)
    x, y = int(xx[0, col]), int(yy[row, 0])
    # Refine against the actual surface in a small window near the best ridge.
    r = max(1, round(min(width, height) * 0.026))
    window = np.s_[y-r:y+r+1, x-r:x+r+1]
    patch = np.where(valid[window], depth[window], -np.inf)
    peak_y, peak_x = np.unravel_index(patch.argmax(), patch.shape)
    x = x - r + peak_x + 0.5
    y = y - r + peak_y + 0.5
    return (mid if abs(x - mid) < width * 0.006 else float(x)), float(y), True


def _fit_face(projected, n, nose_settings=None):
    """Recover landmarks and fit one smooth virtual ellipsoid for the face."""
    front = np.full(n * n, -np.inf)
    for idx, t, u, v in _pixels(projected[:, :, :2], n):
        np.maximum.at(front, idx, _interp(projected[:, :, 2], t, u, v))
    front = front.reshape(n, n)
    valid = np.isfinite(front)
    rows = np.flatnonzero(valid.any(axis=1))
    if len(rows) < n * 0.08 or valid.mean() < 0.01:
        raise ValueError('面部正投影面积过小，请确认面部网格、朝向和 Z 向上。')
    x = np.arange(n)
    for i in rows:
        ok = valid[i]
        front[i] = np.interp(x, x[ok], front[i, ok])
    missing = np.flatnonzero(~valid.any(axis=1))
    nearest = np.abs(missing[:, None] - rows[None, :]).argmin(axis=1)
    front[missing] = front[rows[nearest]]
    # Use a robust width, not the width of each scanline: ears and eye holes
    # must never imprint their silhouette onto the moving terminator.
    half_width = np.max(valid * np.abs(x + 0.5 - n / 2), axis=1)
    width = float(2 * np.quantile(half_width[rows], 0.65))
    bottom, height = float(rows[0]), float(np.ptp(rows) + 1)
    cx, nose, detected = _nose_tip(front, valid, width, bottom, height)
    # Approximate frontal convexity with one scalar. Normal changes at a lip
    # or a nostril then cannot introduce individual bumps into the shadow.
    c, d = int(cx), round(width * 0.19)
    band = rows[(rows > bottom + height * 0.2) & (rows < bottom + height * 0.72)]
    if not band.size:
        band = rows
    inset = front[band, c] - (front[band, c - d] + front[band, c + d]) / 2
    gain = 1.54 + 1.45 * float(np.clip(np.median(inset) / width, 0, 0.28))
    tip_depth = float(front[int(nose), int(cx)])
    if nose_settings is None or not nose_settings.enabled or not detected:
        return Face(width, height, bottom, cx, nose, detected, gain, tip_depth)

    # Estimate the depth and outward slope at the actual wing anchor. Average
    # the two flanks to keep swapped light directions consistent on both UVs.
    row = np.clip(nose + height * nose_settings.vertical - 0.008 * width - 0.5, 0, n - 1)
    i = int(row)
    line = front[i] + (row - i) * (front[min(i + 1, n - 1)] - front[i])
    reach = (0.024 + nose_settings.horizontal) * width
    step = max(1.0, width * 0.008)

    def profile(offset):
        return np.mean(np.interp([cx - 0.5 - offset, cx - 0.5 + offset], x, line))

    anchor = float(profile(reach))
    slope = float(np.clip((profile(reach - step) - profile(reach + step)) / (2 * step), 0, 2))
    return Face(width, height, bottom, cx, nose, detected, gain, tip_depth, anchor, slope)


def _rounded_min(a, b, radius):
    return np.minimum(a, b) - np.maximum(radius - np.abs(a - b), 0) ** 2 / (4 * radius)


def _triangle(x, y):
    """Signed distances to three oriented edges, with a softly rounded join.

    Coordinates are relative to the nose, in units of face width. The upper
    edge follows the lower eyelid. Distance to the incenter controls the last
    lit angle, so the island narrows to a point instead of blinking off.
    """
    corners = ((-0.053, 0.032), (-0.016, -0.077), (0.068, 0.052))
    area2 = perimeter = 0.0
    distance = None
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        ex, ey = bx - ax, by - ay
        length = (ex * ex + ey * ey) ** 0.5
        edge = (ex * (y - ay) - ey * (x - ax)) / length
        distance = edge if distance is None else _rounded_min(distance, edge, 0.017)
        area2 += ax * by - ay * bx
        perimeter += length
    return (area2 / perimeter - distance).clip(0)


@dataclass(frozen=True)
class NoseShadow:
    """Bake settings; offsets are fractions of face height and width."""
    enabled: bool = False
    size: float = 1.0
    stretch: float = 1.0
    vertical: float = 0.0
    horizontal: float = 0.0
    start: float = 25.0


def _nose_wing(face, x, y, depth, nose):
    """Return indices and target angular offsets for a small rounded wedge.

    Only visit the visible nose region. Points on the back of a full head can
    have exactly the same projected (x, y) as the nose, but a much lower depth.
    Distance units follow the original face, independent of the virtual sphere.
    """
    dx = (x - face.center_x) / face.width
    u = (np.abs(dx) - 0.024 - nose.horizontal) / nose.size
    v = ((y - face.nose_y - nose.vertical * face.height) / face.width + 0.008)
    v /= nose.size * nose.stretch
    region = ((np.abs(u) < 0.045) & (np.abs(v) < 0.055) &
              (depth > face.nose_depth - 0.32 * face.width))
    idx = np.flatnonzero(region)
    if not idx.size:
        return idx, dx[idx]
    u, v = u[idx], v[idx]
    # A front-only projection kinks at the point of the nose when viewed
    # obliquely. Bound the inner edge in frontal space, but measure the outer
    # edge along the receding flank. Normalize by slope to retain its width.
    flank = u
    if face.wing_depth is not None:
        retreat = (face.wing_depth - depth[idx]) / (face.width * nose.size)
        flank = (u + 1.15 * retreat) / (1 + 1.15 * face.wing_slope)
    inner = (-u - 0.12 * v) / 0.014
    lower = (-v - 0.18 * u) / 0.012
    outer = (flank + 0.72 * v) / 0.017
    radius = 0.60
    d = -_rounded_min(_rounded_min(-inner, -lower, radius), -outer, radius)
    # Two polynomial joins at the common origin add 25/64 of the radius.
    d = (d - radius * 25 / 64) / (1 - radius * 25 / 64)
    oval = np.hypot((u + 0.2 * v) / 0.018, (v - 0.15 * u) / 0.021)
    weight = np.clip(1 - (0.70 * d + 0.30 * oval), 0, 1)
    edge = np.minimum(np.abs(dx[idx]) / 0.006, 1)
    peak = (90 - nose.start) / 180
    wing = peak * np.sqrt(weight) * edge * edge * (3 - 2 * edge)
    return idx, np.copysign(wing, dx[idx])


def _threshold(face, x, y, style, triangle_size, nose_offset, spacing, *,
               sphere_z=0.0, sphere_height=1.0):
    """Sample a smooth analytic angular field directly at UV pixel centers."""
    dx = (x - face.center_x) / face.width
    # Projected y is mesh-local Z. Move/scale only the virtual ellipsoid:
    # leave the raw surface coordinate y intact for the nose landmark below.
    dy = (y - face.bottom) / face.height - 0.5 - sphere_z
    u = np.abs(dx) / 0.515
    v = dy / ((0.502 + 0.48 * (1 - style)) * sphere_height)
    # Horizontal angle of the virtual normal (gain*u, v, sqrt(1-u²-v²)).
    # A smooth positive continuation avoids a hard stop at the ellipse rim.
    q = 1 - u * u - v * v
    depth = np.sqrt(0.5 * (q + np.sqrt(q * q + 0.0036)))
    angle = np.arctan2(face.gain * u, depth) / np.pi
    if triangle_size > 0:
        tx = (np.abs(dx) - 0.198 - spacing) / triangle_size
        ty = (y - face.nose_y - nose_offset * face.height) / (face.width * triangle_size)
        # Compress the offset from 90° in the two mirrored lobes. With a Sun
        # on the right this raises the left threshold and lowers the right.
        # The opposite azimuth swaps them, even with 1-gray atlas sampling.
        limit = _triangle(tx, ty) * 4.2
        # Soften the junction while the triangle is still connected to the
        # lit cheek. Keep its three edges crisp as it separates at grazing light.
        join = np.clip((angle - 0.14) / 0.12, 0, 1)
        softness = 0.024 + 0.105 * join ** 2 * (3 - 2 * join)
        angle = _rounded_min(angle, limit, softness).clip(0)
    return np.clip(0.5 + np.copysign(angle, dx), 0.008, 0.992)


def _pad(values, pixels):
    # Propagate only from valid samples, without wrapping across the image.
    buf = np.pad(values, 1, constant_values=-1)
    inside = buf[1:-1, 1:-1]
    for _ in range(pixels):
        empty = inside < 0
        cross = np.maximum(np.maximum(buf[:-2, 1:-1], buf[2:, 1:-1]),
                           np.maximum(buf[1:-1, :-2], buf[1:-1, 2:]))
        np.copyto(inside, cross, where=empty)
    return np.maximum(inside, 0)


def bake(xyz, uv, resolution, style=0.90, *, triangle_size=1.0, nose_offset=0.0, spacing=0.0,
         sphere_z=0.0, sphere_height=1.0, nose=NoseShadow(), half_plane=None):
    """Inputs: per-triangle rest positions (T,3,3), UVs (T,3,2)."""
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(uv).all():
        raise ValueError('当前材质没有可烘焙的有效三角面。')
    # Landmark estimates should not move when switching the output size.
    n = 640
    flat = xyz.reshape(-1, 3)
    extent = np.ptp(flat, axis=0)
    center = flat.min(axis=0) + extent * 0.5
    if extent[:2].min() <= 1e-8:
        raise ValueError('面部投影无宽度或高度。请检查正面轴向或应用物体旋转。')
    scale = n * 0.91 / extent[:2].max()
    projected = (xyz - center) * scale + n / 2
    face = _fit_face(projected, n, nose)
    # Keep the original rest mesh for landmarks. Only the UV rasterizer sees
    # virtual triangles; the shader evaluates the same plane per fragment.
    crossings = 0
    if half_plane is not None:
        xyz, uv, crossings = split_crossings(xyz, uv, half_plane)
        uv = pack_halves(xyz, uv, half_plane)
        if crossings:
            projected = (xyz - center) * scale + n / 2
    total = resolution * resolution
    lower = np.full(total, 2, np.float32)
    upper = np.full(total, -1, np.float32)
    # Determine the sampling convention from the unmodified field. A local
    # shadow must not change the classification of a symmetric atlas.
    wing_samples = []
    for idx, t, u, v in _pixels(uv * resolution, resolution):
        x = _interp(projected[:, :, 0], t, u, v)
        y = _interp(projected[:, :, 1], t, u, v)
        values = _threshold(face, x, y, style, triangle_size, nose_offset, spacing,
                            sphere_z=sphere_z, sphere_height=sphere_height)
        if nose.enabled:
            depth = _interp(projected[:, :, 2], t, u, v)
            local, target = _nose_wing(face, x, y, depth, nose)
            if local.size:
                wing_samples.append((idx[local], target))
        np.minimum.at(lower, idx, values)
        np.maximum.at(upper, idx, values)
    count = int((upper >= 0).sum())
    if count < 32:
        raise ValueError('UV 在 0–1 范围内没有足够面积，请选择正确的面部 UV 层。')
    conflict = float(((upper - lower) > 0.10).sum() / count)
    if conflict > 0.035:
        raise ValueError(f'约 {conflict:.0%} 的 UV 重叠且左右阈值冲突。镜像半脸请选「自动识别」或「半脸对开」，其他重叠可新增独立正投影 UV。')
    result = upper.reshape(resolution, resolution)
    flipped = result[:, ::-1]
    paired = (result >= 0) & (flipped >= 0)
    # Mirroring an arbitrary atlas would fetch unrelated islands. In that
    # case use the complementary angle at the same texel on the opposite side.
    # A continuous UV island cut across the centre leaves two unpaired
    # half-islands by design. Fill their reverse addresses below even if
    # they exceed 10% of the map. Still check agreement wherever both exist.
    paired_count = int(paired.sum())
    symmetric = ((crossings > 0 or paired_count > count * 0.90) and
                 (not paired_count or np.mean(np.abs(result[paired] + flipped[paired] - 1)) < 0.125))
    # Some mirrored heads have separately unwrapped lip islands. Flipping U
    # then addresses empty atlas pixels. Populate only those missing samples
    # from the opposite base threshold BEFORE nose shaping and UV padding.
    missing = (result < 0) & (flipped >= 0) if symmetric else None
    if symmetric and missing.any():
        result[missing] = 1.0 - flipped[missing]
    # For right-hand light, only the left side enters shadow early. Flipping
    # U provides the other side. Writing a second, white lobe on a mirrored
    # chart would create a spurious isolated highlight in backlight.
    for pixels, delta in wing_samples:
        dark = delta < 0
        np.minimum.at(upper, pixels[dark], 0.5 + delta[dark])
        if symmetric:
            # A singly mapped right wing needs a dark threshold at the
            # reflected address, never a bright island on its lit side.
            opposite = pixels + resolution - 1 - 2 * (pixels % resolution)
            absent = (delta > 0) & missing.ravel()[opposite]
            np.minimum.at(upper, opposite[absent], 0.5 - delta[absent])
        else:
            # The legacy complementary sampler reads 1-gray at the same UV.
            # Store its opposite-side threshold too on asymmetric charts.
            bright = delta > 0
            np.maximum.at(upper, pixels[bright], 0.5 + delta[bright])
    stats = dict(coverage=count / total, conflict=conflict, symmetric=bool(symmetric), crossings=crossings,
                 detected=face.detected, nose_height=(face.nose_y - face.bottom) / face.height)
    return _pad(result, max(5, resolution // 96)), stats
