"""Synthetic geometry / UV tests, run with Blender 5.2 -b --factory-startup."""
from pathlib import Path
import sys
import bpy
import numpy as np

assert bpy.app.background

if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as a
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import face_sdf as a


def test_landmarks():
    # A deliberately taller forehead must not win over the opposing normals
    # on the nose. Move the tip both vertically and horizontally.
    _nose_tip, _threshold, Face = a.field._nose_tip, a.field._threshold, a.field.Face
    y, x = np.indices((400, 400)) + 0.5
    plane = np.zeros_like(x)
    valid = np.ones_like(plane, dtype=bool)
    mid, base, detected = _nose_tip(plane, valid, 320, 40, 320)
    assert not detected and mid == 200 and base == 152
    for tip_x, tip_y in [(200, 130), (209, 180), (193, 156)]:
        nose = 30 * np.exp(-((x-tip_x)/12)**2 - ((y-tip_y)/18)**2)
        head = 52 * np.exp(-((x-200)/90)**2 - ((y-280)/45)**2)
        cx, cy, detected = _nose_tip(head + nose, valid, 320, 40, 320)
        assert detected and abs(cx-tip_x) < 2 and abs(cy-tip_y) < 2, (cx, cy, detected)
    face = Face(320, 320, 40, mid, base, False, 1.70)
    smooth = _threshold(face, x, y, 0.9, 0, 0, 0)
    assert np.all(np.diff(smooth, axis=1) >= 0)
    normal = _threshold(face, x, y, 0.9, 1, 0, 0)
    assert np.max(np.abs(normal + normal[:, ::-1] - 1)) < 1e-10
    # Offsets move the bright island; both sides of the signed map change.
    def island(image):
        ry, rx = np.nonzero((image > 70 / 180) & (x < 157))
        return len(ry), np.mean(ry), np.mean(rx)
    area, sy, sx = island(normal)
    smaller, oy, ox = island(_threshold(face, x, y, 0.9, 0.7, 0.03, 0.03))
    assert 0 < smaller < area and oy > sy + 5 and ox < sx - 5
    print('CHECK shifted noses, flat fallback, complementary map, size and offsets passed')

    # 10% of a 320-pixel face moves the main arc up by exactly 32 rows.
    raised = _threshold(face, x, y, 0.9, 0, 0, 0, sphere_z=0.10)
    assert np.allclose(raised[32:], smooth[:-32], atol=1e-10, rtol=0)
    taller = _threshold(face, x, y, 0.9, 0, 0, 0, sphere_height=1.5)
    assert taller[85, 270] < smooth[85, 270]
    assert abs(taller[200, 270] - smooth[200, 270]) < 1e-5
    # The triangle's location is still nose-relative, not sphere-relative.
    adjusted = _threshold(face, x, y, 0.9, 1, 0, 0, sphere_z=0.15, sphere_height=0.9)
    assert np.array_equal(island(adjusted), island(normal))
    for z in (-0.5, 0.5):
        for h in (0.25, 2.5):
            for spacing in (-0.18, 0.30):
                values = _threshold(face, x, y, 0.9, 1.6, 0, spacing, sphere_z=z, sphere_height=h)
                assert np.isfinite(values).all() and 0 < values.min() < values.max() < 1
                assert np.allclose(values + values[:, ::-1], 1)
                assert (values[:, :200] <= 0.5).all() and (values[:, 200:] >= 0.5).all()
    print('CHECK independent sphere height and center, nose anchoring and new limits passed')


def test_nose_shadow():
    # A planar synthetic face uses the documented 35% fallback. The same
    # shape must work on a symmetric chart and a shifted, asymmetric atlas.
    from dataclasses import replace
    xyz = np.array([[[-1, -1, 0], [1, -1, 0], [1, 1, 0]],
                    [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]], dtype=float)
    uv = (xyz[:, :, :2] + 1) * 0.5
    nose = a.field.NoseShadow(enabled=True)

    def bake(config, triangle=1.0, chart=uv):
        return a.field.bake(xyz, chart, 512, triangle_size=triangle, nose=config)

    off = replace(nose, enabled=False)
    base, _ = bake(off)
    on, info = bake(nose)
    assert info['symmetric'] and not info['detected']
    assert np.array_equal(base, bake(replace(off, size=1.9, start=60))[0])
    assert np.all(on <= base) and np.array_equal(on[:, 256:], base[:, 256:])
    assert np.allclose(base - on, bake(off, 0)[0] - bake(nose, 0)[0])
    assert np.all(on[:, 255:257] == base[:, 255:257])
    assert np.isfinite(on).all() and 0 < on.min() < on.max() < 1

    def footprint(field, angle):
        return np.nonzero((field < angle / 180) & (base >= angle / 180))

    counts = [len(footprint(on, d)[0]) for d in (0, 15, 35, 50, 70, 90, 125, 180)]
    assert counts[0] == counts[1] == 0 < counts[2] < counts[3] < counts[4]
    assert counts[5:] == [0, 0, 0]
    y, x = footprint(on, 50)
    assert x.mean() < 256 and y.mean() < 180
    assert len(footprint(bake(replace(nose, start=60))[0], 50)[0]) == 0
    assert len(footprint(bake(replace(nose, size=1.5))[0], 50)[0]) > len(y) * 1.8
    tall, _ = footprint(bake(replace(nose, stretch=1.6))[0], 50)
    assert np.ptp(tall) > np.ptp(y)
    moved = bake(replace(nose, vertical=0.03, horizontal=0.03))[0]
    my, mx = footprint(moved, 50)
    assert np.allclose((my.mean() - y.mean(), x.mean() - mx.mean()), (15.36, 15.36), atol=1)
    atlas = uv * [0.5, 1]
    orig, _ = bake(off, chart=atlas)
    shifted, stats = bake(nose, chart=atlas)
    assert not stats['symmetric']
    diff = shifted[:, :256] - orig[:, :256]
    assert diff.min() < -0.2 and np.allclose(diff, -diff[:, ::-1], atol=1e-6)
    # Depth test: the back of the head has no nose even at identical XY.
    face = a.field.Face(100, 100, 0, 50, 35, True, gain=1.7, nose_depth=70)
    index, values = a.field._nose_wing(face, np.array([47.6, 47.6]), np.array([34.2, 34.2]),
                                       np.array([70., 0.]), nose)
    assert list(index) == [0] and np.isclose(0.5 + values[0], nose.start / 180)
    print('CHECK nose wedge, growth, offsets, triangle independence, backlight and atlas', counts)


def test_mixed_uv():
    # A folded face plus a small, separately charted mouth. Each lip's
    # reflected U address is empty, well beyond the ordinary padding radius.
    def rect(x0, x1, y0, y1):
        return np.array([[[x0, y0], [x1, y0], [x1, y1]],
                         [[x0, y0], [x1, y1], [x0, y1]]], dtype=float)

    half = rect(0, 1, -1, 1)
    lip = rect(0.02, 0.2, -0.65, -0.53)
    points = np.concatenate((half, half * [-1, 1], lip, lip * [-1, 1]))
    xyz = np.dstack((points, np.zeros(points.shape[:2])))
    skin = rect(0.01, 0.99, 0.24, 0.99)
    uv = np.concatenate((skin, skin, rect(0.22, 0.36, 0.04, 0.16), rect(0.68, 0.82, 0.04, 0.16)))
    center = a.field.half_center(xyz, uv)
    assert center == 0
    packed = a.field.pack_halves(xyz, uv, center)
    for size in (512, 1024):
        values, stats = a.field.bake(xyz, packed, size)
        assert stats['symmetric'] and stats['conflict'] == 0
        for index in (4, 6):
            u, v = (packed[index].mean(axis=0) * size).astype(int)
            direct, reverse = values[v, u], values[v, size - 1 - u]
            assert min(direct, reverse) > 0.3 and np.isclose(direct + reverse, 1)
            assert (direct > 0.5) == (index == 4)
        assert values[0, 0] == 0  # untouched background
    print('CHECK mixed mirror + unpaired lip charts: both light directions')


def test_virtual_cut():
    # One off-centre vertex on the plane vs. two true edge intersections,
    # in both windings. Each independent UV chart has its own affine map.
    field = a.field
    plane = 3.0
    for x in (3.0, 2.6, 3.4):
        for reverse in (False, True):
            p = np.array([[2., 0., .4], [4.5, .25, .2], [x, 1., -.6]])
            if reverse:
                p = p[::-1]
            xyz = np.stack((p, p))
            uv = xyz[:, :, :2] * [.1, .3]
            uv[1] += [.43, .4]
            xyz.flags.writeable = uv.flags.writeable = False
            q, w, count = field.split_crossings(xyz, uv, plane)
            n = 2 if x == plane else 3
            assert count == 2 and len(q) == len(w) == 2 * n
            left = q[:, :, 0].max(1) <= plane
            right = q[:, :, 0].min(1) >= plane
            assert np.all(left ^ right) and left.any() and right.any()
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            areas = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            assert (areas @ normal > 0).all()
            assert np.allclose(areas[:n].sum(0), normal) and np.allclose(areas[n:].sum(0), normal)
            assert np.allclose((q - p[0]) @ normal, 0)
            assert np.allclose(w[:n], q[:n, :, :2] * [.1, .3])
            assert np.allclose(w[n:], w[:n] + [.43, .4])
            packed = field.pack_halves(q, w, plane)
            assert packed[left, :, 0].max() < .5 < packed[right, :, 0].min()
            # Already split: a second pass must be a no-op.
            same, coords, count = field.split_crossings(q, w, plane)
            assert same is q and coords is w and count == 0

    # A shared, folded chart and a wide centre strip, beyond the old 90%
    # pairing heuristic. Both signs of light must cover the complete strip.
    tri = np.array([[[0., -1, 0], [1, -1, 0], [1, 1, 0]],
                    [[0., -1, 0], [1, 1, 0], [0, 1, 0]]])
    cheek = tri * [.9, 1, 1] + [.1, 0, 0]
    strip = tri * [.2, 1, 1] - [.1, 0, 0]
    xyz = np.concatenate((cheek, cheek * [-1, 1, 1], strip))
    chart = tri[:, :, :2] * [.70, .45] + [.02, .5]
    uv = np.concatenate((chart, chart, tri[:, :, :2] * [.21, .45] + [.76, .5]))
    center = field.half_center(xyz, uv)
    assert center == field.half_center(xyz, uv, 'HALF') == 0
    assert field.half_center(xyz, uv, 'DIRECT') is None
    baked, info = field.bake(xyz, uv, 512, half_plane=center, triangle_size=0)
    assert info['crossings'] == 2 and info['symmetric'] and info['conflict'] == 0
    for dx in (-.08, -.02, .02, .08):
        u = field.HALF_OFFSET + field.HALF_WIDTH * (.865 + dx * 1.05)
        i = int((u if dx > 0 else 1-u) * 512)
        assert np.isclose(baked[256, i] + baked[256, 511-i], 1)
        assert (baked[256, i] > .5) == (dx > 0)
    print('CHECK virtual cut: both windings, exact centre, area, UV seams and reflected samples')


test_landmarks()
test_nose_shadow()
test_mixed_uv()
test_virtual_cut()
if '--installed' not in sys.argv:
    a.register()
assert bpy.types.FSDF_PT_about.bl_parent_id == 'FSDF_PT_panel'
bpy.ops.object.select_all(action='DESELECT')
mesh = bpy.data.meshes.new('Folded')
verts = [(x, x*x*0.5, z) for z in (-1, 0, 1) for x in (-1, 0, 1)]
faces = [(i, i+1, i+4, i+3) for i in (0, 1, 3, 4)]
mesh.from_pydata(verts, [], faces)
o = bpy.data.objects.new('Folded', mesh)
bpy.context.scene.collection.objects.link(o)
bpy.context.view_layer.objects.active = o
o.select_set(True)
s = o.face_sdf
s.size = '512'
# One-click apply to a mesh with zero materials and missing UVs.
assert bpy.ops.face_sdf.project_uv() == {'FINISHED'}
assert len(mesh.uv_layers) == 1
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.image['face_sdf_side'] == 'MIRROR'
assert bpy.ops.face_sdf.restore() == {'FINISHED'} and len(o.material_slots) == 0
# Deliberately fold left and right onto the same UV range.
original = mesh.uv_layers[0]
original.name = 'Fold'
s.uv_name = original.name
for loop in mesh.loops:
    x, y, z = verts[loop.vertex_index]
    original.uv[loop.index].vector = (abs(x), (z+1)*0.5)


def uvs(index):
    return [item.vector[:] for item in mesh.uv_layers[index].uv]


folded = uvs(0)
try:
    a.images.generate(o, original, '-Y', 512, 0.56, uv_layout='DIRECT')
    raise AssertionError('conflicting UV not detected')
except ValueError as e:
    assert '重叠' in str(e), e
    print('CHECK strict mode rejected folded UV', e)
# Auto mode unfolds a real mirror, without allocating a layer or modifying UVs.
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.image['face_sdf_half'] and s.image['face_sdf_conflict'] == 0
assert a.shader.active_group(o.active_material)['face_sdf_half']
assert len(mesh.uv_layers) == 1 and folded == uvs(0)
assert bpy.ops.face_sdf.restore() == {'FINISHED'}
xyz, coords = a.images.extract(o, original, '-Y')
center = a.field.half_center(xyz, coords)
assert center == 0
assert np.allclose(a.field.half_center(xyz + np.array([4, 2, 0]), coords), 4)
assert a.field.half_center(xyz, coords * 0.35 + 0.31) == 0
# A top/bottom flip on only one side puts unrelated points on the same UVs.
wrong = coords.copy()
negative = xyz[:, :, 0].mean(axis=1) < 0
wrong[negative, :, 1] = 1 - wrong[negative, :, 1]
assert a.field.half_center(xyz, wrong) is None
try:
    a.field.bake(xyz, wrong, 512)
    raise AssertionError('unrelated overlap accepted')
except ValueError as e:
    assert '重叠' in str(e)
# A chart placed on one half of an atlas is not necessarily a folded face.
ordinary = coords.copy()
ordinary[:, :, 0] = (xyz[:, :, 0] + 1) * 0.23
assert a.field.half_center(xyz, ordinary) is None
assert a.field.half_center(xyz, coords, 'DIRECT') is None
print('CHECK folded vs unrelated overlap, translated center and sub-atlas passed')
assert bpy.ops.face_sdf.project_uv() == {'FINISHED'}
assert s.uv_name == mesh.uv_layers[1].name and mesh.uv_layers.active_index == 0
assert mesh.uv_layers[0].active_render and folded == uvs(0)
# A second object with a shared mesh must not see a material replacement.
mat = bpy.data.materials.new('shared source')
mesh.materials.append(mat)
other = o.copy()
bpy.context.collection.objects.link(other)
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.image['face_sdf_side'] == 'MIRROR'
first = s.image.packed_file.data
assert other.active_material == mat and o.active_material != mat
s.swap = True
s.invert = True
s.side = 'COMPLEMENT'
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert s.swap and s.invert and s.side == 'COMPLEMENT'
assert bpy.ops.face_sdf.restore() == {'FINISHED'} and o.active_material == mat
# Same UV, different depth profile -> different directional field.
mesh.vertices[4].co.y = -0.4
mesh.update()
assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
assert s.image.packed_file.data != first
# A displaced island must not sample the adjacent atlas half.
for item in mesh.uv_layers[1].uv:
    item.vector.x *= 0.44
slot = o.material_slots[0]
slot.link = 'OBJECT'
local = bpy.data.materials.new('original object-linked material')
slot.material = local
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.side == 'COMPLEMENT'
assert bpy.ops.face_sdf.restore() == {'FINISHED'}
assert o.material_slots[0].link == 'OBJECT' and o.active_material == local
assert mat == other.active_material
assert not any(m.get(a.shader.MARK) for m in bpy.data.materials)
assert not any(g.get(a.shader.MARK) for g in bpy.data.node_groups)
print('CHECK projection, missing UV, shared data, object-linked restore, geometry sensitivity and asymmetric UV passed')
if '--installed' not in sys.argv:
    a.unregister()
