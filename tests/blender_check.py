"""Run inside a disposable Blender 5.2 --background --factory-startup process.
Default: fresh PMX import with MMD Tools. Optional: pass a cached .blend + -- --cached.
"""
import math
from pathlib import Path
import sys
import numpy as np
import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import import_fixture, ROOT, OUT

if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as addon
else:
    import face_sdf as addon
    addon.register()

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
if '--cached' not in sys.argv:
    import_fixture()


def select_face():
    o = bpy.data.objects['005_面']
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    return o


def settings_for_render(scene):
    scene.render.resolution_x = scene.render.resolution_y = 256
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = True
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = 'Standard'
    scene.eevee.taa_render_samples = 8
    scene.cycles.samples = 2
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    cam = bpy.data.cameras.new('SDF QA')
    scene.camera = bpy.data.objects.new('SDF QA', cam)
    scene.collection.objects.link(scene.camera)
    scene.camera.location = (0, -0.75, 1.555)
    scene.camera.rotation_euler = (math.pi / 2, 0, 0)
    cam.type = 'ORTHO'
    cam.ortho_scale = 0.21
    for o in scene.objects:
        if o.type == 'MESH':
            o.hide_render = o != face


def evaluated_yaw():
    bpy.context.view_layer.update()
    active = face.evaluated_get(bpy.context.evaluated_depsgraph_get())
    group = addon.shader.active_group(active.active_material)
    assert group['face_sdf_bone'] == '頭'
    return tuple(math.degrees(group.inputs[k].default_value) for k in ('太阳方位', '面部方位'))


def sample(pitch, yaw, name):
    s.sun.rotation_euler = (math.radians(pitch), 0, math.radians(yaw))
    v, f = evaluated_yaw()
    assert abs(abs(v) - abs(yaw)) < 0.002 and abs(f) < 0.002, (v, f)
    path = str(OUT / (sc.render.engine + '_' + name + '.png'))
    sc.render.filepath = path
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    a = np.empty((256, 256, 4), dtype=np.float32)
    img.pixels.foreach_get(a.ravel())
    bpy.data.images.remove(img)
    return np.rint(255 * a).astype(np.int16)


def arc_error(mask):
    # In the frontal 256px camera, scan from the centre to the first shadow.
    # Ignore transparent edges and the outer, disconnected light triangle.
    band = mask[45:208, 72:128]
    color, alpha = band[..., 0], band[..., 3]
    edges = (color[:, :-1] < 128) & (color[:, 1:] >= 128)
    edges &= (alpha[:, :-1] > 245) & (alpha[:, 1:] > 245)
    y = np.flatnonzero(edges.any(axis=1))
    assert len(y) >= 135
    x = edges.shape[1] - 1 - edges[y, ::-1].argmax(axis=1)
    offset = (128 - color[y, x]) / (color[y, x+1] - color[y, x])
    # On an ellipse the squared horizontal displacement is quadratic in y.
    distance = 128 - (72 + x + 0.5 + offset)
    fit = np.polyval(np.polyfit(y, distance ** 2, deg=2), y)
    residual = np.sqrt(np.mean((distance - np.sqrt(fit.clip(0))) ** 2))
    return float(residual)


def triangle_area(mask):
    # This rectangle is entirely on the shadow side at 70° and beyond.
    return int((mask[78:106, 80:104, 0] > 127).sum())


def verify_engine(engine):
    sc.render.engine = engine
    front = sample(55, 0, 'front')
    back = sample(55, 180, 'back')
    left = sample(35, -70, 'left')
    right = sample(35, 70, 'right')
    raised = sample(80, 70, 'raised')
    opaque = front[..., 3] == 255
    assert opaque.sum() > 15000
    l = opaque & (np.arange(256) < 105)
    r = opaque & (np.arange(256) > 150)
    means = [round(float(a[..., 0][mask].mean()), 2) for a, mask in (
        (front, opaque), (back, opaque), (left, l), (left, r), (right, l), (right, r))]
    diff = np.abs(right - raised)
    print('CHECK', engine, 'opaque', int(opaque.sum()), 'front/back/L_l/L_r/R_l/R_r', means,
          'pitch_delta_max', int(diff.max()), 'changed_pixels', int(np.any(diff, axis=2).sum()))
    assert means[0] >= 254 and means[1] <= 1
    assert means[2] > means[3] + 100 and means[5] > means[4] + 100
    assert diff.max() <= 1
    err = arc_error(right)
    reverse = left[:, ::-1]
    assert err < 0.65 and arc_error(reverse) < 0.65
    assert triangle_area(right) > 55 and triangle_area(reverse) > 55
    assert abs(triangle_area(right) - triangle_area(reverse)) < 10
    count = [triangle_area(right)] + [triangle_area(sample(35, a, f'sweep_{a}'))
                                     for a in (74, 78, 82, 90)]
    print('CHECK', engine, 'arc fit RMS px', round(err, 3), 'island 70/74/78/82/90', count)
    assert all(a > b for a, b in zip(count, count[1:])) and count[-1] == 0
    return right


face = select_face()
sc = bpy.context.scene
s = face.face_sdf
source = face.active_material
other = bpy.data.objects['011_眉睫']
other_material = other.active_material
orig_nodes = list(source.node_tree.nodes.keys())
initial_suns = len([l for l in bpy.data.lights if l.type == 'SUN'])
assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
assert face.active_material == source and s.sun is None
img = s.image
assert img.packed_file and img.colorspace_settings.is_data and img.size[:] == (1024, 1024)
assert img['face_sdf_conflict'] == 0 and s.side == 'MIRROR'
assert img['face_sdf_detected'] and 0.32 < img['face_sdf_nose_height'] < 0.35
baseline = ROOT / 'examples' / 'Elyms-Face-SDF-1.1.png'
if baseline.exists():
    assert img.packed_file.data == baseline.read_bytes()
# Simulate selecting a pre-1.2 packed image after a customized bake.
for key in ('face_sdf_sphere_z', 'face_sdf_sphere_height'):
    del img[key]
s.sphere_z, s.sphere_height, s.spacing = -12.5, 135, 18
assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
custom = s.image
assert custom.packed_file.data != img.packed_file.data
assert custom['face_sdf_nose_height'] == img['face_sdf_nose_height']
s.image = img
assert (s.sphere_z, s.sphere_height, s.spacing) == (0, 100, 0)
s.image = custom
assert (s.sphere_z, s.sphere_height, s.spacing) == (-12.5, 135, 18)
s.image = img
print('CHECK sphere Z settings and pre-1.2 map fallback passed')
print('CHECK image', img.type, img.size[:], img.depth, 'UV', s.uv_name, 'coverage', img['face_sdf_coverage'])
path = OUT / 'test_sdf.png'
assert bpy.ops.face_sdf.export_map(filepath=str(path)) == {'FINISHED'}
assert path.read_bytes() == img.packed_file.data and path.read_bytes()[24:26] == bytes([16, 0])
assert bpy.ops.face_sdf.bake(apply_now=True) == {'FINISHED'}
assert s.image != img and s.image.packed_file.data == img.packed_file.data
assert s.sun.data.type == 'SUN' and not s.sun.data.energy
assert len([l for l in bpy.data.lights if l.type == 'SUN']) == initial_suns + 1
assert face.material_slots[0].link == 'OBJECT' and face.data.materials[0] == source
assert other.active_material == other_material and list(source.node_tree.nodes.keys()) == orig_nodes
assert addon.shader.active_group(face.active_material)
assert bpy.ops.face_sdf.angle(degrees=-65) == {'FINISHED'}
assert abs(evaluated_yaw()[0] + 65) < 0.002
for pitch in (0, 0.01, 15, 60, 90, 160, 180):
    s.sun.rotation_euler = (math.radians(pitch), 0, math.radians(-67))
    assert abs(evaluated_yaw()[0] + 67) < 0.002, (pitch, evaluated_yaw())
arm = face.find_armature()
bone = arm.pose.bones['頭']
old_basis = bone.matrix_basis.copy()
rot = Matrix.Rotation(math.radians(32), 4, 'Z')
m = bone.matrix.copy()
bone.matrix = Matrix.Translation(m.translation) @ rot @ Matrix.Translation(-m.translation) @ m
assert abs(evaluated_yaw()[1] - 32) < 0.02, evaluated_yaw()
bone.matrix_basis = old_basis
assert abs(evaluated_yaw()[1]) < 0.002
print('CHECK head tracking, zenith fallback and pivot angles passed')
settings_for_render(sc)
addon.shader.active_group(face.active_material).inputs['遮罩预览'].default_value = 1
reference = verify_engine('CYCLES')
if '--skip-eevee' not in sys.argv:
    verify_engine('BLENDER_EEVEE')
sc.render.engine = 'CYCLES'
# The light island is actually encoded in the map, not baked on the model or
# hard-wired into the shader. Re-baking without it preserves the smooth arc.
s.rembrandt = False
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
plain = sample(35, 70, 'no_triangle')
assert triangle_area(plain) == 0 and arc_error(plain) < 0.65
s.rembrandt = True
legacy = ROOT / 'examples' / 'Elyms-Face-SDF.png'
if legacy.exists():
    assert bpy.ops.face_sdf.open_map(filepath=str(legacy)) == {'FINISHED'}
    assert bpy.ops.face_sdf.apply() == {'FINISHED'}
    previous = sample(35, 70, 'v1_0')
    print('CHECK 70 deg arc fit RMS px: v1.0', round(arc_error(previous), 3),
          'current', round(arc_error(reference), 3))
    assert arc_error(previous) > arc_error(reference) * 4
# User-provided SDF already in the blend: never change another image's colorspace.
original_file = bpy.data.images.load(str(path), check_existing=False)
original_file.colorspace_settings.name = 'sRGB'
s.image = original_file
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert original_file.colorspace_settings.name == 'sRGB' and s.image != original_file
assert s.image.colorspace_settings.is_data
assert np.array_equal(reference, sample(35, 70, 'data_copy'))
# User-provided SDF loaded from the file chooser, alternate channel and options.
assert bpy.ops.face_sdf.open_map(filepath=str(path)) == {'FINISHED'}
assert s.image.colorspace_settings.is_data
s.channel = 'G'
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert np.array_equal(reference, sample(35, 70, 'file'))
s.swap = True
s.side = 'COMPLEMENT'
s.curve = 'COS'
s.invert = True
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert len([m for m in bpy.data.materials if m.get(addon.shader.MARK)]) == 1
assert len([g for g in bpy.data.node_groups if g.get(addon.shader.MARK)]) == 1
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.channel == 'R' and not s.swap and not s.invert and s.curve == 'ANGLE'
assert np.array_equal(reference, sample(35, 70, 'regenerated'))
print('CHECK file, shared color image, repeated apply and independent material passed')
sc.render.filepath = '//'
save_path = str(OUT / 'roundtrip.blend')
assert bpy.ops.wm.save_as_mainfile(filepath=save_path, compress=True) == {'FINISHED'}
assert bpy.ops.wm.open_mainfile(filepath=save_path) == {'FINISHED'}
face = select_face()
sc, s = bpy.context.scene, face.face_sdf
assert s.image.packed_file and s.image.packed_file.data == path.read_bytes()
assert np.array_equal(reference, sample(35, 70, 'roundtrip'))
assert bpy.ops.face_sdf.restore() == {'FINISHED'}
assert face.active_material.name == '面' and face.material_slots[0].link == 'DATA'
assert not any(m.get(addon.shader.MARK) for m in bpy.data.materials)
assert not any(g.get(addon.shader.MARK) for g in bpy.data.node_groups)
print('CHECK save, re-open and restore passed')
if '--installed' not in sys.argv:
    addon.unregister()
print('FACE_SDF_TESTS_PASSED')
