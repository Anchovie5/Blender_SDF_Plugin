"""Real half-face regression. Run in a fresh Blender 5.2 background process.
Local test model: 野餐式2021赛车初音休闲服 / Crypton Future Media, INC.
"""
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import import_fixture, OUT

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as addon
else:
    import face_sdf as addon
    addon.register()
if '--cached' not in sys.argv:
    import_fixture('racingmiku2021private1.2.pmx')


def select_face():
    obj = bpy.data.objects['005_脸']
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def original_data(obj):
    mesh = obj.data
    layers = []
    for layer in mesh.uv_layers:
        buf = np.empty(len(mesh.loops) * 2, np.float32)
        layer.uv.foreach_get('vector', buf)
        layers.append((layer.name, layer.active, layer.active_render, buf.tobytes()))
    return layers, list(mesh.shape_keys.key_blocks.keys()), [n.vector[:] for n in mesh.corner_normals]


def render(label, yaw, pitch=35):
    s.sun.rotation_euler = (math.radians(pitch), 0, math.radians(yaw))
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / ('fold_' + scene.render.engine + '_' + label + '.png'))
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    img = bpy.data.images.load(scene.render.filepath, check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    a = np.empty((356, 356, 4), np.float32)
    img.pixels.foreach_get(a.ravel())
    bpy.data.images.remove(img)
    return np.rint(a * 255).astype(np.int16)


def check_lighting(engine):
    scene.render.engine = engine
    left, front, right = render('left', -70), render('front', 0), render('right', 70)
    high = render('high', 70, 80)
    back = render('back', 180)
    middle = render('side', 90)
    valid = front[..., 3] == 255
    assert valid.sum() > 30000 and front[..., 0][valid].mean() > 254 and back[..., 0][valid].mean() < 1
    a, b = valid & (np.arange(356) < 139), valid & (np.arange(356) > 216)
    levels = [round(float(m[..., 0][mask].mean()), 2) for m, mask in
              ((left, a), (left, b), (right, a), (right, b))]
    assert levels[0] > 248 and levels[3] > 248 and max(levels[1:3]) < 10, levels
    assert np.abs(right - high).max() <= 1
    # Nose seam at grazing light, and the small white islands in the shadows.
    assert middle[75:290, 170:175, 0].mean() < 8
    assert middle[75:290, 181:186, 0].mean() > 244
    islands = [int(np.count_nonzero(mask[89:118, 111:139, 0] > 127))
               for mask in (right, left[:, ::-1])]
    assert min(islands) > 100 and abs(islands[0]-islands[1]) < 15, islands
    print('CHECK', engine, 'left/right means', levels, 'pitch changed',
          int((right != high).any(axis=2).sum()), 'triangle', islands)
    return right


face = select_face()
s = face.face_sdf
before = original_data(face)
source = face.active_material
assert s.uv_layout == 'AUTO' and len(before[0]) == 5 and len(before[1]) == 33
try:
    addon.images.generate(face, face.data.uv_layers.active, '-Y', 1024, s.style, uv_layout='DIRECT')
    raise AssertionError('unfolded baseline should fail')
except ValueError as exc:
    assert '92%' in str(exc), exc
    print('CHECK baseline', exc)
assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
assert s.sun is None and face.active_material == source and s.image['face_sdf_half']
assert s.image['face_sdf_conflict'] == 0 and s.side == 'MIRROR' and s.uv_name == 'UVMap'
assert s.image['face_sdf_detected']
file = OUT / 'half.png'
assert bpy.ops.face_sdf.export_map(filepath=str(file)) == {'FINISHED'}
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.image.packed_file.data == file.read_bytes()
group = addon.shader.active_group(face.active_material)
assert group['face_sdf_half'] and group['face_sdf_bone'] == '頭'
assert face.active_material.node_tree.nodes['mmd_base_tex'].image == source.node_tree.nodes['mmd_base_tex'].image
assert before == original_data(face)
print('CHECK auto', s.image['face_sdf_coverage'], 'conflict', s.image['face_sdf_conflict'])
group.inputs['遮罩预览'].default_value = 1
scene = bpy.context.scene
scene.render.resolution_x = scene.render.resolution_y = 356
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.render.film_transparent = True
scene.render.dither_intensity = 0
scene.view_settings.view_transform = 'Standard'
scene.cycles.samples = 3
scene.cycles.max_bounces = 2
scene.cycles.use_denoising = False
scene.eevee.taa_render_samples = 8
cam = bpy.data.cameras.new('Half UV inspection')
scene.camera = bpy.data.objects.new('Camera', cam)
scene.collection.objects.link(scene.camera)
scene.camera.location = (0, -0.76, 1.47)
scene.camera.rotation_euler = (math.pi / 2, 0, 0)
cam.type = 'ORTHO'
cam.ortho_scale = 0.23
for obj in scene.objects:
    if obj.type == 'MESH':
        obj.hide_render = obj != face
reference = check_lighting('CYCLES')
check_lighting('BLENDER_EEVEE')
scene.render.engine = 'CYCLES'
# A moving armature must not make the side selector slide across the face.
# Translate the head bone by 40 mm and move the orthographic camera with it.
arm = face.find_armature()
bone = arm.pose.bones['頭']
basis = bone.matrix_basis.copy()
base_head = bone.head.copy()
bone.matrix = Matrix.Translation((0.04, 0, 0)) @ bone.matrix
bpy.context.view_layer.update()
shift = bone.head - base_head
assert shift.x > 0.035, shift
scene.camera.location += shift
pose = render('moved', 70)
err = np.abs(pose[70:300, 93:263, 0] - reference[70:300, 93:263, 0]).mean()
print('CHECK head movement', shift[:], 'central error', float(err))
assert err < 2
scene.camera.location -= shift
bone.matrix_basis = basis
blink = face.data.shape_keys.key_blocks['まばたき']
blink.value = 1
expression = render('blink', 70)
assert (expression != reference).any() and expression[105:130, 200:235, 0].mean() > 240
blink.value = 0
bpy.context.view_layer.update()
# Round-trip a plain PNG with no Blender ID metadata, then re-bake, save/reopen.
assert bpy.ops.face_sdf.open_map(filepath=str(file)) == {'FINISHED'}
assert 'face_sdf_half' not in s.image
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert np.array_equal(render('reimport', 70), reference)
s.uv_layout = 'HALF'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert np.array_equal(render('forced', 70), reference)
s.uv_layout = 'AUTO'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert len([m for m in bpy.data.materials if m.get(addon.shader.MARK)]) == 1
assert len([g for g in bpy.data.node_groups if g.get(addon.shader.MARK)]) == 1
assert len([o for o in scene.objects if o.get('face_sdf_control')]) == 1
assert before == original_data(face)
path = str(OUT / 'half_reload.blend')
assert bpy.ops.wm.save_as_mainfile(filepath=path, compress=True) == {'FINISHED'}
assert bpy.ops.wm.open_mainfile(filepath=path) == {'FINISHED'}
scene, face = bpy.context.scene, select_face()
s = face.face_sdf
assert s.image['face_sdf_half'] and s.image.packed_file.data == file.read_bytes()
assert np.array_equal(render('reload', 70), reference)
assert bpy.ops.face_sdf.restore() == {'FINISHED'} and face.active_material.name == '脸'
assert original_data(face) == before and face.material_slots[0].link == 'DATA'
print('HALF_UV_PASSED 5 UV layers, shape keys, normals, blink, reimport, repeated bake, save, reload, restore')
