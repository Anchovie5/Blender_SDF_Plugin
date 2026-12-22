"""Blender 5.2 nose-wing regression. Use -- --miku for the folded fixture.
Run in a fresh background process; --cached accepts a separated test scene.
"""
import math
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import import_fixture, OUT, ROOT

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as addon
else:
    import face_sdf as addon
    addon.register()
miku = '--miku' in sys.argv
if '--cached' not in sys.argv:
    import_fixture('racingmiku2021private1.2.pmx' if miku else '曳尔沐.pmx')
name = 'miku' if miku else 'elyms'
face = bpy.data.objects['005_脸' if miku else '005_面']
bpy.ops.object.select_all(action='DESELECT')
face.select_set(True)
bpy.context.view_layer.objects.active = face
scene = bpy.context.scene
s = face.face_sdf
assert not s.wing and s.rembrandt
s.size = '1024'
cam = bpy.data.cameras.new('Nose test')
scene.camera = bpy.data.objects.new('Nose test', cam)
scene.collection.objects.link(scene.camera)
scene.camera.location = (0, -0.76, 1.4224 if miku else 1.5275)
scene.camera.rotation_euler = (math.pi / 2, 0, 0)
cam.type = 'ORTHO'
cam.ortho_scale = 0.1608 if miku else 0.1396
scene.render.resolution_x = 512
scene.render.resolution_y = 224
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
for obj in scene.objects:
    if obj.type == 'MESH':
        obj.hide_render = obj != face


def bake(wing, cheek):
    s.wing, s.rembrandt = wing, cheek
    assert bpy.ops.face_sdf.bake() == {'FINISHED'}
    assert s.image['face_sdf_half'] == miku and s.side == 'MIRROR'
    assert s.image['face_sdf_wing'] == wing and s.rembrandt == cheek
    addon.shader.active_group(face.active_material).inputs['遮罩预览'].default_value = 1
    return s.image


def render(degrees, pitch=55):
    s.sun.rotation_euler = (math.radians(pitch), 0, math.radians(degrees))
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / f'{name}_nose_mask.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    buf = bpy.data.images.load(scene.render.filepath, check_existing=False)
    buf.colorspace_settings.name = 'Non-Color'
    pixels = np.empty((224, 512, 4), dtype=np.float32)
    buf.pixels.foreach_get(pixels.ravel())
    bpy.data.images.remove(buf)
    return np.rint(pixels[:, :, 0] * 255).astype(np.int16)


# Both independent switches, including legacy maps with no nose metadata.
old = bake(False, True)
baseline = ROOT / 'examples' / ('Miku-Face-SDF-1.3.png' if miku else 'Elyms-Face-SDF-1.1.png')
if baseline.exists():
    assert old.packed_file.data == baseline.read_bytes()
for key in list(old.keys()):
    if key.startswith('face_sdf_wing'):
        del old[key]
s.wing_size, s.wing_stretch = 1.25, 0.8
s.wing_vertical, s.wing_horizontal, s.wing_start = -1.5, 2.0, 40
custom = bake(True, False)
s.image = old
assert not s.wing and s.wing_size == s.wing_stretch == 1 and s.wing_start == 25
s.image = custom
assert not s.rembrandt and s.wing
assert np.allclose((s.wing_size, s.wing_stretch, s.wing_vertical, s.wing_horizontal, s.wing_start),
                   (1.25, 0.8, -1.5, 2, 40))
s.image = old
near = np.s_[86:136, 222:290]
for engine in ('BLENDER_EEVEE', 'CYCLES'):
    scene.render.engine = engine
    masks = {}
    for wing, cheek in ((False, False), (True, False), (False, True), (True, True)):
        image = bake(wing, cheek)
        masks[wing, cheek] = render(70)
        if not wing and cheek:
            assert image.packed_file.data == old.packed_file.data
            front, rear = render(0), render(120)
    diff = masks[False, True] - masks[True, True]
    assert (diff > 100).sum() > 70 and diff.min() >= 0
    assert np.array_equal(diff, masks[False, False] - masks[True, False])
    assert (masks[True, True] - masks[True, False] > 100).sum() > 200
    assert (diff[near] > 100).sum() == (diff > 100).sum()
    assert np.array_equal(front, render(0)) and np.array_equal(rear, render(120))
    assert np.array_equal(masks[True, True], render(70, 25))
    assert np.array_equal(masks[True, True], render(70, 80))
    areas = [int((render(d)[near] < 128).sum()) for d in (0, 15, 35, 50, 70)]
    assert areas[0] == areas[1] == 0 < areas[2] < areas[3] < areas[4], areas
    swapped = render(-70)[near]
    assert (swapped[:, 34:] < 128).sum() > 70 and not (swapped[:, :34] < 128).any()
    print('NOSE', name, engine, 'areas 0/15/35/50/70', areas, 'switches, pitch and backlight OK')

png = OUT / f'{name}_nose.png'
assert bpy.ops.face_sdf.export_map(filepath=str(png)) == {'FINISHED'}
assert png.read_bytes() == s.image.packed_file.data
assert bpy.ops.face_sdf.open_map(filepath=str(png)) == {'FINISHED'}
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
reloaded = render(70)
error = np.abs(masks[True, True] - reloaded)
print('RELOAD', name, 'max', error.max(), 'count', np.count_nonzero(error),
      'nose', error[near].max(), 'positions', np.argwhere(error)[:10])
# The PNG bytes above and the nose itself must match exactly. Allow one
# quantization step elsewhere in the 8-bit render across material rebuilds.
assert error[near].max() == 0 and error.max() <= 1
assert bpy.ops.face_sdf.restore() == {'FINISHED'}
print('NOSE_PASSED', name, 'settings, old maps, PNG roundtrip and restore')
