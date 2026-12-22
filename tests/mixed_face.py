"""Optional mixed-UV regression, 暁朱改変博麗霊夢 Ver2.0. No model is bundled."""
import argparse
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import import_fixture, OUT

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
parser = argparse.ArgumentParser()
parser.add_argument('--pmx', required=True, type=Path)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
import_fixture(str(args.pmx.resolve()))
import face_sdf as addon
addon.register()
scene = bpy.context.scene
obj = bpy.data.objects['005_顔']
bpy.ops.object.select_all(action='DESELECT')
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
s = obj.face_sdf
s.wing = s.rembrandt = True
scene.render.resolution_percentage = 100
scene.render.resolution_x, scene.render.resolution_y = 680, 480
scene.render.dither_intensity = 0
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.view_settings.view_transform = 'Standard'
scene.cycles.samples = 5
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 3
scene.eevee.taa_render_samples = 10
cam = bpy.data.cameras.new('Mixed UV test')
scene.camera = bpy.data.objects.new('Camera', cam)
scene.collection.objects.link(scene.camera)
cam.type = 'ORTHO'
for other in scene.objects:
    if other.type == 'MESH':
        other.hide_render = other != obj


def shot(view, light):
    phi = math.radians(view)
    scene.camera.rotation_euler = (math.pi / 2, 0, phi)
    scene.camera.location = Vector((0, -0.084, 1.369)) + 0.6 * Vector((math.sin(phi), -math.cos(phi), 0))
    cam.ortho_scale = 0.103 if view else 0.122
    addon.shader.active_group(obj.active_material).inputs['遮罩预览'].default_value = 1
    assert bpy.ops.face_sdf.angle(degrees=light) == {'FINISHED'}
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / 'mixed_mask.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    img = bpy.data.images.load(scene.render.filepath, check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    data = np.empty((480, 680, 4), np.float32)
    img.pixels.foreach_get(data.ravel())
    bpy.data.images.remove(img)
    return np.rint(data[::-1] * 255).astype(np.int16)


def check_lips():
    for light in (-51, 51):
        mouth = shot(0, light)[300:372, 229:451]
        skin = mouth[:, :, 3] > 250
        assert skin.sum() > 6000 and not (mouth[:, :, 0][skin] < 128).any()


def notch(pixels):
    # The flank should retain a visible, connected nose shadow. Measure the
    # deepest indentation on its outer edge against chords between scanlines.
    region = pixels[160:275, 255:405]
    dark = (region[:, :, 0] < 128) & (region[:, :, 3] > 250)
    y = np.flatnonzero(dark.any(axis=1))
    assert dark.sum() > 190 and len(y) > 15 and np.diff(y).max() == 1
    x = dark.shape[1] - 1 - dark[y, ::-1].argmax(axis=1)
    return max(float(np.max(np.interp(y[i:j+1], [y[i], y[j]], [x[i], x[j]]) - x[i:j+1]))
               for i in range(len(y)) for j in range(i + 1, len(y)))


def uv_state():
    return [(uv.name, uv.active_render, [item.vector[:] for item in uv.uv]) for uv in obj.data.uv_layers]


before = uv_state()
for size in (512, 1024, 2048, 4096):
    s.size = str(size)
    assert bpy.ops.face_sdf.bake() == {'FINISHED'}
    assert s.side == 'MIRROR' and s.image['face_sdf_half'] and s.image['face_sdf_detected']
    for engine in ('CYCLES', 'BLENDER_EEVEE'):
        scene.render.engine = engine
        check_lips()
        defects = [notch(shot(58, -51)), notch(shot(-58, 51)[:, ::-1])]
        print('MIXED', size, engine, 'max notch in pixels', defects)
        assert max(defects) < 2.5
        if size == 1024:
            key = obj.data.shape_keys.key_blocks['あ']
            key.value = 0.7
            check_lips()
            key.value = 0
s.wing = False
s.size = '1024'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
check_lips()
s.wing = True
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
reference = shot(0, -51)
path = OUT / 'mixed_roundtrip.png'
assert bpy.ops.face_sdf.export_map(filepath=str(path)) == {'FINISHED'}
assert path.read_bytes() == s.image.packed_file.data
assert bpy.ops.face_sdf.open_map(filepath=str(path)) == {'FINISHED'}
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
assert np.max(np.abs(shot(0, -51) - reference)) <= 1
assert bpy.ops.face_sdf.restore() == {'FINISHED'} and uv_state() == before
print('MIXED_UV_PASSED')
