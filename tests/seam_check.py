"""Regression: thin black strokes on a fully lit nose in oblique EEVEE views.
Use Blender 5.2 -b --factory-startup --disable-autoexec -P tests/seam_check.py.
Optional -- --cached on a disposable, separated PMX; --upgrade uses a 1.3.0
material saved in that scene. Local model: 野餐式2021赛车初音休闲服 / Crypton Future Media, INC.
"""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import import_fixture, OUT, ROOT

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as addon
else:
    import face_sdf as addon
    addon.register()
if '--cached' not in sys.argv:
    import_fixture('racingmiku2021private1.2.pmx')

scene = bpy.context.scene
face = bpy.data.objects['005_脸']
bpy.ops.object.select_all(action='DESELECT')
face.select_set(True)
bpy.context.view_layer.objects.active = face
s = face.face_sdf
width, height = 648, 506
camera = bpy.data.cameras.new('Seam QA')
ob = bpy.data.objects.new('Seam QA', camera)
scene.collection.objects.link(ob)
scene.camera = ob
scene.render.resolution_x, scene.render.resolution_y = width, height
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.render.dither_intensity = 0
scene.render.film_transparent = True
scene.view_settings.view_transform = 'Standard'
scene.eevee.taa_render_samples = 12
scene.cycles.samples = 5
scene.cycles.max_bounces = 2
scene.cycles.use_denoising = False
scene.render.engine = 'BLENDER_EEVEE'
meshes = [o for o in scene.objects if o.type == 'MESH']


def view(yaw=18, pitch=12, roll=-3, perspective=False):
    a, p = math.radians(yaw), math.radians(pitch)
    camera.type = 'PERSP' if perspective else 'ORTHO'
    camera.ortho_scale = 0.16
    camera.lens = 108
    target = Vector((0, -0.071, 1.424))
    ob.location = target + 0.47 * Vector((math.sin(a)*math.cos(p), -math.cos(a)*math.cos(p), math.sin(p)))
    ob.rotation_euler = (math.pi / 2 - p, 0, a)
    ob.rotation_euler.rotate_axis('Z', math.radians(roll))


def render(name, angle=74, full=False):
    for obj in meshes:
        obj.hide_render = obj.name.endswith(('眼镜', '特效')) if full else obj != face
    s.sun.rotation_euler = (math.radians(55), 0, math.radians(angle))
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / ('seam_' + name + '.png'))
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    img = bpy.data.images.load(scene.render.filepath, check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    pixels = np.empty((height, width, 4), np.float32)
    img.pixels.foreach_get(pixels.ravel())
    bpy.data.images.remove(img)
    return np.rint(pixels[::-1] * 255).astype(np.int16)


def defects(pixels):
    # Count dark slivers surrounded by white on both sides. Restrict to the
    # centre to exclude the silhouette, eye rims and the actual terminator.
    red = pixels[:, :, 0]
    pts = (pixels[:, :, 3] == 255) & (red < 244)
    pts &= (np.roll(red, 4, axis=1) > 250) & (np.roll(red, -4, axis=1) > 250)
    return int(pts[40:485, 266:389].sum())


def assert_clean(tag, angle):
    pixels = render(tag, angle)
    count = defects(pixels)
    print('SEAM', tag, 'isolated dark pixels', count)
    assert count == 0, (tag, count)
    # A uniform white mask is not a fix: keep a substantial shadow area.
    lit = pixels[:, :, 0][pixels[:, :, 3] == 255]
    assert (lit > 249).mean() > 0.30 and (lit < 6).mean() > 0.15
    return pixels


view()
if '--upgrade' in sys.argv:
    old = addon.shader.active_group(face.active_material)
    assert old['face_sdf_half'] and not old.get('face_sdf_split_filter')
    old.inputs['遮罩预览'].default_value = 1
    img, sun = s.image, s.sun
    original = img.packed_file.data
    faulty = render('before')
    print('BASELINE isolated dark pixels', defects(faulty))
    assert defects(faulty) > 80
    # The same original image, light, camera, exposure and samples throughout.
    assert bpy.ops.face_sdf.apply() == {'FINISHED'}
    assert s.image == img and s.image.packed_file.data == original and s.sun == sun
    assert addon.shader.active_group(face.active_material).inputs['遮罩预览'].default_value == 1
    corrected = assert_clean('after', 74)
    assert np.array_equal(corrected[:, :240], faulty[:, :240])
    print('UPGRADE kept packed image and shadow-triangle region unchanged')
else:
    png = ROOT / 'examples' / 'Miku-Face-SDF-1.3.png'
    if not png.is_file():
        # No model-derived reference images are shipped in the source tree.
        png = OUT / 'seam-input.png'
        assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
        assert bpy.ops.face_sdf.export_map(filepath=str(png)) == {'FINISHED'}
    assert bpy.ops.face_sdf.open_map(filepath=str(png)) == {'FINISHED'}
    assert bpy.ops.face_sdf.apply() == {'FINISHED'}
    addon.shader.active_group(face.active_material).inputs['遮罩预览'].default_value = 1
    assert_clean('original_png', 74)

for resolution in (512, 1024, 2048, 4096):
    s.size = str(resolution)
    assert bpy.ops.face_sdf.bake() == {'FINISHED'}
    group = addon.shader.active_group(face.active_material)
    samplers = [n for n in group.node_tree.nodes if n.type == 'TEX_IMAGE']
    assert len(samplers) == 2 and all(n.image == s.image and n.interpolation == 'Linear' for n in samplers)
    for engine in ('BLENDER_EEVEE', 'CYCLES'):
        scene.render.engine = engine
        for i, (cam, sun_angle) in enumerate([((18, 12, -3), 74), ((-21, 6, 8), -74),
                                              ((0, 0, 0), 70), ((12, 8, 4, True), 72)]):
            view(*cam)
            assert_clean(f'{engine}_{resolution}_{i}', sun_angle)
print('SEAM_REGRESSION_PASSED')
