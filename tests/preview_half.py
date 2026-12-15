"""Render the PMX integration fixture, using the extension operators, not a mock shader.
Uses a disposable MMD Tools import. No model, diffuse textures or .blend are distributed.
模型：野餐式2021赛车初音休闲服。版权：Crypton Future Media, INC.
"""
import math
from pathlib import Path
import sys
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmd_fixture import ROOT, OUT, import_fixture
import face_sdf

assert bpy.app.background
face_sdf.register()
if '--cached' not in sys.argv:
    import_fixture('racingmiku2021private1.2.pmx')
folder = ROOT / 'examples'
folder.mkdir(exist_ok=True)
sc = bpy.context.scene
face = bpy.data.objects['005_脸']
bpy.ops.object.select_all(action='DESELECT')
face.select_set(True)
bpy.context.view_layer.objects.active = face
s = face.face_sdf
s.size = '1024'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
current = s.image
assert current['face_sdf_half'] and current['face_sdf_detected']
assert bpy.ops.face_sdf.export_map(filepath=str(folder / 'Miku-Face-SDF-1.3.png')) == {'FINISHED'}
sc.render.engine = 'CYCLES'
sc.cycles.samples = 40
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'Standard'
sc.world.color = (0.83, 0.83, 0.83)
if sc.world.node_tree:
    sc.world.node_tree.nodes.get('Background').inputs[0].default_value = (0.83, 0.83, 0.83, 1)
cam = bpy.data.cameras.new('Preview')
sc.camera = bpy.data.objects.new('Preview', cam)
sc.collection.objects.link(sc.camera)
sc.camera.location = (0, -0.76, 1.562)
sc.camera.rotation_euler = (math.pi / 2, 0, 0)
cam.type = 'ORTHO'
cam.ortho_scale = 0.260
# Only the face gets a new shader; the eyes, lashes, clothing and hair are original.
for ob in sc.objects:
    if ob.type == 'MESH' and ob.name.endswith(('眼镜', '特效')):
        ob.hide_render = True


def render_series(tag, angles, w, h, span, z):
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.camera.location.z = z
    cam.ortho_scale = span
    frames = []
    for angle in angles:
        assert bpy.ops.face_sdf.angle(degrees=angle) == {'FINISHED'}
        bpy.context.view_layer.update()
        sc.render.filepath = str(OUT / f'{tag}_{angle}.png')
        assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
        frame = bpy.data.images.load(sc.render.filepath, check_existing=False)
        pixels = np.empty((h, w, 4), dtype=np.float32)
        frame.pixels.foreach_get(pixels.ravel())
        frames.append(pixels)
        bpy.data.images.remove(frame)
    return np.hstack(frames)


def save_sheet(name, pixels):
    # Side by side, with no post processing.
    h, w = pixels.shape[:2]
    contact = bpy.data.images.new(name, width=w, height=h, alpha=False)
    contact.pixels.foreach_set(pixels.ravel())
    contact.file_format = 'PNG'
    contact.save(filepath=str(folder / (name + '.png')))
    print('PREVIEW_RENDERED', name, contact.size[:])


save_sheet('Miku-Light-Test-1.3', render_series('miku', (-70, 0, 70), 560, 608, 0.258, 1.465))
