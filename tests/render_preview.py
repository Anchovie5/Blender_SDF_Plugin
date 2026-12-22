"""Render the PMX integration fixture, using the extension operators, not a mock shader.
Uses a disposable MMD Tools import. No model, diffuse textures or .blend are distributed.
模型：异环 / 矩阵映画。版权：Hotta Studio。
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
    import_fixture()
folder = ROOT / 'examples'
folder.mkdir(exist_ok=True)
sc = bpy.context.scene
face = bpy.data.objects['005_面']
bpy.ops.object.select_all(action='DESELECT')
face.select_set(True)
bpy.context.view_layer.objects.active = face
s = face.face_sdf
s.size = '1024'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
current = s.image
assert current['face_sdf_detected']
if '--nose-only' not in sys.argv:
    assert bpy.ops.face_sdf.export_map(filepath=str(folder / 'Elyms-Face-SDF-1.1.png')) == {'FINISHED'}
sc.render.engine = 'CYCLES'
sc.cycles.samples = 36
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
    if ob.type == 'MESH' and ob.name.endswith(('发轮廓线', '表情')):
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
    # Side by side, no color corrections or retouching of either version.
    h, w = pixels.shape[:2]
    contact = bpy.data.images.new(name, width=w, height=h, alpha=False)
    contact.pixels.foreach_set(pixels.ravel())
    contact.file_format = 'PNG'
    contact.save(filepath=str(folder / (name + '.png')))
    print('PREVIEW_RENDERED', name, contact.size[:])


if '--nose-only' in sys.argv:
    # Leave the original cheek triangle enabled; change only the nose shadow.
    zoom = (520, 372, 0.129, 1.535)
    off = render_series('nose_off', (70,), *zoom)
    s.wing = True
    assert bpy.ops.face_sdf.bake() == {'FINISHED'}
    assert bpy.ops.face_sdf.export_map(filepath=str(folder / 'Elyms-Nose-SDF-1.4.png')) == {'FINISHED'}
    on = render_series('nose_on', (70, -70), *zoom)
    save_sheet('Elyms-Nose-1.4', np.hstack((off, on)))
    raise SystemExit(0)

save_sheet('Elyms-Light-Test-1.1', render_series('full', (-70, 0, 70), 600, 680, 0.260, 1.562))
# Compare the original v1.0 data and the new image in the SAME shader and camera.
params = ((48, 68, -70), 520, 480, 0.160, 1.536)
new = render_series('detail', *params)
old_path = folder / 'Elyms-Face-SDF.png'
if old_path.exists():
    assert bpy.ops.face_sdf.open_map(filepath=str(old_path)) == {'FINISHED'}
    assert bpy.ops.face_sdf.apply() == {'FINISHED'}
    old = render_series('old', *params)
    # Blender stores bottom rows first.
    save_sheet('Elyms-Compare-1.0-1.1', np.vstack((new, old)))

# Re-selecting the stored default map resets all bake parameters between shots.
sc.cycles.samples = 18
for mode, levels, angle in [('sphere_z', (-16, 0, 16), 52),
                            ('sphere_height', (70, 100, 145), 52),
                            ('spacing', (-4, 0, 14), 74)]:
    row = []
    for value in levels:
        s.image = current
        setattr(s, mode, value)
        assert bpy.ops.face_sdf.bake() == {'FINISHED'}
        row.append(render_series(f'{mode}_{value}', [angle], 432, 420, 0.163, 1.54))
    save_sheet('Elyms-' + mode + '-1.2', np.hstack(row))
