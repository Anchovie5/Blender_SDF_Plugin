"""Blender 5.2: low-poly head with folded cheeks and a continuous central strip.
No external models needed. Run in a fresh disposable background process.
"""
from pathlib import Path
import math
import sys

import bpy
import numpy as np

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.checks'
OUT.mkdir(exist_ok=True)
if '--installed' in sys.argv:
    from bl_ext.user_default import face_sdf as addon
else:
    sys.path.insert(0, str(ROOT))
    import face_sdf as addon
    addon.register()


def make_head():
    # There is no centre column. Each quad from chin to crown straddles X=0.
    # Use per-loop UVs: the middle spans its own island; the cheeks overlap.
    rows = [(-1.12, .14), (-1.00, .43), (-.79, .69), (-.58, .83), (-.47, .88),
            (-.36, .92), (-.28, .94), (-.13, .98), (.04, 1), (.26, 1),
            (.47, .97), (.67, .89), (.85, .76), (1.01, .54), (1.1, .24)]
    cols = (-1, -.87, -.64, -.42, -.25, -.14, -.07, .07, .14, .25, .42, .64, .87, 1)
    verts, faces, coords = [], [], []
    for z, width in rows:
        for u in cols:
            x = u * width
            nose = .22 * math.exp(-((z + .36) / .175)**2 - (x / .116)**2)
            depth = .64 * math.sqrt(1 - .94*u*u) * (1 - .25*z*z) + nose
            verts.append((x + .25, -depth, z))  # nonzero local split plane
    n = len(cols)
    for i in range(len(rows) - 1):
        for j in range(n - 1):
            a = i * n + j
            b, c, d = a + 1, a + n + 1, a + n
            # Cheek diagonals are reflected; the centre diagonal also crosses.
            for tri in (((a, b, c), (a, c, d)) if cols[j] < 0 else ((a, b, d), (b, c, d))):
                faces.append(tri)
                for vertex in tri:
                    u = cols[vertex % n]
                    if cols[j] < 0 < cols[j+1]:
                        uv_x = .89 + u * 1.2
                    else:
                        uv_x = .02 + (abs(u) - .07) * .79
                    coords.append((uv_x, .05 + .90 * (verts[vertex][2] + 1.12) / 2.22))
    mesh = bpy.data.meshes.new('Crossing topology')
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name='Folded cheeks')
    layer.uv.foreach_set('vector', np.asarray(coords, np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new('Crossing face', mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(bpy.data.materials.new('Original skin'))
    obj.shape_key_add(name='Basis')
    expression = obj.shape_key_add(name='Smile')
    for pt in expression.data:
        x, y, z = pt.co
        pt.co.z += .08 * math.exp(-((z + .58)/.12)**2 - ((abs(x-.25)-.24)/.16)**2)
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()
    return obj


obj = make_head()
mesh = obj.data
xyz, uv = addon.images.extract(obj, mesh.uv_layers.active, '-Y')
x = xyz[:, :, 0] - .25
crossed = (x.min(1) < 0) & (x.max(1) > 0)
assert crossed.sum() == 28
print('FIXTURE', len(mesh.vertices), 'vertices,', len(x), 'triangles,', crossed.sum(), 'crossing')


def snapshot(mesh):
    return ([v.co[:] for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons],
            [(uv.name, uv.active, uv.active_render, [p.vector[:] for p in uv.uv]) for uv in mesh.uv_layers],
            [(k.name, [pt.co[:] for pt in k.data]) for k in mesh.shape_keys.key_blocks],
            [normal.vector[:] for normal in mesh.corner_normals])


before = snapshot(mesh)
source = obj.active_material
s = obj.face_sdf
assert s.uv_layout == 'AUTO'
s.size = '1024'
s.wing = True
assert bpy.ops.face_sdf.bake(apply_now=False) == {'FINISHED'}
assert obj.active_material == source and s.sun is None
assert s.image['face_sdf_crossings'] == 28 and s.image['face_sdf_conflict'] == 0
assert s.image['face_sdf_half'] and s.side == 'MIRROR'
path = OUT / 'crossing.png'
assert bpy.ops.face_sdf.export_map(filepath=str(path)) == {'FINISHED'}
s.uv_layout = 'HALF'
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert s.image.packed_file.data == path.read_bytes()
assert before == snapshot(mesh)
assert addon.shader.active_group(obj.active_material)['face_sdf_split_filter']

# Independent reference: project a separate copy of the original uncut mesh.
ref = bpy.data.objects.new('Control', mesh.copy())
bpy.context.collection.objects.link(ref)
obj.select_set(False)
ref.select_set(True)
bpy.context.view_layer.objects.active = ref
ref.face_sdf.wing = True
ref.face_sdf.size = s.size
ref.face_sdf.sun = s.sun
assert bpy.ops.face_sdf.project_uv() == {'FINISHED'}
assert bpy.ops.face_sdf.bake() == {'FINISHED'}
assert not ref.face_sdf.image['face_sdf_half']
ref.select_set(False)
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
scene = bpy.context.scene
for other in scene.objects:
    if other.type == 'MESH' and other != obj:
        other.hide_render = True
camera = bpy.data.cameras.new('Seam test')
scene.camera = bpy.data.objects.new('Seam test', camera)
scene.collection.objects.link(scene.camera)
camera.type = 'ORTHO'
camera.ortho_scale = 2.5
scene.render.resolution_percentage = 100
scene.render.resolution_x = scene.render.resolution_y = 400
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.color_depth = '8'
scene.render.film_transparent = True
scene.render.dither_intensity = 0
scene.view_settings.view_transform = 'Standard'
scene.eevee.taa_render_samples = 12
scene.cycles.samples = 4
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 2


def render(target, angle, view=0, label='mask'):
    obj.hide_render = target != obj
    ref.hide_render = target != ref
    yaw = math.radians(view)
    scene.camera.rotation_euler = (math.pi / 2, 0, yaw)
    scene.camera.location = (.25 + 5*math.sin(yaw), -.62 - 5*math.cos(yaw), 0)
    s.sun.rotation_euler = (math.radians(55), 0, math.radians(angle))
    addon.shader.active_group(target.active_material).inputs['遮罩预览'].default_value = 1
    bpy.context.view_layer.update()
    scene.render.filepath = str(OUT / f'crossing_{label}.png')
    assert bpy.ops.render.render(write_still=True) == {'FINISHED'}
    img = bpy.data.images.load(scene.render.filepath, check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    pixels = np.empty((400, 400, 4), np.float32)
    img.pixels.foreach_get(pixels.ravel())
    bpy.data.images.remove(img)
    return np.rint(pixels * 255).astype(np.int16)


for engine in ('CYCLES', 'BLENDER_EEVEE'):
    scene.render.engine = engine
    for view, angle in ((0, 0), (0, 70), (0, -70), (0, 86), (0, -86), (0, 90),
                        (0, 180), (24, 74), (-24, -74), (20, -86)):
        control = render(ref, angle, view)
        mask = render(obj, angle, view, f'{engine}_{view}_{angle}')
        mid = np.s_[60:340, 183:217]
        assert (mask[mid][:, :, 3] == 255).all()
        err = np.abs(mask[mid][:, :, 0] - control[mid][:, :, 0])
        print('CROSS', engine, view, angle, 'mean', round(float(err.mean()), 3),
              'bad', int((err > 128).sum()))
        assert err.mean() < 2 and err.max() <= 128, (engine, view, angle, err.max())
        if angle == 0:
            assert mask[mid][:, :, 0].min() > 250
        if angle == 180:
            assert mask[mid][:, :, 0].max() < 5
        if angle == 90:
            assert mask[80:320, 194:197, 0].mean() < 15
            assert mask[80:320, 203:206, 0].mean() > 240
        if abs(angle) == 70:
            a, b = mask[180:230, 95:113, 0].mean(), mask[180:230, 287:305, 0].mean()
            assert (a < 5 and b > 250) if angle > 0 else (b < 5 and a > 250)
    key = mesh.shape_keys.key_blocks['Smile']
    key.value = 1
    smile = render(obj, -86)
    key.value = 0
    assert not np.array_equal(smile, render(obj, -86))

# Discard the in-memory map and load the plain PNG like a new user.
reference = [render(obj, angle) for angle in (-70, 70)]
assert bpy.ops.face_sdf.restore() == {'FINISHED'}
assert obj.active_material == source and before == snapshot(mesh)
s.uv_layout = 'AUTO'
s.image = None
assert bpy.ops.face_sdf.open_map(filepath=str(path)) == {'FINISHED'}
assert 'face_sdf_half' not in s.image
assert bpy.ops.face_sdf.apply() == {'FINISHED'}
for angle, expected in zip((-70, 70), reference):
    assert np.abs(render(obj, angle) - expected).max() <= 1
assert bpy.ops.face_sdf.restore() == {'FINISHED'} and obj.active_material == source
assert snapshot(mesh) == before
print('CROSSING_FACE_PASSED')
