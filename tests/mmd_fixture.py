"""Import the local PMX in a fresh Blender process; never edit the source file."""
import sys
from pathlib import Path
import bpy
import addon_utils

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.checks'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))


def import_fixture(filename='曳尔沐.pmx'):
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError('Fixture import requires a new, unsaved background scene.')
    pmx = Path(filename)
    if not pmx.is_absolute():
        pmx = next(ROOT.glob('*/' + filename), None)
    if pmx is None or not pmx.is_file():
        raise FileNotFoundError(f'Optional model {filename} not found. See CONTRIBUTING.md or run tests/problem_uv.py.')
    addon = next((m for m in addon_utils.modules() if m.__name__.endswith('.mmd_tools')), None)
    if addon is None:
        raise RuntimeError('Optional PMX tests require the MMD Tools extension.')
    if not addon_utils.check(addon.__name__)[1]:
        assert addon_utils.enable(addon.__name__, default_set=False)
    # --factory-startup has no shared Toon directory. Use the bundled ramps
    # in this test process only; never change or save user preferences.
    toon_folder = Path(addon.__file__).parent / 'externals' / 'MikuMikuDance'
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    assert bpy.ops.mmd_tools.import_model(
        filepath=str(pmx), types={'MESH', 'ARMATURE', 'MORPHS'}, log_level='WARNING'
    ) == {'FINISHED'}
    for img in bpy.data.images:
        if img.source == 'FILE' and img.name.lower() in {'toon01.bmp', 'toon02.bmp'}:
            ramp = toon_folder / img.name
            if not Path(bpy.path.abspath(img.filepath)).is_file() and ramp.is_file():
                img.filepath = str(ramp)
                img.reload()
    meshes = (o for o in bpy.context.scene.objects if o.type == 'MESH')
    model = max(meshes, key=lambda o: len(o.data.vertices))
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = model
    model.select_set(True)
    assert bpy.ops.mmd_tools.separate_by_materials() == {'FINISHED'}
    bpy.context.view_layer.update()
