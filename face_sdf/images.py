# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Blender mesh extraction and lossless linear grayscale images."""
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector

from .field import NoseShadow, bake, half_center, pack_halves


FRONTS = {'-Y': (0, -1, 0), '+Y': (0, 1, 0), '+X': (1, 0, 0), '-X': (-1, 0, 0)}


def uv_layer(obj, name):
    layers = obj.data.uv_layers
    layer = layers.get(name) if name else layers.active
    if layer is None:
        raise ValueError('找不到 UV 层，请先展开面部 UV，或清空 UV 选项以使用活动层。')
    return layer


def _geometry(obj, front):
    mesh = obj.data
    mesh.calc_loop_triangles()
    sel = np.fromiter((tri.material_index == obj.active_material_index
                       for tri in mesh.loop_triangles), dtype=bool)
    loops = np.empty((len(sel), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get('loops', loops.ravel())
    corners = loops[sel]
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    if not len(corners):
        raise ValueError('当前材质槽没有三角面。')
    co = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get('co', co.ravel())
    forward, up = Vector(FRONTS[front]), Vector((0, 0, 1))
    axes = np.asarray([up.cross(forward), up, forward], dtype=np.float64)
    return (co @ axes.T)[indices], corners


def project_uv(obj, front):
    """Explicit recovery for folded or missing UVs. Retain all original layers."""
    mesh = obj.data
    if mesh.users > 1 or not mesh.is_editable:
        raise ValueError('网格被共享或不可编辑，请先创建单用户网格副本。')
    layers = mesh.uv_layers
    if len(layers) >= 8:
        raise ValueError('不能新增 UV 层：该网格已有 8 层。')
    positions, corners = _geometry(obj, front)
    selected = np.unique(corners)
    plane = positions[selected, :2]
    extent = np.ptp(plane, axis=0)
    if not np.isfinite(plane).all() or extent.min() < 1e-8:
        raise ValueError('正投影面积不足，请检查面部朝向。')
    center = plane.min(axis=0) + 0.5 * extent
    previous = layers.active_index if len(layers) else None
    render = next((i for i, layer in enumerate(layers) if layer.active_render), None)
    layer = layers.new(name='Face SDF · UV', do_init=True)
    try:
        uv = np.empty((len(positions), 2), np.float32)
        layer.uv.foreach_get('vector', uv.ravel())
        uv[selected] = (plane - center) * (0.94 / extent.max()) + 0.5
        layer.uv.foreach_set('vector', uv.ravel())
        mesh.update()
        return layer.name
    except Exception:
        layers.remove(layer)
        raise
    finally:
        if previous is not None:
            layers.active_index = previous
        if render is not None:
            layers[render].active_render = True


def extract(obj, layer, front):
    positions, corners = _geometry(obj, front)
    xyz = positions[corners]
    uv = np.empty((len(positions), 2), np.float32)
    layer.uv.foreach_get('vector', uv.ravel())
    coords = uv[corners].astype(np.float64)
    if (coords < -0.001).any() or (coords > 1.001).any():
        raise ValueError('该材质 UV 超出 0–1 单张范围，请先整理 UV。当前不支持 UDIM 或平铺。')
    return xyz, coords


def sampling_split(obj, layer, settings):
    """Convert the source mesh's split plane to Generated (rest ORCO) space.

    The material uses this only to choose a side. UV within the chosen half
    still comes from the original layer, also when the head turns or emotes.
    """
    mode = settings.uv_layout
    image = settings.image
    if mode == 'DIRECT' or not image:
        return None
    if mode == 'AUTO' and 'face_sdf_half' in image and not image['face_sdf_half']:
        return None
    xyz, uv = extract(obj, layer, settings.front)
    center = half_center(xyz, uv, mode)
    if center is None:
        if image.get('face_sdf_half'):
            raise ValueError('对开贴图与当前 UV 不匹配；请检查原始半脸 UV 层和正面轴，或手动选「半脸对开」。')
        return None
    mesh = obj.data
    right = Vector((0, 0, 1)).cross(Vector(FRONTS[settings.front]))
    axis = 0 if right.x else 1
    radius = mesh.texspace_size[axis]
    if abs(radius) < 1e-10:
        raise ValueError('纹理空间宽度为零。请启用网格的自动纹理空间，或使用独立正投影 UV。')
    plane = 0.5 + (center * right[axis] - mesh.texspace_location[axis]) / (2 * radius)
    return axis, plane, right[axis] * radius > 0


def _chunk(tag, data):
    crc = zlib.crc32(data, zlib.crc32(tag))
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)


def grayscale_png(values):
    """16-bit one-channel PNG with no view transform or sRGB conversion."""
    height, width = values.shape
    header = struct.pack('>2I5B', width, height, 16, 0, 0, 0, 0)
    # Blender UVs originate at the bottom; PNG starts at the top.
    gray = np.rint(np.clip(values[::-1], 0, 1) * 65535).astype('>u2')
    raw = b''.join(b'\x00' + row.tobytes() for row in gray)
    return (b'\x89PNG\r\n\x1a\n' + _chunk(b'IHDR', header) +
            _chunk(b'IDAT', zlib.compress(raw, 5)) + _chunk(b'IEND', b''))


def generate(obj, layer, front, size, style, *, triangle_size=1.0, nose_offset=0.0, spacing=0.0,
             sphere_z=0.0, sphere_height=1.0, uv_layout='AUTO', nose=NoseShadow()):
    xyz, coords = extract(obj, layer, front)
    center = half_center(xyz, coords, uv_layout)
    if center is not None:
        coords = pack_halves(xyz, coords, center)
    values, stats = bake(xyz, coords, size, style, triangle_size=triangle_size,
                         nose_offset=nose_offset, spacing=spacing,
                         sphere_z=sphere_z, sphere_height=sphere_height, nose=nose)
    data = grayscale_png(values)
    name = 'SDF_' + bpy.path.clean_name(obj.name)
    image = bpy.data.images.new(name, width=size, height=size, is_data=True)
    try:
        image.filepath_raw = '//' + image.name + '.png'
        image.source = 'FILE'
        image.pack(data=data, data_len=len(data))
        if not image.packed_file or not image.size[0]:
            raise ValueError('未能创建内嵌灰度图像。')
        image['face_sdf_uv'] = layer.name
        image['face_sdf_half'] = center is not None
        image['face_sdf_layout'] = uv_layout
        image['face_sdf_front'] = front
        image['face_sdf_side'] = 'MIRROR' if stats['symmetric'] else 'COMPLEMENT'
        image['face_sdf_coverage'] = stats['coverage']
        image['face_sdf_conflict'] = stats['conflict']
        image['face_sdf_detected'] = stats['detected']
        image['face_sdf_nose_height'] = stats['nose_height']
        image['face_sdf_triangle_size'] = triangle_size
        image['face_sdf_nose_offset'] = nose_offset
        image['face_sdf_spacing'] = spacing
        image['face_sdf_arc'] = style
        image['face_sdf_sphere_z'] = sphere_z
        image['face_sdf_sphere_height'] = sphere_height
        image['face_sdf_wing'] = nose.enabled
        image['face_sdf_wing_size'] = nose.size
        image['face_sdf_wing_stretch'] = nose.stretch
        image['face_sdf_wing_vertical'] = nose.vertical
        image['face_sdf_wing_horizontal'] = nose.horizontal
        image['face_sdf_wing_start'] = nose.start
        return image
    except Exception:
        bpy.data.images.remove(image)
        raise


def as_data(image):
    if not image or image.source not in {'FILE', 'GENERATED'} or not image.size[0]:
        raise ValueError('请选择已加载的单张有效 SDF 图像。')
    if image.colorspace_settings.is_data:
        return image
    # Do not change how the original is interpreted in other materials.
    if image.is_dirty:
        raise ValueError('请先保存绘制中的图像，或将其色彩空间设为 Non-Color 再应用。')
    copy = image.copy()
    copy.name = image.name + ' · SDF Data'
    copy.colorspace_settings.name = 'Non-Color'
    return copy


def export_png(image, path, channel):
    width, height = image.size
    if not width or not height:
        raise ValueError('贴图无像素，请检查源文件。')
    buf = np.empty((height, width, image.channels), dtype=np.float32)
    image.pixels.foreach_get(buf.ravel())
    idx = 'RGBA'.index(channel)
    if idx >= image.channels:
        raise ValueError('图像中没有所选通道。')
    data = grayscale_png(buf[:, :, idx])
    with open(path, 'wb') as f:
        f.write(data)
