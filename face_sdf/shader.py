# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Build a self-contained, editable shader. Never rewrite the source material."""
from math import pi

import bpy

from . import images, lighting
from .field import HALF_OFFSET, HALF_WIDTH


LIVE = ('阴影色', '阴影强度', '明暗偏移 °', '边缘柔和 °', '遮罩预览')
MARK = 'face_sdf_v1'


def _put(tree, target, value):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, target)
    else:
        target.default_value = value


def _node(tree, kind, label, x, y):
    node = tree.nodes.new(kind)
    node.label = label
    node.location = (x, y)
    node.select = False
    return node


def _math(tree, label, op, x, y, *args, clamp=False):
    node = _node(tree, 'ShaderNodeMath', label, x, y)
    node.operation = op
    node.use_clamp = clamp
    node.hide = True
    for socket, value in zip(node.inputs, args):
        _put(tree, socket, value)
    return node.outputs[0]


def _mix(tree, label, x, y, factor, a, b, mode='MIX'):
    node = _node(tree, 'ShaderNodeMixRGB', label, x, y)
    node.blend_type = mode
    for socket, value in zip(node.inputs, (factor, a, b)):
        _put(tree, socket, value)
    return node.outputs[0]


def _interface(tree):
    api = tree.interface
    api.new_socket(name='着色器', in_out='OUTPUT', socket_type='NodeSocketShader')

    def socket(name, value, lo=0.0, hi=1.0, hidden=False):
        color = isinstance(value, tuple)
        item = api.new_socket(name=name, in_out='INPUT',
                              socket_type='NodeSocketColor' if color else 'NodeSocketFloat')
        if not color:
            item.min_value, item.max_value = lo, hi
        item.default_value = value
        item.hide_in_modifier = True
        item.hide_value = hidden

    socket('底色', (1.0, 1.0, 1.0, 1.0))
    socket('透明度', 1.0)
    socket('阴影色', (0.66, 0.375, 0.43, 1.0))
    socket('阴影强度', 0.92)
    socket('明暗偏移 °', 0.0, -90.0, 90.0)
    socket('边缘柔和 °', 1.6, 0.01, 30.0)
    socket('遮罩预览', 0.0)
    socket('太阳方位', 0.0, -pi, pi, True)
    socket('面部方位', 0.0, -pi, pi, True)


def _half_uv(tree, vector, split):
    """Choose the packed half from the undeformed mesh, not world position."""
    axis, plane, positive = split
    rest = _node(tree, 'ShaderNodeTexCoord', '静止坐标', -2280, 200)
    axes = _node(tree, 'ShaderNodeSeparateXYZ', '面部横轴', -2080, 200)
    _put(tree, axes.inputs[0], rest.outputs['Generated'])
    sign = _math(tree, '静止左右', 'GREATER_THAN' if positive else 'LESS_THAN',
                 -1870, 180, axes.outputs[axis], plane)
    right = _node(tree, 'ShaderNodeVectorMath', '右脸 · 对开 UV', -2070, 820)
    right.operation = 'MULTIPLY_ADD'
    _put(tree, right.inputs[0], vector)
    _put(tree, right.inputs[1], (HALF_WIDTH, 1, 1))
    _put(tree, right.inputs[2], (HALF_OFFSET, 0, 0))
    left = _node(tree, 'ShaderNodeVectorMath', '左脸 · 对开 UV', -1850, 600)
    left.operation = 'MULTIPLY_ADD'
    _put(tree, left.inputs[0], right.outputs[0])
    _put(tree, left.inputs[1], (-1, 1, 1))
    _put(tree, left.inputs[2], (1, 0, 0))
    return sign, left.outputs[0], right.outputs[0]


def _read_threshold(tree, image, vector, settings, side, y, suffix=''):
    """Filter a continuous UV chart. The Sun's side is uniform over the face."""
    if settings.side == 'MIRROR':
        flip = _node(tree, 'ShaderNodeVectorMath', '沿 U 镜像', -1150, y - 150)
        flip.operation = 'MULTIPLY_ADD'
        _put(tree, flip.inputs[0], vector)
        _put(tree, flip.inputs[1], (-1, 1, 1))
        _put(tree, flip.inputs[2], (2 * settings.pivot, 0, 0))
        vector = _mix(tree, '选择采样侧', -890, y, side, vector, flip.outputs[0])
    tex = _node(tree, 'ShaderNodeTexImage', '面部阈值 · Non-Color', -620, y)
    tex.name = 'Face SDF Map' + suffix
    tex.image = image
    tex.extension = 'EXTEND'
    tex.interpolation = 'Linear'
    _put(tree, tex.inputs['Vector'], vector)
    if settings.channel == 'A':
        return tex.outputs['Alpha']
    channels = _node(tree, 'ShaderNodeSeparateColor', '阈值通道', -300, y - 20)
    _put(tree, channels.inputs[0], tex.outputs['Color'])
    return channels.outputs['RGB'.index(settings.channel)]


def _build(tree, image, uv, settings, split):
    _interface(tree)
    inp = _node(tree, 'NodeGroupInput', '方位与调节', -1630, -160).outputs
    out = _node(tree, 'NodeGroupOutput', '面部', 1780, 150)

    def calc(label, op, x, y, *args, clamp=False):
        return _math(tree, label, op, x, y, *args, clamp=clamp)

    # Trig wraps 0/360 continuously; no world elevation enters the material.
    delta = calc('相对方位', 'SUBTRACT', -1390, -400, inp['太阳方位'], inp['面部方位'])
    sine = calc('左右', 'SINE', -1190, -290, delta)
    side = calc('反侧', 'GREATER_THAN' if settings.swap else 'LESS_THAN', -990, -290, sine, 0)
    cosine = calc('前后', 'COSINE', -1190, -490, delta)
    if settings.curve == 'ANGLE':
        rad = calc('夹角', 'ARCCOSINE', -990, -490, cosine)
        threshold = calc('0 → 180°', 'DIVIDE', -780, -490, rad, pi)
    else:
        threshold = calc('半兰伯特', 'MULTIPLY_ADD', -780, -490, cosine, -0.5, 0.5)
    coords = _node(tree, 'ShaderNodeUVMap', '面部 UV', -1400, 400)
    coords.uv_map = uv
    vector = coords.outputs[0]
    if split is None:
        value = _read_threshold(tree, image, vector, settings, side, 400)
    else:
        # Selecting a chart BEFORE the texture lookup gives adjacent pixels a
        # discontinuous U derivative. EEVEE then samples coarse mip levels on
        # oblique views, pulling the atlas background into a dotted seam.
        # Filter both charts independently; select the scalar only afterwards.
        coords.location = (-2290, 820)
        sign, left, right = _half_uv(tree, vector, split)
        a = _read_threshold(tree, image, left, settings, side, 920)
        b = _read_threshold(tree, image, right, settings, side, 400, ' Right')
        select = _node(tree, 'ShaderNodeMix', '按静止侧选择阈值', -70, 620)
        select.data_type = 'FLOAT'
        _put(tree, select.inputs[0], sign)
        _put(tree, select.inputs[2], a)
        _put(tree, select.inputs[3], b)
        value = select.outputs[0]
    if settings.invert:
        value = calc('反相', 'SUBTRACT', -80, 360, 1, value)
    if settings.side == 'COMPLEMENT':
        correction = calc('互补差值', 'MULTIPLY_ADD', -80, 230, value, -2, 1)
        value = calc('反侧互补', 'MULTIPLY_ADD', 120, 290, side, correction, value)
    offset = calc('偏移', 'DIVIDE', -590, -140, inp['明暗偏移 °'], 180)
    biased = calc('阈值修正', 'ADD', 330, 190, value, offset, clamp=True)
    soft = calc('半宽', 'DIVIDE', -590, -300, inp['边缘柔和 °'], 180)
    scale = calc('端点补偿', 'MULTIPLY_ADD', -370, -490, soft, 2, 1)
    center = calc('分界', 'MULTIPLY', -160, -490, scale, threshold)
    start = calc('暗边', 'MULTIPLY_ADD', 80, -300, soft, -2, center)
    smooth = _node(tree, 'ShaderNodeMapRange', '柔和明暗分界', 540, 190)
    smooth.interpolation_type = 'SMOOTHSTEP'
    smooth.clamp = True
    for s, value in zip(smooth.inputs, (biased, start, center, 0, 1)):
        _put(tree, s, value)
    lit = smooth.outputs[0]
    # Use emission so the scene's direct and indirect diffuse lighting cannot
    # introduce a second (elevation-dependent) terminator on top of the SDF.
    colors = _node(tree, 'NodeGroupInput', '色彩与透明度', 310, 750).outputs
    dark = _mix(tree, '阴影乘色', 550, 720, colors['阴影强度'], colors['底色'], colors['阴影色'], 'MULTIPLY')
    tint = _mix(tree, '双色阶', 770, 550, lit, dark, colors['底色'])
    color = _mix(tree, '显示遮罩', 980, 410, colors['遮罩预览'], tint, lit)
    emit = _node(tree, 'ShaderNodeEmission', '纯色 NPR', 1210, 280)
    _put(tree, emit.inputs['Color'], color)
    clear = _node(tree, 'ShaderNodeBsdfTransparent', '透明', 1210, 470)
    mix = _node(tree, 'ShaderNodeMixShader', '保留透明度', 1470, 310)
    for s, value in zip(mix.inputs, (colors['透明度'], clear.outputs[0], emit.outputs[0])):
        _put(tree, s, value)
    _put(tree, out.inputs[0], mix.outputs[0])


def _source(socket):
    return socket.links[0].from_socket if socket.is_linked else socket.default_value


def _albedo(mat, output):
    """Reuse existing image/UV chains and alpha, not the lit shader output."""
    tree = mat.node_tree
    mmd = tree.nodes.get('mmd_shader')
    if mmd and 'Base Tex' in mmd.inputs:
        tex = mmd.inputs['Base Tex']
        base = _source(tex) if tex.is_linked else _source(mmd.inputs['Diffuse Color'])
        alpha = _source(mmd.inputs['Alpha'])
        base_alpha = mmd.inputs.get('Base Alpha')
        if base_alpha and base_alpha.is_linked:
            alpha = _math(tree, 'MMD · 透明度', 'MULTIPLY', mmd.location.x + 200,
                          mmd.location.y - 430, alpha, _source(base_alpha))
        return base, alpha
    surface = output.inputs['Surface']
    if surface.is_linked:
        shader = surface.links[0].from_node
        for name in ('Base Color', 'Color', 'Albedo'):
            if name in shader.inputs:
                a = shader.inputs.get('Alpha')
                return _source(shader.inputs[name]), _source(a) if a else 1.0
    tex = tree.nodes.get('mmd_base_tex')
    if tex and tex.type == 'TEX_IMAGE':
        return tex.outputs['Color'], tex.outputs['Alpha']
    return mat.diffuse_color[:], mat.diffuse_color[3]


def active_group(mat):
    if mat and mat.get(MARK) and mat.node_tree:
        return next((n for n in mat.node_tree.nodes if n.type == 'GROUP' and n.get(MARK)), None)
    return None


def _dispose(mat, group):
    if mat and not mat.users and mat.get(MARK):
        bpy.data.materials.remove(mat)
    if group and not group.users and group.get(MARK):
        bpy.data.node_groups.remove(group)


def _install(mat, tree, image, layer, settings, sun, binding, old_node, split):
    _build(tree, image, layer.name, settings, split)
    nodes = mat.node_tree.nodes
    outputs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
    if not outputs:
        outputs = [nodes.new('ShaderNodeOutputMaterial')]
    base, alpha = _albedo(mat, outputs[0])
    x = max((n.location.x + n.width for n in nodes if not n.parent), default=0) + 140
    group = _node(mat.node_tree, 'ShaderNodeGroup', 'Face SDF  ·  面部光照', x, 200)
    group.node_tree = tree
    group.width = 245
    group[MARK] = True
    group['face_sdf_half'] = split is not None
    if split is not None:
        group['face_sdf_split_filter'] = True
    _put(mat.node_tree, group.inputs['底色'], base)
    _put(mat.node_tree, group.inputs['透明度'], alpha)
    for i, out in enumerate(outputs):
        out.parent = None
        out.location = (x + 340, 200 - 250 * i)
        _put(mat.node_tree, out.inputs['Surface'], group.outputs[0])
    if old_node:
        for name in LIVE:
            if name in old_node.inputs:
                group.inputs[name].default_value = old_node.inputs[name].default_value
    lighting.bind(group, sun, binding)
    group.inputs['太阳方位'].hide = group.inputs['面部方位'].hide = True
    group.select = True
    nodes.active = group


def apply(context, obj, settings, layer):
    old = obj.active_material
    previous = active_group(old)
    managed = old and old.get(MARK)
    source = old.get('face_sdf_original') if managed else old
    slots = obj.material_slots
    if not slots and obj.data.users > 1:
        raise ValueError('空材质网格由多个物体共享；请先添加材质槽。')
    link = slots[obj.active_material_index].link if slots else 'DATA'
    binding = lighting.head_binding(obj, settings)
    sun = settings.sun
    if sun and (not lighting.is_sun(sun) or sun.name not in context.scene.objects):
        raise ValueError('请选择当前场景中的太阳光，或清空后自动新建。')
    split = images.sampling_split(obj, layer, settings)
    image = images.as_data(settings.image)
    created = not sun
    mat = tree = None
    try:
        if created:
            sun = lighting.new_sun(context, obj, binding)
        mat = source.copy() if source else bpy.data.materials.new('Face')
        mat.name = 'SDF · ' + (source.name if source else obj.name)
        mat.use_fake_user = False
        mat[MARK] = True
        if source:
            mat['face_sdf_original'] = source
        mat['face_sdf_link'] = old['face_sdf_link'] if managed else link
        mat['face_sdf_added'] = old['face_sdf_added'] if managed else not len(slots)
        tree = bpy.data.node_groups.new('Face SDF · ' + obj.name, 'ShaderNodeTree')
        tree[MARK] = True
        _install(mat, tree, image, layer, settings, sun, binding, previous, split)
        # Commit only after the whole graph, data image and drivers are valid.
        if not slots:
            obj.data.materials.append(None)
        slot = slots[obj.active_material_index]
        slot.link = 'OBJECT'
        slot.material = mat
        if settings.image != image:
            settings.image = image
        settings.sun = sun
    except Exception:
        _dispose(mat, tree)
        if created and sun:
            lighting.remove_sun(sun)
        if image != settings.image and not image.users:
            bpy.data.images.remove(image)
        raise
    if managed:
        _dispose(old, previous.node_tree if previous else None)
    obj.update_tag()


def restore(obj):
    mat = obj.active_material
    if not mat or not mat.get(MARK):
        raise ValueError('当前材质不是由 Face SDF 应用的。')
    node = active_group(mat)
    source, link, added = mat.get('face_sdf_original'), mat['face_sdf_link'], mat['face_sdf_added']
    slot = obj.material_slots[obj.active_material_index]
    slot.material = source if link == 'OBJECT' else None
    slot.link = link
    if (added and len(obj.material_slots) == len(obj.data.materials) == 1
            and not slot.material and obj.data.users == 1):
        # In 5.2 pop(index=0) on a None slot leaves a stale object-side slot.
        obj.data.materials.clear()
    _dispose(mat, node.node_tree if node else None)
    obj.update_tag()
