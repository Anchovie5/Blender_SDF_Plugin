# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""World-space, animation-safe azimuth drivers. No callbacks or driver namespace."""
from math import atan2, radians

import bpy
from mathutils import Vector

from .images import FRONTS


SIDE_PREVIEW = 70


def is_sun(obj):
    return obj is not None and obj.type == 'LIGHT' and obj.data.type == 'SUN'


def head_binding(obj, settings):
    """Represent the mesh's rest forward in the coordinate frame of the head."""
    front = Vector(FRONTS[settings.front])
    arm = obj.find_armature()
    if not arm or not settings.follow_bone or obj.parent_type == 'BONE':
        return obj, '', front
    bones = arm.data.bones
    if settings.head_bone:
        bone = bones.get(settings.head_bone)
        if not bone:
            raise ValueError('找不到指定的头骨；清空名称以自动匹配，或关闭跟随头骨。')
    else:
        names = {b.name.casefold(): b for b in bones}
        bone = next((names[k] for k in ('頭', '头', 'head', 'mixamorig:head', 'def-spine.006', 'j_bip_c_head')
                     if k in names), None)
        if not bone:
            return obj, '', front
    rest = (arm.matrix_world @ bone.matrix_local).to_quaternion()
    axis = rest.inverted() @ (obj.matrix_world.to_quaternion() @ front)
    return arm, bone.name, axis.normalized()


def face_yaw(binding):
    obj, bone, axis = binding
    matrix = obj.matrix_world
    if bone:
        matrix = matrix @ obj.pose.bones[bone].matrix
    f = matrix.to_quaternion() @ axis
    return atan2(f.x, -f.y)


def new_sun(context, obj, binding):
    data = bpy.data.lights.new('SDF · 方向', 'SUN')
    data.energy = 0  # Control only. Do not relight clothes, hair, or the set.
    sun = bpy.data.objects.new('SDF · 太阳', data)
    context.scene.collection.objects.link(sun)
    center = sum((Vector(p) for p in obj.bound_box), Vector()) / 8
    span = max(max(obj.dimensions), 0.05)
    sun.rotation_euler = (radians(55), 0, face_yaw(binding) + radians(SIDE_PREVIEW))
    sun.location = obj.matrix_world @ center + Vector((span, -span, span * 1.35))
    sun.show_in_front = True
    sun['face_sdf_control'] = True
    return sun


def remove_sun(sun):
    light = sun.data
    bpy.data.objects.remove(sun, do_unlink=True)
    if not light.users:
        bpy.data.lights.remove(light)


def _driver(socket, obj, bone, expression):
    drv = socket.driver_add('default_value').driver
    drv.type = 'SCRIPTED'
    for name in 'wxyz':
        var = drv.variables.new()
        var.type = 'TRANSFORMS'
        var.name = name
        target = var.targets[0]
        target.id = obj
        if bone:
            target.bone_target = bone
        target.transform_space = 'WORLD_SPACE'
        target.rotation_mode = 'QUATERNION'
        target.transform_type = 'ROT_' + name.upper()
    drv.expression = expression
    if not drv.is_simple_expression:
        raise RuntimeError('无法建立原生方位驱动。')


def bind(group, sun, binding):
    # Blender's Sun emits along local -Z. Project the vector TO the Sun (+Z)
    # onto world XY; atan2 cancels the common length even for a tilted head.
    # At the poles the ray has no azimuth. Fall back to the light's X axis.
    light = ('atan2(x*z+w*y,w*x-y*z) if (x*x+y*y)*(w*w+z*z)>1e-10 '
             'else atan2(2*(x*y+w*z),1-2*(y*y+z*z))')
    _driver(group.inputs['太阳方位'], sun, '', light)
    obj, bone, axis = binding
    a, b, c = (format(v, '.8g') for v in axis)
    right = f'{a}*(1-2*(y*y+z*z))+{b}*2*(x*y-w*z)+{c}*2*(x*z+w*y)'
    forward = f'{a}*2*(x*y+w*z)+{b}*(1-2*(x*x+z*z))+{c}*2*(y*z-w*x)'
    _driver(group.inputs['面部方位'], obj, bone, f'atan2({right},-({forward}))')
    group['face_sdf_bone'] = bone
