# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Blender 5.2 extension: bake and light an MMD face from the 3D View."""
import math
import os
import time
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import images, lighting, shader
from .field import NoseShadow


_WING = NoseShadow()


def _poll_sun(self, obj):
    return lighting.is_sun(obj)


def _poll_image(self, image):
    return image.source in {'FILE', 'GENERATED'} and image.type in {'IMAGE', 'UV_TEST'}


def _map_defaults(self, context):
    image = self.image
    if image and 'face_sdf_side' in image:
        self.side = image['face_sdf_side']
        self.channel, self.curve = 'R', 'ANGLE'
        self.swap = self.invert = False
        self.pivot = 0.5
        self.front = image['face_sdf_front']
        self.uv_layout = image.get('face_sdf_layout', 'AUTO')
        name = image['face_sdf_uv']
        if name in self.id_data.data.uv_layers:
            self.uv_name = name
        # Older packed maps used a centered sphere with its original height.
        self.sphere_z = 100 * image.get('face_sdf_sphere_z', 0.0)
        self.sphere_height = 100 * image.get('face_sdf_sphere_height', 1.0)
        # Pre-1.4 maps have no local nose shadow. Reset on switching back.
        self.wing = image.get('face_sdf_wing', _WING.enabled)
        self.wing_size = image.get('face_sdf_wing_size', _WING.size)
        self.wing_stretch = image.get('face_sdf_wing_stretch', _WING.stretch)
        self.wing_vertical = 100 * image.get('face_sdf_wing_vertical', _WING.vertical)
        self.wing_horizontal = 100 * image.get('face_sdf_wing_horizontal', _WING.horizontal)
        self.wing_start = image.get('face_sdf_wing_start', _WING.start)
        if 'face_sdf_arc' in image:
            self.style = image['face_sdf_arc']
            self.rembrandt = image['face_sdf_triangle_size'] > 0
            if self.rembrandt:
                self.triangle_size = image['face_sdf_triangle_size']
            self.nose_offset = 100 * image['face_sdf_nose_offset']
            self.spacing = 100 * image['face_sdf_spacing']


class FSDF_PG_settings(PropertyGroup):
    image: PointerProperty(name='SDF 贴图', type=bpy.types.Image, poll=_poll_image, update=_map_defaults,
                           description='选择当前文件内的单张图像，或用右侧文件夹打开贴图')
    sun: PointerProperty(name='太阳', type=bpy.types.Object, poll=_poll_sun,
                         description='选择当前场景的太阳光；留空时应用会新建零能量的方向控制灯')
    uv_name: StringProperty(name='UV 层', description='留空使用活动 UV。仅对当前材质槽烘焙和采样')
    uv_layout: EnumProperty(name='UV 布局', default='AUTO', items=[
        ('AUTO', '自动识别', '检测左右脸是否共用同一块 UV；烘焙和应用自动匹配'),
        ('DIRECT', '原始 UV', '直接使用所选 UV，不做半脸分区。用于普通布局或其他约定的自带图'),
        ('HALF', '半脸对开', '用于左右脸共用 UV 的模型；烘焙时自动虚拟切分跨中线的三角面')])
    size: EnumProperty(name='分辨率', default='1024', items=[
        (s, s + ' px', s + ' × ' + s) for s in ('512', '1024', '2048', '4096')])
    style: FloatProperty(name='球面弧度', description='虚拟椭球的弯曲程度。越大越圆，不改动网格法线',
                         min=0, max=1, default=0.90, subtype='FACTOR')
    sphere_z: FloatProperty(name='球心 Z 偏移', description='以脸高为单位上下移动虚拟球心。正值向上，0% 位于脸部中央，不移动鼻尖定位',
                            default=0, min=-50, max=50, precision=1, subtype='PERCENTAGE')
    sphere_height: FloatProperty(name='球体 Z 高度', description='沿局部 Z 轴缩放虚拟球体。100% 保持原高度，降低可收紧上下弧线',
                                 default=100, min=25, max=250, precision=1, subtype='PERCENTAGE')
    rembrandt: BoolProperty(name='鼻侧伦勃朗光', default=True,
                            description='先从原始几何法线检出鼻尖，再在双侧烘焙互为反色的三角光')
    triangle_size: FloatProperty(name='三角大小', description='调节三角光相对脸宽的尺寸，1 为默认大小',
                                 default=1, min=0.35, max=1.6, precision=2)
    nose_offset: FloatProperty(name='上下偏移', description='以检出的鼻尖为基准，按脸高百分比调整，正值向上',
                               default=0, min=-20, max=20, precision=1, subtype='PERCENTAGE')
    spacing: FloatProperty(name='内外偏移', description='按脸宽百分比移动两侧三角光，负值靠近鼻梁，正值靠近脸颊外缘',
                           default=0, min=-18, max=30, precision=1, subtype='PERCENTAGE')
    wing: BoolProperty(name='鼻翼阴影', default=_WING.enabled,
                       description='在背光侧鼻翼烘焙一小块楔形暗影，独立于鼻侧伦勃朗光')
    wing_size: FloatProperty(name='鼻影大小', default=_WING.size, min=0.3, max=2.0, precision=2,
                             description='以脸宽为基准缩放鼻翼阴影，1 为默认大小')
    wing_stretch: FloatProperty(name='纵向拉伸', default=_WING.stretch, min=0.35, max=2.0, precision=2,
                                description='保持宽度不变，减小变扁，增大变长')
    wing_vertical: FloatProperty(name='上下偏移', default=100 * _WING.vertical, min=-12, max=12,
                                 subtype='PERCENTAGE', precision=1, description='相对鼻尖按脸高移动，正值向上')
    wing_horizontal: FloatProperty(name='内外偏移', default=100 * _WING.horizontal, min=-2, max=12,
                                   subtype='PERCENTAGE', precision=1, description='相对鼻尖按脸宽移动，负值靠近鼻梁，正值移向脸颊')
    wing_start: FloatProperty(name='起影角度 °', default=_WING.start, min=5, max=70, precision=1,
                              description='从正面转向侧光时，鼻影开始出现的参考角度。值越小，出现越早')
    front: EnumProperty(name='脸部正面', items=[(s, s, '物体局部 ' + s + ' 朝前') for s in images.FRONTS],
                        default='-Y', description='以网格静止姿态的局部 Z 为上方；MMD Tools 默认正面为 -Y')
    follow_bone: BoolProperty(name='跟随头骨', default=True,
                              description='自动识别 頭、头、Head 等常用名称；没有匹配时使用物体方向')
    head_bone: StringProperty(name='头骨', description='留空自动识别；未识别时使用面部物体的世界朝向')
    channel: EnumProperty(name='阈值通道', items=[(s, s, '读取 ' + s + ' 通道') for s in 'RGBA'])
    side: EnumProperty(name='反侧采样', items=[
        ('MIRROR', '镜像 U', '适用于左右对称 UV 的常见单通道面部 SDF'),
        ('COMPLEMENT', '灰度互补', '反侧用原坐标的 1 − 灰度，避免在不对称 UV 上采到其他岛')])
    pivot: FloatProperty(name='镜像中线 U', default=0.5, min=0, max=1, precision=4)
    curve: EnumProperty(name='角度编码', items=[
        ('ANGLE', '线性角度', '正面到背面按 0–180 度均匀编码，适用于本插件生成的贴图'),
        ('COS', '余弦', '使用 (1 − cos 夹角) / 2，适用于部分外部贴图')])
    invert: BoolProperty(name='黑白反相', description='阴影和亮部相反时开启')
    swap: BoolProperty(name='左右互换', description='光线方向左右颠倒时开启')


def _has_mesh(context):
    obj = context.active_object
    return (obj is not None and obj.type == 'MESH' and obj.mode == 'OBJECT'
            and obj.select_get() and obj.is_editable)


class _MeshOperator:
    @classmethod
    def poll(cls, context):
        return _has_mesh(context)

    def execute(self, context):
        obj = context.active_object
        try:
            self.run(context, obj, obj.face_sdf)
        except (ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, 'Face SDF：' + str(exc))
            return {'CANCELLED'}
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class FSDF_OT_bake(_MeshOperator, Operator):
    bl_idname = 'face_sdf.bake'
    bl_label = '生成面部 SDF'
    bl_description = '从活动材质的静止几何轮廓与 UV 生成内嵌 16 位灰度图，不改动网格或原图'
    bl_options = {'REGISTER', 'UNDO'}

    apply_now: BoolProperty(name='同时应用', default=True)

    def run(self, context, obj, settings):
        start = time.perf_counter()
        layer = images.uv_layer(obj, settings.uv_name)
        if self.apply_now:
            lighting.head_binding(obj, settings)
        if context.window:
            context.window.cursor_set('WAIT')
        try:
            settings.image = images.generate(
                obj, layer, settings.front, int(settings.size), settings.style,
                triangle_size=settings.triangle_size if settings.rembrandt else 0.0,
                nose_offset=settings.nose_offset / 100, spacing=settings.spacing / 100,
                sphere_z=settings.sphere_z / 100, sphere_height=settings.sphere_height / 100,
                uv_layout=settings.uv_layout,
                nose=NoseShadow(enabled=settings.wing, size=settings.wing_size,
                                stretch=settings.wing_stretch, vertical=settings.wing_vertical / 100,
                                horizontal=settings.wing_horizontal / 100, start=settings.wing_start),
            )
            if self.apply_now:
                try:
                    shader.apply(context, obj, settings, layer)
                except Exception as exc:
                    self.report({'WARNING'}, '贴图已生成，但未应用：' + str(exc))
                    return
        finally:
            if context.window:
                context.window.cursor_set('DEFAULT')
        note = '已生成并应用' if self.apply_now else '已生成'
        if settings.image.get('face_sdf_half'):
            count = settings.image.get('face_sdf_crossings', 0)
            cut = f'，虚拟切分 {count} 个跨线三角面' if count else ''
            note += f'（半脸 UV 已对开{cut}，原 UV 不变）'
        if settings.side == 'COMPLEMENT':
            note += '（非对称 UV，反侧采用灰度互补）'
        if (settings.rembrandt or settings.wing) and not settings.image['face_sdf_detected']:
            note += '（鼻尖不明显，使用估计高度，可在相应分组调整上下偏移）'
        self.report({'INFO'}, f'{note} {settings.image.name} · {settings.size} px · {time.perf_counter()-start:.2f} s')


class FSDF_OT_project(_MeshOperator, Operator):
    bl_idname = 'face_sdf.project_uv'
    bl_label = '新增独立正投影 UV'
    bl_description = '缺少 UV 或重叠无法自动分开时使用；新增正投影层，不改写原 UV'
    bl_options = {'REGISTER', 'UNDO'}

    def run(self, context, obj, settings):
        settings.uv_name = images.project_uv(obj, settings.front)
        settings.uv_layout = 'AUTO'
        self.report({'INFO'}, '已为 SDF 选中独立 UV，请重新生成贴图。')


class FSDF_OT_apply(_MeshOperator, Operator):
    bl_idname = 'face_sdf.apply'
    bl_label = '应用所选贴图'
    bl_description = '以原材质为底创建独立 SDF 材质，重复应用可更新贴图、方向和采样选项'
    bl_options = {'REGISTER', 'UNDO'}

    def run(self, context, obj, settings):
        layer = images.uv_layer(obj, settings.uv_name)
        shader.apply(context, obj, settings, layer)
        group = shader.active_group(obj.active_material)
        label = '半脸对开' if group.get('face_sdf_half') else '原始 UV'
        self.report({'INFO'}, f'已应用 SDF（{label}），切换到材质预览或渲染模式查看。')


class FSDF_OT_restore(_MeshOperator, Operator):
    bl_idname = 'face_sdf.restore'
    bl_label = '还原原材质'
    bl_description = '恢复原来的材质及槽位链接。贴图和太阳保留，可再次使用'
    bl_options = {'REGISTER', 'UNDO'}

    def run(self, context, obj, settings):
        shader.restore(obj)


class FSDF_OT_open(_MeshOperator, Operator, ImportHelper):
    bl_idname = 'face_sdf.open_map'
    bl_label = '打开 SDF 贴图'
    bl_description = '作为独立 Non-Color 数据载入，不改变已有图像的颜色空间'
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default='*.png;*.tga;*.tif;*.tiff;*.exr;*.bmp;*.jpg;*.jpeg;*.webp', options={'HIDDEN'})

    def run(self, context, obj, settings):
        image = bpy.data.images.load(bpy.path.abspath(self.filepath), check_existing=False)
        if not image.size[0]:
            bpy.data.images.remove(image)
            raise ValueError('图像加载失败，请检查文件。')
        image.colorspace_settings.name = 'Non-Color'
        settings.image = image


class FSDF_OT_export(_MeshOperator, Operator, ExportHelper):
    bl_idname = 'face_sdf.export_map'
    bl_label = '导出灰度 PNG'
    bl_description = '按选定通道导出 16 位灰度 PNG，不包含照明或反相等材质参数'
    filename_ext = '.png'
    filter_glob: StringProperty(default='*.png', options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return _has_mesh(context) and bool(context.active_object.face_sdf.image)

    def invoke(self, context, event):
        image = context.active_object.face_sdf.image
        self.filepath = '//' + bpy.path.clean_name(image.name) + '.png'
        return ExportHelper.invoke(self, context, event)

    def run(self, context, obj, settings):
        path = bpy.path.abspath(bpy.path.ensure_ext(self.filepath, '.png'))
        if not os.path.isdir(os.path.dirname(os.path.abspath(path))):
            raise ValueError('请选择有效的保存目录。')
        image = images.as_data(settings.image)
        try:
            images.export_png(image, path, settings.channel)
        finally:
            if image != settings.image and not image.users:
                bpy.data.images.remove(image)
        self.report({'INFO'}, '已导出 ' + os.path.basename(path))


class FSDF_OT_angle(_MeshOperator, Operator):
    bl_idname = 'face_sdf.angle'
    bl_label = '设置试光方向'
    bl_description = '把插件创建的控制灯转到相对当前面部的指定方位'
    bl_options = {'UNDO'}
    degrees: FloatProperty(name='相对方位', min=-180, max=180)

    def run(self, context, obj, settings):
        sun = settings.sun
        if not _simple_control(sun):
            raise ValueError('快速试光仅用于插件新建且未绑定约束的控制灯。')
        heading = lighting.face_yaw(lighting.head_binding(obj, settings))
        sun.rotation_euler = (math.radians(55), 0, heading + math.radians(self.degrees))


def _simple_control(sun):
    return (lighting.is_sun(sun) and sun.get('face_sdf_control') and sun.rotation_mode == 'XYZ'
            and not sun.parent and not sun.constraints and sun.is_editable)


class FSDF_PT_panel(Panel):
    bl_label = '一键面部光照'
    bl_idname = 'FSDF_PT_panel'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Face SDF'

    def draw(self, context):
        ui = self.layout
        if not _has_mesh(context):
            ui.label(text='物体模式下选中面部网格', icon='INFO')
            ui.label(text='MMD Tools → 按材质分离')
            return
        obj = context.active_object
        settings = obj.face_sdf
        mat = obj.active_material
        group = shader.active_group(mat)
        ui.label(text=obj.name + ('  /  ' + mat.name if mat else ''), icon='MESH_DATA')
        if len(obj.material_slots) > 1:
            ui.label(text='仅处理活动材质槽', icon='INFO')
        if not obj.data.uv_layers:
            ui.label(text='此网格尚无 UV 层', icon='ERROR')
        else:
            active = obj.data.uv_layers.active
            label = 'UV' if settings.uv_name or not active else 'UV · ' + active.name
            ui.prop_search(settings, 'uv_name', obj.data, 'uv_layers', text=label, icon='UV')
        ui.prop(settings, 'uv_layout')
        box = ui.box()
        line = box.row(align=True)
        line.scale_y = 1.45
        line.operator('face_sdf.bake', text='生成并应用', icon='SHADING_RENDERED').apply_now = True
        line.operator('face_sdf.bake', text='仅生成', icon='IMAGE_DATA').apply_now = False
        row = box.row(align=True)
        row.prop(settings, 'size', text='')
        row.prop(settings, 'style', slider=True)
        col = box.column(align=True)
        col.prop(settings, 'sphere_z', slider=True)
        col.prop(settings, 'sphere_height', slider=True)
        head, body = ui.panel('fsdf_shape', default_closed=True)
        head.prop(settings, 'rembrandt')
        if body:
            col = body.column(align=True)
            col.enabled = settings.rembrandt
            col.prop(settings, 'triangle_size', slider=True)
            col.prop(settings, 'nose_offset', slider=True)
            col.prop(settings, 'spacing', slider=True)
            image = settings.image
            if image and 'face_sdf_nose_height' in image:
                method = '鼻尖距下缘' if image['face_sdf_detected'] else '未检出 · 估计高度'
                body.label(text=f'{method} · {image["face_sdf_nose_height"]:.1%}')
            body.label(text='调整后请重新生成', icon='INFO')

        head, body = ui.panel('fsdf_wing', default_closed=True)
        head.prop(settings, 'wing')
        if body:
            col = body.column(align=True)
            col.enabled = settings.wing
            for key in ('wing_size', 'wing_stretch', 'wing_vertical', 'wing_horizontal', 'wing_start'):
                col.prop(settings, key, slider=True)
            body.label(text='调整后请重新生成', icon='INFO')

        box = ui.box()
        row = box.row(align=True)
        row.prop(settings, 'image', text='')
        row.operator('face_sdf.open_map', text='', icon='FILE_FOLDER')
        row.operator('face_sdf.export_map', text='', icon='EXPORT')
        if settings.image:
            image = settings.image
            if image.get('face_sdf_half'):
                box.label(text='半脸对开贴图 · 保留原 UV', icon='UV')
                count = image.get('face_sdf_crossings', 0)
                if count:
                    box.label(text=f'已虚拟切分 {count} 个跨线三角面', icon='INFO')
            if 'face_sdf_coverage' in image:
                box.label(text=f'{image.size[0]} px  ·  UV 覆盖 {image["face_sdf_coverage"]:.1%}  ·  内嵌', icon='IMAGE_DATA')
        else:
            box.label(text='选择已有图像，或打开文件', icon='INFO')
        box.prop(settings, 'sun', text='太阳', icon='LIGHT_SUN')
        if not settings.sun:
            box.label(text='留空时自动创建方向控制灯')
        if group and group.get('face_sdf_half') and not group.get('face_sdf_split_filter'):
            box.label(text='旧版半脸材质：重新应用可修复中缝', icon='INFO')
        row = box.row()
        row.enabled = bool(settings.image)
        row.scale_y = 1.2
        row.operator('face_sdf.apply', icon='NODE_MATERIAL')

        head, body = ui.panel('fsdf_sampling', default_closed=True)
        head.label(text='方向与贴图约定', icon='UV')
        if body:
            body.prop(settings, 'front')
            body.operator('face_sdf.project_uv', icon='MOD_UVPROJECT')
            arm = obj.find_armature()
            if arm and obj.parent_type != 'BONE':
                body.prop(settings, 'follow_bone')
                if settings.follow_bone:
                    body.prop_search(settings, 'head_bone', arm.data, 'bones',
                                     text='头骨' if settings.head_bone else '头骨 · 自动')
            body.prop(settings, 'channel', expand=True)
            body.prop(settings, 'side')
            if settings.side == 'MIRROR':
                body.prop(settings, 'pivot')
            body.prop(settings, 'curve')
            row = body.row()
            row.prop(settings, 'swap')
            row.prop(settings, 'invert')
            body.label(text='修改后请重新应用贴图', icon='INFO')

        if group:
            box = ui.box()
            if group.get('face_sdf_half'):
                label = '半脸独立采样' if group.get('face_sdf_split_filter') else '旧版半脸对开采样'
                box.label(text='当前材质 · ' + label, icon='UV')
            bone = group.get('face_sdf_bone')
            box.label(text='实时调光  ·  ' + (bone or '物体朝向'), icon='LIGHT_SUN')
            sun = settings.sun
            if _simple_control(sun):
                box.prop(sun, 'rotation_euler', index=2, text='Z 方位')
                row = box.row(align=True)
                side = lighting.SIDE_PREVIEW
                for title, angle in [('左', -side), ('正', 0), ('右', side), ('背', 180)]:
                    row.operator('face_sdf.angle', text=title).degrees = angle
            else:
                box.label(text='旋转太阳光改变水平方位')
            for name in shader.LIVE:
                if name in group.inputs:
                    box.prop(group.inputs[name], 'default_value', text=name, slider=True)
        if mat and mat.get(shader.MARK):
            ui.operator('face_sdf.restore', icon='LOOP_BACK')
        if context.space_data.shading.type not in {'MATERIAL', 'RENDERED'}:
            ui.label(text='请切换至材质预览或渲染', icon='INFO')


class FSDF_PT_about(Panel):
    bl_label = '关于 Face SDF'
    bl_idname = 'FSDF_PT_about'
    bl_parent_id = 'FSDF_PT_panel'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Face SDF'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        self.layout.label(text='共同开发', icon='INFO')
        self.layout.label(text='Anchovies × GPT6.3-Astra', translate=False)


_CLASSES = (FSDF_PG_settings, FSDF_OT_bake, FSDF_OT_project, FSDF_OT_apply, FSDF_OT_restore,
            FSDF_OT_open, FSDF_OT_export, FSDF_OT_angle, FSDF_PT_panel, FSDF_PT_about)


def register():
    if bpy.app.version[:2] != (5, 2):
        raise RuntimeError('Face SDF 仅支持 Blender 5.2.x。')
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.face_sdf = PointerProperty(type=FSDF_PG_settings)


def unregister():
    del bpy.types.Object.face_sdf
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
