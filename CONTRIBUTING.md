# 参与开发

请先阅读 [README](README.md) 和 [兼容性说明](docs/compatibility.md)。插件是 Blender 扩展，不能直接用系统 Python 导入 bpy 来代替 Blender 验收。

## 本地构建

进入仓库根目录。构建脚本要求 Python 3.11+，只使用标准库。将 Blender 5.2 加到 PATH 或指定可执行程序的完整路径：

~~~sh
python scripts/build.py --blender blender
~~~

脚本调用 Blender 官方工具构建、验证 ZIP，核对清单及归档内容，在临时用户目录中安装后重启，执行无模型回归；只将通过检查的包复制到 release/。不会修改日常偏好设置。

仅使用 Blender、无独立 Python 时，也可以按顺序手动执行：

~~~sh
blender -b --factory-startup --command extension validate ./face_sdf
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/problem_uv.py
mkdir release
blender -b --factory-startup --command extension build --source-dir ./face_sdf --output-dir ./release
blender -b --factory-startup --command extension validate ./release/face_sdf-1.4.2.zip
~~~

[合成网格回归](tests/problem_uv.py) 不依赖任何外部模型或 MMD Tools。它验证注册、缺失和折叠 UV、图集误判、共享数据、球面与三角光、重复应用及还原。

## 可选：跨中线低模渲染回归

[跨中线测试](tests/crossing_face.py) 会在空场景创建含 28 个跨线三角面的低模脸，不需要下载模型。使用支持 EEVEE 的环境运行，比较虚拟切分和独立正投影的双引擎遮罩，并检查原网格、UV、法线、形态键、PNG 重载和材质还原。

~~~sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/crossing_face.py
~~~

## 可选：真实 PMX 回归

下面的脚本只在本地有相应测试夹具时运行。请自行取得使用许可，不要把素材或渲染结果提交至仓库。将 PMX 及其相对纹理目录放在仓库根目录的独立子目录中；测试只匹配下一层的文件名。需要已安装 MMD Tools。请使用新的后台进程，勿在已打开的工作场景中执行。输出保存在忽略的 .checks/ 或 examples/ 下。

| 脚本 | 需要的 PMX | 验收内容 |
| --- | --- | --- |
| [blender_check.py](tests/blender_check.py) | 曳尔沐.pmx | 常规 UV、头骨与双引擎、旧图回退、保存重开 |
| [half_uv.py](tests/half_uv.py) | racingmiku2021private1.2.pmx | 镜像 UV、左右换光、表情及原图重载 |
| [nose_shadow.py](tests/nose_shadow.py) | 曳尔沐.pmx 或 racingmiku2021private1.2.pmx | 鼻影与伦勃朗光独立开关、左右方向、起影角度、PNG 回读 |
| [mixed_face.py](tests/mixed_face.py) | 暁朱改変博麗霊夢 Ver2.0 普通版 | 通过 --pmx 传入本地 PMX 路径；检查独立唇部 UV、张嘴表情、双侧鼻影轮廓和 PNG 回读 |
| [seam_check.py](tests/seam_check.py) | racingmiku2021private1.2.pmx | 斜视、透视、四档分辨率与半脸中缝 |

~~~sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/blender_check.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/half_uv.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/seam_check.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/mixed_face.py -- --pmx "/path/to/暁朱改変博麗霊夢.pmx"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/nose_shadow.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/nose_shadow.py -- --miku
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/render_preview.py -- --nose-only
~~~

## 提交与发行

- 尽量让每次提交只解决一个问题。报告问题时给出 Blender 完整版本、渲染引擎、UV 布局、复现步骤和可公开的最小样例。
- 新功能应含对应回归。修改支持范围时，同步调整清单、注册检查、文档及工作流；先验证再声明兼容。
- 发布前更新扩展清单、README 与 CHANGELOG，确认仓库根目录和扩展目录内的两份 [MITNC-1.0 许可证](LICENSE)一致。源码和扩展清单使用自定义 SPDX 标识符 `LicenseRef-MITNC-1.0`。
- 检查 Git 待提交清单，不上传第三方模型、纹理、演示工程、缓存或本地配置。二进制安装包请作为 Release 附件发布，不放入源码历史。不要把仓库源码 ZIP 当作插件安装包。
- GitHub Actions 的 Blender 检查可在 Actions 页面手动触发，默认只检查 5.2.3。选择全矩阵可覆盖兼容性文档列出的官方补丁版本，需下载七份 Linux 构建。工作流不推送或自动发布。
