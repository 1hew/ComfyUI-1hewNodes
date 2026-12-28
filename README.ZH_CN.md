<div align="center">
<a href="./README.md"><img src="https://img.shields.io/badge/🇬🇧English-e9e9e9"></a>
<a href="./README.ZH_CN.md"><img src="https://img.shields.io/badge/🇨🇳中文简体-0b8cf5"></a>
</div>

# ComfyUI-1hewNodes

这是 ComfyUI 的自定义节点集合，提供了一系列实用的图像处理、遮罩操作和工具节点。



## 📦 安装

将仓库克隆到 ComfyUI 的 `custom_nodes` 目录中：

```bash
git clone https://github.com/1hew/ComfyUI-1hewNodes
```



## 📜 更新日志

**v4.8.0**
- feat(image)：新增透明图拆分两个独立节点 `Image Sheet Split`（`nodes/image_crop/image_sheet_split.py`，节点 ID `1hew_ImageSheetSplit`）与 `Image Island Split`（`nodes/image_crop/image_island_split.py`，节点 ID `1hew_ImageIslandSplit`），算法移植自 `ComfyUI-Transparent-Canvas-Split` 并放在 `utils/_canvas_split.py`：宫格型按透明间隔自动识别行列，用 `output_crop` 选择紧裁到每格内容的最小矩形，或保留原图尺寸和位置；独立岛型（`alpha_threshold`、`output_crop`）把原「粒子重组」的相对间距合并为 `spacing_scale`，开启完整画布时可调整各岛位置；两者均支持可选 `mask`、批次展平与 RGBA 画布列表输出，并附中英文文档与测试。
- fix(image)：颜色解析现支持省略 `#` 的 HEX 色值（如 `ff0000`、`f00`），覆盖 `Image Stroke by Mask`、`Image Solid`、`Mask to Image`、`Image Rotate with Mask`、`Image Mask Blend`、`Image Crop Square`、`Image Edge Crop/Pad`、`Image Batch Group`、`Image Resize Area`、`Image Plot` 以及缩放/拼接/alpha 节点共用的 `utils/_image_ops.py`、`utils/_alpha_ops.py`，裸 HEX（含 3 位简写）不再回退为白色；同步更新文档与测试。
- feat(logic)：新增 `Image Alpha Check`（`nodes/logic/image_alpha_check.py`，节点 ID `1hew_ImageAlphaCheck`）——输出 `bool`（4 通道输入的 alpha 存在低于 `threshold` 的像素，批次按 `mode` any/all 汇总，默认 all）与 `channel`（实际通道数），用于区分真实 alpha 与全不透明占位通道；`threshold` 默认 254/255，同步补充中英文文档与测试。
- feat(multi)：统一动态多输入节点的列表批量与空列表安全——`Int Image Count` / `Int Video Count`、`Image List Append`、`Image Batch to List` / `Mask Batch to List`、`Video to Image` / `Video to URL` / `String Resolution Seedance 2.5 Multimodal Video` / `Audio Duration`、`Multi Image Batch` / `Multi Mask Batch` / `Multi Mask Math Ops` / `Multi Image Stitch` / `Multi Image Overlay` / `Image Smart Stitch` / `Image Main Stitch` / `Image Edit Stitch` / `Text Encode Qwen Image Edit` / `Multi String Join` / `Multi Switch Select` / `Any Switch Select` 均声明整包列表输入并正确处理空列表，不再触发 ComfyUI 逐项映射的 `IndexError`；图片/遮罩列表按 `Image List to Batch` 规则合并为批次（不同尺寸在右下补零），`Multi String Join` 与视频/字符串输出节点按序展开或逐项输出列表，`Multi Switch Select` / `Any Switch Select` 保持惰性与旧批次槽结构；这些都是在现有节点上的增量改动，不改 `node_id`，单输入与旧工作流兼容；同步更新中英文文档与测试。
- feat(multi)：`Multi Video Stitch` 支持 VIDEO 列表批量——每个动态 `video_X` 端口都可接单个视频或列表（如 `Load Zip` 的 `video` 输出），按批次索引对齐并广播单个视频（长度不一致时循环补齐，与 `Multi Image Stitch` 图片批广播一致），输出改为 VIDEO LIST：第 i 项为各端口第 i 个视频按端口顺序首尾拼接；`get_video_size` 同样支持列表广播，空列表直接输出空列表，不再触发逐项映射取 `v[-1]` 的 `IndexError`；同步更新中英文文档与测试。
- feat(mask)：新增 `Mask Placeable Surface`（`nodes/mask/mask_placeable_surface.py`，节点 ID `1hew_MaskPlaceableSurface`）——用核心 MoGe 法线找朝上表面（推荐 MoGe-3 ViT-L，兼容 MoGe-2），接 `wevisone_clip`（核心 `CLIPLoader`，type 保持 `stable_diffusion`）做单次逗号多类 `segmentation`，把返回的 alpha matte 二值化后用 `up_threshold` 与朝上法线求交；组装、去重、补洞、多边形与预览逻辑放在 `utils/_placeable_surface.py`，输出 `mask` / `region_mask` / `preview` / `count` / `regions`。
- test：覆盖节点 schema 契约与守卫、WeVisOne query 拼接、嵌套/扁平 `boxes` 对齐、alpha 阈值、畸形输出兜底、torch/4D 掩码、`up_threshold` 求交阈值、细长碎片、去重、排序与补洞规则、MoGe-3 `refine_steps=0` 兼容、假后端批量执行与 xformers 注意力切换恢复。
- docs：新增 `Mask Placeable Surface` 中英文文档，并同步 README 节点表与更新日志。
- feat(io)：Load Image / Load Text / Load Video / Load Video to Image / Load PS / Get File Count 支持将 `.zip` 当作只读目录读取（包括 `archive.zip::member` 引用）；前端上传/拖拽支持 `.zip`，自行实现 ZIP 成员过滤、路径穿越/符号链接/加密成员防护、编码恢复、按需解压缓存与读取限额，并为 Load PS 新增 `file_index` 选择压缩包内 PSD/PSB。
- feat(io)：新增 `Save Zip`——将 ComfyUI output 目录内的文件或目录按 output 相对成员路径打包为 zip，支持多行 `source_path`（可直接连接 Save 节点的 `file_path`）、自动编号、压缩级别、隐藏/系统垃圾文件过滤、output 路径白名单、排除目标自身与原子写入；补充 `1hew_SaveZip` 中英文文档与专项测试。
- feat(io)：新增独立 `Load Zip`（`1hew_LoadZip`）——上传或拖入 `.zip`，按类型以列表形式读取：`image` / `mask` 列表（`_mask.png` / `.mask.png` 伴生遮罩转为 MASK，并合并图片 alpha，每张图保留原始尺寸）、`video` / `audio` 列表、`text` / `json` 列表与相对路径 `filename` 列表，包含隐藏/系统垃圾文件过滤、路径穿越/符号链接/加密成员防护、冲突处理、大小/成员上限、缓存原子解压与压缩包指纹变更判断；补充 `1hew_LoadZip` 中英文文档与专项测试。
- fix(io)：`Save Video` 与 `Save Audio` 节点内预览支持展示本次执行的全部结果——连接 `Load Zip` 的 `video` / `audio` 列表并逐项保存后，不再只显示第一个视频或第一个音频；`Save Video` 在节点内以自适应网格展示全部视频缩略图并用分数序号标注，点击进入单视频 `Load Video` 风格预览（自动循环、无原生控制条、点击暂停/恢复、悬停出声、透明背景）：尺寸与时间信息在视频下方同一行显示（`分:秒:帧 当前时间 / 总时长 · fps · 宽 × 高`），聚焦后按 `d` / `f` 逐帧查看（上一帧/下一帧）；右下角分数按钮切换到下一个、右上角 `x` 返回网格，缩略图使用首帧封面并单独显示尺寸，浏览器无法直接解码的编码也能看到封面；带透明通道的视频以透明背景预览并保留 WebM alpha 元数据；预览高度随节点拖拽缩放自动填充，Nodes 2.0 支持手柄调节；`Save Audio` 按顺序渲染全部音频播放器。`Save Video` 改用可合并的列表预览数据，绕开 ComfyUI 前端只挂载第一项视频的限制。
- fix(io)：`Save Video by Image` 改为整包接收列表输入——接 `Load Zip` 等列表输出时按顺序合并为一个视频（尺寸不一致时补齐到最大宽高），空列表时直接通过，不再因 ComfyUI 对空列表逐项映射取 `v[-1]` 抛 `IndexError: list index out of range` 而中止整条工作流；同步更新中英文文档与测试。
- fix(io)：`Save Video`、`Save Audio`、`Save Image`、`Save Text`、`Save SVG`、`Save Zip` 统一改为整包接收列表输入（共用 `utils/_list_inputs.py` 辅助函数）——接 `Load Zip` 的空列表时直接通过、不写文件并清空旧预览，不再抛 `IndexError` 中止工作流；列表逐项保存（固定文件名模式下第 2 项起追加 `_001`、`_002` 后缀），一次返回全部预览与换行分隔的 `file_path`；`Save Zip` 会把 STRING 列表合并为多行 `source_path` 打包进同一个 zip；`Save Text` 的顶层 `list` 改为逐项保存为独立文件，`tuple` 仍写为单个 JSON 数组；同步更新中英文文档与测试。
- feat(io)：`Save Video by Image` 改用与 `Save Video` 一致的单视频预览样式（画面下方一行 `分:秒:帧 当前时间 / 总时长 · fps · 宽 × 高`、`d` / `f` 逐帧查看、点击暂停/恢复并出声、悬停出声、透明背景），`Load Video` / `Load Video to Image` 的单视频预览下方也统一显示同一行 `时间 / 总时长 · fps · 宽 × 高` 信息（共用 `web/js/core/video_timing.js`），点击预览画面聚焦后同样支持 `d` / `f` 逐帧查看；单个视频结果会自动聚焦预览，无需额外点击即可逐帧；同步更新中英文文档。
- feat(io)：新增 `Save SVG`——原样保存 ComfyUI 的 `SVG` 类型（内嵌 base64 位图保持上游原始分辨率，不缩放、不重编码），展开内部 `<use href="#id">` 引用——Illustrator 不展开指向 `<defs>` 的 `<use>`，会显示空文字图层；把 `<image href>` 改为 `xlink:href`——Illustrator 2024 对纯 `href` 只建立置入项、不渲染像素，背景会变空；并追加 `<desc>` workflow 块供 pysssss 的 SVG 拖回处理器读取；矢量层、版式与 prompt/workflow 元数据保持不变。
- feat(image)：新增 `Image Resize Gemini Nano Banana 3`、`String Ratio Gemini Nano Banana 3`、`String Resolution Gemini Nano Banana 3`，共用 `utils/_gemini_nano_banana_3.py` 的官方尺寸表（14 种比例 × 1k/2k/4k/8k）；resize 节点新增 8k 预设与按面积自动选档。
- test：覆盖 `<use>` 展开、`xlink:href` 改写、元数据替换/移除、`<desc>` workflow 块、绝对路径、自动编号、临时预览，以及内嵌位图按原始尺寸原样保留。
- docs：新增 `Save SVG` 与 Nano Banana 3 三个节点的中英文文档，并同步 README 节点表与更新日志。

**v4.7.1**
- refactor(data)：移除 `Text Path Extract` legacy 兼容节点——旧 `1hew_TextPathExtract` 工作流仍会通过已有替换映射迁移到 `Data Path Extract`，因此已保存的工作流可继续加载，仓库不再保留重复节点。

**v4.7.0**
- feat(mask)：新增 `Mask Select Island`——对目标遮罩做连通域标记，整岛保留与选取遮罩至少有一个像素重叠的岛；完全在选取遮罩外或仅与边缘相切的岛会被排除，二值化阈值固定为 0.5、连通规则固定为 8 邻域。
- feat(logic)：`Multi Switch Select` 的动态输入/输出上限由 10 提高到 50（前后端与文档同步），`select` 的编号表达式可写到 50。
- feat(text)：恢复 `Text Path Extract (legacy)` 兼容节点——旧工作流里的 `1hew_TextPathExtract` 继续可加载，接口保持改名前的 `text` / `path` / `output_format` / `separator` / `fallback` 与 `text` / `value` / `count` 三输出，便于封装的运行时同时服务旧发布与已迁移工作流；新工作仍建议使用 `Data Path Extract`。
- change(mask)：`Mask Stroke` 的 `include_mask` 默认改为 `False`——默认只输出描边环；需要“原遮罩 + 描边”的并集时手动打开。
- feat(mask)：`Mask Stroke` 新增 `close_border`（默认 `False`）——开启后用遮罩自身的内侧描边带补全被画布裁掉的一侧，补出的部分沿原轮廓圆角走、与已有描边连成一条完整的线；关闭时保持裁切效果。
- fix(mask)：`Mask Fill Hole` 与 `Mask Stroke` 自动识别整圈 1px 白框并在补洞/描边时忽略——白框不再把轮廓外背景误判成孔洞或膨胀成环绕画布的一圈描边，真实贴边内容不受影响。
- feat(mask)：`Mask Fill Hole` 新增 `threshold`（`0.00–1.00`，默认 `0.20`，步长 `0.01`）二值化阈值——大于该值的像素视为前景，低于它的封闭区域才被填充；软边或整体偏暗的遮罩不再被固定切在 0.5，`Mask Stroke` 的 `fill_hole` 复用同一默认阈值。
- fix(data)：`Data Path Replace` 的 `value` 改为连线通配输入，不再是文本框——string 端口会让 ComfyUI 把上游列表按元素逐次传入，导致整列表无法完整到达节点。
- change(data)：`List Math Expression` 的默认表达式改为 `a`；`Data Path Replace` 的 `value` 支持 JSON 数组，每个匹配位置可写入不同的值，单个值仍然广播。
- fix(data)：`Data Path Replace` 去掉单元素列表包装——`data` 输出与输入形状一致（字典还是字典），不再无条件宣称自己是列表。
- change(data)：`Data Path Extract` 与 `Data Path Replace` 的 `data_path` 默认值改为 `[*]`（此前为 `values[*]`，两者在对象和数组上行为一致，写法更短）。
- refactor(data)：`Multi Dict` 与 `Data Path Replace` 共用同一份 `value_type` 选项——`auto` / `dict` / `list` / `string` / `int` / `float` / `boolean` / `null`；删除冗余的 `json` 模式，因为两个输出本就同类型、可原样互转。
- refactor(data)：`Multi Dict` 的 `key_type` 增加 `int` / `float` / `boolean` / `null`（默认 `auto`），产出真正的 Python 键类型，`json` 输出再转成字符串；`Data Path Replace` 的输出由 `value` 改名为 `data`，与输入端口对应。
- refactor(data)：`Data Path Extract` / `Data Path Replace` 的输入由 `text` 文本框改为必填通配 `data` 连线，JSON 文本与已解析的 dict / list 都能直接接入。
- refactor(data)：`Data Path Extract` 取消 `output_type`——`value` 始终是原生值列表并输出到列表样式端口，序列化为 JSON 交给 `Multi List` / `Save Text`。
- refactor(data)：`Text Path Extract` / `Text Path Replace` 改名为 `Data Path Extract` / `Data Path Replace`，路径参数 `json_path` 改为 `data_path`；旧 node_id 已登记替换映射，旧工作流可正常加载。
- refactor(data)：`Multi Dict` 的输入改为 `DICT` 类型端口，`Multi List` 的输出 `list` 使用列表样式端口；两者都取消 `output_type`，改为同时输出两个端口（`dict` / `list` 与 `json`）。
- refactor(data)：`Text Path Extract` 与 `Text Path Replace` 的 `path` 改名为 `json_path`，避免与文件路径混淆；`Text Path Extract` 新增 `output_type`（`list` / `json`）；`List Text` 的通配端口两侧都改名为 `text_list`，因为 ComfyUI 只在输出端口显示列表样式。
- refactor(data)：`Multi Dict` 与 `Multi List` 改为单一 `data` 输出，由 `output_type` 切换类型；`Multi Dict` 的 `key` / `value` 改为直接输入并新增 `key_type`。
- refactor(data)：`Text Path Replace` 改为写入直接输入的值——移除连线端口与 `is_input_list`，只留单行 `value` 输入框，该值广播到所有匹配位置。
- refactor(data)：`Multi List` 的输入端口由 `item_X` 改名为 `any_X`，与其通配类型一致；`Multi Dict` 的文本框由 `value_text` 改为 `value`（单行）。
- refactor(model)：把模型预设节点拆到 `nodes/model/ratio/`（分类 `1hewNodes/model/ratio`）与 `nodes/model/resolution/`（分类 `1hewNodes/model/resolution`）——`String Ratio *` 与 `String Resolution *` 离开 `nodes/text/`，该目录现在只放通用文本节点。
- refactor(data)：把数据类节点统一到 `nodes/data/`，分类改为 `1hewNodes/data`——`Text Path Extract`、`Text Path Replace`、`Multi Dict`、`Multi List`；列表类节点（`List Math Expression`、`List Text`、`List Custom Int` / `Float` / `String` / `Seed`）统一放在 `nodes/list/`，分类为 `1hewNodes/list`。节点 ID 未变，已保存的工作流不受影响。
- refactor(text)：`Text Path Replace` 与 `Text Path Extract` 对齐——移除 `text` 输出与 `output_format`，输入 `replace` 改名为 `value` 以对应 `value_type`，编辑后的文档通过 `value` 以只含一项的列表输出，排版交给下游。
- refactor(text)：`Text Path Extract` 只负责取值——移除 `text` / `output_format` / `separator` / `fallback` 四个参数，`value` 始终是每个匹配一项的列表，排版交给 `List Text` / `Text List to String` / `Save Text`。
- test：覆盖 `Mask Select Island` 的重叠 / 贴边规则，以及提高后的 `Multi Switch Select` 输入 / 输出上限。
- docs：新增 `Mask Select Island` 中英文文档，更新 `Multi Switch Select` 文档、两份 README 节点表与更新日志。

**v4.6.1**
- feat(text)：新增 `Text Path Replace`——`Text Path Extract` 的写入部分：读取时用的路径同时决定新值写到哪里。`replace` 列表与匹配位置一一对应，单个值广播到所有位置；数量不一致直接报错，不会写到别处。`value_type` 复用 `Multi Dict` 的转换，`keys` / `count` 类路径只读，`value` 输出为只含一项的列表，根节点是数组时也不会被下游拆开。
- feat(text)：`Text Path Extract` 的 `value` 输出改为声明式列表输出并始终返回列表（每项一个匹配，未命中为 `[]`），单个列表值不再被 ComfyUI 的逐项执行拆开。
- feat(list)：新增 `List Math Expression` 与 `List Text`——把核心 `Math Expression` 逐项应用：语法、函数与结果检查相同，但输入输出均为列表，长度为 1 的输入广播，长度不一致时报错；`List Text` 按 `Text List to String` 的前后缀逐项处理并保持列表。
- test：覆盖写回路径及其错误情况、列表对齐规则、端口编号别名，以及两个节点的列表输入输出约定。
- docs：新增 `Text Path Replace`、`List Math Expression`、`List Text` 的中英文文档，并更新两个 README 的节点表与更新日志。

**v4.6.0**
- feat(multi)：新增 `Multi Dict`、`Multi List`——`Multi Dict` 先按端口顺序合并动态 `dict_X`，再用 `key` / `value` 添加或覆盖一个键（后出现的同名键覆盖前面的，`key` / `value` 最后应用，`value_type` 支持 `auto` / `string` / `int` / `float` / `boolean` / `dict` / `list` / `json` / `null` 转换）；`Multi List` 把动态 `any_X` 合并为数组，支持 `extend` 摊平与 `append` 嵌套；两个节点都同时输出原生 `dict` / `list` 和紧凑 `json` 文本。
- feat(io)：`Save Text` 的 `text` 改为通配输入，dict/list/数字/布尔可直接保存；`json` 对容器做缩进美化，`txt` / `md` 写美化后的 JSON 文本，`csv` 仍只接受文本；set、tensor、NaN 等非 JSON 值会带路径报错，不再被悄悄转成字符串。
- feat(text)：`Text Path Extract` 新增 `keys[*]` / `values[*]` 分别取对象的所有键名 / 所有值（键名未知也能取），`[0]` / `[-1]` 可按位置取对象的值（与 Python 一致），`path` 默认值改为 `values[*]`；裸 `*` / `[*]` 通配保持原有语义。
- test：补充字典合并顺序与覆盖、key/value 连线、extend 与 append 差异、Save Text 转换矩阵，以及 `keys` / `values` 选择器与对象下标的回归测试。
- docs：新增两个新节点的中英文文档，更新 `Save Text` / `Text Path Extract` 文档、README 节点列表与更新日志。

**v4.5.0**
- **破坏性变更（节点 ID）**：`1hew_SaveTxt` → `1hew_SaveText`、`1hew_LoadTxt` → `1hew_LoadText`，让 ID 与 `SaveText` / `LoadText` 类名、`Save Text` / `Load Text` 显示名以及其它 I/O 节点的完整单词写法一致；`Save Text` 现在支持 `txt` / `csv` / `md` / `json`，`Txt` 也已名不副实。显示名、端口、默认值与文件格式均未变化。
- refactor(io)：通过 ComfyUI 的 Node replacement API 注册这两个改名（`utils/_node_replacements.py`，由 `on_load` 调用）：旧 ID 的工作流可在「缺失节点」面板一键换到新节点（连线与 widget 值一并迁移，`old_widget_ids` 负责旧 `widgets_values` 的位置映射），仍使用旧 class_type 的 API prompt 会在执行前自动改写（服务端会按 `input_mapping` 重建 `inputs`，因此映射必须显式列全）。不支持节点替换的旧版 ComfyUI 仍需手动重新添加节点。
- test：锁定两个新 node_id，并校验迁移表与节点 schema 的输入名 / widget 顺序一致。
- docs：在 `Save Text` / `Load Text` 文档补充改名与迁移说明，并在 `nodes/__init__.py` 写明改名规范。

**v4.4.0**
- feat(float)：新增 `Float Mask Area Ratio`，把遮罩覆盖整张图像的面积比例输出为 `0–1` 浮点数：遮罩软值按权重计算（羽化、抗锯齿边缘得到真实覆盖率，而不是按整像素放大），批次取平均，超出 `0–1` 先钳制，`None` / 空张量 / 非遮罩输入返回 `0.0`；`round`（`0–10`，默认 `2`，名称与范围同 `Range Mapping`）控制小数位；前端会直接在 `float` 输出上显示该数值。
- feat(text)：新增 `Text System Prompt`，把 `utils/system_prompt/` 下的每个 `.txt` 作为单层 `<模型>/[<语言>] <名称>` 下拉项，选中后原样输出到 `string`；键表在启动时扫描一次，改已有条目正文按 mtime 生效、不必重启，`_` / `.` 开头的文件不进下拉，目录为空或键不存在时输出 `""` 而不阻塞工作流。内置 Qwen-Image-2.1 的 `t2i` / `edit` 正文改编自 benjiyaya/ComfyUI-Qwen-Image-2.1-Prompt-Enhancer（MIT），已改为纯文本输出。
- feat(image)：重构 `Image Crop With BBox Mask` 的 `auto` 预设为自适应构图——先忽略稀疏噪点（只丢掉比最密行/列轻 10 倍、且累计不超过总量 1% 的边），去噪 bbox 的比例与最近标准比例的线性偏差 ≤30% 时才吸附，对齐后的框必然能放进原图、不会再“装不下就整幅返回”；`scale_strength` 改为取景权重，`0` 贴遮罩、`1` 近似全图，宽高各自在对数尺度上过渡；`crop_to_side` / `crop_to_length` 非 `None` 时仍由它们接管尺寸、`scale_strength` 不参与。旧版 `auto`（按原图比例吸附标准比例）保存的工作流重新打开后输出会变化，属预期。
- feat(util)：`Range Mapping` 的小数位输入由 `rounding` 更名为 `round`（范围 `0–10`、默认 `3` 不变），与新浮点节点统一；旧工作流的该参数会回落到默认值。
- refactor(shared)：把成对像素颜色估计迁到 `utils/_color_fit.py` 并被 `Image Align Change Mask` 复用，结构一致性采样、增益/偏置上限与留出验证收敛到一处；实际施加的校正幅度与原先一致，渲染结果不变。
- refactor(pad)：统一 `pad_color` 的空值语义，覆盖 `Image Pad By BBox Mask`、`Image Edge Crop/Pad`、`Multi Image Batch`、`Multi Image Stitch`、`Multi Video Stitch`、`Image Main Stitch`、`Image Edit Stitch`、`Image Resize Universal` / `Area` 与 `Image Minimum Area`——留空（或填 `transparent`）时一律输出 RGBA：3 通道输入会扩成 4 通道，原内容保持不透明、补边区域为 `(0,0,0,0)`（resize 系列只在 `pad` 模式下扩展，`crop` / `stretch` 没有补边、仍为 RGB）。显式颜色继续补不透明 alpha，resize 系列的空值底色不再回落到黑色。留空过该字段的 RGB 工作流输出通道数会变化，建议重新检查。
- test：补充颜色拟合内核、`Float Mask Area Ratio`、`Text System Prompt`、`auto` 取景链路（噪点、长条图、比例吸附、`divisible_by`、`scale_strength` 过渡、贴边主体平移、批次）以及空值 / `transparent` 补边的回归测试。
- docs：新增两个新节点的中英文文档，更新 `Image Crop With BBox Mask` / `Range Mapping` 文档，在 README 节点列表中新增「浮点节点」分区，并在致谢中标注内置 Qwen-Image-2.1 提示词的来源，同步更新日志。

**v4.3.0**
- feat(image)：新增 `Image Shift`，按 `shift_x` / `shift_y` 平移整批图像，可循环卷回（`cyclic`）或用 `background_color`（写法与 `Image Alpha Split` 相同，含 `sm`）填充空位，输出平移后的 `image`、对应的 `mask` 与用于无缝贴图的模糊接缝 `border_mask`；保持通道数（含 alpha），遮罩按帧匹配，非循环模式边界像素级精确；可选 `pad` 会把平移结果环向扩展（另出 `pad_mask` 标出补边），让穿过画布边界的接缝可以带上下文 inpaint。
- test：补充循环/非循环边界、零位移、alpha 遮罩、逐帧遮罩匹配、接缝带几何、`pad` 环向扩展 / `pad_mask` 与空批次的回归测试。
- docs：新增 `Image Shift` 中英文文档，并同步 README 节点列表与更新日志。

**v4.2.1**
- fix(text)：`Text Path Extract` 路径解析异常时 `value` 输出也返回 `fallback`（原先返回 `None`），避免下游收到端口未声明的类型；并为异常路径补了回归测试。
- docs：在 `Text Path Extract` 文档中补充解析异常时的 fallback 说明。

**v4.2.0**
- feat(text)：新增 `Text Path Extract`，从 `text` 输入框（JSON、代码块 JSON、Python 字面量、宽松 JSON 或普通文本）用 `[0].content`、`[-1].bbox[0]`、`[*].content` 等路径取值，输出 `auto` / `json` / `text` / `csv` 文本、`value` 原值与 `count` 数量；默认路径 `[*]` 列出所有项，`[*].content` / `[*].bbox` 可收集整组（`json` 输出一个完整 JSON 数组），路径末尾写 `.count` / `.length` / `[#]` 可直接计数；`count` 输出名在前端会显示该数字（如 `3 count`）。
- refactor(shared)：把 `Text Custom Extract` 的类 JSON 解析迁到 `utils/_json_path.py`，与新的路径查询、格式化方法共用一份实现。
- test：补充路径语法、宽松解析回退、输出格式与 `Text Custom Extract` 共享解析的回归测试。
- docs：新增该节点的中英文文档，并同步 README 节点列表与更新日志。
- feat(conversion)：新增 `Seedream BBox to Mask`，把 Seedream 的 `<bbox>x1 y1 x2 y2</bbox>` 千分位坐标（`x = round(px / width * 1000)`）或图层 `bounding_box` 反解回像素并栅格化成矩形遮罩（只处理 bbox，`<point>` 忽略）：`separate` 每个框一张 mask、`merge` 合并为一张，并输出 `count`；解析不绑格式（标签、`bbox(...)`、JSON、裸数字、全角标点、`图1` / `Image 1` 前缀）；坐标单位只有 `normalized`（千分位 0-1000）与 `absolute`（像素）二选一，格式固定 xyxy（right/bottom 是边界）；图层拆分的 `bounding_box` 可整段贴入，两个字段都在时按 `coord_mode` 取、只剩一个时用该字段自己的单位，每层只出一个框；normalized 下遇到 >1000 的像素值直接报错提示改 `absolute`。
- test：补充归一化反解、多点/多框批次、点选圆点、xywh 与 auto 空间、越界收敛与空输入的回归测试。

**v4.1.0**
- feat(conversion)：新增 `Any to Any`，通过 `*` 通配端口把任意值原样透传，让声明类型不同的输出与输入也能连线，不做真正的类型转换。
- feat(int)：新增 `Int Mask Count`、`Int Audio Count`、`Int Text Count`，分别统计动态 `mask_X` / `audio_X` / 通配 `text_X` 输入；空值判定与 `Any Empty Bool` 一致，图像/遮罩批次按帧计数、列表输出先展开再计数，`Int Image Count` / `Int Video Count` 同步改用 `utils/_count_ops.py` 共享实现。
- feat(logic)：`Multi Switch Select` 的 `select` 支持独立写法 `a` / `all`（大小写不敏感），一次惰性选中全部已连接输入；`Image Batch Index` 仍只接受数字语法。
- feat(io)：`Load PS` 的 `preview` 默认改为 `true`；同时把 psd_tools 日志级别设为 WARNING，屏蔽未知 image resource / tagged block 的 INFO 噪音，保留 WARNING/ERROR。
- feat(io)：`Save Audio` 的新节点与未知旧值默认使用 `mp3`（320 kbps）；节点内播放器改用独立 DOM 容器，在经典画布与 Nodes 2.0 下都保持完整宽度，并在无关执行消息到达时保留上一次预览。
- fix(multi)：`Multi String Join` 的 `string_1` 改为可选纯插槽输入，动态追加的 `string_N` 不再错位到节点顶部设置区。
- refactor(shared)：`Multi Image Batch`、`Multi Video Stitch` 与 resize 共享层改用 `utils/_image_ops.py` 的 `parse_pad_color` / `pad_to_rgb`，去掉节点内重复实现。
- test：补充 `Any to Any`、三个新计数节点、`Multi Switch Select` 全选与 `Save Audio` mp3 回退的回归测试。
- docs：新增 4 个节点的中英文文档，更新 `Load PS` / `Save Audio` / `Multi Switch Select` / `Multi String Join` 以及计数节点文档，并同步 README 节点列表与更新日志。

**v4.0.0**
- **I/O 大版本升级**：统一 `Load Text` / `Save Text` 的文本读写与元数据链路，新增 `Save Audio`，`Save Video` 按源容器安全保存，`Load PS` 改为按需图层预览与缓存。
- **逻辑与共享层**：`Multi Switch Select` 共用 `Image Batch Index` 的区间语法并支持多选；重复的图像/视频/文本/文件辅助代码收敛到 `utils/_*.py`，由扩展后的一致性检查与回归测试覆盖。
- **兼容性**：所有节点 ID 保持 `1hew_*` 不变；`Save Text` 使用可选 STRING `text` 端口（原 `any`），`Load Text` 移除 `encode`，旧工作流由前端自动迁移；`Save Audio` 依赖 PyAV。
- **文档**：中英文节点文档与 README 同步；v4.0.0 之前的更新日志折叠归档。

<details>
<summary><b>3.x 版本更新日志</b></summary>

**v3.31.0**
- fix(io)：`Save Video` 保存 WebM/VP8 等源视频时按源容器命名（`.webm` / `.mp4` / `.mkv`，编码不兼容时回退 Matroska），不再强制 MP4 并报 `'mp4' format does not support 'vp8' codec`；元数据 remux 与静音音轨封装也兼容当前 PyAV 版本
- feat(io)：新增 `Save Audio`，将 AUDIO 保存为 FLAC / WAV / MP3 / Opus，支持输出/临时目录、自动编号或固定文件名、可选元数据与批量拆分，并在未连接音频时直接空输出、不写文件；节点内嵌音频播放器，保存后可直接试听，效果与原生 `Save Audio (Advanced)` 一致
- feat(io)：`Save Text` 支持 `txt` / `csv` / `md` / `json`，固定 UTF-8 输出，可选追加 workflow/prompt 元数据，输入为空时同步清空节点内预览；输入端口由 `any` 改为可选 STRING `text`
- feat(io)：`Load Text` 新增文件上传、节点内即时预览、自动编码识别，并自动剥离 `Save Text` 写入的元数据块；移除 `encode` 输入，旧工作流由前端自动迁移
- feat(io)：`Load PS` 预览改为按需加载——新增 `/1hew/view_ps_info` 与 `/1hew/view_ps_layer` 接口列出图层并用 LRU 缓存生成单层 PNG 预览，merged 预览复用内嵌合成图，`all_layers` 在经典模式使用原生批次预览、Nodes 2.0 使用单层查看器，节点框随图片比例展开/收起
- feat(logic)：`Multi Switch Select` 的 `select` 改为与 `Image Batch Index` 相同的 1-based 区间/列表写法（`1,3`、`1-3`、`[1,3]`、`:步长`、负数），支持多路选择；两节点共用新增的 `utils/_index_range.py`
- refactor(utils)：把重复的图像/视频/文本/文件辅助函数收敛到 `utils/_*.py`，并在 `scripts/check_node_consistency.py` 中强制一文件一节点、禁止跨分类引用节点模块

**v3.30.1**
- refactor(logic)：`Image Minimum Area` 的 `divisible_by` 参数移到 `fit` / `pad_color` 之后，参数顺序与 `Image Resize Universal` 一致；旧工作流中的该节点建议重新检查参数
- fix(detect)：`Detect Remove SolidBG UnMult` 的色域安全反预乘对齐 `UnMult (Auto Background)` 2026-10-15 的修复——负通道截断、正通道超限时按峰值整体缩放，单个负通道不再把整像素回退为原始 RGB
- fix(color)：`Image Color Restore` 的孔洞填充在图像四周全为前景（如 1–2px 透明边）时直接跳过，不再把整张图误填为前景

**v3.30.0**
- feat(multi)：新增 `Multi Video Stitch`，把动态 `video_X` 输入首尾拼接成一段视频，支持 `crop` / `pad` / `stretch` 尺寸统一、可选 `get_video_size` 参考视频尺寸，并可配置 `pad_color` 与 `fps`（默认 `video_1` 沿用第一段，也可填数字或 `auto`）；前端动态端口表会把 `get_video_size` 固定在所有 `video_X` 之后
- feat(text)：新增 `String Resolution Seedance 2.5 Multimodal Video`，按输入视频的总像素面积推断最接近的 Seedance 2.5 分辨率档位（`480p` / `720p` / `1080p` / `2k` / `4k`），未连接视频时透传所选标签
- feat(detect)：新增 `Detect Remove SolidBG UnMult`，从图像边缘自动估计纯色背景并做 UnMult 反解得到 alpha，可用 `threshold` 清理低 alpha、用 `background_color`（或 `sm` 智能底色）合成底色，输出前景图与 alpha 遮罩
- refactor(image_resize)：让 `Image Resize Area` 的 `divisible_by` / `fit` 与 `Image Resize Universal` 对齐——所有分支都把输出宽高对齐到倍数（区间内无倍数时不再报错），并把 `int` 输出改名为 `resolution`
- fix(io)：`Save Video by Image` 的音频准备/编码失败时改为抛出明确错误，不再静默丢弃音轨；保存失败时会清理占位与半成品文件

**v3.29.2**
- fix(image)：将 `Image Alpha Split` 的 `sm` 智能背景选择改为完整复刻 stroke-aware refiner 的评分与选择策略（候选灰色按需求使用 `#808080`），包含 OKLab/亮度对比、alpha 边界、采样分组、低分位和灰色阈值规则；同时支持灰度+alpha 输入

**v3.29.1**
- feat(image)：`Image Alpha Split` 的 `background_color` 新增 `sm` 智能背景模式；对每张带 alpha 的图片从黑、白和 `#808080` 中选择更利于主体及半透明边缘辨识的底色

**v3.29.0**
- feat(image_resize)：新增 `Image Resize Area`，按面积保持原比例缩放：将 `√(宽 × 高)` 夹到可配置区间并对齐倍数，同步处理可选遮罩，兼容 `Image Resize Universal` 的 `fit` / `pad_color` 行为，并且只在小图时懒加载可选 `upscale_model`
- fix(image)：`Image Alpha Join` 在 `image` 输入为空（未连接或空批次）时改为输出空，不再输出透明画布；空批次的 `mask` 按未输入处理
- fix(image)：`Image Alpha Split` 在 `image` 输入为空（未连接或空批次）时，`image` / `mask` 两个输出都返回空
- docs：新增 `Image Resize Area` 中英文文档并同步 README 节点列表


**v3.28.2**
- chore(tooling)：`scripts/check_node_consistency.py` 新增规则——`web/**/*.js` 中任何带引号的 `1hew_*` 字面量都必须是当前存在的 node_id，节点改名或删除后不会残留失效的前端引用

**v3.28.1**
- chore(tooling)：`scripts/check_node_consistency.py` 新增 `web/js/dynamic_port.js` 端口表校验——失效的 node_id、重复 key、`base` / `addType` / `select` / `outputBase` / `outputType` 不匹配、`initial` / `max` 非法都会直接报错

**v3.28.0**
- feat(text)：新增按模型区分的 `String Resolution` 选择器——`String Resolution GPT Image 2.0`（`1k` / `2k` / `4k`）、`String Resolution Gemini 3.1 Flash Image`（`0.5k` / `1k` / `2k` / `4k`）、`String Resolution Jimeng`（`1k` / `2k` / `4k`）、`String Resolution Doubao Seedream 5.0 Pro`（`1k` / `1.5k` / `2k`）与 `String Resolution Qwen Image 3.0 Pro`（`1k` / `2k`），替代通用 `String Resolution` 节点；旧工作流请改用对应模型节点
- feat(text)：新增 `String Ratio Doubao Seedream 5.0 Pro`（8 个比例）与 `String Ratio Qwen Image 3.0 Pro`（15 个比例），从输入图像推断最接近的支持比例
- refactor(image_resize)：`Image Resize Doubao Seedream 5.0 Pro` 预设改为按「最宽 → 正方形 → 最高」排列，与 API 节点 `aspect_ratio` 选项顺序一致
- docs：新增上述 7 个文本节点的中英文文档，移除通用 `String Resolution` 文档并同步节点列表；在节点文档中补充即梦 `String Resolution Jimeng` / `Image Resize Jimeng` 的按节点/模型可用档位表
- refactor(naming)：统一模型类节点的 display_name 为分词写法（`Image Resize Gemini 3.1 Flash Image`、`String Ratio GPT Image 2.0`、`Text Encode Qwen Image Edit` 等）；`node_id` 未变，旧工作流不受影响
- feat(image)：`Image Align Change Mask` 新增可选 `mask` 输入——对齐、颜色补偿与噪声估计只使用重绘区域以外的背景，只保留与该区域重叠的整块变化岛（mask 按画到的像素原样使用）
- chore(tooling)：新增 `scripts/check_node_consistency.py`，并在 `nodes/__init__.py` 写明命名规范；以 `nodes/**/*.py` 为唯一真源，重复的 node_id/display_name、缺失或多余的 `web/docs`、README 节点列表漂移、`pyproject.toml` 与更新日志版本不一致都会直接报错

**v3.27.0**
- feat(logic)：新增 `Image Area Compare`，比较两个 IMAGE 输入的像素面积（宽 × 高）大小，按比较符输出布尔值
- fix(image_resize)：移除与 `Image Resize Qwen Image 3.0 Pro` 完全重复的 `Image Resize Qwen Image 3.0` 节点，旧工作流请改用 Pro 节点
- refactor(image)：重构 `Image Alpha Edge`，收边/扩边与羽化只修改 alpha 通道，不再模糊或重染主体 RGB；仅对新出现的可见像素做 alpha 感知的颜色延展，替代旧的实心区 RGB 外扩
- docs：新增 `Image Area Compare` 中英文文档，更新 `Image Alpha Edge` 文档并同步节点列表

**v3.26.0**
- feat(image)：新增 `Image Alpha Edge`，对带 alpha 图像的边缘做向内收边/向外扩边与羽化，内置 RGB 外扩，用于清理抠图毛边（填孔仍由遮罩节点负责）
- feat(image_resize)：新增 `Image Resize Doubao Seedream 5.0 Pro`（官方 1k/1.5k/2k 精确预设）与 `Image Resize Qwen Image 3.0`、`Image Resize Qwen Image 3.0 Pro`（1k/2k 预设与动态尺寸）
- refactor(image_resize)：重建 `Image Resize GPT Image 2.0` 的 `1k`/`2k` 预设为 16 的精确倍数，并让 `4k` 档在官方限制与 `3840` 最长边上限内严格等比
- refactor(color)：`Image Color Restore` 输出改名为 `image` / `unchanged_mask`，`unchanged_threshold` 默认值改为 0（自动）
- docs：新增上述图像与尺寸节点的中英文文档并同步节点列表

**v3.25.0**
- feat(color)：新增 `Image Color Restore`，将已对齐的 AI 编辑图颜色还原到参考图，并平滑物体移除/遮挡产生的接缝
- feat(mask)：新增 `Mask Levels`，对灰度遮罩做色阶（black_point/white_point）调整，支持反相与二值退化
- refactor(image)：`Image Align Change Mask` 的 `expand`/`feather` 默认值调整为 16/8
- docs：新增上述两节点的中英文文档并同步节点列表

**v3.24.0**
- feat(image_resize)：统一 `auto`（先按面积定档→档内选比例）到 GPT Image 2.0 / Gemini30Pro / Gemini31Flash / Jimeng 四个 resize 节点
- feat(image_resize)：Jimeng `auto` 排除 `[2.0_pro]` 预设
- docs：同步四个 resize 节点的中英文文档与节点列表

**v3.23.1**
- fix(io)：`Load Video` 与 `Load Video to Image` 支持绝对路径和相对于 ComfyUI 输入目录的路径，并统一应用于目录扫描与缓存变化判断
- fix(io)：加载和保存支持透明通道的视频流；处理透明 MOV 时使用 ProRes 4444 输出
- fix(io)：`Save Video` 收到 `source_path` 时优先保留原始视频流，避免不必要的重新编码导致透明通道丢失

**v3.23.0**
- feat(int)：新增 `Int Video Count`，统计动态 `video_X` 输入中的已连接视频数量
- docs：新增 `Int Video Count` 中英文文档并同步节点列表
- feat(conversion)：新增 `Video to URL`，将 ComfyUI VIDEO 对象上传为公网 URL，并支持内容缓存复用
- feat(conversion)：`Image to URL` 的 image 输入改为可选，未连接时输出空字符串

**v3.22.0**
- feat(conversion)：新增 `Video to Image`，从 ComfyUI VIDEO 对象中提取图像、音频、FPS 和帧数

**v3.21.2**
- feat(image_resize)：更新 `Image Resize GPT Image 2.0`，支持 1:3–3:1 比例预设，并按 GPT Image 2 尺寸限制调整 1k/2k/4k 分辨率

**v3.21.1**
- feat(image_crop): `Image Edge Crop/Pad` 兼容 RGBA 透明通道输入，pad 默认透明、crop 保持 alpha，支持 `transparent` 关键字与 4 分量颜色字符串（如 `255,0,0,128`）

**v3.21.0**
- feat(logic): 添加 `Text Compare` 节点，支持字符串相等、包含、前后缀与正则布尔比较
- feat(text): 扩展 `String Ratio Gpt20Image` 与 `String Ratio Gemini31FlashImage` 的支持比例集合，使其与最新选择器预设一致
- refactor(image_resize): 对齐 `Image Resize Gemini30ProImage` 与 `Image Resize Gemini31FlashImage` 的预设比例族与排序

**v3.20.0**
- feat(image): 添加精简版 `Image BW Matte`，固定使用 `auto + soft` 生成遮罩，仅保留 `gamma`、向内收边与羽化参数
- feat(mask): 添加 `Mask Stroke` 节点，支持按百分比宽度生成遮罩外廓描边

**v3.19.1**
- feat(conversion): 添加 `Image to Mask` 节点，支持可选图像按亮度转遮罩，未连接时输出 64x64 全黑遮罩
- refactor(conversion): 将 `Mask to Image` 从遮罩操作分组移动到转换分组

**v3.18.1**
- fix(image_resize): 修正 `Image Resize Gemini31FlashImage` 的 `[1k] 4:1` 预设为 `2064x512`

**v3.18.0**
- feat(logic): 添加 `Int Number Compare` 与 `Float Number Compare`，支持两个数值按比较符输出布尔结果

**v3.17.1**
- feat(image_blend): `Image Mask Blend` 的 `background_color` 支持 `edge`/`e` 边缘平均色与 `extend`/`ex` 边缘扩展填充

**v3.17.0**
- feat(image_crop): 添加 `Image Pad By BBox Mask`，支持按 bbox 遮罩将局部图像补回整张遮罩画布并使用可配置颜色填充空白区域

**v3.16.0**
- feat(image_resize): 添加 `Image Resize GPT Image 2.0`，支持与 Gemini 统一的 auto 预设匹配、dynamic 动态保比例档位与 1k/2k/4k 固定预设尺寸

**v3.15.1**
- refactor(io): `Get File Count` 增加 `psd` 扫描、列表形式的 `filename` / `file_path` 输出与 `filename_suffix` 控制；`Load Image.filename` 与 `Load PS.layer_name` 改为字符串列表输出
- refactor(logic): `text_match_value` 支持将简单数字与布尔文本自动输出为对应类型

**v3.15.0**
- feat(io): 添加 `Load PS` 节点，支持读取单个 PSD/PSB 的指定图层、全部图层批次或完整合成图，并提供拖拽上传与节点预览
- refactor(batch): 重整批处理取样节点，为 `Image Batch Range` / `Mask Batch Range` 增加 `step` 与 `num_frame=0`，并用 `Image Batch Index`、`Image Batch Uniform` 替换 `Image Batch Extract`
- refactor(text): 增强 `List Custom Int` 与 `List Custom Float`，支持更灵活的多行数值/区间/步长文本解析

**v3.14.0**
- feat: 添加批量图像列表、图像计数、列表交错与遮罩外接框等实用节点
- fix: 优化 `Image Mask Crop` 输出通道与 alpha 处理

**v3.13.0**
- feat(text): 新增 `String Ratio Gpt20Image`，使用 GPT 2.0 图像模型比例集合（`3:2`、`1:1`、`2:3`、`5:4`、`4:5`、`16:9`、`9:16`、`21:9`、`3:4`、`4:3`）

**v3.12.0**
- feat(text): 将 `String Image Ratio Gemini31FlashImage` 重命名为 `String Ratio Gemini31FlashImage`，并将 `String Image Resolution` 重命名为 `String Resolution`，同步对齐文件名、节点名与文档命名

**v3.11.0**
- feat(image): 添加 `Image Batch Interleave` 节点，支持将图像批次按连续分段后做列优先交错重排

**v3.10.0**
- feat(image): 添加 `Image Alpha Join`

**v3.9.0**
- feat(image): 添加 `Image Alpha Split` 节点，支持提取 alpha 为 `mask`，并将透明图按可调 `background_color` 铺到底色

**v3.8.0**
- feat(conversion): 添加 `Image to URL` 节点，支持 `auto` / `kefan` / `data` 三种模式输出 URL

**v3.7.2**
- build(repo): 将历史中的 `fonts/*.otf` 迁入 Git LFS 以减小克隆体积，无节点行为变更

**v3.7.1**
- feat(image_resize): 添加 `Image Resize Square` 节点，提供 256/512/1024/2048/4096 方形预设，并支持 `auto` 与 `auto (0.5k | 1k)` 自动匹配

**v3.6.0**
- feat(mask): 添加 `Mask to Image` 节点，支持黑白区域颜色映射、`fill_hole` 与可选 RGBA 输出

**v3.5.2**
- refactor(io): 调整 `Save Text` 节点命名设置与文件名生成逻辑

**v3.5.1**
- refactor(io): 优化视频加载/保存兼容性，并在 `save_output` 关闭时保留 `Save Image` 预览

**v3.5.0**
- feat(io): 添加 `Load Text` 与 `Save Text` 节点

**v3.4.0**
- feat(nodes): 新增 `Image Resize Gemini30ProImage`、`Image Resize Gemini31FlashImage`、`Detect Remove BG`、`Detect Remove BG Refine`、`text_match_rownum` 节点；同时将 resize 相关能力独立整理为 `image_resize` 分组，并同步补齐对应文档与 README 节点列表说明。

**v3.3.0**
- feat(conversion): 添加 `Mask to SAM3 Box`、`Text to Any` 节点

**v3.2.6**
- refactor(condition): 优化 `Text Encode QwenImageEdit` 节点

**v3.2.3**
- refactor(io): 优化 IO 组

**v3.2.1**
- feat(io): 添加视频加载条

**v3.2.0**
- refactor(io): 重构 IO 组

**v3.1.0**
- feat(io): 添加 `Save Video by Image` 节点，用于将图像序列编码保存为视频
- refactor(color): 优化 `Match Brightness Contrast` 节点一致性选项

**v3.0.8**
- refactor(image_crop): 优化 `Image Crop With BBox Mask` 节点
- refactor(color): 优化 `Match Brightness Contrast` 节点

**v3.0.7**
- feat(color): 添加 `Match Brightness Contrast` 节点

**v3.0.6**
- feat(mask): 添加 `Mask Repeat` 节点，支持遮罩批量重复与反转
- feat(io): 添加 `Get File Count`、`Load Image From Folder`、`Load Video From Folder` 节点，优化文件加载逻辑与稳定性

**v3.0.5**
- feat(image_tile): 合并 `Image Tile Split` 和 `Image Tile Split Preset` 节点为统一的 `Image Tile Split` 节点

**v3.0.2**
- feat(text): 添加 `String Filter` 节点
- feat(text): 添加 `String Join Multi` 节点
- feat(conversion): 添加 `Text List to String` 节点

**v3.0.1**
- feat(image): 添加 `Image PingPong` 节点，用于批量往返帧生成，支持预反转与拼接处去重、帧数截取
- feat(audio): 添加 `Audio Duration` 节点，用于获取音频时长（秒）

**v3.0.0**
- build: 版本升级至 3.0.0

</details>

<details>
<summary><b>2.x 版本更新日志</b></summary>

**v2.0.5**
- feat(multi): 新增 `Multi String Join`、`Multi Image Batch`、`Multi Mask Batch`、`Multi Image Stitch`
- feat(image): 新增 `Image Three Stitch` 节点
- feat(condition): 新增 `Text Encode QwenImageEdit Keep Size` 节点

**v2.0.3**
- feat(image_blend): 为 `Image Mask Blend` 节点新增 `output_mask_invert` 参数

**v2.0.0**
- 重要变更：重大版本更新，升级到 2.0.0 后，已有 1.x 工作流需重新设置节点与参数方可正常运行，请谨慎更新。

</details>

<details>
<summary><b>1.x 版本更新日志</b></summary>

**v1.2.46**
- feat(detection): 添加 `DetectGuideLine` 节点

**v1.2.45**
- feat(detection): 添加 `DetectYolo` 节点，支持YOLO模型目标检测

**v1.2.44**
- feat(util): 添加 `Workflow Name` 节点

**v1.2.43**
- feat(logic): 添加 `Video Cut Group` 节点

**v1.2.42**
- feat(logic): 添加 `Image Batch Extract` 节点，支持从批量图像中提取特定图像，提供多种模式包括自定义索引、步长间隔和均匀分布

**v1.2.40**
- feat(text): 添加 `IntWan` 节点，支持生成4n+1等差数列序列，具有可配置步长控制和范围验证功能
- refactor(logic): 增强 `Image Batch Split` 和 `Mask Batch Split` 节点，改进边界条件处理和全面错误恢复机制

<details>
<summary><b>v1.2.39</b></summary>

- feat(logic): 添加 `Image Batch Group` 节点，支持智能图像批次分组，具有重叠处理和灵活填充策略

</details>

<details>
<summary><b>v1.2.38</b></summary>

- refactor(image): 增强 `ImageResizeUniversal` 节点，完善 mask 处理逻辑

</details>

<details>
<summary><b>v1.2.37</b></summary>

- feat(image): 增强 `Image Solid` 节点，新增高级颜色参数
- feat(image): 添加 `ImageGridSplit` 节点，支持将图像分割为网格布局，提供灵活的输出选项

</details>

<details>
<summary><b>v1.2.36</b></summary>

- feat(conversion): 增强 `URL to Video` 节点

</details>

<details>
<summary><b>v1.2.35</b></summary>

- feat(image): 添加 `Image Resize Qwen Image` 节点，专为 Qwen 视觉模型优化的图像缩放器，提供 7 种预设分辨率和自动宽高比选择

</details>

<details>
<summary><b>v1.2.32</b></summary>

- feat(image): 添加 `Image Solid Flux Kontext` 节点，支持基于 Flux Kontext 尺寸预设生成纯色图像
- feat(image): 添加 `Image Solid Qwen Image` 节点，支持基于 QwenImage 尺寸预设生成纯色图像

</details>

<details>
<summary><b>v1.2.31</b></summary>

- fix: 修复相关bug，提升稳定性

</details>

<details>
<summary><b>v1.2.28</b></summary>

- feat(mask): 添加 `Mask Paste by BBox Mask` 节点，支持简化遮罩粘贴，具有自动基础遮罩创建和边界框检测功能
- feat(image_tile): 添加 `Image Tile Split Preset` 节点，提供预定义分辨率预设和智能瓦片尺寸选择
- feat(image): 添加 `Image Rotate with Mask` 节点，支持高级图像旋转，具有遮罩支持和多种填充模式
- feat(text): 增强 `Text Load Local` 节点，新增 `user_prompt` 参数，支持将JSON内容与额外用户提示词结合

</details>

<details>
<summary><b>v1.2.26</b></summary>

- feat(image_crop): 增强 `Image Crop with BBox Mask` 节点，添加精确尺寸控制功能，新增 `crop_to_side` 和 `crop_to_length` 参数

</details>

<details>
<summary><b>v1.2.25</b></summary>

- feat(image_crop): 为 `Image Paste by BBox Mask` 节点添加 `apply_paste_mask` 参数，用于控制智能缩放行为

</details>

<details>
<summary><b>v1.2.24</b></summary>

- feat(image_crop): 为 `Image Paste by BBox Mask` 节点添加 `opacity` 透明度参数，用于控制粘贴图像的透明度
- feat(image): 增强 `Image Stroke by Mask` 节点，添加批处理支持，可处理多个图像和遮罩

</details>

<details>
<summary><b>v1.2.23</b></summary>

- fix(image): 增强 `Image Stroke by Mask` 节点颜色解析逻辑，支持RGB字符串格式并改进默认兜底为白色
- fix(image): 增强 `Image Paste by BBox Mask` 节点旋转参数

</details>

<details>
<summary><b>v1.2.21</b></summary>

- feat(text): 添加 `Text Filter Comment` 节点，支持过滤单行注释（#开头）和多行注释（三引号包裹），保留非注释空行
- feat(text): 添加 `Text Join by Text List` 节点，支持将任意类型列表合并为字符串，支持前缀、后缀和自定义分隔符
- refactor(text): 重构 `Text Format` 节点为 `Text Prefix Suffix`，优化通配符输入处理和格式化功能

</details>

<details>
<summary><b>v1.2.18</b></summary>

- feat(sample): 添加 `Step Split` 节点，用于高低频采样步数分离，支持百分比和整数输入模式

</details>

<details>
<summary><b>v1.2.17</b></summary>

- feat(image_crop): 优化 `Image Crop with BBox Mask` 节点

</details>

<details>
<summary><b>v1.2.15</b></summary>

- feat(text): 添加 `Text Join Multi` 节点，支持多个文本输入的连接和动态变量引用
- feat(image_crop): 添加 `Image Edge Crop Pad` 节点，支持智能边缘裁剪和填充，提供遮罩输出功能
- feat(image_blend): 增强 `Image Luma Matte` 节点，新增羽化和透明度输出功能，支持多种颜色格式和边缘处理

</details>

<details>
<summary><b>v1.2.13</b></summary>

- feat(text): 添加 `Text Load Local` 节点，支持从prompt目录加载JSON格式提示词文件，提供中英文双语输出

</details>

<details>
<summary><b>v1.2.12</b></summary>

- feat(text): 添加 `Text Format` 节点，支持通配符输入的灵活文本格式化功能

</details>

<details>
<summary><b>v1.2.9</b></summary>

- feat(image_crop): 重构 Image Crop with BBox Mask 节点

</details>

<details>
<summary><b>v1.2.8</b></summary>

- feat(image): 添加 `Image Resize Flux Kontext` 节点，支持图像和遮罩的尺寸自动选择和手动选择
- feat(image): 优化 `Image Edit Stitch` 节点图像拼接算法和参数处理

</details>

<details>
<summary><b>v1.2.7</b></summary>

- feat(text): 添加 `List Custom Seed` 节点，支持生成唯一随机种子列表和control after generate功能

</details>

<details>
<summary><b>v1.2.6</b></summary>

- feat(image_hlfreq): 添加高低频分离节点组，包含 `Image HLFreq Separate`、`Image HLFreq Combine` 和 `Image HLFreq Transform` 三个节点，支持RGB、HSV、IGBI三种频率分离方法

</details>

<details>
<summary><b>v1.2.5</b></summary>

- feat(mask): 添加 `Mask Fill Hole` 节点，用于填充遮罩中的封闭区域孔洞，支持批量处理。

</details>

<details>
<summary><b>v1.2.3</b></summary>

- fix(image_blend): 修复 `Image Blend Modes by Alpha` 节点设备不一致的问题

</details>

<details>
<summary><b>v1.2.2</b></summary>

- feat(image): 添加 `Image BBox Overlay by Mask` 节点，基于遮罩的图像边界框叠加

</details>

<details>
<summary><b>v1.2.1</b></summary>

- refactor(image/crop): 重命名节点类并更新相关文档
- feat(image_crop): 增强 `ImageCropByMaskAlpha` 节点的功能和输出选项

</details>

<details>
<summary><b>v1.2.0</b></summary>

- feat: 新增 `conversion` ，重构图像混合与遮罩处理

</details>

<details>
<summary><b>v1.1.6</b></summary>

- feat(ImageEditStitch): 添加 spacing 参数控制拼接图像间的间距

</details>

<details>
<summary><b>v1.1.5</b></summary>

- feat: 新增文本处理和逻辑节点，优化现有节点功能
- refactor(util): 重构工具节点，重命名节点 `RangeMapping` 和 `PathBuild`
- feat(logic): 新增 `ImageListAppend` 节点用于图像列表合并
- feat(text): 新增 `TextCustomList` 和 `TextCustomExtract` 文本处理节点
- style: 清理节点参数标签，保持简洁统一

</details>

<details>
<summary><b>v1.1.2</b></summary>

- feat(image_tile): 改进 `Image Tile Merge`算法，使用权重蒙版和余弦渐变实现完美无缝拼接

</details>

<details>
<summary><b>v1.1.1</b></summary>

- feat(image_crop): 为 `Image BBox Paste` 添加智能批次处理功能

</details>

<details>
<summary><b>v1.1.0</b></summary>

- build: 添加 tile 新节点
- feat: 更新节点功能
- docs: 添加中英文文档，完善节点说明

</details>

<details>
<summary><b>v1.0.5</b></summary>

- 添加 `Path Select` 

</details>

<details>
<summary><b>v1.0.4</b></summary>

- 修复 `Image Cropped Paste` 错误，添加批处理功能。

</details>

</details>



## 📋 节点列表

### 🖼️ 图像处理节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Solid | 生成纯色图像，增强颜色参数支持多种输入格式和多种尺寸预设 |
| Image Alpha Join | 将可选 `image` 与 `mask` 合并为 4 通道图像；`image` 为空时输出为空，`mask` 缺失时用全 alpha 兜底 |
| Image Alpha Split | 提取 alpha 作为 `mask`，同时将 RGBA 或带 alpha 的图像铺到可配置底色上；`image` 为空时输出为空 |
| Image Rotate with Mask | 高级图像旋转，支持遮罩集成、多种填充模式和遮罩中心旋转选项 |
| Image Edit Stitch | 图像拼接与缝合，支持图像/遮罩列表合并为批次后广播拼接与多种拼接模式 |
| Image Main Stitch | 主画面拼接，支持动态 `image_2..image_N`（含列表输入合并为批次）与方向/尺寸匹配/间距/填充 |
| Image Smart Stitch | 原尺寸智能拼接，支持动态 `image_2..image_N`（含列表输入展平），按图片实际宽高与目标画幅自动选择行列排布（比例表与 Gemini 一致），可配对齐、间距、背景色与可选重排 |
| Image Add Label | 为图像添加文本标签，并在 RGBA 输入时自动保留 alpha |
| Image Plot | 图像绘制和可视化工具，输入含 alpha 时自动保留 RGBA |
| Image Stroke by Mask | 对遮罩区域应用描边效果，支持自定义宽度和颜色 |
| Image BBox Overlay by Mask | 基于遮罩的图像边界框叠加，支持独立和合并模式 |
| Image Alpha Clean | 清理图像 alpha 透明边缘噪点，支持强度预设与仅检测模式 |
| Image Alpha Edge | 对带 alpha 图像的边缘做向内收边/向外扩边并羽化，内置 RGB 外扩以去除抠图毛边；填孔由遮罩节点负责 |
| Image BW Matte | 从图像生成适合抠图的 `mask`，固定使用 `auto + soft` 流程，并提供 `gamma`、向内收边与羽化参数 |
| Image Align Change Mask | 将 AI 编辑图与原图对齐，输出 clean/raw 变化遮罩、变化评分与叠加图，抑制小幅全局色彩漂移 |
| Image Blur | 整图高斯模糊，支持小数半径、逐帧批量处理，blur 为 0 时原图透传 |
| Image Shift | 按 `shift_x` / `shift_y` 平移整批图像，可循环卷回或用 `background_color` 填充空位（写法与 `Image Alpha Split` 相同，含 `sm`），并输出平移后的 `mask` 与用于无缝贴图的接缝 `border_mask`；可选环向扩展 `pad`（`0` = 关闭，另出 `pad_mask` 标出补边区域）可在 inpaint 前给跑出画布的接缝补上边界外上下文；保持通道数不变 |

### 📐 图像尺寸节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Resize Flux Kontext | 图像尺寸调整为 Flux Kontext 预设尺寸，支持图像和遮罩的自动/手动尺寸选择 |
| Image Resize Qwen Image | 专为 Qwen 视觉模型优化的图像尺寸调整，支持预设分辨率与自动匹配 |
| Image Resize Universal | 通用图像尺寸调整，支持多种比例来源、fit 策略与遮罩同步输出 |
| Image Resize Jimeng | 适配即梦常用分辨率的图像尺寸调整，支持按面积定档的 auto 匹配 |
| Image Resize Gemini 3.0 Pro Image | 适配 Gemini 3.0 Pro 预设分辨率，支持按面积定档的 auto 匹配与 image/mask 同步变换 |
| Image Resize Gemini 3.1 Flash Image | 适配 Gemini 3.1 Flash 预设分辨率，支持按面积定档的 auto 匹配与 0.5k/1k/2k/4k 档位 |
| Image Resize Gemini Nano Banana 3 | 适配 Gemini Nano Banana 3 官方预设分辨率，支持 1k/2k/4k/8k 档位、14 种比例与按面积定档的 auto 匹配 |
| Image Resize GPT Image 2.0 | 适配 GPT Image 2.0 尺寸，支持按面积定档的 auto 预设匹配、dynamic 动态保比例档位与 1k/2k/4k 固定预设 |
| Image Resize Doubao Seedream 5.0 Pro | 适配豆包 Seedream 5.0 Pro 官方 1k/1.5k/2k 精确预设，支持按档位自动匹配、动态尺寸与 image/mask 同步变换 |
| Image Resize Qwen Image 3.0 Pro | 适配 Qwen Image 3.0 Pro 的 1k/2k 预设，支持按档位自动匹配、动态尺寸与 image/mask 同步变换 |
| Image Resize Square | 通用方形尺寸适配节点，支持 256/512/1024/2048/4096 与 `auto`、`auto (0.5k \| 1k)` |
| Image Resize Area | 按面积自动缩放并保持原图比例（N = √面积，夹到 min/max 并对齐倍数；输出面积约 N²、宽高对齐倍数）；复用 Image Resize Universal 的 `fit` / `pad_color` / 遮罩行为，并支持可选懒加载 `upscale_model` |

### 🌈 颜色节点
| 节点名称 | 功能描述 |
|---------|----------|
| Match Brightness Contrast | 调整源图像的亮度和对比度以匹配参考图像 |
| Image Color Match | 将参考图像的颜色迁移到源图像，支持 wavelet/adain（原生）与 mkl/hm/reinhard/mvgd 及其组合（color-matcher），并支持批量循环匹配 |
| Image Color Restore | 将已对齐的 AI 编辑图颜色还原到原始参考图，并在物体移除/遮挡接缝处做局部平滑；输出校正图与可信未变化遮罩 |

### 🎨 图像混合节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Mask Blend | 基于亮度的图像蒙版合成，支持羽化、透明度输出和边缘扩展等多种背景策略 |
| Image Blend Mode by Alpha | 基于透明度的图像混合，支持多种Photoshop风格混合模式 |
| Image Blend Mode by CSS | CSS标准混合模式，基于 PyTorch 原生实现 |

### ✂️ 图像裁剪节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Mask Crop | 基于遮罩的批量裁剪，支持 RGB/RGBA 通道保持与可选遮罩 alpha 输出 |
| Image Crop Square | 方形裁剪，支持遮罩引导和缩放 |
| Image Crop With BBox Mask | 智能边界框裁剪，支持比例预设、`auto` 自适应构图（`0` 贴遮罩、`1` 近似全图，长条图与脏遮罩也不会把主体裁小）、缩放强度与整除约束 |
| Image Paste By BBox Mask | 裁剪图像回贴，支持多种混合模式 |
| Image Pad By BBox Mask | 按 bbox 遮罩将局部图像补回整张画布，并用指定颜色或策略填充空白区域 |
| Image Edge Crop/Pad | 智能边缘裁剪和填充，支持多种填充模式和遮罩输出 |
| Image Grid Split | 将图像分割为网格布局，支持灵活的行列配置和选择性输出选项 |
| Image Sheet Split | 按透明间隔自动拆分宫格，输出 RGBA 画布列表；`output_crop` 选择紧裁到每格内容的最小矩形，或保留原图尺寸和原位置 |
| Image Island Split | 透明图拆分（独立岛型）：按 Alpha 连通区域拆分透明图像为独立 RGBA 画布，支持 `spacing_scale` 相对间距倍率、`alpha_threshold`、`output_crop`  |

### 🧩 图像分块节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Tile Split | 图像分块分割，支持自动/网格/预设模式、重叠处理及参考图尺寸分割 |
| Image Tile Merge | 图像分块合并，智能拼接处理 |

### 🌊 高低频分离节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image HL Freq Separate | 高级频率分离节点，支持RGB、HSV、IGBI三种分离方法，提供精确的高低频图像分离和自动重组功能 |
| Image HL Freq Combine | 高级频率重组节点，支持RGB、HSV、IGBI三种重组模式，提供强度调整和批处理智能匹配 |
| Image HL Freq Transform | 高级细节迁移节点，支持IGBI、RGB、HSV三种迁移方法，实现从细节图像向生成图像的精确纹理细节迁移 |

### 🎭 遮罩操作节点
| 节点名称 | 功能描述 |
|---------|----------|
| Mask Separate | 将遮罩分离为独立的连通区域，支持排序和面积过滤 |
| Mask Select Island | 筛选目标遮罩中与选取遮罩重叠的独立岛并整岛保留，完全在外或仅贴边的岛会被排除 |
| Mask To BBox Mask | 将遮罩前景转换为最小外接矩形遮罩，支持合并/分离输出、阈值与面积过滤、区域排序和 `divisible_by` 向外对齐 |
| Mask Fill Hole | 填充遮罩中的封闭区域孔洞，支持批量处理 |
| Mask Stroke | 对遮罩生成可选补洞的外描边，支持百分比宽度和并集输出 |
| Mask Crop by BBox Mask | 基于蒙版区域的遮罩边界框裁剪 |
| Mask Paste by BBox Mask | 简化遮罩粘贴，支持自动基础遮罩创建和边界框检测 |
| Mask Repeat | 批量重复遮罩，支持反转功能 |
| Mask Alpha Clean | 清理遮罩 alpha 噪点与小孤岛，支持强度预设与仅检测模式 |
| Mask Levels | 对灰度遮罩做色阶（Levels）调整，按 black_point/white_point 重映射灰度区间，支持反相与二值退化 |
| Mask Placeable Surface | 结合 MoGe 法与 WeVisOne-VL 单次多类文本分割提取朝上可放置表面的遮罩（桌面、隔板、椅座、地面等），输出合并遮罩、逐块表面遮罩与编号预览 |

### 🔍 检测节点
| 节点名称 | 功能描述 |
|---------|----------|
| Detect Remove BG | 多后端抠图节点，支持 RMBG/BiRefNet/InSPyReNet，输出前景图与 alpha 遮罩 |
| Detect Remove BG Refine | RMBG 掩码后处理细化，输入原图+mask，输出 refined RGBA 与 alpha |
| Detect Remove SolidBG UnMult | 纯色背景 UnMult 抠图：从图像边缘估计背景并反解 alpha，支持低 alpha 阈值清理与底色合成 |
| Detect Guide Line | 引导线检测，融合 Canny、HoughLinesP 与 DBSCAN 消失点聚类 |
| Detect Yolo | YOLO模型目标检测，支持子文件夹模型、可自定义置信度阈值和可选标签显示控制 |

### 🔧 工具节点
| 节点名称 | 功能描述 |
|---------|----------|
| Workflow Name | 自动获取当前工作流文件名，支持路径控制、自定义前缀后缀和日期格式化 |
| Range Mapping | 数值范围映射工具，支持滑块值的线性变换和精度控制 |
| Memory Cleanup | 请求 ComfyUI 在当前任务结束后释放执行缓存，并可选卸载已加载模型 |

### 🔄 转换节点
| 节点名称 | 功能描述 |
|---------|----------|
| URL to Video | 将视频URL转换为ComfyUI VIDEO对象，改进错误处理、超时控制，支持同步和异步下载方法 |
| Video to Image | 从 ComfyUI VIDEO 对象中提取图像、音频、FPS 和帧数；支持单个视频或列表，四个输出均为逐项列表 |
| Image to URL | 将图像转换为 URL 字符串，支持 `auto`、`kefan`、`data` 三种模式 |
| Video to URL | 将 ComfyUI VIDEO 对象上传为公网 URL，支持内容缓存复用与视频列表逐项上传 |
| Image to Mask | 将可选图像按亮度转换为遮罩，未连接时输出 64x64 全黑遮罩 |
| Image Batch to List | 将批量图像转换为图像列表，支持整包列表输入并逐批次拆帧 |
| Image List to Batch | 将图像列表转换为批量图像，自动进行尺寸标准化 |
| Mask to Image | 将 mask 映射为 RGB/RGBA 图像，支持孔洞填充、黑白区域颜色映射和透明输出 |
| Mask Batch to List | 将批量遮罩转换为遮罩列表，支持整包列表输入并逐批次拆帧 |
| Mask List to Batch | 将遮罩列表转换为批量遮罩，自动进行尺寸标准化 |
| Mask to SAM3 Box | 将遮罩转换为 SAM3 框提示（归一化 cx,cy,bw,bh），支持正/负与合并/分离模式 |
| String Coordinate to BBoxes | 将字符串格式坐标转换为BBOXES格式，增强格式支持并改进SAM2兼容性 |
| String Coordinate to BBox Mask | 将字符串格式坐标转换为BBoxMask格式，支持图像尺寸获取和灵活的输出模式 |
| Seedream BBox to Mask | 把 Seedream 的 `<bbox>` 千分位坐标或图层 `bounding_box` 还原为矩形遮罩（只处理 bbox），`coord_mode` 二选一千分位/像素，`separate` 逐框批次、`merge` 合并，固定按 xyxy 解析 |
| Text List to String | 文本列表合并，逐项应用前后缀并按分隔符拼接，支持转义与复合分隔符 |
| Text to Any | 将文本输出为通配类型，便于连接到更多输入端 |
| Any to Any | 将任意输入原样透传为通配类型（`*`），让声明类型不同的输出与输入也能连接 |

### 🧠 逻辑节点
| 节点名称 | 功能描述 |
|---------|----------|
| Any Empty Bool | 通用空值检查节点（布尔输出版本），检查任意类型输入是否为空，返回布尔值 |
| Any Empty Int | 通用空值检查节点（整数输出版本），检查任意类型输入是否为空，返回自定义的整数值 |
| Any Switch Bool | 通用布尔切换节点，支持任意类型输入和惰性求值，根据布尔值条件选择输出 |
| Any Switch Select | 多路选择节点，支持多个输入选项的惰性切换，将选中的 `input_k` 路由到 `output`，并返回实际生效的 `select` 值；整包列表输入透传，`output` 与 `select` 为列表槽（标量为 `[value]`） |
| Float Number Compare | 浮点数值比较节点，支持通过比较符判断两个 FLOAT 并输出布尔值 |
| Int Number Compare | 整数数值比较节点，支持通过比较符判断两个 INT 并输出布尔值 |
| Multi Switch Select | 多输出多选节点，使用与 Image Batch Index 相同的区间写法（1-based，如 `1-3`、`[1,3]`，或 `a`/`all` 表示全部已连接）惰性选中多路 `input_k` 并输出到对应 `output_k`；列表输入整包透传并按最长选中列表对齐广播，未选中输出为等长 `None` 列表 |
| Text Compare | 比较两个字符串，支持相等、包含、前后缀和正则等运算符，并输出布尔值 |
| Text Match Rownum | 多行文本行号匹配，返回首个匹配项的行号（1-based），未命中返回 0 |
| Text Match Value | 在多行键值对中匹配单行文本并返回对应值，支持简单数字与布尔文本自动转类型 |
| Image Area Compare | 比较两个 IMAGE 输入的像素面积（宽 × 高）大小，按比较符输出布尔值 |
| Image Alpha Check | 判断 IMAGE 的第 4 通道 alpha 是否真实有效（存在低于阈值的像素）还是全不透明占位通道，并输出实际通道数 |
| Image Minimum Area | 将图像放大至面积达到最小正方形参考面积（N²），支持 crop/pad/stretch、divisible_by 取整、遮罩输出与 resize_bool 标志 |
| String Random | 按固定种子从多行自定义文本中随机抽取一项（支持虚线/换行/标点分隔） |

### 🔢 整数节点
| 节点名称 | 功能描述 |
|---------|----------|
| Int Image Count | 统计动态 `image_X` 输入中的有效图像数量，忽略空输入、空张量与全 0 图像；整包列表输入按项统计 |
| Int Mask Count | 统计动态 `mask_X` 输入中的有效遮罩数量，忽略空输入、空张量与全 0 遮罩 |
| Int Image Side Length | 基于图像尺寸输出选定边长（最长/最短/宽/高） |
| Int Image Size | 输出图像宽度与高度两个整数 |
| Int Mask Side Length | 基于遮罩尺寸输出选定边长（最长/最短/宽/高） |
| Int Video Count | 统计动态 `video_X` 输入中的非空视频数量（列表输出整包接收并按项计数） |
| Int Audio Count | 统计动态 `audio_X` 输入中的非空音频数量（列表输出按元素计数） |
| Int Text Count | 统计动态通配 `text_X` 输入中的非空 STRING / INT / FLOAT 数量（BOOLEAN 按 INT 处理） |
| Int Split | 将总数值分割为两部分，支持百分比与整数分割点 |
| Int Wan | 生成 4n+1 等差数列，支持步长与范围校验 |

### 🧮 浮点节点
| 节点名称 | 功能描述 |
|---------|----------|
| Float Mask Area Ratio | 输出遮罩覆盖整张图像的面积比例（0-1 浮点数，`round` 默认保留 2 位小数）|

### 📦 批处理节点
| 节点名称 | 功能描述 |
|---------|----------|
| Image Batch Index | 使用多行索引文本从图像批次提取图像，支持灵活的列表/区间/步长语法与倒序 |
| Image Batch Split | 智能图像批次拆分器，支持正向/反向拆分模式和增强的边界条件处理 |
| Image Batch Group | 智能图像批次分组器，支持可配置的批次大小、重叠处理和灵活的填充策略 |
| Image Batch Range | 按 `start_index`、`step` 与最终 `num_frame` 从图像批次取样；`num_frame=0` 时从起点一直取到末尾 |
| Image Batch Uniform | 按最终 `num_frame` 对整个图像批次做均匀采样；`num_frame=0` 时返回全部 |
| Image Batch Interleave | 将图像批次按连续分段后做列优先交错重排，适合打散顺序为跨段轮询 |
| Image List Interleave | 将图像列表按连续分段后做列优先交错重排，保持每张图片原尺寸 |
| Image PingPong | 批量往返帧生成，支持预反转、拼接处去重与帧数截取 |
| Image List Append | 图像列表追加器，按端口顺序合并单张/批次/嵌套列表，输出声明为列表输出 |
| Mask Batch Math Ops | 批量遮罩数学运算 |
| Mask Batch Range | 按 `start_index`、`step` 与最终 `num_frame` 从遮罩批次取样；`num_frame=0` 时从起点一直取到末尾 |
| Mask Batch Split | 智能遮罩批次拆分器，支持正向/反向拆分模式和增强的边界条件处理 |
| Video Cut Group | 视频硬切检测器，通过分析相邻帧相似度识别场景切换点，支持快速和精确模式 |

### 📝 文本处理节点
| 节点名称 | 功能描述 |
|---------|----------|
| Text Prefix Suffix | 文本前缀后缀器，支持通配符输入的灵活数据格式化，可自定义前缀和后缀 |
| Text Custom Extract | 文本自定义提取器，从JSON中提取指定键值 |
| Text System Prompt | 从 `utils/system_prompt/<模型>/[<语言>] <名称>.txt` 中选一条内置系统提示词，原样输出到 `string` 输出；内置 Qwen-Image-2.1 的 `t2i` / `edit`，新增的 `.txt` 重载后会出现在下拉中 |
| String Filter | 文本过滤器，支持用 `input` 值替换 `{input}` / `{n}`、注释过滤（# 与三引号）、可选空行移除 |
| String Join Multi | 多段文本拼接，支持 `{input}` 占位符、注释/空行过滤与复合分隔符 |

### 🎯 模型预设节点
| 节点名称 | 功能描述 |
|---------|----------|
| String Ratio GPT Image 2.0 | 从输入图像推断最接近的 GPT 2.0 图像模型支持比例；未连接图像时透传所选比例 |
| String Ratio Gemini 3.1 Flash Image | 从输入图像推断最接近的 Gemini 3.1 Flash 支持比例；未连接图像时透传所选比例 |
| String Ratio Gemini Nano Banana 3 | 从输入图像推断最接近的 Gemini Nano Banana 3 支持比例；未连接图像时透传所选比例 |
| String Ratio Jimeng | 从输入图像推断最接近的 Jimeng 支持比例；未连接图像时透传所选比例 |
| String Ratio Doubao Seedream 5.0 Pro | 从输入图像推断最接近的 Doubao Seedream 5.0 Pro 支持比例；未连接图像时透传所选比例 |
| String Ratio Qwen Image 3.0 Pro | 从输入图像推断最接近的 Qwen Image 3.0 Pro 支持比例；未连接图像时透传所选比例 |
| String Resolution GPT Image 2.0 | 从输入图像推断最接近的 GPT Image 2.0 分辨率档位（`1k` / `2k` / `4k`）；未连接图像时透传所选标签 |
| String Resolution Gemini 3.1 Flash Image | 从输入图像推断最接近的 Gemini 3.1 Flash Image 分辨率档位（`0.5k` / `1k` / `2k` / `4k`）；未连接图像时透传所选标签 |
| String Resolution Gemini Nano Banana 3 | 从输入图像推断最接近的 Gemini Nano Banana 3 分辨率档位（`1k` / `2k` / `4k` / `8k`）；未连接图像时透传所选标签 |
| String Resolution Jimeng | 从输入图像推断最接近的即梦分辨率档位（`1k` / `2k` / `4k`）；未连接图像时透传所选标签 |
| String Resolution Doubao Seedream 5.0 Pro | 从输入图像推断最接近的 Doubao Seedream 5.0 Pro 分辨率档位（`1k` / `1.5k` / `2k`）；未连接图像时透传所选标签 |
| String Resolution Qwen Image 3.0 Pro | 从输入图像推断最接近的 Qwen Image 3.0 Pro 分辨率档位（`1k` / `2k`）；未连接图像时透传所选标签 |
| String Resolution Seedance 2.5 Multimodal Video | 从输入视频或视频列表逐项推断最接近的 Seedance 2.5 分辨率档位（`480p` / `720p` / `1080p` / `2k` / `4k`）并返回标签列表；未连接视频时透传所选标签 |

### 🔗 多输入节点
| 节点名称 | 功能描述 |
|---------|----------|
| Multi String Join | 动态多输入字符串连接（`string_1` 为纯插槽），支持列表展开拼接、`{input}` 变量与注释/三引号过滤，可自定义分隔符 |
| Multi Image Batch | 从动态 `image_X` 构建批次，支持列表输入展开、crop/pad/stretch 尺寸统一，并在任一输入带 alpha 时自动保留 RGBA |
| Multi Image List | 从动态 `image_X` 批次或列表输入构建 `image_list`，并拆分为单张图像列表项 |
| Multi Image Overlay | 按顺序叠加多个图像图层，支持列表输入合并为批次、alpha 合成、尺寸适应，并在任一输入带 alpha 时自动保留 RGBA |
| Multi Image Stitch | 动态多图像拼接，支持列表输入合并为批次、方向、尺寸匹配、间距与填充颜色，并在任一输入带 alpha 时自动保留 RGBA |
| Multi Mask Batch | 从动态 `mask_X` 构建批次，支持列表输入展开、crop/pad/stretch 尺寸统一与灰度填充 |
| Multi Mask Math Ops | 动态多遮罩运算（交/并/差/异或），支持列表输入拆分、批次广播与统一尺寸 |
| Multi Video Stitch | 将动态 `video_X` 输入首尾拼接；每个 `video_X` 可接单个视频或 VIDEO 列表（如 Load Zip 的 video 输出），按批次索引对齐并广播单个视频，输出 VIDEO LIST；支持 crop/pad/stretch 尺寸统一、可选 `get_video_size` 参考尺寸与填充颜色/帧率 |

### 🗂️ 数据节点
| 节点名称 | 功能描述 |
|---------|----------|
| Multi Dict | 先按端口顺序合并动态 `dict_X`（`DICT` 类型端口），再添加或覆盖一个键值对（`key` / `value` 直接输入）；`key_type` 决定键的类型，`value_type` 决定值的类型（`auto` / `dict` / `list` / `string` / `int` / `float` / `boolean` / `null`，与 Data Path Replace 共用）；`dict` 与 `json` 两个输出同类型 |
| Multi List | 把动态 `any_X` 合并为数组；`extend` 摊平列表/元组一层，`append` 保留嵌套；同时输出整个 `list`（列表样式端口）与紧凑 `json` |
| Data Path Extract | 从连线的 `data`（JSON 文本、代码块 JSON、Python 字面量或已解析的 dict / list）按 `data_path`（如 `[0].content`、`[-1].bbox[0]`、`values[*].content`）取值，用 `keys[*]` / `values[*]` 分别取键名 / 值，用 `.count` / `.length` / `[#]` 计数；`value` 始终是原生值列表 |
| Data Path Replace | 按 `Data Path Extract` 的路径把值写回连线的 `data`；`value` 同样是连线输入（`*`），接单个值时广播到所有匹配位置，接列表时每项对应一个位置，由 `value_type` 转换；`data` 输出的形状与输入一致 |

### 📃 列表节点
| 节点名称 | 功能描述 |
|---------|----------|
| List Math Expression | 把核心 Math Expression 逐项应用到列表输入：语法与函数相同，输入输出均为列表（`FLOAT` / `INT` / `BOOL`），长度为 1 的列表广播 |
| List Text | 为列表每一项添加前后缀并保持列表输出（输入与 `Text List to String` 一致） |
| List Custom Int | 使用灵活的多行数值/区间/步长文本构建整数列表，支持倒序与中英文符号混合输入 |
| List Custom Float | 使用灵活的多行数值/区间/步长文本构建浮点列表，支持倒序与中英文符号混合输入 |
| List Custom String | 自定义字符串列表生成器，支持连字符分割和多种分隔符 |
| List Custom Seed | 自定义种子列表生成器，支持生成唯一随机种子列表和control after generate功能 |


### 📁 IO 节点
| 节点名称 | 功能描述 |
|---------|----------|
| Get File Count | 统计目录中图片/视频/psd/文本文件数量，支持递归扫描、列表形式的 `filename` / `file_path` 输出，以及 `filename` 后缀保留控制 |
| Load Image | 从文件/目录加载图片，支持批量加载、尺寸统一、遮罩输出与列表形式 `filename` |
| Load PS | 从 PSD/PSB 文件读取指定图层、全部图层批次或完整合成图，支持拖拽上传、默认开启的按需缓存图层预览、隐藏图层、组模式与列表形式 `layer_name` |
| Load Text | 从文件或目录读取 `.txt` 文本，支持上传、即时预览、自动编码识别与按索引取文件 |
| Load Video | 从文件/目录选择视频并输出 VIDEO 对象，解码阶段应用裁切与 FPS 设置 |
| Load Video to Image | 将视频解码为图像帧批次、音频、fps 与帧数信息 |
| Load Zip | 上传或拖入 `.zip`，按类型以列表输出：`image` / `mask` 列表（每张图保留原始尺寸，支持 `_mask.png` / `.mask.png` 伴生遮罩）、`video` / `audio` 列表、`text` / `json` 列表与相对路径 `filename` 列表；支持过滤、资源上限与缓存解压 |
| Save Audio | 将 AUDIO 保存为 FLAC/WAV/MP3/Opus（默认 mp3），支持输出/临时目录、元数据写入、批量拆分、空输入直通与节点内播放器列表预览 |
| Save Image | 保存图像批次到输出/临时目录，并输出保存后的绝对路径 |
| Save SVG | 原样保存 ComfyUI 的 `SVG` 类型，展开 `<use>` 引用并把 `<image href>` 改为 `xlink:href`——让 Gemini SVG 在 Illustrator 中正常打开且文字、分组与原始背景位图都在；支持输出/临时目录、自动编号与 prompt/workflow 元数据 |
| Save Text | 将文本/字典/列表/数字等通配输入保存为 `txt` / `csv` / `md` / `json`（固定 UTF-8），支持自动编号、元数据与仅预览模式 |
| Save Video by Image | 将图像批次编码为视频，支持可选音频混流与 Alpha 输出策略 |
| Save Video | 保存 VIDEO 对象并返回路径，沿用容器扩展名、生成 Alpha 预览，并在节点内以可缩放网格展示全部保存结果（点击进入 `Load Video` 风格单视频预览，同行显示尺寸、分:秒:帧时间与 fps，支持切换与返回网格） |
| Save Zip | 将 ComfyUI output 目录内的文件或目录打包为 zip，保留相对输出目录的成员路径，支持路径安全限制、过滤、自动编号与原子写入 |


### 🎛️ 条件编码节点
| 节点名称 | 功能描述 |
|---------|----------|
| Text Encode Qwen Image Edit | Qwen 图文编辑条件编码，支持图像列表展平、多图视觉编码、尺寸保持策略与参考潜空间 |


### 🔊 音频节点
| 节点名称 | 功能描述 |
|---------|----------|
| Audio Duration | 获取音频时长（秒）；支持音频列表逐项输出时长列表 |



## 🙆 致谢

[ComfyUI](https://github.com/comfyanonymous/ComfyUI)

[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)

[ComfUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use)

[ComfyUI_LayerStyle](https://github.com/chflame163/ComfyUI_LayerStyle)

[Comfyui_TTP_Toolset](https://github.com/TTPlanetPig/Comfyui_TTP_Toolset)

[comfyUI_FrequencySeparation_RGB-HSV](https://github.com/risunobushi/comfyUI_FrequencySeparation_RGB-HSV)

[comfyui_extractstoryboards](https://github.com/gitadmini/comfyui_extractstoryboards)

[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)

[ComfyUI-RH-Nodes](https://github.com/dakun333/ComfyUI-RH-Nodes)

[ComfyUI-Qwen-Image-2.1-Prompt-Enhancer](https://github.com/benjiyaya/ComfyUI-Qwen-Image-2.1-Prompt-Enhancer)（内置 Qwen-Image-2.1 系统提示词，MIT）



## 🌟 星星

感谢慷慨点亮星星的人

[<img src="imgs/Stargazers.png" alt="Stargazers" style="zoom:80%;" />](https://github.com/1hew/ComfyUI-1hewNodes/stargazers)
