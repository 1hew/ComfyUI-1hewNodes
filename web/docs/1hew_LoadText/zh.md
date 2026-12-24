# Load Text - 加载文本文件

**节点功能：** `Load Text` 用于从文本文件路径或目录中读取 `.txt` 内容，并输出文本内容与文件名。支持目录扫描、递归子目录、通过 `index` 在多个文本文件中按序取值，以及在节点上直接 `choose file to upload` 上传文本文件。

## 输入

| 参数名称 | 入端选择 | 数据类型 | 默认值 | 取值范围 | 描述 |
| -------- | -------- | -------- | ------ | -------- | ---- |
| `file` | - | STRING | `""` | - | 文本文件、目录或 `.zip` 压缩包路径；也支持 `archive.zip::member`。支持绝对路径，也会尝试在 ComfyUI 的 input/output/temp 目录中解析相对路径。 |
| `index` | - | INT | `0` | -8192-8192 | `file` 为目录时的文本索引；支持负数索引（按数量取模）。 |
| `include_subdir` | - | BOOLEAN | `false` | - | `file` 为目录时是否包含子目录。 |

## 输出

| 输出名称 | 数据类型 | 描述 |
|---------|----------|------|
| `text` | STRING | 读取到的文本内容。 |
| `filename` | STRING | 当前选中文本文件名（不含扩展名）。 |

## 功能说明

- 文件/目录输入：支持直接读取单个 `.txt` 文件，也支持从目录内选择文本文件。
- 压缩包输入：支持直接读取 `.zip` 中的 `.txt`；`include_subdir` 控制是否扫描压缩包子目录，`.zip::member` 可直接指定成员。压缩包内的 `__MACOSX`、隐藏项和系统垃圾文件会被忽略。
- 文件上传：节点上的 `choose file to upload` 按钮会打开文件选择器，支持上传 `.txt` 或 `.zip`；`.txt` 会保存到 ComfyUI 的 `input/text` 目录，`.zip` 会保存到 `input/1hew_uploads_archives`，并自动填入 `file`。
- 编码：自动识别 `utf-8-sig` / `utf-16` / `gbk`，无需手动选择编码。
- 稳定排序：目录模式下按大小写无关排序，保证 `index` 行为更稳定。
- 索引选择：目录模式下用 `index` 选择目标文件，负数索引按数量取模。
- 界面预览：选择/上传文件、修改 `index` 或加载工作流后，节点底部会立即读取并显示文本，无需先执行工作流；支持选中、滚动和复制。
- 元数据剥离：读取 `Save Text` 生成的带元数据文本/Markdown 文件时，自动去掉末尾的 workflow/prompt 注释块，返回保存时的原始正文。

## 典型用法

- 从提示词目录中按索引读取不同 `.txt` 模板，驱动批量工作流。
- 读取单个配置文本文件，并把 `text` 输出连接到文本处理或提示词节点。

## 注意与建议

- 文本文件仅匹配 `.txt` 扩展名；`choose file to upload` 接受 `.txt` 和 `.zip`。
- 上传的 `.txt` 会保存到 `ComfyUI/input/text/`；上传的 `.zip` 会保存到 `ComfyUI/input/1hew_uploads_archives/`。
- 压缩包内单个文本成员读取上限为 32 MB，单个 `.zip` 上传上限为 4 GB。
- `Save Text` 写入的元数据块只影响磁盘文件，`Load Text` 的 `text` 输出不会包含该块。
- 当目录中没有可用文本文件，或路径不存在时，节点会报错。
- 节点 ID 为 `1hew_LoadText`（v4.5.0 由 `1hew_LoadTxt` 改名；显示名与端口未变）。旧 ID 的工作流可在「缺失节点」面板换成新节点，仍发送 `1hew_LoadTxt` 的 API prompt 会在执行前自动改写；不支持节点替换的旧版 ComfyUI 需手动重新添加节点。
- 已移除旧工作流中的 `encode` 控件；加载旧工作流时前端会自动迁移 widget 顺序。
