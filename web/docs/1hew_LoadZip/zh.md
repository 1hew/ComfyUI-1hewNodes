# Load Zip - 从 zip 压缩包读取图片、遮罩、视频、音频、文本与 JSON

**节点用途：** `Load Zip` 打开 `.zip` 压缩包并按类型以列表形式输出其中的可读内容：`image` / `mask` 列表、`video` / `audio` 列表、`text` / `json` 列表，以及已加载文件的 `filename` 列表。归档成员会先安全解压到 ComfyUI 临时归档缓存，再进行解码，并带有隐藏/系统垃圾文件过滤、路径安全校验、成员上限和压缩包指纹变更判断。

## 输入

| 名称 | 端口 | 类型 | 默认值 | 范围 | 说明 |
| ---- | ---- | ---- | ------ | ---- | ---- |
| `file` | - | STRING | `""` | - | 要读取的 `.zip` 路径。相对路径按 ComfyUI `input` 目录解析（依次回退到 `output`、`temp` 和当前工作目录），也支持绝对路径。可使用节点上的上传按钮，或把 `.zip` 直接拖到节点上，上传到 `input/1hew_uploads_archives/` 后自动填入此字段。 |
| `include_subdir` | - | BOOLEAN | `true` | - | 包含子目录中的成员；关闭后只读取压缩包根目录成员。 |

## 输出

| 名称 | 类型 | 说明 |
|------|------|------|
| `image` | IMAGE LIST | 按确定性相对路径顺序解码的图片列表，每项为保留原始尺寸的 `[1, H, W, C]` 张量（图片之间不缩放、不裁剪，混合尺寸压缩包不会失真）。以 `_mask.png` 或 `.mask.png` 结尾的伴生文件会作为遮罩处理，不进入图片输出。 |
| `mask` | MASK LIST | 与 `image` 按索引对齐的遮罩列表，每张图片对应一个 `[1, H, W]` 遮罩。每张图片合并图片 alpha/透明通道与同 stem 的 `_mask.png` / `.mask.png` 伴生遮罩；伴生遮罩的黑白/灰度图会转换为 `[0, 1]` 遮罩，尺寸不一致时缩放到对应图片尺寸。 |
| `video` | VIDEO LIST | 每个支持的视频成员一个视频包装对象，按确定性相对路径顺序排列；对象引用缓存中的解压文件。 |
| `audio` | AUDIO LIST | 每个支持的音频成员一个解码后的音频对象（`waveform` + `sample_rate`），按确定性相对路径顺序排列。 |
| `text` | STRING LIST | `.txt` / `.md` 成员的文本内容，按确定性相对路径顺序排列；自动识别 UTF-16 BOM、UTF-8（含/不含 BOM）与 GBK，统一换行并剥离 Save Text 写入的元数据尾部。 |
| `json` | STRING LIST | `.json` 成员的内容，按确定性相对路径顺序排列，以 JSON 文本形式返回（不强制解析）；需要结构化取值时请连接到 JSON/Data Path 类节点。 |
| `filename` | STRING LIST | 成功加载的主要文件（图片、视频、音频、文本、JSON）在压缩包内的相对路径（POSIX 风格），按确定性顺序排列；`_mask` / `.mask` 伴生遮罩以及被跳过/无法读取的文件不包含在内。 |

## 功能特点

- 支持成员类型：图片 `.png` / `.jpg` / `.jpeg` / `.bmp` / `.tiff` / `.webp`；视频 `.avi` / `.mkv` / `.mov` / `.mp4` / `.webm` / `.wmv` / `.flv` / `.gif` / `.m4v` / `.qt`；音频 `.wav` / `.mp3` / `.flac` / `.ogg` / `.opus` / `.m4a` / `.aac` / `.wma` / `.aiff` / `.aif`；文本 `.txt` / `.md`；JSON `.json`。
- 伴生遮罩：文件名以 `_mask.png` 或 `.mask.png` 结尾的图片不进入 `image`，而是作为同目录同 stem 图片的遮罩；没有匹配主图的遮罩文件会被忽略；没有伴生遮罩的图片仍使用自身 alpha 遮罩（没有 alpha 时为零遮罩）。
- 逐图尺寸：`image` 与 `mask` 都是列表输出，每一对保留自己的宽高与通道数，不会被强行拼成同一批次；下游需要批次时可使用 `Image List to Batch` 等支持列表的节点。
- 过滤与安全：跳过 `__MACOSX`、点号开头的隐藏条目、`Thumbs.db`、`desktop.ini`、`.DS_Store` 以及 Windows 保留名称；拒绝 `..`、绝对路径、盘符、冒号与 Windows 非法结尾字符；符号链接或加密成员跳过而不解压。
- 资源上限：归档成员最多 8192 个，单成员声明/实际解压大小最多 512 MB，单次运行总解压/读取最多 2 GB（与其他归档读取共享），单个文本/JSON 文件最多 32 MB；单个成员损坏或超限时只跳过该成员，不影响其他有效成员。
- 稳定缓存：文件原子写入到 `temp/1hew_archive_cache/<archive_key>/extracted/` 并保留相对路径与 Unicode 名称；`archive_key` 由压缩包真实路径、大小和修改时间生成；已存在且声明大小一致的文件会复用；超过 7 天未使用的缓存会定期清理。
- 变更检测：`IS_CHANGED` 对压缩包路径/大小/修改时间指纹和 `include_subdir` 一起计算哈希；替换压缩包或切换子目录选项后，下次运行会刷新输出。
- 空结果：文件不存在、不是 `.zip`、空压缩包或没有支持/可读成员时，所有输出均返回空列表，并在控制台提示。

## 典型用法

- 上传或拖入包含图片与 `_mask.png` / `.mask.png` 遮罩的 `.zip`，把 `image` / `mask` 列表接到支持列表的批量图像工作流（需要批次时可用 `Image List to Batch` 转换）。
- 读取混合素材包：图片、视频、音频、文本和 JSON 分别从各自类型端口输出，无需手动逐一指向每个成员。
- 通过 `filename` 列表追踪原始压缩包相对路径，用于保存或配对输出。

## 说明与提示

- 仅支持 `.zip`；不支持 `.7z`、`.rar`，加密成员不会解密。
- 七个输出（`image`、`mask`、`video`、`audio`、`text`、`json`、`filename`）都是 ComfyUI 列表输出；需要单个对象或批次的下游节点请使用支持列表/索引/转换的节点。
- `json` 以列表形式返回原始 JSON 文本；需要结构化取值时请使用 JSON 解析或 Data Path 类节点。
- `Load Image`、`Load Text`、`Load Video`、`Load Video to Image`、`Load PS`、`Get File Count` 本身仍可直接把 `.zip` 路径当只读目录读取；`Load Zip` 是一站式多类型加载节点。
- 视频/音频列表预览：把 `video` 连接到本包 `Save Video` 可保存视频并同时展示全部视频结果；把 `audio` 连接到本包 `Save Audio` 可保存音频并同时展示全部音频播放器（也可以用核心 `Preview Audio` 试听）。
- 解压文件位于 ComfyUI 临时目录，可作为可丢弃缓存；清空 `temp` 只会删除缓存，下次运行节点会重新生成。
