# Save Zip - 将输出文件或目录打包为 zip

**节点功能：** `Save Zip` 将 ComfyUI `output` 目录内的文件或目录打包成标准 `.zip` 文件，并输出 zip 的绝对路径和实际打包的文件数量。适合把 `Save Image` / `Save Video` / `Save SVG` / `Save Text` 等节点生成的产物统一打包下载。

## 输入

| 参数名称 | 入端选择 | 数据类型 | 默认值 | 取值范围 | 描述 |
| -------- | -------- | -------- | ------ | -------- | ---- |
| `source_path` | - | STRING | `""` | - | 要打包的文件或目录，每行一个；也可直接连接 STRING 列表（多个路径会合并为一个多行路径，打包进同一个 zip）。相对路径按 ComfyUI `output` 目录解析，也接受 `output` 内的绝对路径；可直接连接 `Save Image` / `Save Video` / `Save SVG` / `Save Text` 的 `file_path` 输出（多行路径会被逐行处理）。目录会递归扫描子目录。 |
| `filename` | - | STRING | `zip/ComfyUI` | - | zip 保存前缀，按 ComfyUI `output` 目录解析，自动追加 `.zip` 后缀；也支持 `output` 内的绝对路径。 |
| `auto_increment` | - | BOOLEAN | `true` | - | 为 `true` 时生成 `前缀_00001_.zip` 形式的自动编号文件；为 `false` 时固定使用 `前缀.zip` 并覆盖已有文件。 |
| `compression_level` | - | INT | `6` | 0-9 | ZIP 压缩级别：`0` 表示仅存储不压缩，`9` 表示最高压缩。 |

## 输出

| 输出名称 | 数据类型 | 描述 |
|---------|----------|------|
| `file_path` | STRING | 生成的 zip 文件绝对路径；没有可打包文件时为空字符串。 |
| `count` | INT | 实际写入 zip 的文件数量；没有可打包文件时为 `0`。 |

## 功能说明

- 路径白名单：`source_path` 与 `filename` 最终都必须位于 ComfyUI `output` 目录内；例如 `../outside.txt` 或 output 外的绝对路径会直接报错，避免把任意本地文件打进压缩包。
- 多路径输入：`source_path` 支持换行分隔多个文件/目录，也支持直接传入 STRING 列表（列表项会合并为多行路径，打包进同一个 zip），并自动去重；重复给出的同一路径只打包一次。
- 目录递归：目录会递归收集所有普通文件；符号链接目录不会被跟随，指向 output 外的符号链接文件会被跳过。
- 归档路径：zip 内成员路径统一相对于 `output` 目录保存（例如 `images/a.png`），并保留子目录结构，方便与 `Load Image` / `Load Video` / `Load PS` / `Load Text` 的 `.zip` 读取能力对应。
- 过滤规则：与归档读取器保持一致，跳过 `__MACOSX`、`.` 开头的隐藏项、`Thumbs.db`、`desktop.ini`、`.DS_Store` 以及 Windows 保留文件名；跳过 path 中含 `..`、冒号或 Windows 非法结尾的条目。
- 排除目标自身：如需打包整个 output 目录，会跳过当前要写入的目标 zip，避免把自身（或正在覆盖的旧 zip）读入压缩包。
- 稳定排序：成员按大小写无关路径排序后写入，顺序与读取端排序规则一致。
- 原子写入：先写入同目录临时文件，完成后用 `os.replace` 原子替换目标 zip；失败时清理临时文件，不破坏已有目标文件。
- 编码：成员名使用 UTF-8 写入，中文文件名可正常保存与读取。
- 文件数量限制：单次最多打包 8192 个文件（与归档读取器上限一致），超过会报错并提示缩小 `source_path`。
- 空结果：`source_path` 为空（空字符串、空列表或未连接）、目录中只有被过滤文件、或只包含目标 zip 时，不创建 zip，返回 `("", 0)` 并在控制台打印提示。

## 典型用法

- 将 `Save Image` 的 `file_path` 连接到 `source_path`，把所有保存的图片打包为一个 zip。
- 将整个 `output/images` 目录或其中若干文件打包下载，保留原始子目录结构。
- 把多个 `Save Text` / `Save SVG` 的输出路径合并成一个多行字符串，统一打包。

## 注意与建议

- 节点只接受 `output` 目录内的路径；不要把 `input`、`temp` 或其它任意目录传给 `source_path`。
- 打包目录时建议指向明确的子目录，而不是整个 `output`；整个 output 可能包含大量历史文件或其它 zip。
- `filename` 中若含 `.zip` 后缀会自动去掉重复后缀，最终始终以 `.zip` 结尾。
- zip 内只保存普通文件，不额外写入空目录条目；空目录不会出现在压缩包中。
- 如果下游要通过本项目的读取节点使用该 zip，注意读取端还会限制单个成员大小（512 MB）和归档成员总数（8192）。
