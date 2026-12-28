# Save SVG - 保存 SVG

**节点功能：** `Save SVG` 把 ComfyUI 的 `SVG` 值写入磁盘，并自动修正两处 Illustrator 不兼容的写法（展开指向 `<defs>` 的 `<use>`、把 `<image>` 的 SVG2 `href` 改为 `xlink:href`），同时写入可选的 prompt/workflow 元数据。内嵌的 base64 位图不缩放、不重编码，上游输出什么就保存什么。

## 输入

| 参数名称 | 入端选择 | 数据类型 | 默认值 | 取值范围 | 描述 |
| -------- | -------- | -------- | ------ | -------- | ---- |
| `svg` | 可选 | SVG | - | - | 要保存的 SVG（单个或 SVG 列表）；列表逐项保存，输入为空（未连接或空列表）时节点输出空结果。 |
| `filename` | - | STRING | `svg/ComfyUI` | - | 保存文件前缀或绝对路径；开启自动编号时会追加序号。 |
| `auto_increment` | - | BOOLEAN | `true` | - | 为 true 时使用 ComfyUI 自动编号（取同前缀最大序号 +1）；为 false 时固定文件名并覆盖（SVG 列表第 2 项起追加 `_001`、`_002` 后缀）。 |
| `save_output` | - | BOOLEAN | `true` | - | 开启时写入文件；关闭时只在临时目录写预览、输出目录不落盘，并返回空路径。 |
| `save_metadata` | - | BOOLEAN | `true` | - | 开启时用本次运行的 prompt/workflow 替换 SVG 内已有的 ComfyUI 元数据块；关闭时移除该块。 |

## 输出

| 输出名称 | 数据类型 | 描述 |
|---------|----------|------|
| `file_path` | STRING | 每个保存文件的绝对路径，多个 SVG（批次或列表）按换行分隔。 |

## 功能说明

- 内嵌位图原样保留：`data:image/jpeg|png|webp;base64,...` 不做缩放或重编码，按上游返回的原始分辨率写入。
- 元数据：prompt/workflow JSON 写入 `<svg>` 起始标签之后的 `<metadata>` CDATA 块；上游已带的 ComfyUI 元数据块会被替换为本次运行的内容，非 ComfyUI 元数据（RDF、版权信息等）保留。
- 拖回兼容：同时在 `</svg>` 前追加 `<desc>{workflow JSON}</desc>`，兼容 ComfyUI-Custom-Scripts（pysssss）的 SVG 拖入实现——它会拦截所有 SVG 且只认 `<desc>`；原生 ComfyUI 仍读 `<metadata>`。
- `<use>` 自动展开：内部引用被就地克隆（继承 `fill` / `style` 等表现属性，并保留 `x` / `y` 位移），Illustrator 因此能导入文字和组内容，而不是得到空组。
- 位图引用自动兼容：`<image href>` 改为 `xlink:href` 并补上 `xmlns:xlink`；Illustrator 2024 对纯 `href` 会建立置入项但不渲染像素。
- 其余矢量内容不动：`<g>` / `<text>` / `<path>` / `<style>` 图层和根节点 `viewBox` 均不修改。
- 批次与路径：批次或列表中的每个 SVG 单独保存并返回多行路径；空列表直接空输出（不写文件并清空旧预览）；绝对路径前缀会绕过输出目录。

## 典型用法

- 保存 Gemini `svg_layering` 的结果后再用 Illustrator / Figma 打开。
- 需要保留上游原始分辨率位图、不希望保存节点二次压缩的场景。

## 注意事项

- 内嵌位图按原始分辨率写入，文件体积由上游产物决定；本节点不提供压缩选项。
- 整图 base64 的 SVG 体积较大时，Illustrator 打开会明显变慢，这是保留原始像素的代价。
- Illustrator 导入 SVG 固定生成一个 AI 图层，顶层 `<g>` 会变成该图层里的组；组名来自 `id`（如 `layer-background` / `layer-typography`），这是 SVG 导入的正常行为，不是丢层。
