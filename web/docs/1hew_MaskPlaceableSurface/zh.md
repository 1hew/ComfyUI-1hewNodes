# Mask Placeable Surface - 提取朝上可放置表面遮罩（MoGe + WeVisOne-VL）

**节点功能：** `Mask Placeable Surface` 从背景图中提取“水平朝上、可以放置物品”的表面区域（地面、地毯、桌面、柜子隔板、椅座、台面等），输出合并遮罩、逐块表面遮罩、叠加预览图与 JSON 区域信息。节点用核心 `LoadMoGeModel` 的 MoGe 表面法线（推荐 MoGe-3 ViT-L：`moge_3_vitl_fp16.safetensors`，兼容带 normal 头的 MoGe-2 权重）判断像素是否朝上，再用核心 `CLIPLoader` 加载的 WeVisOne-VL CLIP 做单次逗号多类 `segmentation`，把返回的 alpha matte 阈值化后与朝上法线求交，得到各块二值表面遮罩。

## 输入

| 参数名称 | 入端选择 | 数据类型 | 默认值 | 取值范围 | 描述 |
| -------- | -------- | -------- | ------ | -------- | ---- |
| `image` | 必需 | IMAGE | - | - | 待分析的背景图，`[B,H,W,3]`；MoGe 法线对整批一次推理（显存随 B 增长），WeVisOne 分割与组装逐帧处理 |
| `moge_model` | 必需 | MOGE_MODEL | - | - | 核心 `LoadMoGeModel` 加载的 MoGe 权重：推荐 MoGe-3 ViT-L（`moge_3_vitl_fp16.safetensors`），兼容带 normal 头的 MoGe-2 权重（如 `moge_2_vitl_normal_fp16.safetensors`） |
| `wevisone_clip` | 必需 | CLIP | - | - | 核心 `CLIPLoader` 加载的 WeVisOne-VL CLIP（`type` 保持默认 `stable_diffusion`，如 `wevisone_vl_4b_int8_convrot.safetensors`）；不是 WeVisOne-VL 的 CLIP 会在执行前报错 |
| `wevisone_prompts` | - | STRING | 见下 | - | 查询类别（逗号/换行分隔的短类别名，单次 `segmentation` 调用，不要写自然语言句子；为空会报错；标签取自模型返回的类别名） |
| `wevisone_alpha_threshold` | - | FLOAT | 0.5 | 0.05–0.95 | alpha matte 二值化阈值（输出为 0/1 二值遮罩，不保留软 alpha） |
| `up_threshold` | - | FLOAT | 0.72 | 0.30–0.95 | 朝上阈值：`-n_y` 大于该值视为水平朝上，越大越严格；直接与朝上法线图求交 |
| `min_area` | - | INT | 1200 | 1–100000000 | 单块表面的最小像素面积，过小的碎片丢弃（实例预过滤另有 300 像素固定下限） |
| `resolution_level` | - | INT | 9 | 0–9 | MoGe 推理细度，0 最快、9 最细 |
| `use_cache` | - | BOOLEAN | true | true / false | 按图像内容与全部参数做磁盘缓存；相同输入再次执行时直接复用缓存结果，跳过 MoGe 与 WeVisOne 推理；改动图像、词表、阈值、参数或模型会自动重算，关闭本项可强制重算 |

默认提示词：

- `wevisone_prompts`：`floor, rug, tabletop, desk surface, shelf board, seat cushion, chair seat, sofa seat, bed, countertop, cabinet top, oven top`

## 输出

| 输出名称 | 数据类型 | 描述 |
|---------|----------|------|
| `mask` | MASK | 所有可放表面的合并遮罩，`[B,H,W]` |
| `region_mask` | MASK | 逐块表面遮罩，`[N,H,W]`，按上→下、左→右编号，与 `regions` 的 id 对应 |
| `preview` | IMAGE | 叠加预览图：半透明色块 + 白色/彩色轮廓 + 编号，`[B,H,W,3]` |
| `count` | INT | 整个批次识别出的表面块数 |
| `regions` | STRING | JSON：每块的 `image` / `id` / `label` / `source` / `area` / `up_mean` / `bbox` / `centroid` / `polygon`；`source` 恒为 `direct` |

## 功能说明

- 法线朝上：MoGe（MoGe-3 ViT-L / MoGe-2）预测相机系表面法线，`-n_y` 经轻微高斯平滑后作为朝上度；相机系 Y 向下，所以 `-n_y` 越大越朝上。MoGe-3 ViT-L 自动以 `refine_steps=0` 推理（法线来自 normal_head，不依赖稀疏 refiner，避免高分辨率下 refiner 的巨量显存与耗时）。
- 单次多类查询：把 `wevisone_prompts` 按逗号/换行拆成类别列表后，用 `", "` 拼成一次 `segmentation` 查询，逐帧调用核心 `WeVisOneDetect`；返回的每个实例 alpha matte 按 `wevisone_alpha_threshold` 二值化（严格大于阈值算前景，NaN 归 0、正无穷归 1），再与朝上法线按 `up_threshold` 求交，之后做形态学清理、细长碎片过滤、去重、补洞、多边形与排序。每个实例 matte 先按 300 像素固定下限预过滤，最终表面再按 `min_area` 过滤。
- 结果与清理规则：面积小于 `min_area` 的碎片丢弃；小于 5000 像素且外接框填充率低于 0.18 的细长条（边缘线、阴影缝）丢弃；被已接受表面覆盖超过 55%、大部分被包含或 IoU 超过 0.45 的候选丢弃；每块表面内部小于 4000 像素的封闭孔洞会被填平；最终按包围盒上→下、左→右排序。
- 模型管理：节点不加载权重、不下载模型、不做全局模型缓存；`wevisone_clip` 与 `moge_model` 都由 ComfyUI 核心加载器提供并交给 `comfy.model_management` 与 `ModelPatcher` 换入换出，执行结束后不保留 GPU 张量，输出全部在 CPU 上构造。MoGe 法线先对整批 `[B,H,W,3]` 一次推理，显存随批大小 B 增长（RTX 5090、1329×1440、`resolution_level=9` 实测单图峰值约 14–15GB（MoGe-2）或约 12GB（MoGe-3 ViT-L），B=2 约 32GB（MoGe-2）），大图或多图请拆批执行；WeVisOne 分割阶段逐帧（B=1）调用核心 `WeVisOneDetect`，`tokenize` / `generate` / `decode_masks` 的模型换入与量化上下文均由核心负责。
- 结果缓存：`use_cache` 开启时按单帧内容 SHA-256、规范化后的 `wevisone_prompts`、`wevisone_alpha_threshold` / `up_threshold` / `min_area` / `resolution_level` 以及 MoGe / WeVisOne 模型指纹（版本、权重名/形状/dtype/量化布局签名）生成 cache key；命中帧跳过 MoGe 与 WeVisOne 推理，仅重建预览与批量输出。缓存保存在 `<临时目录>/1hew_mask_placeable_surface_cache/v1/`，默认 LRU 上限 128 条（可用环境变量 `HEW_PLACEABLE_SURFACE_CACHE_DIR` / `HEW_PLACEABLE_SURFACE_CACHE_MAX_ENTRIES` 覆盖）；缓存文件损坏会自动删除并重算。批量处理时按帧独立命中，只对未命中的帧运行推理。
- 注意力兼容：在 RTX 50 等新架构上 xformers 可能缺少所需算子；节点仅在调用分割后端期间把检测器 attention 临时切到 PyTorch SDPA，退出即恢复，模型权重与显存管理不受影响。直接在 ComfyUI 界面单独跑核心 `WeVisOneDetect` 时，可用 `--use-pytorch-cross-attention` 或 `--disable-xformers` 启动。

## 典型用法

- 场景放置区生成：把输出 `mask` 作为游戏中可点击/可摆放物品的热区。
- 逐块交互：用 `region_mask` 的每个通道做单块高亮，用 `regions` 里的多边形、包围盒和面积做标签或对齐。
- 检查调参效果：直接查看 `preview` 上的编号与轮廓，对照 `regions` JSON 调提示词或阈值。

## 注意与建议

- 需要 `models/text_encoders/wevisone_vl_4b_int8_convrot.safetensors`（4.93GB）与 MoGe 权重：推荐 `models/geometry_estimation/moge_3_vitl_fp16.safetensors`（MoGe-3 ViT-L），兼容带 normal 头的 `models/geometry_estimation/moge_2_vitl_normal_fp16.safetensors`（MoGe-2）。
- 接线方式：`CLIPLoader` 加载 WeVisOne-VL 权重（type 保持 `stable_diffusion`）接 `wevisone_clip`，`LoadMoGeModel` 加载 MoGe-3 ViT-L（或 MoGe-2）权重接 `moge_model`。
- WeVisOne 的 matte 按类别给出，不是“只含可放表面”：`sofa seat` / `bed` 等类别可能包含整件家具，求交后沙发靠背顶、扶手顶等朝上小面可能被切成独立区域；可通过词表、`min_area` 与阈值调整来减少这类小区域。
- 召回取决于词表：默认词表覆盖常见室内表面；街机、曲棍球台等场景需自行把 `arcade machine`、`air hockey table`、`claw machine`、`pinball machine`、`stool`、`bench` 等词加进 `wevisone_prompts`。类别越多、实例越多，文本生成耗时越长（对比脚本的 14 类探针词表加到 20 类时，街机场景 8.5s → 17.6s；本节点默认 12 类在街机场景实测约 8.2s）。`wevisone_prompts` 只能填逗号分隔的短类别名，长句或自然语言描述（如 `flat upward-facing surfaces where objects can be placed`）会被当成整体意图，只返回 0–2 个 matte 或输出格式异常。
- 默认词表面向室内：户外、沙滩、船舱等场景会把沙滩、屋顶误检为 `floor` / `bed`，同时漏掉木平台等真实表面；这类场景需要自行改写词表，并预期同时存在大片误检与漏检。
- 标签取自模型返回的类别名，可能出现归类偏差（实测 boho 客厅整张沙发被标成 `bed`，街机机顶被标成 `chair seat`，探针 14 词表时还出现过 `mattress`），仅作粗粒度参考。
- `wevisone_prompts` 为空或只有逗号/空白会直接报错；它只接受逗号/换行分隔的短类别名，不要写自然语言句子。
- WeVisOne 输出的软 alpha 在本节点中会被二值化，只得到二值 mask；若需要平滑/半透明边缘，请在节点输出之后自行做羽化或改用核心 `WeVisOneDetect` 直接拿 matte。
- 受分割粒度影响，密集重复的小物体（例如成排课椅）座面可能被切成相邻的两小块，必要时可提高 `min_area` 或调整提示词。
- 同一批图片重复执行时可复用上游已加载的模型；开启 `use_cache` 时节点会按帧内容缓存最终表面结果与区域元数据（不缓存模型权重、提示词 embedding 或 GPU 中间张量），命中时跳过 MoGe 与 WeVisOne 推理；关闭 `use_cache` 可强制重算。
- 显存峰值以 MoGe 为主（MoGe-2 单图约 14–15GB，MoGe-3 ViT-L 单图约 12GB，B=2 约 32GB（MoGe-2 实测））；显存不足时请拆批或降低 `resolution_level`。单图耗时约 8–19s（默认 12 类词表，首次调用含模型装载可能更慢）。
