---
name: release
description: ComfyUI-1hewNodes 发布与推送流程。发布新版本、升版本号、同步中英文 README 更新日志与节点文档，并推送 main 触发 Comfy Registry 发布时使用；用户提到“发布”“推送”“出个版本”“可以推了吗”“更新版本号”时触发。
---

# ComfyUI-1hewNodes 发布流程

## 核心约定

1. **版本唯一权威**：`pyproject.toml` 的 `version` 必须等于 `README.md` / `README.ZH_CN.md` 更新日志最上方的最新版本标题。
2. **改版本号 + 推送 = 发布**：`.github/workflows/publish.yml` 监听 `main` 上 `pyproject.toml` 的改动；普通推送不会发布到 Comfy Registry。
3. **已发布版本不可复用**：先查 Registry 已有版本，再决定新版本号。
4. **中英文同步**：两份 README 的更新日志、节点表，以及 `web/docs/<node_id>/{en,zh}.md` 必须同时更新。
5. **发布提交格式**：`feat(release): 发布 vX.Y.Z，<主要变更摘要>`，结尾按当次会话要求添加 `Co-Authored-By` 行。

## 步骤

### 1. 预检

```bash
git status --short --branch
git fetch origin
git log --oneline origin/main..HEAD
gh run list --workflow=publish.yml --limit 5
curl -sSL https://api.comfy.org/nodes/ComfyUI-1hewNodes/versions
```

- 必须在 `main` 分支且工作区干净；未提交的功能改动先单独提交，不要混入发布提交。
- Registry `/versions` 返回的 `version` 列表即已发布版本；`latest_version` 可能滞后，以版本列表为准。
- 不要复用列表里已有的版本号，即使状态是 `Pending` 或 `Flagged`。
- Windows PowerShell 中 `curl` 是 `Invoke-WebRequest` 别名，请改用 `curl.exe -sSL …`。

### 2. 确定版本号

| 变更类型 | 版本 |
|---|---|
| 新增节点或用户可见功能 | 次版本 +1（4.6.1 → 4.7.0） |
| 仅修复 / 重构 / 文档 | 修订号 +1（4.7.0 → 4.7.1） |
| 破坏性变更 | 主版本 +1，并在条目注明 **Breaking** |

无法判断时先问用户，不要自行猜测。

### 3. 更新版本与更新日志

1. `pyproject.toml`：`version = "X.Y.Z"`。
2. 在 `README.md`（`## 📜 Changelog`）和 `README.ZH_CN.md`（`## 📜 更新日志`）顶部新增 `**vX.Y.Z**` 段：
   - 只收录**上次发布之后**的改动；已发布版本段保持不变。
   - 条目按新→旧排列，每条以 `feat(...)` / `fix(...)` / `change(...)` / `refactor(...)` / `test:` / `docs:` 开头。
   - 中英文各一条，语义一致。
   - 新增节点要写 `feat(<分类>)` 条目，并同步两份 README 的节点表。
3. 新节点文档：`web/docs/<node_id>/en.md`、`zh.md`，目录名必须等于 `node_id`，正文提及 `display_name`。

### 4. 校验（必须全部通过）

```bash
python scripts/check_node_consistency.py
python -m pytest -q
```

一致性脚本会检查：

- README 节点表与 `nodes/**` 的 `display_name` 集合一致；
- 每个节点都有 `web/docs/<node_id>/{en,zh}.md` 且文档提及显示名；
- `web/js/dynamic_port.js` 与节点 schema 一致；
- `pyproject.toml` 版本 = 两份 README 最新更新日志标题。

任何硬错误都必须修复后再发布。

### 5. 提交并推送

```bash
git add pyproject.toml README.md README.ZH_CN.md
git commit -m "feat(release): 发布 vX.Y.Z，<摘要>"
git push origin main
```

提交前再跑一次 `git status`，确认只包含版本与文档改动。

### 6. 确认发布

```bash
gh run list --workflow=publish.yml --limit 3
gh run watch <run-id> --exit-status
curl -sSL https://api.comfy.org/nodes/ComfyUI-1hewNodes/versions
```

- 工作流成功且 Registry 版本列表出现新版本，才算发布完成。
- 新版本状态可能是 `Pending` / `Flagged`（等待审核），属正常状态；`latest_version` 可能暂时仍指向旧版本。
- 失败时用 `gh run view <run-id> --log-failed` 查看原因；修复后必须使用新版本号重新发布。

## 禁止事项

- 不为普通功能推送随意修改 `pyproject.toml`（会触发 Registry 发布）。
- 不跳过一致性脚本或测试。
- 不复用已发布版本号。
- 不只更新中文或只更新英文 README。
- 不把未发布的功能改动和发布提交混在一起。
