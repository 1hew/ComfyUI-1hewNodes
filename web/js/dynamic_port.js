import { app } from "../../../scripts/app.js";

// 浏览器空闲时会节流 requestAnimationFrame，setDirtyCanvas 只在下一帧真正绘制时
// 才重排控件与连线；等不到这一帧时用户必须先点一下画布。这里在连接事务结束后
// 合并触发一次真实绘制，不再依赖渲染循环的调度。
const pendingDrawGraphs = new Set();
let pendingDrawTimer = null;

function scheduleForcedDraw(graph) {
    if (!graph) return;
    pendingDrawGraphs.add(graph);
    if (pendingDrawTimer !== null) return;
    pendingDrawTimer = setTimeout(() => {
        pendingDrawTimer = null;
        const graphs = [...pendingDrawGraphs];
        pendingDrawGraphs.clear();
        for (const g of graphs) {
            try {
                let drew = false;
                g.canvasAction?.((canvas) => {
                    if (typeof canvas?.draw !== "function") return;
                    canvas.draw(true, true);
                    drew = true;
                });
                if (!drew) g.setDirtyCanvas?.(true, true);
            } catch (_) {
                g.setDirtyCanvas?.(true, true);
            }
        }
    }, 0);
}

app.registerExtension({
    name: "ComfyUI-1hewNodesV3.DynamicPorts",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        const configs = {
            "1hew_MultiStringJoin": { base: "string_", addType: "STRING", select: null, initial: 1 },
            "1hew_MultiDict": { base: "dict_", addType: "DICT", select: null, initial: 1 },
            "1hew_MultiList": { base: "any_", addType: "*", select: null, initial: 1 },
            "1hew_MultiImageBatch": { base: "image_", addType: "IMAGE", select: null, initial: 1 },
            "1hew_MultiImageList": { base: "image_", addType: "IMAGE", select: null, initial: 1 },
            "1hew_MultiImageOverlay": { base: "image_", addType: "IMAGE", select: null, initial: 1 },
            "1hew_IntImageCount": { base: "image_", addType: "IMAGE", select: null, initial: 1 },
            "1hew_IntVideoCount": { base: "video_", addType: "VIDEO", select: null, initial: 1 },
            "1hew_IntMaskCount": { base: "mask_", addType: "MASK", select: null, initial: 1 },
            "1hew_IntAudioCount": { base: "audio_", addType: "AUDIO", select: null, initial: 1 },
            "1hew_IntTextCount": { base: "text_", addType: "*", select: null, initial: 1 },
            "1hew_MultiVideoStitch": { base: "video_", addType: "VIDEO", select: null, initial: 1, trailing: "get_video_size" },
            "1hew_MultiMaskBatch": { base: "mask_", addType: "MASK", select: null, initial: 1 },
            "1hew_MultiImageStitch": { base: "image_", addType: "IMAGE", select: null, initial: 2 },
            "1hew_ImageSmartStitch": { base: "image_", addType: "IMAGE", select: null, initial: 2 },
            "1hew_MultiSwitchSelect": { base: "input_", addType: "*", select: "select", initial: 1, max: 50, outputBase: "output_", outputType: "*" },
            "1hew_ImageMainStitch": { base: "image_", addType: "IMAGE", select: null, initial: 3 },
            "1hew_AnySwitchSelect": { base: "input_", addType: "*", select: "select", initial: 1, max: 10 },
            "1hew_TextEncodeQwenImageEdit": { base: "image_", addType: "IMAGE", select: null, initial: 1, max: 10 },
            "1hew_ImageListAppend": { base: "image_", addType: "IMAGE", select: null, initial: 2 },
            "1hew_MultiMaskMathOps": { base: "mask_", addType: "MASK", select: null, initial: 2 },
        };
        const typeName = nodeData?.name
            || nodeType?.type
            || nodeType?.title
            || nodeType?.name;
        const cfg = configs[typeName];
        if (!cfg) return;

        const baseInput = cfg.base;
        const baseOutput = cfg.outputBase;
        const outputType = cfg.outputType || cfg.addType;
        const selectName = cfg.select;
        const cap = typeof cfg.max === "number" && cfg.max > 0 ? cfg.max : Infinity;
        // 固定在末尾的非动态输入；支持单个名称或名称数组。
        const trailingNames = Array.isArray(cfg.trailing)
            ? cfg.trailing
            : (cfg.trailing ? [cfg.trailing] : []);

        const originalOnConnectionsChange = nodeType.prototype.onConnectionsChange;

        // 动态端口节点在移除输入后都应尝试自动收缩高度，
        // 否则会出现端口数量减少但面板高度不回收的问题。
        const enableAutoCompact = true;

        function compactNodeHeight(node) {
            if (!enableAutoCompact) {
                return;
            }
            if (!node || node.flags?.collapsed) {
                return;
            }

            let desiredHeight = null;
            try {
                const computed = node.computeSize?.([node.size?.[0], node.size?.[1]]);
                if (
                    Array.isArray(computed)
                    && computed.length >= 2
                    && Number.isFinite(computed[1])
                ) {
                    desiredHeight = computed[1];
                }
            } catch (_) {}

            if (
                Number.isFinite(desiredHeight)
                && node.size?.[1] > desiredHeight + 2
            ) {
                node.setSize([node.size[0], desiredHeight]);
                node.setDirtyCanvas(true, true);
            }
        }

        function scheduleCompact(node) {
            if (!enableAutoCompact) {
                return;
            }
            const run = () => {
                compactNodeHeight(node);
                scheduleForcedDraw(node.graph);
            };
            setTimeout(run, 0);
            setTimeout(run, 120);
            setTimeout(run, 600);
        }

        function listDynamicInputs(node) {
            return node.inputs?.filter(inp => inp?.name?.startsWith(baseInput)) || [];
        }

        function nextInputName(node) {
            const inputs = listDynamicInputs(node);
            let maxIndex = 0;
            for (const inp of inputs) {
                const suffix = parseInt(String(inp?.name).slice(baseInput.length), 10);
                if (!isNaN(suffix)) maxIndex = Math.max(maxIndex, suffix);
            }
            return baseInput + (maxIndex + 1);
        }

        function listDynamicInputIndices(node) {
            const idxs = [];
            for (let i = 0; i < (node.inputs?.length || 0); i++) {
                if (node.inputs[i]?.name?.startsWith(baseInput)) idxs.push(i);
            }
            return idxs;
        }

        function findInputIndex(node, name) {
            const inputs = node.inputs || [];
            for (let i = 0; i < inputs.length; i++) {
                if (inputs[i]?.name === name) return i;
            }
            return -1;
        }

        function getGraphLink(node, id) {
            const links = node?.graph?.links;
            if (!links || id == null) return null;
            return typeof links.get === "function" ? (links.get(id) ?? null) : (links[id] ?? null);
        }

        // 把指定输入移到末尾，并同步被移动区间内链接的 target_slot。
        // 1.6x 里 input.link 是按槽位索引反查的派生 getter：splice 之后再用
        // inputs[i].link 推导，拿到的就是 target_slot === i 的那条 link，回写等于
        // no-op，槽对象移动而连线留在旧索引。这里按“槽对象 → linkId”快照后回写。
        // target_slot 是 LinkStore 校验过的 setter：目标槽位仍被占用时会被拒绝
        // （occupied-target），因此先迁向空闲槽位，交换环借空闲同类型槽位腾挪。
        function snapshotInputLinks(node) {
            const snapshot = new Map();
            const inputs = node.inputs || [];
            for (let index = 0; index < inputs.length; index++) {
                const slot = inputs[index];
                const id = slot?.link;
                if (id == null) continue;
                const link = getGraphLink(node, id);
                if (!link) continue;
                snapshot.set(slot, {
                    id,
                    link,
                    oldSlot: index,
                    type: slot?.type,
                });
            }
            return snapshot;
        }

        function rewriteInputLinkSlots(node, snapshot) {
            if (!snapshot || snapshot.size === 0) return;
            const inputs = node.inputs || [];
            const updates = [];
            for (let i = 0; i < inputs.length; i++) {
                const entry = snapshot.get(inputs[i]);
                if (!entry) continue;
                if (entry.oldSlot === i) continue;
                updates.push({
                    link: entry.link,
                    oldSlot: entry.oldSlot,
                    newSlot: i,
                    type: entry.type,
                });
            }
            if (!updates.length) return;
            const occupied = new Set();
            for (const entry of snapshot.values()) occupied.add(entry.oldSlot);
            let guard = 0;
            while (updates.length && guard < 1000) {
                guard += 1;
                const idx = updates.findIndex((update) => !occupied.has(update.newSlot));
                if (idx >= 0) {
                    const update = updates.splice(idx, 1)[0];
                    occupied.delete(update.oldSlot);
                    occupied.add(update.newSlot);
                    update.link.target_slot = update.newSlot;
                    if (update.link.target_slot !== update.newSlot) {
                        console.error(
                            "[1hewNodes.DynamicPorts] failed to move link",
                            update.link.id,
                            update.oldSlot,
                            "->",
                            update.newSlot,
                        );
                    }
                    continue;
                }
                const pending = updates[0];
                let temp = -1;
                for (let i = 0; i < inputs.length; i++) {
                    if (occupied.has(i)) continue;
                    if (updates.some((other) => other.newSlot === i)) continue;
                    const slotType = inputs[i]?.type;
                    if (slotType === pending.type || slotType === "*" || pending.type === "*") {
                        temp = i;
                        break;
                    }
                }
                if (temp < 0) {
                    console.error("[1hewNodes.DynamicPorts] unable to resolve link slot permutation");
                    break;
                }
                occupied.delete(pending.oldSlot);
                occupied.add(temp);
                pending.link.target_slot = temp;
                if (pending.link.target_slot !== temp) {
                    console.error(
                        "[1hewNodes.DynamicPorts] failed to move link to temporary slot",
                        pending.link.id,
                    );
                    break;
                }
                pending.oldSlot = temp;
            }
        }

        function moveInputToEnd(node, index) {
            const inputs = node.inputs || [];
            if (index < 0 || index >= inputs.length - 1) return;
            const snapshot = snapshotInputLinks(node);
            const [moved] = inputs.splice(index, 1);
            inputs.push(moved);
            rewriteInputLinkSlots(node, snapshot);
        }

        // 动态端口总是追加到末尾，因此每次变动后都把 trailing 锚点重新压回最后。
        function ensureTrailingAnchor(node) {
            if (trailingNames.length === 0) return;
            const inputs = node.inputs || [];
            const tail = inputs
                .slice(-trailingNames.length)
                .map(input => input?.name);
            if (
                tail.length === trailingNames.length
                && tail.every((name, i) => name === trailingNames[i])
            ) {
                return;
            }
            for (const name of trailingNames) {
                const index = findInputIndex(node, name);
                if (index >= 0) moveInputToEnd(node, index);
            }
        }

        function listDynamicOutputs(node) {
            if (!baseOutput) return [];
            return node.outputs?.filter(out => out?.name?.startsWith(baseOutput)) || [];
        }

        function isConnectedIndex(node, idx) {
            return (node.inputs?.[idx] ?? {}).link != null;
        }

        function addNextInput(node) {
            const count = listDynamicInputs(node).length;
            if (count >= cap) return;
            const name = nextInputName(node);
            node.addInput(name, cfg.addType);
        }

        function renumberDynamicInputs(node) {
            const dynIdxs = listDynamicInputIndices(node);
            for (let i = 0; i < dynIdxs.length; i++) {
                const idx = dynIdxs[i];
                const expected = baseInput + (i + 1);
                const slot = node.inputs?.[idx];
                if (slot && slot.name !== expected) {
                    slot.name = expected;
                }
            }
        }

        function normalizeDynamicTypes(node) {
            const dynIdxs = listDynamicInputIndices(node);
            for (let i = 0; i < dynIdxs.length; i++) {
                const idx = dynIdxs[i];
                const slot = node.inputs?.[idx];
                if (slot && slot.type !== cfg.addType) {
                    slot.type = cfg.addType;
                }
            }
        }

        function syncDynamicOutputs(node) {
            if (!baseOutput) return;
            const inputCount = listDynamicInputs(node).length;
            const outputCount = listDynamicOutputs(node).length;
            const target = Math.max(1, inputCount);

            for (let i = outputCount + 1; i <= target; i++) {
                node.addOutput(baseOutput + i, outputType);
            }
            while (listDynamicOutputs(node).length > target) {
                const outs = node.outputs || [];
                let lastIdx = -1;
                for (let i = outs.length - 1; i >= 0; i--) {
                    if (outs[i]?.name?.startsWith(baseOutput)) {
                        lastIdx = i;
                        break;
                    }
                }
                if (lastIdx < 0) break;
                node.removeOutput(lastIdx);
            }

            const outs = node.outputs || [];
            let dynPos = 0;
            for (let i = 0; i < outs.length; i++) {
                if (outs[i]?.name?.startsWith(baseOutput)) {
                    dynPos += 1;
                    outs[i].name = baseOutput + dynPos;
                    outs[i].type = outputType;
                }
            }
        }

        function ensureFirstInput(node) {
            const inputs = listDynamicInputs(node);
            const need = Math.max(1, (cfg.initial ?? 1));
            if (inputs.length === 0) {
                node.addInput(baseInput + "1", cfg.addType);
            }
            let current = listDynamicInputs(node).length;
            const target = Math.min(need, cap);
            while (current < target) {
                addNextInput(node);
                current += 1;
            }
            normalizeDynamicTypes(node);
        }

        function ensureSingleTrailingEmpty(node) {
            const dynIdxs = listDynamicInputIndices(node);
            const minInputs = Math.max(1, (cfg.initial ?? 1));
            const targetMin = Math.min(minInputs, cap);
            if (dynIdxs.length < targetMin) {
                for (let i = dynIdxs.length; i < targetMin; i++) {
                    addNextInput(node);
                }
            }
            let trailingEmpty = 0;
            for (let i = dynIdxs.length - 1; i >= 0; i--) {
                const idx = dynIdxs[i];
                if (!isConnectedIndex(node, idx)) trailingEmpty += 1; else break;
            }
            while (trailingEmpty > 1) {
                const dynIdxs2 = listDynamicInputIndices(node);
                if (dynIdxs2.length <= minInputs) break;
                const lastIdx = dynIdxs2[dynIdxs2.length - 1];
                if (!isConnectedIndex(node, lastIdx)) {
                    node.removeInput(lastIdx);
                    trailingEmpty -= 1;
                } else {
                    break;
                }
            }
            const dynIdxs3 = listDynamicInputIndices(node);
            const lastIdx = dynIdxs3[dynIdxs3.length - 1];
            if (isConnectedIndex(node, lastIdx)) {
                const count = listDynamicInputs(node).length;
                if (count < cap) addNextInput(node);
            }
        }

        function renumberDynamicInputsCompact(node) {
            const dynIdxs = listDynamicInputIndices(node);
            for (let i = 0; i < dynIdxs.length; i++) {
                const idx = dynIdxs[i];
                const expected = baseInput + (i + 1);
                const slot = node.inputs?.[idx];
                if (slot && slot.name !== expected) slot.name = expected;
            }
        }

        function scheduleCompactOnDisconnect(node, slot) {
            if (!node._dpTimers) node._dpTimers = {};
            const key = String(slot);
            clearTimeout(node._dpTimers[key]);
            node._dpTimers[key] = setTimeout(() => {
                const name = node.inputs?.[slot]?.name;
                if (!name || !String(name).startsWith(baseInput)) return;
                const idxs = listDynamicInputIndices(node);
                const pos = idxs.indexOf(slot);
                if (pos < 0) return;
                const empty = !isConnectedIndex(node, slot);
                const laterHasConn = idxs.slice(pos + 1).some(j => isConnectedIndex(node, j));
                if (empty && laterHasConn) {
                    node.removeInput(slot);
                    addNextInput(node);
                    renumberDynamicInputsCompact(node);
                    ensureSingleTrailingEmpty(node);
                    syncSelectRange(node);
                    normalizeDynamicTypes(node);
                    ensureTrailingAnchor(node);
                    node.setDirtyCanvas(true, true);
                    scheduleForcedDraw(node.graph);
                }
            }, 20);
        }

        function syncSelectRange(node) {
            if (!selectName) return;
            const total = listDynamicInputs(node).length;
            if (!node.widgets) return;
            const w = node.widgets.find(w => w.name === selectName);
            if (!w) return;
            // 多选节点的 select 是编号列表字符串（如 "1,2,4"），没有数值上限，
            // 由后端解析；不要按端口数量对文本值做数值夹取。
            if (typeof w.value === "string") return;
            if (!w.options) w.options = {};
            w.options.max = Math.max(1, Math.min(total, cap));
            if (typeof w.value === "number" && w.value > w.options.max) {
                w.value = w.options.max;
            }
            node.setDirtyCanvas(true, true);
        }

        nodeType.prototype.onConnectionsChange = function(type, slot, connected, link_info, output) {
            const rv = originalOnConnectionsChange?.call(this, type, slot, connected, link_info, output);
            try {
                if (type !== LiteGraph.INPUT) {
                    syncSelectRange(this);
                    syncDynamicOutputs(this);
                    scheduleCompact(this);
                    return rv;
                }
                ensureFirstInput(this);
                const dynIdxs = listDynamicInputIndices(this);
                const isLastDynamic = dynIdxs.length > 0 && dynIdxs[dynIdxs.length - 1] === slot;
                const slotName = this.inputs?.[slot]?.name;
                const isDynamicSlot = typeof slotName === "string" && slotName.startsWith(baseInput);
                if (connected && isDynamicSlot && isLastDynamic) {
                    addNextInput(this);
                }
                if (!connected && isDynamicSlot) {
                    scheduleCompactOnDisconnect(this, slot);
                }
                ensureSingleTrailingEmpty(this);
                syncSelectRange(this);
                normalizeDynamicTypes(this);
                syncDynamicOutputs(this);
                ensureTrailingAnchor(this);
                this.setDirtyCanvas(true, true);
                scheduleCompact(this);
            } catch (err) {
                console.error("[1hewNodesV3.DynamicPorts] onConnectionsChange error", err);
            }
            return rv;
        };

        const originalCtor = nodeType.prototype.onAdded;
        nodeType.prototype.onAdded = function() {
            originalCtor?.call(this);
            try {
                if (this.convertWidgetToInput && this.widgets) {
                    const w = this.widgets.find(w => w.name === baseInput + "1");
                    if (w) this.convertWidgetToInput(w);
                }
                if (selectName && this.widgets && enableAutoCompact) {
                    const w = this.widgets.find(w => w.name === selectName);
                    if (w) {
                        const nodeInstance = this;
                        const prev = w.callback;
                        w.callback = function() {
                            const r = prev?.apply(this, arguments);
                            try {
                                scheduleCompact(nodeInstance);
                            } catch (_) {}
                            return r;
                        };
                    }
                }
                ensureFirstInput(this);
                ensureSingleTrailingEmpty(this);
                syncSelectRange(this);
                normalizeDynamicTypes(this);
                syncDynamicOutputs(this);
                ensureTrailingAnchor(this);
                this.setDirtyCanvas(true, true);
            } catch (err) {
                console.error("[1hewNodesV3.DynamicPorts] onAdded error", err);
            }
            try {
                scheduleCompact(this);
            } catch (_) {}
        };

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = originalOnConfigure?.apply(this, arguments);
            try {
                syncDynamicOutputs(this);
                ensureTrailingAnchor(this);
                scheduleCompact(this);
            } catch (_) {}
            return r;
        };
    }
});
