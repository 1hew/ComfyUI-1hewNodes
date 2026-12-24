import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";

const SAVE_AUDIO_NODE = "1hew_SaveAudio";
const AUDIO_WIDGET_NAME = "audio_preview";
// Do not use the built-in "audioUI" type here.  Nodes 2.0 maps that type to its
// own Vue AudioPreviewPlayer, which ignores a custom <audio> element and reads
// the widget value instead; the result is an empty/zero-width player.  A custom
// type keeps this DOM element mounted in both the legacy canvas and Nodes 2.0.
const AUDIO_WIDGET_TYPE = "1hewAudioPreview";
const PLAYER_HEIGHT = 58;
const PLAYER_GAP = 6;
const PLAYER_MIN_WIDTH = 180;

function buildAudioUrl(entry) {
    if (!entry || !entry.filename) {
        return "";
    }
    const params = new URLSearchParams({
        filename: String(entry.filename),
        subfolder: String(entry.subfolder ?? ""),
        type: String(entry.type ?? "output"),
        rand: String(Date.now()),
    });
    return api.apiURL(`/view?${params.toString()}`);
}

function extractAudioEntries(message) {
    // null = payload has no "audio" key, so an unrelated executed message must
    // not clear a player from a previous run.  [] = explicit empty result.
    if (!message || typeof message !== "object") {
        return null;
    }
    if (Object.prototype.hasOwnProperty.call(message, "audio")) {
        const value = message.audio;
        if (Array.isArray(value)) {
            return value;
        }
        return value ? [value] : [];
    }
    for (const key of ["output", "result", "ui"]) {
        const nested = message[key];
        if (nested && typeof nested === "object") {
            const found = extractAudioEntries(nested);
            if (found !== null) {
                return found;
            }
        }
    }
    return null;
}

function buildAudioUrls(entries) {
    if (!Array.isArray(entries)) {
        return [];
    }
    const urls = [];
    for (const entry of entries) {
        if (
            !entry
            || typeof entry !== "object"
            || typeof entry.filename !== "string"
            || !entry.filename.length
        ) {
            continue;
        }
        const url = buildAudioUrl(entry);
        if (url) {
            urls.push(url);
        }
    }
    return urls;
}

function syncWidgetWidth(node) {
    const widget = node?._comfy1hewAudioWidget;
    const width = Number(node?.size?.[0]);
    if (!widget || !Number.isFinite(width) || width <= 0) {
        return;
    }
    // Older frontends size DOM widgets from widget.width.  The modern overlay
    // uses node.size, so keeping both in sync is safe.
    widget.width = width;
}

function playerListHeight(count) {
    if (count <= 0) {
        return 0;
    }
    return count * PLAYER_HEIGHT + (count - 1) * PLAYER_GAP;
}

function resizeNodeForPlayers(node, hasAudio) {
    // Nodes 2.0 measures the DOM and resizes the node itself; calling setSize()
    // there fights the ResizeObserver and can cause a grow/shrink loop.
    if (typeof LiteGraph !== "undefined" && LiteGraph.vueNodesMode) {
        return;
    }
    try {
        const width = node?.size?.[0] ?? 240;
        const currentHeight = node?.size?.[1] ?? 0;
        const computed = node?.computeSize?.([width, currentHeight]);
        const nextHeight = Array.isArray(computed) ? computed[1] : null;
        if (!Number.isFinite(nextHeight)) {
            return;
        }
        // Grow to fit players when audio exists; only shrink back when the
        // node was still at its computed height (the user did not resize it).
        if (hasAudio && nextHeight > currentHeight + 0.5) {
            node.setSize([width, nextHeight]);
        } else if (!hasAudio && currentHeight <= nextHeight + 0.5) {
            node.setSize([width, nextHeight]);
        }
    } catch {}
}

function clearPlayerElements(node) {
    const players = node?._comfy1hewAudioEls;
    if (Array.isArray(players)) {
        for (const audioEl of players) {
            try {
                audioEl.pause();
            } catch {}
            audioEl.removeAttribute("src");
            try {
                audioEl.load();
            } catch {}
        }
    }
    const container = node?._comfy1hewAudioContainer;
    if (container) {
        container.replaceChildren();
    }
    node._comfy1hewAudioEls = [];
    node._comfy1hewAudioEl = null;
}

function createPlayerElement(node) {
    const audioEl = document.createElement("audio");
    audioEl.controls = true;
    audioEl.preload = "metadata";
    audioEl.className = "comfy-1hew-save-audio";
    Object.assign(audioEl.style, {
        display: "block",
        width: "100%",
        minWidth: "0",
        height: `${PLAYER_HEIGHT}px`,
        margin: "0",
        flex: "0 0 auto",
    });
    return audioEl;
}

function setPlayerSources(node, urls) {
    const container = node?._comfy1hewAudioContainer;
    if (!container) {
        return;
    }

    const list = Array.isArray(urls) ? urls.filter(Boolean) : [];
    const key = list.join("\n");
    if (node._comfy1hewAudioUrlsKey === key) {
        return;
    }
    node._comfy1hewAudioUrlsKey = key;

    clearPlayerElements(node);

    const hasAudio = list.length > 0;
    node._comfy1hewAudioUrl = hasAudio ? list[0] : "";

    if (hasAudio) {
        container.style.display = "flex";
        for (const url of list) {
            const audioEl = createPlayerElement(node);
            audioEl.src = url;
            container.appendChild(audioEl);
            node._comfy1hewAudioEls.push(audioEl);
        }
        node._comfy1hewAudioEl = node._comfy1hewAudioEls[0] ?? null;
    } else {
        container.style.display = "none";
    }

    const widget = node._comfy1hewAudioWidget;
    if (widget) {
        widget.computeSize = (width) => [
            width,
            playerListHeight(list.length),
        ];
        widget.value = node._comfy1hewAudioUrl;
    }

    syncWidgetWidth(node);
    resizeNodeForPlayers(node, hasAudio);
    node.graph?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
}

function ensureAudioPlayer(node) {
    if (!node) {
        return null;
    }
    if (node._comfy1hewAudioContainer) {
        return node._comfy1hewAudioContainer;
    }
    if (typeof node.addDOMWidget !== "function") {
        return null;
    }

    const container = document.createElement("div");
    container.className = "comfy-1hew-save-audio-container";
    Object.assign(container.style, {
        display: "none",
        flexDirection: "column",
        gap: `${PLAYER_GAP}px`,
        width: "100%",
        minWidth: `${PLAYER_MIN_WIDTH}px`,
        padding: "0",
        boxSizing: "border-box",
    });

    const widget = node.addDOMWidget(
        AUDIO_WIDGET_NAME,
        AUDIO_WIDGET_TYPE,
        container,
        { serialize: false, hideOnZoom: false, margin: 0 },
    );
    if (!widget) {
        return null;
    }

    widget.serialize = false;
    widget.options = widget.options || {};
    widget.options.serialize = false;
    // Keep a URL value on the widget as well.  It is what the built-in Vue
    // audio component would read, and it also makes the DOM widget's value
    // observable by other extensions.
    widget.options.getValue = () => node._comfy1hewAudioUrl || "";
    widget.options.setValue = (value) => {
        node._comfy1hewAudioUrl = typeof value === "string" ? value : "";
    };
    widget.computeSize = (width) => [width, 0];
    widget.width = Number(node.size?.[0]) || 0;

    node._comfy1hewAudioContainer = container;
    node._comfy1hewAudioEls = [];
    node._comfy1hewAudioEl = null;
    node._comfy1hewAudioWidget = widget;
    node._comfy1hewAudioUrl = "";
    node._comfy1hewAudioUrlsKey = "";
    syncWidgetWidth(node);
    return container;
}

app.registerExtension({
    name: "ComfyUI-1hewNodes.SaveAudio",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== SAVE_AUDIO_NODE) {
            return;
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            ensureAudioPlayer(this);
            syncWidgetWidth(this);
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            ensureAudioPlayer(this);
            syncWidgetWidth(this);
            return result;
        };

        const onResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function () {
            const result = onResize?.apply(this, arguments);
            syncWidgetWidth(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            ensureAudioPlayer(this);
            const entries = extractAudioEntries(message);
            if (entries !== null) {
                setPlayerSources(this, buildAudioUrls(entries));
            }
            return result;
        };
    },
});
