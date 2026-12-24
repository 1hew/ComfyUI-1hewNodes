import { app } from "../../../scripts/app.js";
import { isZipFile, uploadArchiveFile } from "./core/archive_upload.js";
import { collectDropPayload } from "./core/media_utils.js";
import { registerExtensionOnce } from "./core/runtime.js";
import { attachCanvasUploadHandlers } from "./core/upload_drop_runtime.js";

const LOAD_ZIP_NODE = "1hew_LoadZip";
const UPLOAD_LABEL = "choose zip to upload";

function setFileWidget(node, value) {
    const widget = node?.widgets?.find((item) => item.name === "file");
    if (!widget) {
        return false;
    }
    widget.value = value;
    try {
        widget.callback?.(value);
    } catch {}
    node.graph?.setDirtyCanvas?.(true, true);
    return true;
}

function setUploadProgress(node, percent) {
    const button = node?.widgets?.find((item) => item._comfy1hewLoadZipButton);
    if (!button) {
        return;
    }
    if (percent === null) {
        button.name = "uploading zip...";
    } else if (typeof percent === "number") {
        button.name = `uploading zip... ${percent}%`;
    } else {
        button.name = "uploading zip...";
    }
    node.graph?.setDirtyCanvas?.(true, true);
}

function resetUploadButton(node) {
    const button = node?.widgets?.find((item) => item._comfy1hewLoadZipButton);
    if (!button) {
        return;
    }
    button.name = UPLOAD_LABEL;
    node.graph?.setDirtyCanvas?.(true, true);
}

async function uploadZipFile(node, file) {
    if (!isZipFile(file)) {
        window.alert("Please choose a .zip file.");
        return;
    }
    if (node._comfy1hewLoadZipUploading) {
        return;
    }
    node._comfy1hewLoadZipUploading = true;
    setUploadProgress(node, null);
    try {
        const data = await uploadArchiveFile(file, (percent) => {
            setUploadProgress(node, percent);
        });
        if (!setFileWidget(node, data.path)) {
            throw new Error("file widget not found");
        }
    } catch (error) {
        console.error("[1hewNodes] Failed to upload zip archive:", error);
        window.alert(`Upload failed: ${error?.message || error}`);
    } finally {
        node._comfy1hewLoadZipUploading = false;
        resetUploadButton(node);
    }
}

function pickZipFile(node) {
    const input = document.createElement("input");
    input.type = "file";
    input.id = "comfy-1hew-load-zip-upload";
    input.accept = ".zip,application/zip";
    input.style.display = "none";
    document.body.appendChild(input);

    const cleanup = () => {
        input.remove();
    };
    input.addEventListener("cancel", cleanup);
    input.addEventListener("change", async () => {
        const file = input.files?.[0];
        cleanup();
        if (!file) {
            return;
        }
        await uploadZipFile(node, file);
    });
    input.click();
}

function installUploadButton(node) {
    if (!node || node._comfy1hewLoadZipButtonInstalled) {
        return;
    }
    node._comfy1hewLoadZipButtonInstalled = true;

    const button = node.addWidget(
        "button",
        UPLOAD_LABEL,
        null,
        () => pickZipFile(node),
    );
    if (!button) {
        return;
    }
    button.serialize = false;
    button.options = button.options || {};
    button.options.serialize = false;
    button._comfy1hewLoadZipButton = true;
    button.tooltip = "Choose a .zip file to upload to ComfyUI input";

    const computed = node.computeSize?.();
    if (
        Array.isArray(computed)
        && Number.isFinite(computed[1])
        && computed[1] > (Number(node.size?.[1]) || 0)
    ) {
        node.setSize?.([Number(node.size?.[0]) || 240, computed[1]]);
    }
}

registerExtensionOnce("__comfy1hewLoadZipExtensionRegistered", () => app.registerExtension({
    name: "ComfyUI-1hewNodes.load_zip",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== LOAD_ZIP_NODE) {
            return;
        }
        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnNodeCreated?.apply(this, arguments);
            installUploadButton(this);
            attachCanvasUploadHandlers({
                node: this,
                setDragPassthrough: () => {},
                resetDragPassthrough: () => {},
                onFileDrop: (file) => {
                    if (isZipFile(file)) {
                        void uploadZipFile(this, file);
                    }
                },
                onEventDrop: (event) => {
                    void (async () => {
                        try {
                            const payload = await collectDropPayload(event);
                            const pair = (payload?.pairs || []).find(
                                (item) => isZipFile(item?.file)
                            );
                            if (pair?.file) {
                                await uploadZipFile(this, pair.file);
                            }
                        } catch (error) {
                            console.error(
                                "[1hewNodes] Failed to handle dropped zip:",
                                error,
                            );
                        }
                    })();
                    return true;
                },
            });
            return result;
        };
    },
}));
