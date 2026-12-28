import { createVideoInfoRow } from "./video_timing.js";

export function createLoadVideoDom({ app, node, openFilePicker }) {
    const videoEl = document.createElement("video");
    Object.assign(videoEl.style, {
        width: "100%",
        maxWidth: "100%",
        height: "auto",
        maxHeight: "calc(100% - 24px)",
        display: "block",
        flex: "0 0 auto",
        objectFit: "contain",
        minHeight: "0",
    });

    // Same info row as Save Video's single-video view:
    // `MM:SS:FF current / total · N fps · width × height`.
    const { infoEl, dimsEl, timeEl } = createVideoInfoRow();

    const container = document.createElement("div");
    container.tabIndex = -1;
    Object.assign(container.style, {
        display: "none",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        width: "100%",
        height: "100%",
        minHeight: "0",
        overflow: "hidden",
        boxSizing: "border-box",
        outline: "none",
    });

    container.appendChild(videoEl);
    container.appendChild(infoEl);
    container.style.cursor = "pointer";

    const fileInputEl = document.createElement("input");
    fileInputEl.type = "file";
    fileInputEl.accept = ".mp4,.webm,.mkv,.mov,.avi,video/*,.zip";
    fileInputEl.style.display = "none";
    container.appendChild(fileInputEl);

    const uploadWidget = node.addWidget(
        "button",
        "choose file to upload",
        "image",
        () => {
            app.canvas.node_widget = null;
            openFilePicker();
        }
    );
    uploadWidget.serialize = false;

    return {
        container,
        videoEl,
        infoEl,
        dimsEl,
        timeEl,
        fileInputEl,
        uploadWidget,
    };
}
