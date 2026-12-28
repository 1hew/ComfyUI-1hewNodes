import {
    normalizeTimingInfo,
    scheduleVideoFrameUpdate,
    updateTimeDisplay,
} from "./video_timing.js";

export function createLoadVideoPreviewController({
    app,
    api,
    node,
    videoEl,
    infoEl,
    dimsEl,
    timeEl,
    container,
    videoWidget,
    fileWidget,
    indexWidget,
    includeSubdirWidget,
    updateLayout,
    ensurePreviewLayout,
    resetNodeHeightToBase,
}) {
    const timingState = { videoEl, timeEl, timingInfo: normalizeTimingInfo({}) };
    node._comfy1hewVideoTimingState = timingState;

    const updateTime = () =>
        updateTimeDisplay(timingState, null, { frameStepHint: true });

    const setDims = (width, height) => {
        const w = Number(width) || 0;
        const h = Number(height) || 0;
        const text = w > 0 && h > 0 ? `${w} × ${h}` : "";
        dimsEl.textContent = text;
        infoEl.classList.toggle("no-dims", !text);
    };

    const setStatus = (text) => {
        const value = String(text ?? "");
        dimsEl.textContent = value;
        timeEl.textContent = "";
        timeEl.removeAttribute("title");
        infoEl.classList.toggle("no-dims", !value);
        infoEl.classList.add("no-time");
    };

    const syncInfoFromVideo = () => {
        const info = node._comfy1hewVideoInfo;
        const w = Number(info?.width) || 0;
        const h = Number(info?.height) || 0;
        if (w > 0 && h > 0) {
            setDims(w, h);
        } else if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
            setDims(videoEl.videoWidth, videoEl.videoHeight);
        }
        updateTime();
    };

    const clearInfo = () => {
        timingState.timingInfo = normalizeTimingInfo({});
        setDims(0, 0);
        timeEl.textContent = "";
        timeEl.removeAttribute("title");
        infoEl.classList.add("no-time");
    };

    videoEl.addEventListener("timeupdate", updateTime);
    videoEl.addEventListener("seeked", updateTime);
    videoEl.addEventListener("durationchange", updateTime);
    videoEl.addEventListener("pause", updateTime);
    videoEl.addEventListener("play", () =>
        scheduleVideoFrameUpdate(videoEl, updateTime)
    );
    videoEl.addEventListener("loadeddata", () =>
        scheduleVideoFrameUpdate(videoEl, updateTime)
    );

    const buildPosterUrl = (file, index, includeSubdir) => {
        const params = new URLSearchParams({
            file: String(file || "").trim(),
            index: String(index ?? 0),
            include_subdir: String(includeSubdir),
            t: "0.0",
        });
        return `/1hew/video_frame_from_folder?${params.toString()}`;
    };

    return {
        setStatus,
        clearInfo,
        syncInfoFromVideo,
        updateTime,
        updatePreview: async function updatePreview() {
            const file = fileWidget.value;
            const index = indexWidget.value;
            const includeSubdir = includeSubdirWidget.value;
            const requestId = (node._comfy1hewVideoInfoRequestId || 0) + 1;
            node._comfy1hewVideoInfoRequestId = requestId;

            if (videoWidget) {
                videoWidget._comfy1hew_maxPreviewHeight = 220;
            }

            const trimmedFile = String(file || "").trim();
            if (trimmedFile === "") {
                node._comfy1hewVideoInfo = null;
                node._comfy1hewVideoAutoSizeKey = "";
                videoWidget.aspectRatio = undefined;
                clearInfo();
                container.style.display = "none";
                videoEl.removeAttribute("poster");
                try {
                    videoEl.pause();
                } catch {}
                videoEl.removeAttribute("src");
                try {
                    videoEl.load();
                } catch {}
                updateLayout();
                resetNodeHeightToBase?.();
                setTimeout(() => ensurePreviewLayout({ allowShrink: true }), 0);
                return;
            }

            container.style.display = "flex";
            const currentDims = dimsEl.textContent || "";
            if (currentDims === "uploading..." || currentDims === "upload failed") {
                setStatus("");
            }
            videoEl.poster = buildPosterUrl(trimmedFile, index, includeSubdir);

            const params = new URLSearchParams({
                file: trimmedFile,
                index,
                include_subdir: includeSubdir,
                audio: "false",
                preview: "true",
                t: Date.now(),
            });

            const url = `/1hew/view_video_from_folder?${params.toString()}`;
            if (videoEl.src.indexOf(url.split("&t=")[0]) === -1) {
                node._comfy1hewVideoInfo = null;
                node._comfy1hewVideoAutoSizeKey = "";
                timingState.timingInfo = normalizeTimingInfo({});
                videoEl.src = url;
                setTimeout(
                    () => ensurePreviewLayout({ allowShrink: true, forceAutoSize: true }),
                    0
                );
                setTimeout(
                    () => ensurePreviewLayout({ allowShrink: true, forceAutoSize: true }),
                    200
                );
            }

            let fetchedInfo = null;
            try {
                const infoParams = new URLSearchParams({
                    file: trimmedFile,
                    index,
                    include_subdir: includeSubdir,
                });
                const infoRes = await api.fetchApi(
                    `/1hew/video_info_from_folder?${infoParams.toString()}`,
                    { cache: "no-store" }
                );
                if (requestId !== node._comfy1hewVideoInfoRequestId) {
                    return;
                }
                if (infoRes && infoRes.status === 200) {
                    fetchedInfo = await infoRes.json();
                }
            } catch {
                fetchedInfo = null;
            }
            // A newer updatePreview() call (file/index change) superseded this
            // request; do not let the stale response overwrite its timing info.
            if (requestId !== node._comfy1hewVideoInfoRequestId) {
                return;
            }
            node._comfy1hewVideoInfo = fetchedInfo;

            const info = node._comfy1hewVideoInfo;
            timingState.timingInfo = normalizeTimingInfo(info || {});
            const w = Number(info?.width) || 0;
            const h = Number(info?.height) || 0;
            if (w > 0 && h > 0) {
                setDims(w, h);
                videoWidget.aspectRatio = h / w;
                ensurePreviewLayout({ allowShrink: true, forceAutoSize: true });
            } else if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
                setDims(videoEl.videoWidth, videoEl.videoHeight);
            }
            updateTime();

            if (node.updateVideoPlaybackState) {
                node.updateVideoPlaybackState();
            }

            app.graph.setDirtyCanvas(true, true);
        },
    };
}
