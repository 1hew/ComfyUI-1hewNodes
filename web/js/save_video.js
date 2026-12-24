import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { addPreviewMenuOptions, applyPreviewHiddenState } from "./core/preview_menu.js";
import { chainOnRemoved } from "./core/runtime.js";

const SAVE_VIDEO_NODE = "1hew_SaveVideo";
const SAVE_VIDEO_BY_IMAGE_NODE = "1hew_SaveVideoByImage";
const GALLERY_WIDGET_NAME = "video_gallery";
// Keep a custom widget type so Nodes 2.0 mounts our container instead of
// trying to render a built-in video widget.
const GALLERY_WIDGET_TYPE = "1hewVideoGallery";
const GALLERY_MIN_HEIGHT = 240;
const GALLERY_MARGIN = 10;
const GALLERY_GAP = 6;
const GALLERY_VIEW_GRID = "grid";
const GALLERY_VIEW_SINGLE = "single";
const GALLERY_STYLE_ID = "comfy-1hew-save-video-gallery-style";
const GALLERY_FALLBACK_ASPECT = 16 / 9;
let galleryStylesInstalled = false;

const managedVideos = new Set();
let resumeHooksInstalled = false;

function basename(path) {
    if (!path) return "";
    const normalized = String(path).replace(/\\/g, "/");
    const parts = normalized.split("/");
    return parts.length ? parts[parts.length - 1] : normalized;
}

function buildViewUrl(entry) {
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

function buildPreviewUrl(entry) {
    const fallback = buildViewUrl(entry);
    if (entry && typeof entry.path === "string" && entry.path.length > 0) {
        const params = new URLSearchParams({
            file: entry.path,
            preview: "true",
            audio: "true",
            rand: String(Date.now()),
        });
        return {
            url: api.apiURL(`/1hew/view_video_from_folder?${params.toString()}`),
            fallback,
        };
    }
    return { url: fallback, fallback: "" };
}

function buildPosterUrl(entry) {
    if (!entry || typeof entry.path !== "string" || entry.path.length === 0) {
        return "";
    }
    const params = new URLSearchParams({
        file: entry.path,
        index: "0",
        include_subdir: "true",
        t: "0.0",
    });
    return api.apiURL(`/1hew/video_frame_from_folder?${params.toString()}`);
}

function entryDimsText(entry) {
    const width = Number(entry?.metadata?.width || entry?.width || 0);
    const height = Number(entry?.metadata?.height || entry?.height || 0);
    if (width > 0 && height > 0) {
        return `${width} × ${height}`;
    }
    return "";
}

function normalizeTimingInfo(entry) {
    const meta = entry?.metadata || {};
    const width = Number(meta.width || entry?.width || 0);
    const height = Number(meta.height || entry?.height || 0);
    const fps = Number(meta.fps || entry?.fps || 0);
    let frameCount = Number(meta.frame_count || entry?.frame_count || 0);
    let duration = Number(meta.duration || entry?.duration || 0);
    if (frameCount <= 0 && fps > 0 && duration > 0) {
        frameCount = Math.max(1, Math.round(duration * fps));
    }
    if (duration <= 0 && frameCount > 0 && fps > 0) {
        duration = frameCount / fps;
    }
    if (!(fps > 0) && frameCount > 0 && duration > 0) {
        fps = frameCount / duration;
    }
    return { width, height, fps, frameCount, duration };
}

function finalizeTimingInfo(state) {
    const info = state.timingInfo || (state.timingInfo = normalizeTimingInfo(state.entry));
    const videoEl = state.videoEl;
    if (
        !(info.duration > 0)
        && Number.isFinite(videoEl?.duration)
        && videoEl.duration > 0
    ) {
        info.duration = videoEl.duration;
    }
    if (info.frameCount <= 0 && info.fps > 0 && info.duration > 0) {
        info.frameCount = Math.max(1, Math.round(info.duration * info.fps));
    }
    if (info.duration <= 0 && info.frameCount > 0 && info.fps > 0) {
        info.duration = info.frameCount / info.fps;
    }
    if (!(info.fps > 0) && info.frameCount > 0 && info.duration > 0) {
        info.fps = info.frameCount / info.duration;
    }
    return info;
}

function formatTimecode(seconds) {
    const value = Number(seconds);
    if (!Number.isFinite(value) || value < 0) {
        return "00:00:00.000";
    }
    const totalMs = Math.round(value * 1000);
    const ms = totalMs % 1000;
    const totalSeconds = Math.floor(totalMs / 1000);
    const secs = totalSeconds % 60;
    const totalMinutes = Math.floor(totalSeconds / 60);
    const mins = totalMinutes % 60;
    const hours = Math.floor(totalMinutes / 60);
    const tail = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
    return hours > 0 ? `${String(hours).padStart(2, "0")}:${tail}` : tail;
}

function getCurrentFrameIndex(videoEl, fps, frameCount) {
    if (!(fps > 0) || !(frameCount > 0)) {
        return 0;
    }
    const t = Number(videoEl?.currentTime);
    if (!Number.isFinite(t) || t <= 0) {
        return 0;
    }
    const index = Math.floor(t * fps + 1e-3);
    return Math.max(0, Math.min(frameCount - 1, index));
}

function updateCardTime(state, forcedFrameIndex = null) {
    const timeEl = state?.timeEl;
    if (!timeEl) {
        return;
    }
    const videoEl = state.videoEl;
    const info = finalizeTimingInfo(state);
    const fps = Number(info.fps) || 0;
    const frameCount = Number(info.frameCount) || 0;
    let duration = Number(info.duration) || 0;
    if (
        !(duration > 0)
        && Number.isFinite(videoEl?.duration)
        && videoEl.duration > 0
    ) {
        duration = videoEl.duration;
    }
    let frameIndex = Number.isInteger(forcedFrameIndex)
        ? forcedFrameIndex
        : (fps > 0 && frameCount > 0
            ? getCurrentFrameIndex(videoEl, fps, frameCount)
            : 0);
    if (frameCount > 0) {
        frameIndex = Math.max(0, Math.min(frameCount - 1, frameIndex));
    }
    let currentTime = Number(videoEl?.currentTime) || 0;
    if (fps > 0 && frameCount > 0) {
        currentTime = frameIndex / fps;
    }
    if (!(duration > 0)) {
        duration = currentTime;
    }
    if (
        !(duration > 0)
        && !(fps > 0 && frameCount > 0)
        && !(videoEl.readyState >= 1)
    ) {
        timeEl.textContent = "";
        return;
    }
    let text = `${formatTimecode(currentTime)} / ${formatTimecode(duration)}`;
    if (fps > 0 && frameCount > 0) {
        text += ` · 帧 ${frameIndex + 1}/${frameCount}`;
    }
    timeEl.textContent = text;
    timeEl.title = fps > 0
        ? `${fps} fps · D 上一帧 / F 下一帧`
        : "D 上一帧 / F 下一帧";
}

function applyTimingInfoToState(state, data) {
    if (!state || !data) {
        return;
    }
    const info = state.timingInfo || (state.timingInfo = normalizeTimingInfo(state.entry));
    const width = Number(data.width) || 0;
    const height = Number(data.height) || 0;
    const fps = Number(data.fps) || 0;
    const frameCount = Number(data.frame_count) || 0;
    const duration = Number(data.duration) || 0;
    if (width > 0) info.width = width;
    if (height > 0) info.height = height;
    if (fps > 0) info.fps = fps;
    if (frameCount > 0) info.frameCount = frameCount;
    if (duration > 0) info.duration = duration;
    if (info.width > 0 && info.height > 0) {
        state.entryDimsText = `${info.width} × ${info.height}`;
        if (!(state.videoEl?.videoWidth > 0)) {
            state.videoEl.style.aspectRatio = `${info.width} / ${info.height}`;
        }
        updateCardLabels(
            state,
            state.videoEl?.videoWidth ? videoDimsText(state.videoEl) : "",
        );
    }
    finalizeTimingInfo(state);
    updateCardTime(state);
    if (state.node) {
        scheduleGalleryLayout(state.node);
    }
}

function finishTimingLookup(state) {
    finalizeTimingInfo(state);
    updateCardTime(state);
    return state.timingInfo;
}

function ensureVideoTimingInfo(state) {
    if (!state) {
        return Promise.resolve(null);
    }
    if (state.timingLoaded) {
        return Promise.resolve(state.timingInfo);
    }
    if (state.timingPromise) {
        return state.timingPromise;
    }
    const info = state.timingInfo || (state.timingInfo = normalizeTimingInfo(state.entry));
    const complete = info.fps > 0
        && info.frameCount > 0
        && info.width > 0
        && info.height > 0
        && info.duration > 0;
    if (complete || !state.entry?.path) {
        if (complete) {
            finalizeTimingInfo(state);
            state.timingLoaded = true;
            updateCardTime(state);
            return Promise.resolve(info);
        }
        finishTimingLookup(state);
        state.timingLoaded = true;
        return Promise.resolve(state.timingInfo);
    }
    const params = new URLSearchParams({
        file: state.entry.path,
        index: "0",
        include_subdir: "true",
    });
    state.timingPromise = api.fetchApi(
        `/1hew/video_info_from_folder?${params.toString()}`,
        { cache: "no-store" },
    )
        .then((res) => (res && res.status === 200 ? res.json() : null))
        .then((data) => {
            if (data) {
                applyTimingInfoToState(state, data);
            }
            return finishTimingLookup(state);
        })
        .catch(() => finishTimingLookup(state))
        .finally(() => {
            state.timingPromise = null;
            state.timingLoaded = true;
        });
    return state.timingPromise;
}

function getActiveVideoState(node) {
    const states = node?._comfy1hewVideoCardStates;
    if (
        !Array.isArray(states)
        || node._comfy1hewVideoViewMode !== GALLERY_VIEW_SINGLE
    ) {
        return null;
    }
    return states[node._comfy1hewVideoActiveIndex] || null;
}

function applyFrameStep(state, delta) {
    if (!state) {
        return;
    }
    const videoEl = state.videoEl;
    const info = finalizeTimingInfo(state);
    const fps = Number(info.fps) || 0;
    const frameCount = Number(info.frameCount) || 0;
    if (!(fps > 0) || !(frameCount > 0) || !(videoEl.readyState >= 1)) {
        return;
    }
    videoEl.dataset.comfy1hewUserPaused = "1";
    try {
        videoEl.pause();
    } catch {}
    const currentFrame = getCurrentFrameIndex(videoEl, fps, frameCount);
    const targetFrame = Math.max(
        0,
        Math.min(frameCount - 1, currentFrame + delta),
    );
    const duration = Number.isFinite(videoEl.duration) && videoEl.duration > 0
        ? videoEl.duration
        : info.duration;
    let targetTime = (targetFrame + 0.5) / fps;
    if (duration > 0) {
        targetTime = Math.min(targetTime, Math.max(0, duration - 0.0005));
    }
    try {
        videoEl.currentTime = targetTime;
    } catch {}
    updateCardTime(state, targetFrame);
}

function stepVideoFrame(node, delta) {
    const state = getActiveVideoState(node);
    if (!state) {
        return;
    }
    const info = finalizeTimingInfo(state);
    if (info.fps > 0 && info.frameCount > 0 && state.timingLoaded) {
        applyFrameStep(state, delta);
        return;
    }
    if (!(info.fps > 0) && !state.timingPromise) {
        state.timingLoaded = false;
    }
    ensureVideoTimingInfo(state).then(() => applyFrameStep(state, delta));
}

function extractVideoEntries(message) {
    const normalize = (value) => {
        if (Array.isArray(value)) {
            return value.filter(
                (entry) =>
                    entry
                    && typeof entry === "object"
                    && typeof entry.filename === "string"
                    && entry.filename.length > 0,
            );
        }
        if (
            value
            && typeof value === "object"
            && typeof value.filename === "string"
            && value.filename.length > 0
        ) {
            return [value];
        }
        return null;
    };

    if (!message || typeof message !== "object") {
        return null;
    }
    if (Object.prototype.hasOwnProperty.call(message, "video")) {
        const found = normalize(message.video);
        if (found !== null) {
            return found;
        }
    }
    for (const key of ["output", "result", "ui"]) {
        const nested = message[key];
        if (nested && typeof nested === "object") {
            const found = extractVideoEntries(nested);
            if (found !== null) {
                return found;
            }
        }
    }
    return null;
}

function legacyPreviewEntries(message) {
    if (!message || typeof message !== "object") {
        return null;
    }
    if (Array.isArray(message.images)) {
        return message.images.filter(
            (entry) =>
                entry
                && typeof entry === "object"
                && typeof entry.filename === "string"
                && entry.filename.length > 0,
        );
    }
    for (const key of ["output", "result", "ui"]) {
        const nested = message[key];
        if (nested && typeof nested === "object") {
            const found = legacyPreviewEntries(nested);
            if (found !== null) {
                return found;
            }
        }
    }
    return null;
}

function extractOriginalPath(message) {
    const visit = (v, depth) => {
        if (depth <= 0) return null;
        if (typeof v === "string") {
            const s = v.trim();
            if (!s) return null;
            if (
                /^[a-zA-Z]:\\/.test(s)
                || s.startsWith("\\\\")
                || s.startsWith("/")
            ) {
                return s;
            }
            return null;
        }
        if (!v || typeof v !== "object") {
            return null;
        }
        if (typeof v.file_path === "string" && v.file_path.trim()) {
            return v.file_path.trim();
        }
        if (Array.isArray(v)) {
            for (const item of v) {
                const r = visit(item, depth - 1);
                if (r) return r;
            }
            return null;
        }
        for (const key of Object.keys(v)) {
            const r = visit(v[key], depth - 1);
            if (r) return r;
        }
        return null;
    };
    return visit(message, 6);
}

function installGalleryStyles() {
    if (galleryStylesInstalled || document.getElementById(GALLERY_STYLE_ID)) {
        galleryStylesInstalled = true;
        return;
    }
    galleryStylesInstalled = true;
    const style = document.createElement("style");
    style.id = GALLERY_STYLE_ID;
    style.textContent = `
.comfy-1hew-save-video-gallery {
    position: relative;
    display: flex;
    flex-direction: column;
    width: 100%;
    height: 100%;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    box-sizing: border-box;
}
.comfy-1hew-save-video-gallery:focus {
    outline: none;
}
.comfy-1hew-save-video-gallery *,
.comfy-1hew-save-video-gallery *::before,
.comfy-1hew-save-video-gallery *::after {
    box-sizing: border-box;
}
.comfy-1hew-save-video-gallery-inner {
    flex: 1 1 auto;
    width: 100%;
    height: 100%;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] {
    display: grid;
    gap: ${GALLERY_GAP}px;
    grid-auto-rows: minmax(0, 1fr);
    grid-template-columns: repeat(var(--comfy1hew-video-cols, 1), minmax(0, 1fr));
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] {
    display: flex;
}
.comfy-1hew-save-video-gallery[data-empty="1"] .comfy-1hew-save-video-gallery-inner {
    display: none;
}
.comfy-1hew-save-video-card {
    position: relative;
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    border: 1px solid transparent;
    border-radius: 4px;
    background: transparent;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-save-video-card {
    cursor: pointer;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-save-video-card:hover {
    border-color: rgba(255, 255, 255, 0.35);
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-card {
    display: none;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-card.is-active {
    display: flex;
    flex: 1 1 auto;
}
.comfy-1hew-save-video-stage {
    position: relative;
    flex: 1 1 auto;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
    background: transparent;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-stage {
    display: flex;
    align-items: center;
    justify-content: center;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-card.is-active .comfy-1hew-save-video-stage {
    cursor: pointer;
}
.comfy-1hew-save-video-media {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    height: 100%;
    min-width: 0;
    min-height: 0;
    overflow: hidden;
}
.comfy-1hew-save-video {
    display: block;
    width: 100%;
    height: 100%;
    background: transparent;
    object-fit: contain;
}
.comfy-1hew-save-video-media > .comfy-1hew-save-video {
    flex: 1 1 auto;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-media {
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 100%;
    height: 100%;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-media > .comfy-1hew-save-video {
    flex: 0 0 auto;
    width: 100%;
    height: auto;
    max-height: calc(100% - 40px);
    object-fit: contain;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-save-video {
    pointer-events: none;
}
.comfy-1hew-save-video-grid-open {
    position: absolute;
    inset: 0;
    z-index: 1;
    margin: 0;
    padding: 0;
    border: 0;
    background: transparent;
    cursor: pointer;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-grid-open {
    display: none;
}
.comfy-1hew-save-video-index {
    position: absolute;
    top: 6px;
    left: 6px;
    z-index: 2;
    max-width: calc(100% - 12px);
    padding: 1px 6px;
    overflow: hidden;
    border-radius: 8px;
    background: rgba(0, 0, 0, 0.62);
    color: #fff;
    font: 11px/16px sans-serif;
    text-overflow: ellipsis;
    white-space: nowrap;
    pointer-events: none;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-index {
    display: none;
}
.comfy-1hew-save-video-play {
    position: absolute;
    top: 50%;
    left: 50%;
    z-index: 2;
    width: 34px;
    height: 34px;
    margin: -17px 0 0 -17px;
    border-radius: 50%;
    background: rgba(0, 0, 0, 0.55);
    pointer-events: none;
}
.comfy-1hew-save-video-play::before {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    margin: -6px 0 0 -4px;
    border-style: solid;
    border-width: 6px 0 6px 10px;
    border-color: transparent transparent transparent #fff;
}
.comfy-1hew-save-video-gallery-inner[data-view="single"] .comfy-1hew-save-video-play {
    display: none;
}
.comfy-1hew-save-video-error {
    position: absolute;
    inset: 0;
    z-index: 3;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 6px;
    background: #111;
    color: #f87171;
    font: 12px/1.4 sans-serif;
    text-align: center;
    pointer-events: none;
}
.comfy-1hew-save-video-card.is-error .comfy-1hew-save-video {
    visibility: hidden;
}
.comfy-1hew-save-video-card.is-error .comfy-1hew-save-video-error {
    display: flex;
}
.comfy-1hew-save-video-card.is-error.has-poster .comfy-1hew-save-video {
    visibility: visible;
}
.comfy-1hew-save-video-card.is-error.has-poster .comfy-1hew-save-video-error {
    inset: 26px auto auto 6px;
    display: block;
    padding: 2px 6px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.65);
    font: 11px/16px sans-serif;
}
.comfy-1hew-save-video-card.is-error .comfy-1hew-save-video-play {
    display: none;
}
.comfy-1hew-save-video-info {
    display: flex;
    flex: 0 0 40px;
    flex-direction: column;
    align-items: center;
    justify-content: flex-start;
    width: 100%;
    height: 40px;
    min-width: 0;
    padding-top: 4px;
    overflow: hidden;
    background: transparent;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-save-video-info {
    display: none;
}
.comfy-1hew-video-dimension {
    flex: 0 0 20px;
    width: 100%;
    height: 20px;
    padding: 0 6px;
    overflow: hidden;
    background: transparent;
    color: #aaa;
    font: 12px/20px sans-serif;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.comfy-1hew-save-video-info .comfy-1hew-video-dimension {
    flex: 0 0 18px;
    height: 18px;
    font: 12px/18px sans-serif;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-video-dimension {
    display: none;
}
.comfy-1hew-video-time {
    flex: 0 0 18px;
    width: 100%;
    height: 18px;
    padding: 0 4px;
    overflow: hidden;
    background: transparent;
    color: #999;
    font: 10px/18px sans-serif;
    font-variant-numeric: tabular-nums;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.comfy-1hew-save-video-gallery-inner[data-view="grid"] .comfy-1hew-video-time {
    display: none;
}
.comfy-1hew-save-video-card.is-error:not(.has-poster) .comfy-1hew-video-time {
    display: none;
}
.comfy-1hew-save-video-close,
.comfy-1hew-save-video-counter {
    position: absolute;
    z-index: 4;
    appearance: none;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 30px;
    height: 30px;
    margin: 0;
    padding: 0 4px;
    border: 0;
    border-radius: 4px;
    background: #333;
    color: #fff;
    font: 12px/30px Inter, sans-serif;
    cursor: pointer;
}
.comfy-1hew-save-video-close[hidden],
.comfy-1hew-save-video-counter[hidden] {
    display: none;
}
.comfy-1hew-save-video-close {
    top: 10px;
    right: 10px;
}
.comfy-1hew-save-video-counter {
    right: 10px;
    bottom: 50px;
}
.comfy-1hew-save-video-close:hover,
.comfy-1hew-save-video-counter:hover {
    background: #eee;
    color: #000;
}
.comfy-1hew-save-video-close:active,
.comfy-1hew-save-video-counter:active {
    background: #1e90ff;
    color: #fff;
}
.comfy-1hew-save-video-close:focus-visible,
.comfy-1hew-save-video-counter:focus-visible {
    outline: 2px solid #60a5fa;
    outline-offset: 1px;
}
/* Vue nodes mount DOM widgets in an auto-height grid item; pin the gallery to
   the growable widget row so grid content cannot inflate the node height. */
[data-widget-type="1hewVideoGallery"] > div:not([role="separator"]) {
    position: relative;
    min-height: 0;
    overflow: hidden;
}
[data-widget-type="1hewVideoGallery"] > div:not([role="separator"]) > div {
    position: absolute;
    inset: 0;
    min-height: 0;
}
`;
    document.head.appendChild(style);
}

function computeGridColumns(count, width, height, aspect, gap) {
    if (count <= 1) {
        return 1;
    }
    if (
        !Number.isFinite(width)
        || !Number.isFinite(height)
        || width <= 0
        || height <= 0
    ) {
        return 1;
    }
    const safeAspect = Number.isFinite(aspect) && aspect > 0
        ? aspect
        : GALLERY_FALLBACK_ASPECT;
    let bestCols = 1;
    let bestArea = -1;
    for (let cols = 1; cols <= count; cols += 1) {
        const rows = Math.ceil(count / cols);
        const cellWidth = (width - (cols - 1) * gap) / cols;
        const cellHeight = (height - (rows - 1) * gap) / rows;
        if (cellWidth <= 0 || cellHeight <= 0) {
            continue;
        }
        const fitHeight = Math.min(cellHeight, cellWidth / safeAspect);
        const area = fitHeight * safeAspect * fitHeight * count;
        if (area > bestArea) {
            bestArea = area;
            bestCols = cols;
        }
    }
    return bestCols;
}

function syncGalleryWidth(node) {
    const widget = node?._comfy1hewVideoGalleryWidget;
    const width = Number(node?.size?.[0]);
    if (!widget || !Number.isFinite(width) || width <= 0) {
        return;
    }
    widget.width = width;
}

function resizeNodeForGallery(node, hasVideos) {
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
        if (hasVideos && nextHeight > currentHeight + 0.5) {
            node.setSize([width, nextHeight]);
        }
    } catch {}
}

function scheduleGalleryLayout(node) {
    if (!node || node._comfy1hewVideoLayoutFrame != null) {
        return;
    }
    const run = () => {
        node._comfy1hewVideoLayoutFrame = null;
        updateGalleryLayout(node);
    };
    if (typeof requestAnimationFrame === "function") {
        node._comfy1hewVideoLayoutFrame = requestAnimationFrame(run);
    } else {
        node._comfy1hewVideoLayoutFrame = setTimeout(run, 0);
    }
}

function updateGalleryLayout(node) {
    const inner = node?._comfy1hewVideoGalleryInner;
    if (!inner) {
        return;
    }
    const states = node._comfy1hewVideoCardStates;
    const count = Array.isArray(states) ? states.length : 0;
    if (count <= 1) {
        return;
    }
    if (node._comfy1hewVideoViewMode !== GALLERY_VIEW_GRID) {
        return;
    }
    const width = inner.clientWidth;
    const height = inner.clientHeight;
    if (!width || !height) {
        return;
    }
    const aspect = Number.isFinite(node._comfy1hewVideoGridAspect)
        && node._comfy1hewVideoGridAspect > 0
        ? node._comfy1hewVideoGridAspect
        : GALLERY_FALLBACK_ASPECT;
    const cols = computeGridColumns(
        count,
        width,
        height,
        aspect,
        GALLERY_GAP,
    );
    const value = String(cols);
    if (inner.style.getPropertyValue("--comfy1hew-video-cols") !== value) {
        inner.style.setProperty("--comfy1hew-video-cols", value);
    }
}

function ensureGalleryObserver(node) {
    if (!node || typeof ResizeObserver === "undefined") {
        return;
    }
    if (node._comfy1hewVideoGalleryResizeObserver) {
        return;
    }
    const root = node._comfy1hewVideoGalleryRoot;
    if (!root) {
        return;
    }
    const observer = new ResizeObserver(() => scheduleGalleryLayout(node));
    observer.observe(root);
    node._comfy1hewVideoGalleryResizeObserver = observer;
}

function ensureVideoGallery(node) {
    if (!node) {
        return null;
    }
    if (node._comfy1hewVideoGalleryRoot) {
        ensureGalleryObserver(node);
        return node._comfy1hewVideoGalleryRoot;
    }
    if (typeof node.addDOMWidget !== "function") {
        return null;
    }

    installGalleryStyles();

    const root = document.createElement("div");
    root.className = "comfy-1hew-save-video-gallery";
    root.dataset.empty = "1";
    root.tabIndex = -1;

    const inner = document.createElement("div");
    inner.className = "comfy-1hew-save-video-gallery-inner";
    inner.dataset.view = GALLERY_VIEW_GRID;
    root.appendChild(inner);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "comfy-1hew-save-video-close";
    closeBtn.textContent = "x";
    closeBtn.title = "Back to thumbnails";
    closeBtn.setAttribute("aria-label", "Back to thumbnails");
    closeBtn.hidden = true;
    closeBtn.addEventListener("click", (event) => {
        event.preventDefault();
        returnToVideoGrid(node);
    });

    const counterBtn = document.createElement("button");
    counterBtn.type = "button";
    counterBtn.className = "comfy-1hew-save-video-counter";
    counterBtn.title = "Next video";
    counterBtn.setAttribute("aria-label", "Next video");
    counterBtn.hidden = true;
    counterBtn.addEventListener("click", (event) => {
        event.preventDefault();
        navigateVideoGallery(node, 1);
    });

    root.append(closeBtn, counterBtn);

    root.addEventListener("keydown", (event) => {
        if (event.defaultPrevented) {
            return;
        }
        if (!(event.target instanceof Element) || !root.contains(event.target)) {
            return;
        }
        const target = event.target;
        if (
            target instanceof HTMLInputElement
            || target instanceof HTMLTextAreaElement
            || target instanceof HTMLSelectElement
            || target.isContentEditable
        ) {
            return;
        }
        const key = String(event.key || "").toLowerCase();
        const code = String(event.code || "");
        const isPrevFrame = key === "d" || code === "KeyD";
        const isNextFrame = key === "f" || code === "KeyF";
        if (isPrevFrame || isNextFrame) {
            if (event.ctrlKey || event.metaKey || event.altKey) {
                return;
            }
            if (node._comfy1hewVideoViewMode !== GALLERY_VIEW_SINGLE) {
                return;
            }
            event.preventDefault();
            event.stopPropagation();
            stepVideoFrame(node, isNextFrame ? 1 : -1);
            return;
        }
        if (target instanceof HTMLVideoElement) {
            return;
        }
        const count = Array.isArray(node._comfy1hewVideoCardStates)
            ? node._comfy1hewVideoCardStates.length
            : 0;
        if (count <= 1) {
            return;
        }
        if (event.key === "ArrowLeft") {
            event.preventDefault();
            event.stopPropagation();
            navigateVideoGallery(node, -1);
        } else if (event.key === "ArrowRight") {
            event.preventDefault();
            event.stopPropagation();
            navigateVideoGallery(node, 1);
        } else if (
            event.key === "Escape"
            && node._comfy1hewVideoViewMode === GALLERY_VIEW_SINGLE
        ) {
            event.preventDefault();
            event.stopPropagation();
            returnToVideoGrid(node);
        }
    });

    const widget = node.addDOMWidget(
        GALLERY_WIDGET_NAME,
        GALLERY_WIDGET_TYPE,
        root,
        { serialize: false, hideOnZoom: false, margin: GALLERY_MARGIN },
    );
    if (!widget) {
        return null;
    }

    widget.serialize = false;
    widget.options = widget.options || {};
    widget.options.serialize = false;
    // Using computeLayoutSize (and no computeSize) makes the gallery a
    // growable row: it fills the node's remaining height and follows node
    // resize dragging, matching Save Image's preview widget.
    widget.computeLayoutSize = () => ({
        minHeight: Array.isArray(node._comfy1hewVideoCardStates)
            && node._comfy1hewVideoCardStates.length > 0
            ? GALLERY_MIN_HEIGHT
            : 0,
        minWidth: 0,
    });
    widget.hidden = true;
    widget.width = Number(node.size?.[0]) || 0;

    node._comfy1hewVideoGalleryRoot = root;
    node._comfy1hewVideoGalleryInner = inner;
    node._comfy1hewVideoGalleryClose = closeBtn;
    node._comfy1hewVideoGalleryCounter = counterBtn;
    node._comfy1hewVideoGalleryWidget = widget;
    node._comfy1hewVideoGalleryKey = "";
    node._comfy1hewVideoEntries = [];
    node._comfy1hewVideoPaths = [];
    node._comfy1hewVideoCardStates = [];
    node._comfy1hewVideoViewMode = GALLERY_VIEW_GRID;
    node._comfy1hewVideoActiveIndex = -1;
    node._comfy1hewVideoGridAspect = 0;
    ensureGalleryObserver(node);
    syncGalleryWidth(node);
    return root;
}

function disposeVideoElement(videoEl) {
    if (!videoEl) {
        return;
    }
    try {
        videoEl.pause();
    } catch {}
    videoEl.removeAttribute("src");
    try {
        videoEl.load();
    } catch {}
}

function clearVideoGallery(node) {
    const inner = node?._comfy1hewVideoGalleryInner;
    if (inner) {
        for (const videoEl of Array.from(inner.querySelectorAll("video"))) {
            disposeVideoElement(videoEl);
        }
        inner.replaceChildren();
    }
    node._comfy1hewVideoEntries = [];
    node._comfy1hewVideoPaths = [];
    node._comfy1hewVideoCardStates = [];
    node._comfy1hewVideoViewMode = GALLERY_VIEW_GRID;
    node._comfy1hewVideoActiveIndex = -1;
}

function disposeVideoGallery(node) {
    if (!node) {
        return;
    }
    const observer = node._comfy1hewVideoGalleryResizeObserver;
    if (observer) {
        try {
            observer.disconnect();
        } catch {}
        node._comfy1hewVideoGalleryResizeObserver = null;
    }
    clearVideoGallery(node);
    node._comfy1hewVideoGalleryKey = "";
    if (node._comfy1hewVideoGalleryWidget) {
        node._comfy1hewVideoGalleryWidget.hidden = true;
    }
    if (node._comfy1hewVideoGalleryClose) {
        node._comfy1hewVideoGalleryClose.hidden = true;
    }
    if (node._comfy1hewVideoGalleryCounter) {
        node._comfy1hewVideoGalleryCounter.hidden = true;
    }
}

function videoDimsText(videoEl) {
    if (videoEl?.videoWidth && videoEl?.videoHeight) {
        return `${videoEl.videoWidth} × ${videoEl.videoHeight}`;
    }
    return "";
}

function updateCardLabels(state, dimsText = "") {
    const fraction = `${state.index + 1}/${state.count}`;
    if (state.badge) {
        state.badge.textContent = fraction;
    }
    if (state.label) {
        state.label.textContent = state.failed
            ? (state.entryDimsText || "加载失败")
            : (dimsText || state.entryDimsText || "");
    }
}

function createGalleryCard(node, entry, index, count) {
    const card = document.createElement("div");
    card.className = "comfy-1hew-save-video-card";
    card.dataset.comfy1hewVideoIndex = String(index);
    card.title = entry?.filename ? String(entry.filename) : "";
    if (entry?.has_alpha || entry?.alpha) {
        card.classList.add("has-alpha");
        card.dataset.comfy1hewHasAlpha = "1";
    }

    const stage = document.createElement("div");
    stage.className = "comfy-1hew-save-video-stage";

    const videoEl = document.createElement("video");
    videoEl.className = "comfy-1hew-save-video";
    videoEl.controls = false;
    videoEl.loop = true;
    videoEl.muted = true;
    videoEl.preload = "metadata";
    videoEl.playsInline = true;
    videoEl.dataset.comfy1hewUserPaused = "1";
    if (typeof entry.path === "string" && entry.path.length > 0) {
        videoEl.dataset.comfy1hewOriginalVideoPath = entry.path;
    }
    const posterUrl = buildPosterUrl(entry);
    if (posterUrl) {
        videoEl.poster = posterUrl;
        card.classList.add("has-poster");
    }
    const entryWidth = Number(entry?.metadata?.width || entry?.width || 0);
    const entryHeight = Number(entry?.metadata?.height || entry?.height || 0);
    if (entryWidth > 0 && entryHeight > 0) {
        videoEl.style.aspectRatio = `${entryWidth} / ${entryHeight}`;
    }

    const media = document.createElement("div");
    media.className = "comfy-1hew-save-video-media";
    const info = document.createElement("div");
    info.className = "comfy-1hew-save-video-info";

    const badge = document.createElement("div");
    badge.className = "comfy-1hew-save-video-index";

    const playOverlay = document.createElement("div");
    playOverlay.className = "comfy-1hew-save-video-play";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "comfy-1hew-save-video-grid-open";
    openBtn.setAttribute("aria-label", `Open video ${index + 1} of ${count}`);
    openBtn.addEventListener("click", (event) => {
        event.preventDefault();
        openSingleVideo(node, index);
    });

    const errorEl = document.createElement("div");
    errorEl.className = "comfy-1hew-save-video-error";

    const label = document.createElement("div");
    label.className = "comfy-1hew-video-dimension";
    const timeEl = document.createElement("div");
    timeEl.className = "comfy-1hew-video-time";
    timeEl.setAttribute("aria-label", "Current time / duration and frame");
    info.append(label, timeEl);
    media.append(videoEl, info);

    const state = {
        card,
        videoEl,
        badge,
        label,
        timeEl,
        errorEl,
        index,
        count,
        entry,
        node,
        entryDimsText: entryDimsText(entry),
        timingInfo: normalizeTimingInfo(entry),
        timingLoaded: false,
        timingPromise: null,
        failed: false,
    };
    updateCardLabels(state);
    updateCardTime(state);

    if (
        !(Number(node._comfy1hewVideoGridAspect) > 0)
        && entryWidth > 0
        && entryHeight > 0
    ) {
        node._comfy1hewVideoGridAspect = entryWidth / entryHeight;
    }

    const isSingleActive = () => (
        node._comfy1hewVideoViewMode === GALLERY_VIEW_SINGLE
        && node._comfy1hewVideoActiveIndex === index
    );
    const focusGallery = () => {
        const root = node._comfy1hewVideoGalleryRoot;
        if (root && typeof root.focus === "function") {
            try {
                root.focus({ preventScroll: true });
            } catch {
                try {
                    root.focus();
                } catch {}
            }
        }
    };
    stage.addEventListener("pointerdown", () => {
        if (isSingleActive()) {
            focusGallery();
        }
    });
    let frameCallbackId = null;
    const scheduleFrameUpdate = () => {
        if (
            frameCallbackId != null
            || typeof videoEl.requestVideoFrameCallback !== "function"
        ) {
            return;
        }
        frameCallbackId = videoEl.requestVideoFrameCallback(() => {
            frameCallbackId = null;
            updateCardTime(state);
            if (!videoEl.paused && !videoEl.ended && videoEl.isConnected) {
                scheduleFrameUpdate();
            }
        });
    };
    const safePlay = () => {
        if (!isSingleActive()) {
            return;
        }
        if (videoEl.dataset.comfy1hewUserPaused === "1") {
            return;
        }
        const p = videoEl.play();
        if (p && typeof p.catch === "function") {
            p.catch(() => {});
        }
    };
    videoEl.addEventListener("play", () => {
        if (!isSingleActive()) {
            try {
                videoEl.pause();
            } catch {}
            videoEl.dataset.comfy1hewUserPaused = "1";
            return;
        }
        videoEl.dataset.comfy1hewUserPaused = "0";
        scheduleFrameUpdate();
    });
    videoEl.addEventListener("pause", () => {
        if (node._comfy1hewVideoGalleryRoot?.dataset.comfy1hewForceHidden === "1") {
            return;
        }
        videoEl.dataset.comfy1hewUserPaused = "1";
        updateCardTime(state);
    });
    videoEl.addEventListener("loadeddata", () => {
        if (videoEl.videoWidth > 0) {
            safePlay();
        }
    });
    videoEl.addEventListener("canplay", () => {
        if (videoEl.videoWidth > 0) {
            safePlay();
        }
    });
    videoEl.addEventListener("click", (event) => {
        if (!isSingleActive()) {
            return;
        }
        event.preventDefault();
        event.stopPropagation();
        focusGallery();
        if (videoEl.paused) {
            videoEl.dataset.comfy1hewUserPaused = "0";
            if (videoEl.dataset.comfy1hewForceMute !== "1") {
                videoEl.muted = false;
                videoEl.volume = 1.0;
            }
            safePlay();
        } else {
            videoEl.dataset.comfy1hewUserPaused = "1";
            try {
                videoEl.pause();
            } catch {}
            updateCardTime(state);
        }
    });
    videoEl.addEventListener("pointerenter", () => {
        if (!isSingleActive()) {
            return;
        }
        if (videoEl.dataset.comfy1hewUserPaused === "1") {
            return;
        }
        if (videoEl.dataset.comfy1hewForceMute === "1") {
            videoEl.muted = true;
        } else {
            videoEl.muted = false;
            videoEl.volume = 1.0;
        }
        safePlay();
    });
    videoEl.addEventListener("pointerleave", () => {
        if (videoEl.dataset.comfy1hewForceMute === "1") {
            return;
        }
        videoEl.muted = true;
    });
    videoEl.addEventListener("loadedmetadata", () => {
        state.failed = false;
        card.classList.remove("is-error");
        errorEl.textContent = "";
        const dims = videoDimsText(videoEl);
        if (dims && !state.entryDimsText) {
            state.entryDimsText = dims;
        }
        updateCardLabels(state, state.entryDimsText || dims);
        if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
            videoEl.style.aspectRatio = `${videoEl.videoWidth} / ${videoEl.videoHeight}`;
        }
        if (
            !(Number(node._comfy1hewVideoGridAspect) > 0)
            && videoEl.videoWidth > 0
            && videoEl.videoHeight > 0
        ) {
            node._comfy1hewVideoGridAspect = videoEl.videoWidth / videoEl.videoHeight;
        }
        const info = finalizeTimingInfo(state);
        if (!(info.fps > 0) && !state.timingPromise) {
            state.timingLoaded = false;
            ensureVideoTimingInfo(state);
        }
        updateCardTime(state);
        scheduleGalleryLayout(node);
    });
    videoEl.addEventListener("timeupdate", () => {
        updateCardTime(state);
    });
    videoEl.addEventListener("seeked", () => {
        updateCardTime(state);
        scheduleFrameUpdate();
    });
    videoEl.addEventListener("error", () => {
        const fallbackUrl = videoEl.dataset.comfy1hewFallbackSrc || "";
        if (
            fallbackUrl
            && fallbackUrl !== videoEl.dataset.comfy1hewPrimarySrc
            && videoEl.dataset.comfy1hewFallbackTried !== "1"
        ) {
            videoEl.dataset.comfy1hewFallbackTried = "1";
            videoEl.src = fallbackUrl;
            try {
                videoEl.load();
            } catch {}
            return;
        }
        state.failed = true;
        card.classList.add("is-error");
        errorEl.textContent = "加载失败";
        updateCardLabels(state);
        updateCardTime(state);
        scheduleGalleryLayout(node);
    });

    const { url, fallback } = buildPreviewUrl(entry);
    videoEl.dataset.comfy1hewPrimarySrc = url;
    videoEl.dataset.comfy1hewFallbackSrc = fallback || "";
    videoEl.src = url;

    stage.appendChild(media);
    stage.appendChild(badge);
    stage.appendChild(playOverlay);
    stage.appendChild(openBtn);
    stage.appendChild(errorEl);
    card.appendChild(stage);
    return state;
}

function setGalleryView(node, mode, index, { resetInactive = false } = {}) {
    const states = node?._comfy1hewVideoCardStates;
    const root = node?._comfy1hewVideoGalleryRoot;
    const inner = node?._comfy1hewVideoGalleryInner;
    if (!Array.isArray(states) || !root || !inner) {
        return;
    }
    const count = states.length;
    const closeBtn = node._comfy1hewVideoGalleryClose;
    const counterBtn = node._comfy1hewVideoGalleryCounter;
    if (count === 0) {
        node._comfy1hewVideoViewMode = GALLERY_VIEW_GRID;
        node._comfy1hewVideoActiveIndex = -1;
        root.dataset.empty = "1";
        inner.dataset.view = GALLERY_VIEW_GRID;
        if (closeBtn) {
            closeBtn.hidden = true;
        }
        if (counterBtn) {
            counterBtn.hidden = true;
        }
        return;
    }

    let nextMode = mode === GALLERY_VIEW_SINGLE
        ? GALLERY_VIEW_SINGLE
        : GALLERY_VIEW_GRID;
    if (count <= 1) {
        nextMode = GALLERY_VIEW_SINGLE;
    }
    let nextIndex = Number.isInteger(index) ? index : 0;
    nextIndex = ((nextIndex % count) + count) % count;

    node._comfy1hewVideoViewMode = nextMode;
    node._comfy1hewVideoActiveIndex = nextIndex;
    root.dataset.empty = "0";
    inner.dataset.view = nextMode;
    const showSingleControls = nextMode === GALLERY_VIEW_SINGLE && count > 1;
    if (closeBtn) {
        closeBtn.hidden = !showSingleControls;
    }
    if (counterBtn) {
        counterBtn.hidden = !showSingleControls;
        counterBtn.textContent = `${nextIndex + 1}/${count}`;
    }

    let activeVideo = null;
    let activeState = null;
    for (const state of states) {
        const isActive = nextMode === GALLERY_VIEW_SINGLE
            && state.index === nextIndex;
        state.card.classList.toggle("is-active", isActive);
        const videoEl = state.videoEl;
        videoEl.controls = false;
        if (isActive) {
            videoEl.loop = true;
            videoEl.muted = true;
            videoEl.dataset.comfy1hewUserPaused = "0";
            activeVideo = videoEl;
            activeState = state;
        } else {
            videoEl.dataset.comfy1hewUserPaused = "1";
            if (!videoEl.paused) {
                try {
                    videoEl.pause();
                } catch {}
            }
            if (!videoEl.muted) {
                videoEl.muted = true;
            }
            if (resetInactive && videoEl.readyState >= 1) {
                try {
                    videoEl.currentTime = 0;
                } catch {}
            }
        }
    }

    if (activeState) {
        ensureVideoTimingInfo(activeState);
        updateCardTime(activeState);
    }

    if (activeVideo) {
        const playPromise = activeVideo.play();
        if (playPromise && typeof playPromise.catch === "function") {
            playPromise.catch(() => {});
        }
    }

    updateGalleryLayout(node);
    scheduleGalleryLayout(node);
    node.graph?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
}

function focusGalleryIfIdle(node) {
    const root = node?._comfy1hewVideoGalleryRoot;
    if (!root || typeof root.focus !== "function") {
        return;
    }
    const active = document.activeElement;
    if (active && active !== document.body && !root.contains(active)) {
        const tag = String(active.tagName || "").toUpperCase();
        const isCanvas = tag === "CANVAS"
            || active.id === "graph-canvas"
            || active.classList?.contains("litegraph");
        if (!isCanvas) {
            return;
        }
    }
    try {
        root.focus({ preventScroll: true });
    } catch {
        try {
            root.focus();
        } catch {}
    }
}

function openSingleVideo(node, index) {
    const count = node?._comfy1hewVideoCardStates?.length || 0;
    if (count === 0) {
        return;
    }
    setGalleryView(node, GALLERY_VIEW_SINGLE, index);
    const root = node?._comfy1hewVideoGalleryRoot;
    if (root && typeof root.focus === "function") {
        try {
            root.focus({ preventScroll: true });
        } catch {
            try {
                root.focus();
            } catch {}
        }
    }
}

function navigateVideoGallery(node, delta) {
    const count = node?._comfy1hewVideoCardStates?.length || 0;
    if (count <= 1) {
        return;
    }
    const current = Number.isInteger(node._comfy1hewVideoActiveIndex)
        ? node._comfy1hewVideoActiveIndex
        : 0;
    setGalleryView(node, GALLERY_VIEW_SINGLE, current + delta);
}

function returnToVideoGrid(node) {
    const count = node?._comfy1hewVideoCardStates?.length || 0;
    if (count <= 1) {
        return;
    }
    setGalleryView(node, GALLERY_VIEW_GRID, 0, { resetInactive: true });
}

function setVideoGalleryEntries(node, entries, { force = false } = {}) {
    const root = ensureVideoGallery(node);
    if (!root) {
        return;
    }
    const inner = node._comfy1hewVideoGalleryInner;
    const widget = node._comfy1hewVideoGalleryWidget;
    const list = Array.isArray(entries) ? entries : [];
    const key = list
        .map((entry) => `${entry.path || ""}|${entry.filename}|${entry.subfolder || ""}|${entry.type || ""}`)
        .join("\n");
    if (!force && node._comfy1hewVideoGalleryKey === key) {
        return;
    }
    node._comfy1hewVideoGalleryKey = key;

    clearVideoGallery(node);

    const count = list.length;
    node._comfy1hewVideoEntries = list.slice();
    node._comfy1hewVideoPaths = list
        .map((entry) => (typeof entry.path === "string" ? entry.path : ""))
        .filter(Boolean);
    node._comfy1hewVideoGridAspect = 0;

    if (widget) {
        widget.hidden = count === 0;
    }

    if (count === 0) {
        root.dataset.empty = "1";
        inner.dataset.view = GALLERY_VIEW_GRID;
        if (node._comfy1hewVideoGalleryClose) {
            node._comfy1hewVideoGalleryClose.hidden = true;
        }
        if (node._comfy1hewVideoGalleryCounter) {
            node._comfy1hewVideoGalleryCounter.hidden = true;
        }
        syncGalleryWidth(node);
        node.graph?.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        return;
    }

    root.dataset.empty = "0";
    const states = [];
    for (let index = 0; index < count; index += 1) {
        const state = createGalleryCard(node, list[index], index, count);
        states.push(state);
        inner.appendChild(state.card);
    }
    node._comfy1hewVideoCardStates = states;

    setGalleryView(
        node,
        count <= 1 ? GALLERY_VIEW_SINGLE : GALLERY_VIEW_GRID,
        0,
        { resetInactive: true },
    );
    if (count === 1 && node._comfy1hewVideoViewMode === GALLERY_VIEW_SINGLE) {
        focusGalleryIfIdle(node);
    }
    applyPreviewHiddenState(node);
    syncGalleryWidth(node);
    resizeNodeForGallery(node, true);
    node.graph?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    scheduleGalleryLayout(node);
}

function applyBuiltInVideoStyle(node) {
    if (node.widgets) {
        for (const w of node.widgets) {
            if (w.element) {
                let videoEls = [];
                if (w.element.tagName === "VIDEO") {
                    videoEls = [w.element];
                } else {
                    videoEls = Array.from(
                        w.element.querySelectorAll("video")
                    );
                }

                for (const videoEl of videoEls) {
                    if (node?._comfy1hewOriginalVideoPath) {
                        videoEl.dataset.comfy1hewOriginalVideoPath =
                            node._comfy1hewOriginalVideoPath;
                    } else {
                        delete videoEl.dataset.comfy1hewOriginalVideoPath;
                    }
                    attachDimensionDisplay(videoEl);
                    applyLoopedHoverAudioPreview(videoEl);
                }

                observeForVideos(w.element);
            }
        }
    }

    applyPreviewHiddenState(node);
}

app.registerExtension({
    name: "ComfyUI-1hewNodes.SaveVideo",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (
            nodeData.name !== SAVE_VIDEO_NODE
            && nodeData.name !== SAVE_VIDEO_BY_IMAGE_NODE
        ) {
            return;
        }
        const usesGallery = nodeData.name === SAVE_VIDEO_NODE;

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function(message) {
            if (onExecuted) {
                onExecuted.apply(this, arguments);
            }

            if (usesGallery) {
                const entries = extractVideoEntries(message)
                    ?? legacyPreviewEntries(message);
                if (entries !== null) {
                    setVideoGalleryEntries(this, entries, { force: true });
                    const firstPath = entries.find(
                        (entry) => typeof entry.path === "string" && entry.path,
                    )?.path;
                    this._comfy1hewOriginalVideoPath =
                        firstPath
                        || (entries.length > 0 ? "" : extractOriginalPath(message));
                }
                return;
            }

            const originalPath = extractOriginalPath(message);
            if (originalPath) {
                this._comfy1hewOriginalVideoPath = originalPath;
            }

            // 尝试寻找视频元素并添加尺寸显示
            const checkForVideo = () => applyBuiltInVideoStyle(this);

            // 多次尝试以确保 DOM 已创建
            setTimeout(checkForVideo, 100);
            setTimeout(checkForVideo, 500);
            setTimeout(checkForVideo, 1000);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function() {
            if (onConfigure) {
                onConfigure.apply(this, arguments);
            }
            if (usesGallery) {
                ensureVideoGallery(this);
                if (!this._comfy1hewVideoRemovedHook) {
                    this._comfy1hewVideoRemovedHook = true;
                    chainOnRemoved(this, () => disposeVideoGallery(this));
                }
                syncGalleryWidth(this);
                applyPreviewHiddenState(this);
                scheduleGalleryLayout(this);
                return;
            }
            setTimeout(() => applyBuiltInVideoStyle(this), 100);
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            if (onNodeCreated) {
                onNodeCreated.apply(this, arguments);
            }
            if (usesGallery) {
                ensureVideoGallery(this);
                if (!this._comfy1hewVideoRemovedHook) {
                    this._comfy1hewVideoRemovedHook = true;
                    chainOnRemoved(this, () => disposeVideoGallery(this));
                }
                syncGalleryWidth(this);
                return;
            }
            setTimeout(() => applyBuiltInVideoStyle(this), 100);
        };

        const onResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function() {
            const result = onResize?.apply(this, arguments);
            if (usesGallery) {
                syncGalleryWidth(this);
                scheduleGalleryLayout(this);
            }
            return result;
        };

        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function(ctx) {
            if (onDrawForeground) {
                onDrawForeground.apply(this, arguments);
            }
            if (this.flags.collapsed) return;
            if (usesGallery) {
                ensureVideoGallery(this);
                syncGalleryWidth(this);
                return;
            }

            if (this.widgets) {
                let needsApply = false;
                for (const w of this.widgets) {
                    if (w.element && w.element.dataset.comfy1hewVideoObserver !== "1") {
                        needsApply = true;
                        break;
                    }
                }
                if (needsApply) {
                    applyBuiltInVideoStyle(this);
                }
            }
        };

        const getExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function(_, options) {
            if (getExtraMenuOptions) {
                getExtraMenuOptions.apply(this, arguments);
            }
            addPreviewMenuOptions(options, { app, currentNode: this });

            // Helper to find videos
            const getVideoEls = (node) => {
                let videoEls = [];
                if (node.widgets) {
                    for (const w of node.widgets) {
                        if (w.element) {
                            if (w.element.tagName === "VIDEO") {
                                videoEls.push(w.element);
                            } else {
                                videoEls.push(...Array.from(w.element.querySelectorAll("video")));
                            }
                        }
                    }
                }
                return videoEls;
            };

            const videoEls = getVideoEls(this);

            // Add "Save Video" option
            if (videoEls.length > 0 && videoEls.some(v => v.src)) {
                options.push({
                    content: "Save Video",
                    callback: () => {
                        const canvas = app.canvas;
                        const selected = canvas.selected_nodes || {};
                        const selection = Object.values(selected);
                        const targets = selection.length > 0 && selection.includes(this) ? selection : [this];

                        for (const node of targets) {
                            const paths = Array.isArray(node?._comfy1hewVideoPaths)
                                ? node._comfy1hewVideoPaths.filter(Boolean)
                                : [];
                            const originalPath = node?._comfy1hewOriginalVideoPath;
                            const nodeVideos = getVideoEls(node);
                            if (paths.length > 1) {
                                for (const path of paths) {
                                    const url = `/1hew/download_video_by_path?path=${encodeURIComponent(path)}&t=${Date.now()}`;
                                    const a = document.createElement("a");
                                    a.href = url;
                                    a.download = basename(path) || `video_${node.id}_${Date.now()}.mp4`;
                                    document.body.appendChild(a);
                                    a.click();
                                    document.body.removeChild(a);
                                }
                                continue;
                            }
                            const url = originalPath
                                ? `/1hew/download_video_by_path?path=${encodeURIComponent(originalPath)}&t=${Date.now()}`
                                : null;
                            const suggested = originalPath
                                ? basename(originalPath)
                                : `video_${node.id}_${Date.now()}.mp4`;
                            const fallbackSrc = nodeVideos.find((v) => v && v.src)?.src;
                            const a = document.createElement("a");
                            a.href = url || fallbackSrc || "";
                            a.download = suggested;
                            document.body.appendChild(a);
                            a.click();
                            document.body.removeChild(a);
                        }
                    }
                });
            }

            // Add "Copy Frame" option
            const firstVideo = videoEls.find(v => v.videoWidth && v.videoHeight);
            if (firstVideo) {
                options.push({
                    content: "Copy Frame",
                    callback: async () => {
                        try {
                            const states = Array.isArray(this?._comfy1hewVideoCardStates)
                                ? this._comfy1hewVideoCardStates
                                : [];
                            const activeState = states[this?._comfy1hewVideoActiveIndex];
                            const frameVideo = (
                                activeState?.videoEl?.videoWidth
                                && activeState?.videoEl?.videoHeight
                            )
                                ? activeState.videoEl
                                : (getVideoEls(this).find(v => v.videoWidth && v.videoHeight) || firstVideo);
                            const originalPath =
                                frameVideo.dataset.comfy1hewOriginalVideoPath
                                || this?._comfy1hewOriginalVideoPath;
                            if (originalPath) {
                                const urlParams = new URLSearchParams({
                                    path: originalPath,
                                    t: String(frameVideo.currentTime || 0),
                                    r: String(Date.now()),
                                });
                                const res = await api.fetchApi(
                                    `/1hew/video_frame_by_path?${urlParams.toString()}`,
                                    { cache: "no-store" },
                                );
                                if (res && res.status === 200) {
                                    const blob = await res.blob();
                                    const item = new ClipboardItem({
                                        "image/png": blob,
                                    });
                                    await navigator.clipboard.write([item]);
                                    return;
                                }
                            }

                            const canvas = document.createElement("canvas");
                            canvas.width = frameVideo.videoWidth;
                            canvas.height = frameVideo.videoHeight;
                            const ctx = canvas.getContext("2d");
                            ctx.drawImage(frameVideo, 0, 0);

                            canvas.toBlob(async (blob) => {
                                if (!blob) {
                                    return;
                                }
                                try {
                                    const item = new ClipboardItem({
                                        "image/png": blob,
                                    });
                                    await navigator.clipboard.write([item]);
                                } catch (err) {
                                    console.error(
                                        "Failed to copy frame to clipboard:",
                                        err,
                                    );
                                }
                            }, "image/png");
                        } catch (err) {
                            console.error("Error preparing frame copy:", err);
                        }
                    }
                });
            }
        };
    }
});

function applyLoopedHoverAudioPreview(videoEl) {
    if (!videoEl || videoEl.dataset.comfy1hewPreviewApplied === "1") {
        return;
    }
    videoEl.dataset.comfy1hewPreviewApplied = "1";

    installResumeHooks();
    managedVideos.add(videoEl);

    videoEl.autoplay = true;
    videoEl.loop = true;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.controls = false;
    videoEl.preload = "auto";

    const safePlay = () => {
        if (videoEl.dataset.comfy1hewUserPaused === "1") {
            return;
        }
        const p = videoEl.play();
        if (p && typeof p.catch === "function") {
            p.catch(() => {});
        }
    };

    safePlay();
    videoEl.addEventListener("loadeddata", safePlay);
    videoEl.addEventListener("canplay", safePlay);
    videoEl.addEventListener("playing", () => managedVideos.add(videoEl));

    videoEl.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (videoEl.paused) {
            videoEl.dataset.comfy1hewUserPaused = "0";
            if (videoEl.dataset.comfy1hewForceMute !== "1") {
                videoEl.muted = false;
                videoEl.volume = 1.0;
            }
            safePlay();
        } else {
            videoEl.dataset.comfy1hewUserPaused = "1";
            videoEl.pause();
        }
    });

    videoEl.addEventListener("pointerenter", () => {
        if (videoEl.dataset.comfy1hewUserPaused === "1") {
            return;
        }
        if (videoEl.dataset.comfy1hewForceMute === "1") {
            videoEl.muted = true;
        } else {
            videoEl.muted = false;
            videoEl.volume = 1.0;
        }
        safePlay();
    });

    videoEl.addEventListener("pointerleave", () => {
        videoEl.muted = true;
    });
}

function installResumeHooks() {
    if (resumeHooksInstalled) {
        return;
    }
    resumeHooksInstalled = true;

    const resumeAll = () => {
        for (const videoEl of managedVideos) {
            if (!videoEl) {
                continue;
            }
            if (videoEl.dataset.comfy1hewUserPaused === "1") {
                continue;
            }
            const p = videoEl.play();
            if (p && typeof p.catch === "function") {
                p.catch(() => {});
            }
        }
    };

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            return;
        }
        resumeAll();
    });
    window.addEventListener("focus", resumeAll);
    window.addEventListener("pageshow", resumeAll);
}

function observeForVideos(rootEl) {
    if (!rootEl || rootEl.dataset.comfy1hewVideoObserver === "1") {
        return;
    }
    rootEl.dataset.comfy1hewVideoObserver = "1";

    const observer = new MutationObserver((mutations) => {
        for (const m of mutations) {
            for (const node of m.addedNodes) {
                if (!(node instanceof Element)) {
                    continue;
                }
                const videos = [];
                if (node.tagName === "VIDEO") {
                    videos.push(node);
                } else {
                    videos.push(...node.querySelectorAll("video"));
                }
                for (const videoEl of videos) {
                    attachDimensionDisplay(videoEl);
                    applyLoopedHoverAudioPreview(videoEl);
                }
            }
        }
    });

    observer.observe(rootEl, { childList: true, subtree: true });
}

function attachDimensionDisplay(videoEl) {
    // 1. 获取或创建容器
    // ComfyUI 的视频通常直接放在 widget.element 中，或者包裹在一个 div 中
    // 我们需要确保视频被包裹在一个 Flex 容器中

    let container = videoEl.parentElement;
    if (!container) return;

    const applyStyles = (wrapperEl, videoElement, displayEl) => {
        Object.assign(wrapperEl.style, {
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            alignItems: "center",
            width: "100%",
            height: "100%",
            minHeight: "0",
            overflow: "hidden",
        });

        Object.assign(videoElement.style, {
            flex: "0 0 auto",
            width: "100%",
            height: "auto",
            maxHeight: "calc(100% - 20px)",
            objectFit: "contain",
            minHeight: "0",
            display: "block",
        });

        if (displayEl) {
            Object.assign(displayEl.style, {
                width: "100%",
                height: "20px",
                lineHeight: "20px",
                textAlign: "center",
                fontSize: "12px",
                color: "#aaa",
                fontFamily: "sans-serif",
                flex: "0 0 20px",
                background: "transparent",
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
            });
        }
    };

    // 如果已经处理过，只需要更新尺寸
    if (container.classList.contains("comfy-1hew-video-container")) {
        const display = container.querySelector(".comfy-1hew-video-dimension");
        applyStyles(container, videoEl, display);
        if (display) {
            updateDimensionText(videoEl, display);
        }
        return;
    }

    // 2. 重构 DOM 结构
    // 创建一个新的 wrapper 来包裹 video，防止破坏原有的 parent 布局
    const wrapper = document.createElement("div");
    wrapper.className = "comfy-1hew-video-container";
    applyStyles(wrapper, videoEl, null);

    // 将 video 移动到 wrapper 中
    // 注意：需要先插入 wrapper，再移动 video
    container.insertBefore(wrapper, videoEl);
    wrapper.appendChild(videoEl);

    // 3. 调整 Video 样式
    // 4. 创建底部信息条
    const display = document.createElement("div");
    display.className = "comfy-1hew-video-dimension";
    applyStyles(wrapper, videoEl, display);

    wrapper.appendChild(display);

    // 5. 绑定事件更新尺寸
    const updateDim = () => updateDimensionText(videoEl, display);

    videoEl.addEventListener("loadedmetadata", updateDim);
    videoEl.addEventListener("resize", updateDim); // 监听 resize

    // 初始触发
    if (videoEl.readyState >= 1) {
        updateDim();
    }
}

function updateDimensionText(videoEl, displayEl) {
    if (videoEl.videoWidth && videoEl.videoHeight) {
        displayEl.textContent = `${videoEl.videoWidth} x ${videoEl.videoHeight}`;
        displayEl.style.display = "block";
    } else {
        displayEl.textContent = "";
        // displayEl.style.display = "none"; // 保持占位，避免抖动
    }
}
