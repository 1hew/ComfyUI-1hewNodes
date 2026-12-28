// Shared video info-line helpers for Save Video / Save Video by Image (gallery
// single view) and Load Video (single-video preview). Both render the same line
// directly below the video picture:
//
//   MM:SS:FF current / total · N fps · width × height
//
// with the same fonts, colors and container-query shrinking, so the timing,
// frame rate and dimension readout is identical across these nodes.

const TIMING_STYLE_ID = "comfy-1hew-video-timing-style";
let timingStylesInstalled = false;

export function installVideoTimingStyles() {
    if (timingStylesInstalled || document.getElementById(TIMING_STYLE_ID)) {
        timingStylesInstalled = true;
        return;
    }
    timingStylesInstalled = true;
    const style = document.createElement("style");
    style.id = TIMING_STYLE_ID;
    style.textContent = `
.comfy-1hew-video-info {
    display: flex;
    flex: 0 0 24px;
    flex-direction: row;
    align-items: center;
    justify-content: center;
    gap: 5px;
    width: 100%;
    height: 24px;
    min-width: 0;
    padding: 4px 2px 0;
    overflow: hidden;
    box-sizing: border-box;
    background: transparent;
    container-type: inline-size;
}
.comfy-1hew-video-info *,
.comfy-1hew-video-info *::before {
    box-sizing: border-box;
}
.comfy-1hew-video-info .comfy-1hew-video-dimension {
    flex: 0 0 auto;
    width: auto;
    min-width: 0;
    height: 18px;
    padding: 0;
    overflow: hidden;
    background: transparent;
    color: #aaa;
    font: 11px/18px sans-serif;
    font-size: clamp(8.5px, 4.7cqw, 11px);
    text-align: left;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.comfy-1hew-video-info .comfy-1hew-video-dimension::before {
    content: "·";
    margin-right: 5px;
    color: #777;
}
.comfy-1hew-video-info.no-time .comfy-1hew-video-dimension::before {
    content: none;
}
.comfy-1hew-video-info .comfy-1hew-video-dimension:empty {
    display: none;
}
.comfy-1hew-video-info .comfy-1hew-video-time {
    flex: 0 1 auto;
    width: auto;
    min-width: 0;
    height: 18px;
    padding: 0;
    overflow: hidden;
    background: transparent;
    color: #999;
    font: 10px/18px sans-serif;
    font-size: clamp(8.5px, 4.7cqw, 11px);
    font-variant-numeric: tabular-nums;
    text-align: center;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.comfy-1hew-video-info .comfy-1hew-video-time:empty {
    display: none;
}
`;
    document.head.appendChild(style);
}

export function createVideoInfoRow() {
    installVideoTimingStyles();
    const infoEl = document.createElement("div");
    infoEl.className = "comfy-1hew-video-info";
    const dimsEl = document.createElement("div");
    dimsEl.className = "comfy-1hew-video-dimension";
    const timeEl = document.createElement("div");
    timeEl.className = "comfy-1hew-video-time";
    timeEl.setAttribute(
        "aria-label",
        "Current time / duration in minutes:seconds:frames and fps",
    );
    infoEl.append(timeEl, dimsEl);
    return { infoEl, dimsEl, timeEl };
}

export function normalizeTimingInfo(source) {
    const meta = source?.metadata || {};
    const width = Number(meta.width || source?.width || 0);
    const height = Number(meta.height || source?.height || 0);
    const fps = Number(meta.fps || source?.fps || 0);
    let frameCount = Number(meta.frame_count || source?.frame_count || 0);
    let duration = Number(meta.duration || source?.duration || 0);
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

export function finalizeTimingInfo(state) {
    const info = state.timingInfo
        || (state.timingInfo = normalizeTimingInfo(state.entry || {}));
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

export function formatTimecode(seconds) {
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

export function formatFrameTimecode(frameNumber, fps) {
    const fpsInt = Math.max(1, Math.round(Number(fps) || 0));
    const total = Math.max(0, Math.round(Number(frameNumber) || 0));
    const frames = total % fpsInt;
    const totalSeconds = Math.floor(total / fpsInt);
    const seconds = totalSeconds % 60;
    const minutes = Math.floor(totalSeconds / 60);
    return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}:${String(frames).padStart(2, "0")}`;
}

export function formatFps(fps) {
    const value = Number(fps);
    if (!Number.isFinite(value) || value <= 0) {
        return "";
    }
    const nearest = Math.round(value);
    const rounded = Math.abs(value - nearest) < 0.005
        ? nearest
        : Math.round(value * 1000) / 1000;
    return `${rounded} fps`;
}

export function getCurrentFrameIndex(videoEl, fps, frameCount) {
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

export function applyTimingInfo(state, data) {
    if (!state || !data) {
        return state?.timingInfo || null;
    }
    const info = state.timingInfo
        || (state.timingInfo = normalizeTimingInfo(state.entry || {}));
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
    return info;
}

// Update the `current / duration · fps` readout for `state` = { timeEl, videoEl, timingInfo }.
export function updateTimeDisplay(
    state,
    forcedFrameIndex = null,
    { frameStepHint = true } = {},
) {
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
        timeEl.removeAttribute("title");
        timeEl.parentElement?.classList.add("no-time");
        return;
    }
    let text;
    if (fps > 0) {
        const currentFrame = frameCount > 0
            ? frameIndex
            : Math.max(0, Math.floor(currentTime * fps + 1e-3));
        const durationFrame = frameCount > 0
            ? frameCount
            : Math.max(0, Math.round(duration * fps));
        const fpsText = formatFps(fps);
        text = `${formatFrameTimecode(currentFrame, fps)} / ${formatFrameTimecode(durationFrame, fps)}`;
        if (fpsText) {
            text += ` · ${fpsText}`;
        }
    } else {
        text = `${formatTimecode(currentTime)} / ${formatTimecode(duration)}`;
    }
    timeEl.textContent = text;
    timeEl.parentElement?.classList.remove("no-time");
    const hint = frameStepHint ? " · D 上一帧 / F 下一帧" : "";
    timeEl.title = fps > 0
        ? `当前时间 / 总时长（分:秒:帧）· ${formatFps(fps)}${hint}`
        : `当前时间 / 总时长${hint}`;
}

export function isEditableEventTarget(target) {
    if (!(target instanceof Element)) {
        return false;
    }
    if (
        target instanceof HTMLInputElement
        || target instanceof HTMLTextAreaElement
        || target instanceof HTMLSelectElement
    ) {
        return true;
    }
    return Boolean(target.isContentEditable);
}

// Returns -1 for `d` (previous frame), 1 for `f` (next frame), 0 otherwise.
export function getVideoFrameStepDelta(event) {
    const key = String(event?.key || "").toLowerCase();
    const code = String(event?.code || "");
    if (key === "d" || code === "KeyD") {
        return -1;
    }
    if (key === "f" || code === "KeyF") {
        return 1;
    }
    return 0;
}

export function applyFrameStep(state, delta) {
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
    updateTimeDisplay(state, targetFrame);
}

// Calls `onFrame` on each decoded frame while `videoEl` plays, so the timecode
// line follows playback without waiting for `timeupdate`.
export function scheduleVideoFrameUpdate(videoEl, onFrame) {
    if (!videoEl || typeof videoEl.requestVideoFrameCallback !== "function") {
        return;
    }
    if (videoEl._comfy1hewTimingFrameCallbackId != null) {
        return;
    }
    const tick = () => {
        videoEl._comfy1hewTimingFrameCallbackId = null;
        onFrame();
        if (!videoEl.paused && !videoEl.ended && videoEl.isConnected) {
            scheduleVideoFrameUpdate(videoEl, onFrame);
        }
    };
    videoEl._comfy1hewTimingFrameCallbackId = videoEl.requestVideoFrameCallback(tick);
}
