const container = document.getElementById("manual-review");

if (container) {
    container.innerHTML = `
        <h2>人工审核</h2>
        <form class="review-form">
            <label>审核结论
                <select name="verdict" required>
                    <option value="">请选择</option>
                    <option value="pass">通过</option>
                    <option value="reject">不通过</option>
                    <option value="uncertain">待确认</option>
                </select>
            </label>
            <div class="review-frames">
                <div>
                    <label>事件起点帧<input name="start_frame" type="number" min="0" step="1"></label>
                    <div data-preview="start_frame"></div>
                </div>
                <div>
                    <label>事件关键帧<input name="key_frame" type="number" min="0" step="1"></label>
                    <div data-preview="key_frame"></div>
                </div>
                <div>
                    <label>事件终点帧<input name="end_frame" type="number" min="0" step="1"></label>
                    <div data-preview="end_frame"></div>
                </div>
            </div>
            <p class="sub" style="margin:0">帧号从 0 开始，可留空。</p>
            <label>审核说明<textarea name="reason" rows="3" maxlength="2000"></textarea></label>
            <div class="review-actions"><button type="submit" disabled>保存审核</button> <span role="status" aria-live="polite">正在读取…</span></div>
        </form>`;
    const form = container.querySelector("form");
    const status = form.querySelector('[role="status"]');
    const button = form.querySelector("button");
    const frames = ["start_frame", "key_frame", "end_frame"];
    const fields = ["verdict", ...frames, "reason"];
    const endpoint = new URL("/api/reviews/" + encodeURIComponent(container.dataset.clip), location.href);
    // Keep API calls within the same path prefix when served through a workspace proxy,
    // whether the page is a static /html/... page or a dynamic /review/... page.
    const prefix = location.pathname.split("/html/")[0].split("/review/")[0];
    endpoint.pathname = prefix + endpoint.pathname;

    function updateEventSpan() {
        const frame = key => {
            const input = form.elements[key];
            return input.value !== "" && input.validity.valid ? input.valueAsNumber : null;
        };
        document.dispatchEvent(new CustomEvent("review-span-change", {
            detail: {start: frame("start_frame"), end: frame("end_frame")}
        }));
    }
    for (const key of ["start_frame", "end_frame"]) {
        form.elements[key].addEventListener("input", updateEventSpan);
    }

    const updatePreviews = frames.map(key => {
        const input = form.elements[key];
        const preview = form.querySelector(`[data-preview="${key}"]`);
        let timer;
        function update() {
            clearTimeout(timer);
            preview.replaceChildren();
            if (input.value === "" || input.max === "" || !input.validity.valid) return;
            const frame = input.valueAsNumber;
            timer = setTimeout(() => {
                const image = new Image();
                image.alt = `第 ${frame} 帧预览`;
                image.style.marginTop = "8px";
                image.style.borderRadius = "6px";
                image.addEventListener("error", () => {
                    if (preview.contains(image)) preview.textContent = "该帧预览加载失败。";
                });
                preview.append(image);
                image.src = `${prefix}/api/frames/${encodeURIComponent(container.dataset.clip)}/${frame}`;
            }, 150);
        }
        input.addEventListener("input", update);
        return update;
    });

    async function request(options) {
        const response = await fetch(endpoint, options);
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || "请求失败");
        return body;
    }

    async function load() {
        try {
            const data = await request();
            for (const key of frames) form.elements[key].max = data.max_frame;
            const preset = data.review ?? data.event_frames;
            if (preset) {
                for (const key of fields) form.elements[key].value = preset[key] ?? "";
            }
            updatePreviews.forEach(update => update());
            updateEventSpan();
            status.textContent = data.review ? "已载入上次审核" : "待审核";
            button.disabled = false;
        } catch (error) {
            status.textContent = "读取失败，请刷新页面重试。";
        }
    }

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const payload = Object.fromEntries(new FormData(form));
        for (const key of frames) payload[key] = payload[key] === "" ? null : Number(payload[key]);
        button.disabled = true;
        status.textContent = "正在保存…";
        try {
            await request({method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
            status.textContent = "已保存";
        } catch (error) {
            status.textContent = "保存失败：" + error.message;
        } finally {
            button.disabled = false;
        }
    });
    load();
}

// —— Dynamic per-kind review pages: poll media status, mount videos, draw trajectory ——
window.HighwayReview = (() => {
    const FRAME_FIELDS = ["start_frame", "key_frame", "end_frame"];

    function mountVideo(player, url, fps, captureRate) {
        player.src = url;
        player.hidden = false;
        const ratio = captureRate ? Number(captureRate) / Number(fps) : 1;
        player.defaultPlaybackRate = ratio;
        player.playbackRate = ratio;
    }

    async function poll(root) {
        const statusUrl = root.dataset.statusUrl;
        const clip = root.dataset.clip;
        const media = root.querySelector(".media-state");
        while (true) {
            let data;
            try {
                const res = await fetch(statusUrl, {method: "POST"});
                data = await res.json();
            } catch (error) {
                if (media) media.textContent = "状态读取失败，稍后重试。";
                return null;
            }
            const record = data.clips && data.clips[clip];
            if (!record) return null;
            if (record.state === "ready") return record;
            if (record.state === "error") {
                if (media) media.textContent = "媒体就绪失败：" + (record.error || "未知错误");
                return null;
            }
            if (media) media.textContent = record.state === "queued" ? "媒体排队中…" : "正在渲染媒体…";
            await new Promise(resolve => setTimeout(resolve, 2000));
        }
    }

    function drawTrajectory(canvas, samples, anchors) {
        if (!canvas || !samples || samples.length < 2) return null;
        const ctx = canvas.getContext("2d");
        const width = canvas.width, height = canvas.height;
        const xs = samples.map(s => s.x), ys = samples.map(s => s.y);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        const spanX = (maxX - minX) || 1, spanY = (maxY - minY) || 1;
        const pad = 26;
        const scale = Math.min((width - 2 * pad) / spanX, (height - 2 * pad) / spanY);
        const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
        const px = x => width / 2 + (x - cx) * scale;
        const py = y => height / 2 - (y - cy) * scale;
        ctx.clearRect(0, 0, width, height);
        ctx.strokeStyle = "#8ec8ff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        samples.forEach((s, i) => i ? ctx.lineTo(px(s.x), py(s.y)) : ctx.moveTo(px(s.x), py(s.y)));
        ctx.stroke();
        const colors = {"start_frame": "#46c832", "key_frame": "#f5a523", "end_frame": "#f5283c"};
        for (const key of FRAME_FIELDS) {
            const frame = anchors && anchors[key];
            if (frame == null) continue;
            const sample = samples.reduce((best, s) =>
                !best || Math.abs(s.frame - frame) < Math.abs(best.frame - frame) ? s : best, null);
            if (!sample) continue;
            ctx.fillStyle = colors[key];
            ctx.beginPath();
            ctx.arc(px(sample.x), py(sample.y), 4, 0, Math.PI * 2);
            ctx.fill();
        }
        canvas.hidden = false;
        canvas._pick = (screenX, screenY) => samples.reduce((best, s) => {
            const d = (px(s.x) - screenX) ** 2 + (py(s.y) - screenY) ** 2;
            return !best || d < best.d ? {sample: s, d} : best;
        }, null).sample;
        return samples;
    }

    async function initDynamic(root) {
        const players = [...root.querySelectorAll("video[data-fps]")];
        const canvas = root.querySelector("#trajectory");
        const stateLabel = root.querySelector(".media-state");
        const seekToFrame = frame => {
            const player = players[0];
            if (!player || frame == null) return;
            const fps = Number(player.dataset.fps);
            player.currentTime = (frame + 0.001) / fps;
        };

        root.querySelectorAll("[data-jump]").forEach(btn => {
            btn.addEventListener("click", () => seekToFrame((root._anchors || {})[btn.dataset.jump]));
        });
        root.querySelectorAll("[data-step]").forEach(btn => {
            btn.addEventListener("click", () => {
                const player = players[0];
                if (!player) return;
                const fps = Number(player.dataset.fps);
                const max = Number(root.dataset.maxFrame || 0);
                const frame = Math.floor(player.currentTime * fps + 0.00001) + Number(btn.dataset.step);
                player.currentTime = Math.max(0, Math.min(frame, max)) / fps;
            });
        });

        const record = await poll(root);
        if (!record) return;

        const captureRate = Number(record.capture_rate || (players[0] && players[0].dataset.fps) || 2);
        players.forEach((player, index) => {
            const fps = Number(player.dataset.fps);
            const url = index === 0 ? record.video_url : (record.fast_url || record.video_url);
            mountVideo(player, url, fps, captureRate);
            if (player.nextElementSibling) {
                player.addEventListener("loadedmetadata", () => {
                    player.nextElementSibling.textContent = `当前帧 0 / ${root.dataset.maxFrame}`;
                });
            }
        });
        if (stateLabel) stateLabel.textContent = "媒体就绪";

        const trajectoryUrl = root.dataset.trajectoryUrl;
        if (canvas && trajectoryUrl) {
            try {
                const res = await fetch(trajectoryUrl);
                const data = await res.json();
                canvas.dataset.fps = data.fps || 2;
                root._anchors = data.anchors || {};
                if (drawTrajectory(canvas, data.samples, data.anchors)) {
                    const state = root.querySelector(".trajectory-state");
                    if (state) state.textContent = `轨迹 ${data.samples.length} 个采样点，点击可跳帧`;
                    canvas.addEventListener("click", event => {
                        const rect = canvas.getBoundingClientRect();
                        const x = (event.clientX - rect.left) * (canvas.width / rect.width);
                        const y = (event.clientY - rect.top) * (canvas.height / rect.height);
                        const sample = canvas._pick && canvas._pick(x, y);
                        if (sample) seekToFrame(sample.frame);
                    });
                }
            } catch (error) {
                const state = root.querySelector(".trajectory-state");
                if (state) state.textContent = "轨迹读取失败。";
            }
        }
    }

    function initAll() {
        document.querySelectorAll(".dynamic-review").forEach(root => initDynamic(root));
    }

    if (typeof document !== "undefined" && document.querySelectorAll) {
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", initAll);
        } else {
            initAll();
        }
    }

    return {mountVideo, poll, drawTrajectory, initDynamic};
})();
