"use strict";

(() => {
  const state = {
    uiConfig: null,
    locales: {},
    health: null,
    activeTab: "studio",
    modality: "image",
    dualMode: "generate",
    currentFramesProject: "video_project",
    replaceTargetIndex: null,
    weightsData: null,
    docsList: [],
    activeDocContent: "",
    activeDocName: "",
  };

  const $ = (id) => document.getElementById(id);

  function t(key, fallback = key) {
    return state.locales[key] || fallback;
  }

  function showBanner(msg, kind = "info") {
    const el = $("status-banner");
    el.textContent = msg;
    el.className = "banner";
    if (kind === "error") el.classList.add("error");
    if (kind === "success") el.classList.add("success");
  }

  function hideBanner() {
    $("status-banner").className = "banner hidden";
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({ ok: false, error: "Phản hồi không phải JSON hợp lệ" }));
    if (!res.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.payload = data;
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function applyUiConfig(cfg) {
    state.uiConfig = cfg;
    $("app-title").textContent = cfg.app_title || "Xưởng Đa Phương Thức Nhẹ (~100 MB)";
    document.title = cfg.app_title || "Xưởng Đa Phương Thức Nhẹ (~100 MB)";
    $("theme-link").setAttribute("href", cfg.theme === "dark" ? "/themes/dark.css" : "/themes/light.css");
    document.body.classList.toggle("compact", Boolean(cfg.compact_mode));
    document.querySelectorAll(".adv-param").forEach((el) => {
      el.classList.toggle("hidden", !cfg.show_advanced_params);
    });

    if (cfg.defaults) {
      if ($("img-count")) $("img-count").value = String(cfg.defaults.image_count ?? 1);
      if ($("vid-preset")) $("vid-preset").value = cfg.defaults.video_preset || "vertical_9_16";
      if ($("vid-frames")) $("vid-frames").value = String(cfg.defaults.video_frames ?? 8);
      if ($("vid-fps")) $("vid-fps").value = String(cfg.defaults.video_fps ?? 12);
      if ($("vid-hq")) $("vid-hq").checked = !Boolean(cfg.defaults.video_draft ?? true);
      if ($("mus-bpm")) $("mus-bpm").value = String(cfg.defaults.music_bpm ?? 120);
      if ($("mus-duration")) $("mus-duration").value = String(cfg.defaults.music_duration_sec ?? 4.0);
    }

    renderTabBar(cfg);
    syncUiEditorControls(cfg);
  }

  function renderTabBar(cfg) {
    const nav = $("main-tablist");
    nav.replaceChildren();
    const sortedTabs = [...(cfg.tabs || [])].sort((a, b) => Number(a.order) - Number(b.order));
    const visibleTabs = sortedTabs.filter((tab) => tab.visible !== false);

    visibleTabs.forEach((tab) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn";
      btn.id = `tab-btn-${tab.id}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("data-tab", tab.id);
      btn.textContent = t(tab.label_key, tab.id);
      btn.addEventListener("click", () => switchTab(tab.id));
      nav.appendChild(btn);
    });

    const stillVisible = visibleTabs.some((x) => x.id === state.activeTab);
    const targetTab = stillVisible ? state.activeTab : (cfg.default_tab || (visibleTabs[0] && visibleTabs[0].id) || "studio");
    switchTab(targetTab);
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.getAttribute("data-tab") === tabId;
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabId}`);
    });
    if (tabId === "frames") {
      loadProjectsList();
    } else if (tabId === "sources") {
      loadSources();
    } else if (tabId === "weights") {
      loadWeights();
    } else if (tabId === "docs" && state.docsList.length === 0) {
      loadDocsList();
    }
  }

  async function refreshHealth() {
    try {
      const h = await apiJson("/api/health");
      state.health = h;
      const offBadge = $("badge-offline");
      offBadge.textContent = h.offline_mode ? t("status.offline_on") : t("status.offline_off");
      offBadge.className = h.offline_mode ? "badge ok" : "badge danger";

      const paramsM = h.total_params ? `${(h.total_params / 1e6).toFixed(2)}M tham số` : "--";
      $("badge-weights").textContent = `Trọng số: ${h.active_version || "chưa có"} (${Number(h.total_weight_mb || 0).toFixed(2)} MB / ${paramsM})`;
      $("badge-ram").textContent = `RAM: ${Number(h.ram_mb || 0).toFixed(1)} MB`;
      const ffOk = h.ffmpeg && h.ffmpeg.available;
      $("badge-ffmpeg").textContent = ffOk ? `FFmpeg: ${h.ffmpeg.backend}` : "FFmpeg: Fallback thuần Python";
      $("badge-ffmpeg").className = ffOk ? "badge ok" : "badge warn";
    } catch (err) {
      showBanner(`Không thể tải trạng thái hệ thống: ${err.message}`, "error");
    }
  }

  function updateStudioVisibility() {
    document.querySelectorAll(".pill-btn[data-modality]").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-modality") === state.modality);
    });
    $("form-image").classList.toggle("hidden", state.modality !== "image");
    $("form-video").classList.toggle("hidden", state.modality !== "video");
    $("form-music").classList.toggle("hidden", state.modality !== "music");

    $("card-mode-generate").classList.toggle("selected", state.dualMode === "generate");
    $("card-mode-input").classList.toggle("selected", state.dualMode === "input");

    const isGen = state.dualMode === "generate";
    document.querySelectorAll(".img-gen-only").forEach((el) => el.classList.toggle("hidden", !isGen));
    document.querySelectorAll(".img-input-only").forEach((el) => el.classList.toggle("hidden", isGen));
    document.querySelectorAll(".vid-gen-only").forEach((el) => el.classList.toggle("hidden", !isGen));
    document.querySelectorAll(".vid-input-only").forEach((el) => el.classList.toggle("hidden", isGen));
    document.querySelectorAll(".mus-input-only").forEach((el) => el.classList.toggle("hidden", isGen));
  }

  function renderStudioOutput(kind, data) {
    const card = $("studio-output-card");
    const meta = $("studio-output-meta");
    const actions = $("studio-output-actions");
    const media = $("studio-output-media");
    card.classList.remove("hidden");
    actions.replaceChildren();
    media.replaceChildren();

    if (kind === "image") {
      if (data.action === "extract-char") {
        meta.textContent = `Đã trích xuất đặc trưng nhân vật z_id từ ${data.input_count} ảnh. Tệp lưu tại: ${data.embedding_path} (RAM đỉnh: ${data.peak_rss_mb} MB)`;
        const btnUse = document.createElement("button");
        btnUse.type = "button";
        btnUse.className = "btn primary";
        btnUse.textContent = "Dùng làm Character Ref cho Video & Ảnh";
        btnUse.addEventListener("click", () => {
          $("img-char-ref").value = data.embedding_path;
          $("vid-char-ref").value = data.embedding_path;
          showBanner("Đã gắn character_embedding.json vào ô Character Ref.", "success");
        });
        actions.appendChild(btnUse);
        return;
      }

      meta.textContent = `Chế độ: ${data.mode} | Số ảnh: ${data.count} | Phong cảnh: ${data.scenery} | RAM đỉnh: ${data.peak_rss_mb} MB`;
      (data.outputs || []).forEach((item) => {
        const box = document.createElement("div");
        box.className = "media-box";
        if (item.preview_url) {
          const img = document.createElement("img");
          img.src = item.preview_url;
          img.alt = `Ảnh kết quả ${item.index}`;
          box.appendChild(img);
        }
        const cap = document.createElement("div");
        cap.className = "muted";
        cap.textContent = `#${item.index} (${item.width}x${item.height}) — ${item.path}`;
        box.appendChild(cap);
        media.appendChild(box);
      });
    } else if (kind === "video") {
      const exp = data.export || {};
      meta.textContent = `Dự án: ${data.project_id} | Preset: ${data.preset} | ${data.frame_count} khung hình (${data.fps} fps) | Nhất quán nhân vật TB: ${data.char_consistency_mean ?? "--"} | Backend: ${exp.backend || "--"} | RAM đỉnh: ${data.peak_rss_mb} MB`;
      const btnFrames = document.createElement("button");
      btnFrames.type = "button";
      btnFrames.className = "btn primary";
      btnFrames.textContent = "Mở trong Trình Sửa Khung Hình";
      btnFrames.addEventListener("click", () => {
        $("frames-project-id").value = data.project_id;
        switchTab("frames");
        loadProjectFrames(data.project_id);
      });
      actions.appendChild(btnFrames);
      renderExportPreviewInto(media, exp);
    } else if (kind === "music") {
      meta.textContent = `Chế độ: ${data.mode} | BPM: ${data.bpm} | Thời lượng: ${data.duration_sec}s | Đầu ra: ${data.output_path} | RAM đỉnh: ${data.peak_rss_mb} MB`;
      const btnUseAudio = document.createElement("button");
      btnUseAudio.type = "button";
      btnUseAudio.className = "btn primary";
      btnUseAudio.textContent = "Dùng làm nhạc nền cho Video";
      btnUseAudio.addEventListener("click", () => {
        $("vid-audio").value = data.output_path;
        $("render-audio").value = data.output_path;
        showBanner("Đã gắn đường dẫn nhạc vào mục ghép nhạc cho Video.", "success");
      });
      actions.appendChild(btnUseAudio);
      if (data.preview_url) {
        const box = document.createElement("div");
        box.className = "media-box";
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.src = data.preview_url;
        box.appendChild(audio);
        media.appendChild(box);
      }
    }
  }

  function renderExportPreviewInto(container, exp) {
    container.replaceChildren();
    const box = document.createElement("div");
    box.className = "media-box";
    if (exp.format === "mp4" && exp.preview_url) {
      const video = document.createElement("video");
      video.controls = true;
      video.src = exp.preview_url;
      box.appendChild(video);
    } else if (exp.gif_preview_url) {
      const img = document.createElement("img");
      img.src = exp.gif_preview_url;
      img.alt = "Xem trước GIF thuần Python";
      box.appendChild(img);
    }
    const info = document.createElement("div");
    info.className = "muted";
    info.textContent = `Tệp xuất: ${exp.output_path || "--"} (${exp.width}x${exp.height}, ${exp.fps} fps, ${exp.backend})`;
    box.appendChild(info);

    const links = document.createElement("div");
    links.className = "btn-row";
    [
      ["Tải MP4/AVI", exp.preview_url],
      ["Xem GIF", exp.gif_preview_url],
      ["Nghe WAV", exp.audio_preview_url],
    ].forEach(([label, url]) => {
      if (url) {
        const a = document.createElement("a");
        a.href = url;
        a.className = "btn";
        a.target = "_blank";
        a.textContent = label;
        links.appendChild(a);
      }
    });
    box.appendChild(links);
    container.appendChild(box);
  }

  async function submitImageForm(ev) {
    ev.preventDefault();
    showBanner(t("status.busy_cpu"));
    try {
      const files = $("img-upload").files;
      let res;
      if (state.dualMode === "input" && files && files.length > 0) {
        const fd = new FormData();
        fd.append("mode", state.dualMode);
        fd.append("prompt", $("img-prompt").value);
        fd.append("action", $("img-action").value);
        fd.append("scenery", $("img-scenery").value);
        fd.append("scenery_text", $("img-scenery-text").value);
        fd.append("character_seed", $("img-char-seed").value);
        fd.append("character_ref", $("img-char-ref").value);
        fd.append("upscale_factor", $("img-upscale").value);
        fd.append("steps", $("img-steps").value);
        fd.append("seed", $("img-seed").value);
        fd.append("out_dir", $("img-out-dir").value);
        if ($("img-input-paths").value.trim()) fd.append("input_paths", $("img-input-paths").value.trim());
        for (const f of files) fd.append("files", f);
        res = await apiJson("/api/generate/image", { method: "POST", body: fd });
      } else {
        const payload = {
          mode: state.dualMode,
          prompt: $("img-prompt").value,
          input_paths: $("img-input-paths").value,
          action: $("img-action").value,
          scenery: $("img-scenery").value,
          scenery_text: $("img-scenery-text").value,
          character_seed: $("img-char-seed").value || null,
          character_ref: $("img-char-ref").value || null,
          count: Number($("img-count").value || 1),
          upscale_factor: Number($("img-upscale").value || 1),
          steps: Number($("img-steps").value || 12),
          seed: Number($("img-seed").value || 42),
          out_dir: $("img-out-dir").value || "image_out",
        };
        res = await apiJson("/api/generate/image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      renderStudioOutput("image", res);
      showBanner("Hoàn tất xử lý ảnh!", "success");
      refreshHealth();
    } catch (err) {
      showBanner(`Lỗi xử lý ảnh: ${err.message}`, "error");
    }
  }

  async function submitVideoForm(ev) {
    ev.preventDefault();
    showBanner(t("status.busy_cpu"));
    try {
      const files = $("vid-upload").files;
      let res;
      if (state.dualMode === "input" && files && files.length > 0) {
        const fd = new FormData();
        fd.append("mode", state.dualMode);
        fd.append("project_id", $("vid-project").value);
        fd.append("preset", $("vid-preset").value);
        fd.append("prompt", $("vid-prompt").value);
        fd.append("scenery", $("vid-scenery").value);
        fd.append("scenery_text", $("vid-scenery-text").value);
        fd.append("character_seed", $("vid-char-seed").value);
        fd.append("character_ref", $("vid-char-ref").value);
        fd.append("fps", $("vid-fps").value);
        fd.append("fit_mode", $("vid-fit-mode").value);
        fd.append("audio_path", $("vid-audio").value);
        fd.append("interpolate_factor", $("vid-interp").value);
        fd.append("align_palette", String($("vid-align-palette").checked));
        fd.append("high_quality", String($("vid-hq").checked));
        fd.append("force_fallback", String($("vid-fallback").checked));
        fd.append("seed", $("vid-seed").value);
        if ($("vid-input-paths").value.trim()) fd.append("input_paths", $("vid-input-paths").value.trim());
        for (const f of files) fd.append("files", f);
        res = await apiJson("/api/generate/video", { method: "POST", body: fd });
      } else {
        const payload = {
          mode: state.dualMode,
          project_id: $("vid-project").value,
          preset: $("vid-preset").value,
          prompt: $("vid-prompt").value,
          input_paths: $("vid-input-paths").value,
          scenery: $("vid-scenery").value,
          scenery_text: $("vid-scenery-text").value,
          character_seed: $("vid-char-seed").value || null,
          character_ref: $("vid-char-ref").value || null,
          frames: Number($("vid-frames").value || 8),
          fps: Number($("vid-fps").value || 12),
          fit_mode: $("vid-fit-mode").value,
          audio_path: $("vid-audio").value || null,
          interpolate_factor: Number($("vid-interp").value || 1),
          align_palette: $("vid-align-palette").checked,
          high_quality: $("vid-hq").checked,
          force_fallback: $("vid-fallback").checked,
          seed: Number($("vid-seed").value || 42),
        };
        res = await apiJson("/api/generate/video", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      renderStudioOutput("video", res);
      showBanner(`Hoàn tất xử lý video dự án '${res.project_id}'!`, "success");
      refreshHealth();
    } catch (err) {
      showBanner(`Lỗi xử lý video: ${err.message}`, "error");
    }
  }

  async function submitMusicForm(ev) {
    ev.preventDefault();
    showBanner(t("status.busy_cpu"));
    try {
      const files = $("mus-upload").files;
      let res;
      if (state.dualMode === "input" && files && files.length > 0) {
        const fd = new FormData();
        fd.append("mode", state.dualMode);
        fd.append("prompt", $("mus-prompt").value);
        fd.append("bpm", $("mus-bpm").value);
        fd.append("duration_sec", $("mus-duration").value);
        fd.append("output_format", $("mus-format").value);
        fd.append("trim_start", $("mus-trim-start").value);
        if ($("mus-trim-end").value) fd.append("trim_end", $("mus-trim-end").value);
        fd.append("restyle_strength", $("mus-restyle").value);
        fd.append("beat_sync", String($("mus-beat-sync").checked));
        fd.append("normalize", String($("mus-normalize").checked));
        fd.append("loop", String($("mus-loop").checked));
        fd.append("out_dir", $("mus-out-dir").value);
        fd.append("seed", $("mus-seed").value);
        if ($("mus-input-paths").value.trim()) fd.append("input_paths", $("mus-input-paths").value.trim());
        for (const f of files) fd.append("files", f);
        res = await apiJson("/api/generate/music", { method: "POST", body: fd });
      } else {
        const payload = {
          mode: state.dualMode,
          prompt: $("mus-prompt").value,
          input_paths: $("mus-input-paths").value,
          bpm: Number($("mus-bpm").value || 120),
          duration_sec: Number($("mus-duration").value || 4.0),
          preset: "audio_master",
          output_format: $("mus-format").value,
          trim_start: Number($("mus-trim-start").value || 0),
          trim_end: $("mus-trim-end").value ? Number($("mus-trim-end").value) : null,
          restyle_strength: Number($("mus-restyle").value || 0),
          beat_sync: $("mus-beat-sync").checked,
          normalize: $("mus-normalize").checked,
          loop: $("mus-loop").checked,
          out_dir: $("mus-out-dir").value || "music_out",
          seed: Number($("mus-seed").value || 42),
        };
        res = await apiJson("/api/generate/music", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
      renderStudioOutput("music", res);
      showBanner("Hoàn tất xử lý âm nhạc!", "success");
      refreshHealth();
    } catch (err) {
      showBanner(`Lỗi xử lý âm nhạc: ${err.message}`, "error");
    }
  }

  // --- FRAMES EDITOR ---
  async function loadProjectsList() {
    try {
      const data = await apiJson("/api/projects");
      const sel = $("frames-project-select");
      sel.replaceChildren();
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = data.projects.length ? "-- Chọn dự án --" : "-- Chưa có dự án nào --";
      sel.appendChild(emptyOpt);
      data.projects.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.project_id;
        opt.textContent = `${p.project_id} (${p.frame_count} khung, ${p.preset})`;
        sel.appendChild(opt);
      });
    } catch (err) {
      showBanner(`Lỗi tải danh sách dự án: ${err.message}`, "error");
    }
  }

  async function loadProjectFrames(projectId) {
    const pid = (projectId || $("frames-project-id").value || "").trim();
    if (!pid) return;
    state.currentFramesProject = pid;
    try {
      const data = await apiJson(`/api/projects/${encodeURIComponent(pid)}/frames`);
      renderFramesTimeline(data);
    } catch (err) {
      $("frames-workspace-card").classList.add("hidden");
      showBanner(`Không tải được dự án '${pid}': ${err.message}`, "error");
    }
  }

  function renderFramesTimeline(data) {
    const tl = data.timeline;
    $("frames-workspace-card").classList.remove("hidden");
    $("frames-meta-badge").textContent = `${tl.project_id} • ${tl.preset} (${tl.width}x${tl.height} @ ${tl.fps} fps) • ${tl.frames.length} khung`;

    const intBadge = $("frames-integrity-badge");
    intBadge.textContent = data.integrity_verified ? "SHA-256: Khớp toàn vẹn" : "SHA-256: Sai lệch!";
    intBadge.className = data.integrity_verified ? "badge ok" : "badge danger";

    const cowBadge = $("frames-cow-badge");
    cowBadge.textContent = data.raw_frames_preserved ? "Bản gốc raw_frames/ đã bảo vệ" : "Chưa có raw_frames/";
    cowBadge.className = data.raw_frames_preserved ? "badge ok" : "badge warn";

    const strip = $("frames-filmstrip");
    strip.replaceChildren();
    const total = tl.frames.length;

    tl.frames.forEach((frame, pos) => {
      const card = document.createElement("div");
      card.className = "frame-card";
      if (frame.preview_url) {
        const img = document.createElement("img");
        img.src = `${frame.preview_url}&t=${Date.now()}`;
        img.alt = frame.filename;
        card.appendChild(img);
      }
      const title = document.createElement("strong");
      title.textContent = `#${frame.index} (${frame.source_mode})`;
      card.appendChild(title);

      const sha = document.createElement("div");
      sha.className = "muted";
      sha.textContent = `SHA: ${String(frame.sha256 || "").slice(0, 12)}...`;
      card.appendChild(sha);

      const act = document.createElement("div");
      act.className = "frame-actions";

      const btnDup = document.createElement("button");
      btnDup.type = "button";
      btnDup.className = "btn";
      btnDup.textContent = "Nhân đôi";
      btnDup.addEventListener("click", () => editFrameAction({ action: "duplicate", index: frame.index }));

      const btnRep = document.createElement("button");
      btnRep.type = "button";
      btnRep.className = "btn";
      btnRep.textContent = "Thay thế";
      btnRep.addEventListener("click", () => {
        state.replaceTargetIndex = frame.index;
        $("dlg-replace-idx").textContent = String(frame.index);
        $("dlg-replace-file").value = "";
        $("dlg-replace-frame").showModal();
      });

      const btnLeft = document.createElement("button");
      btnLeft.type = "button";
      btnLeft.className = "btn";
      btnLeft.textContent = "◀ Lên";
      btnLeft.disabled = pos === 0;
      btnLeft.addEventListener("click", () => {
        const order = tl.frames.map((f) => f.index);
        [order[pos - 1], order[pos]] = [order[pos], order[pos - 1]];
        editFrameAction({ action: "reorder", order });
      });

      const btnRight = document.createElement("button");
      btnRight.type = "button";
      btnRight.className = "btn";
      btnRight.textContent = "Xuống ▶";
      btnRight.disabled = pos === total - 1;
      btnRight.addEventListener("click", () => {
        const order = tl.frames.map((f) => f.index);
        [order[pos], order[pos + 1]] = [order[pos + 1], order[pos]];
        editFrameAction({ action: "reorder", order });
      });

      const btnDel = document.createElement("button");
      btnDel.type = "button";
      btnDel.className = "btn danger";
      btnDel.textContent = "Xóa";
      btnDel.disabled = total <= 1;
      btnDel.addEventListener("click", () => editFrameAction({ action: "delete", index: frame.index }));

      act.append(btnDup, btnRep, btnLeft, btnRight, btnDel);
      card.appendChild(act);
      strip.appendChild(card);
    });
  }

  async function editFrameAction(payload, formData = null) {
    const pid = state.currentFramesProject;
    showBanner("Đang cập nhật khung hình (an toàn Copy-on-Write)...");
    try {
      const res = await apiJson(`/api/projects/${encodeURIComponent(pid)}/frames/edit`, {
        method: "POST",
        headers: formData ? undefined : { "Content-Type": "application/json" },
        body: formData || JSON.stringify(payload),
      });
      if (res.timeline) {
        await loadProjectFrames(pid);
      }
      if (res.export) {
        renderExportPreviewInto($("frames-render-preview"), res.export);
      }
      showBanner(`Thao tác '${res.action}' thành công!`, "success");
    } catch (err) {
      showBanner(`Lỗi sửa khung hình: ${err.message}`, "error");
    }
  }

  // --- SOURCES ---
  async function loadSources() {
    try {
      const data = await apiJson("/api/sources");
      const badges = $("sources-summary-badges");
      badges.replaceChildren();
      const bCount = document.createElement("span");
      bCount.className = "badge ok";
      bCount.textContent = `${data.entry_count} mục đã xác minh | ${data.receipt_count} biên nhận HTTP`;
      badges.appendChild(bCount);
      (data.allowed_spdx || []).forEach((spdx) => {
        const s = document.createElement("span");
        s.className = "badge";
        s.textContent = spdx;
        badges.appendChild(s);
      });

      const tbody = $("sources-manifest-tbody");
      tbody.replaceChildren();
      (data.entries || []).forEach((item) => {
        const tr = document.createElement("tr");
        [
          item.id,
          item.kind,
          item.modality,
          item.license_spdx,
          item.usage_scope,
        ].forEach((val) => {
          const td = document.createElement("td");
          td.textContent = String(val || "");
          tr.appendChild(td);
        });
        const tdPath = document.createElement("td");
        const code1 = document.createElement("code");
        code1.textContent = item.local_cache_path || "";
        tdPath.appendChild(code1);
        const br = document.createElement("br");
        tdPath.appendChild(br);
        const small = document.createElement("small");
        small.className = "muted";
        small.textContent = `URL tham khảo: ${item.canonical_url || ""}`;
        tdPath.appendChild(small);
        tr.appendChild(tdPath);
        tbody.appendChild(tr);
      });

      const bBody = $("sources-blocked-tbody");
      bBody.replaceChildren();
      const blocked = data.blocked_patterns || {};
      (blocked.blocked_datasets || []).forEach((ds) => {
        const tr = document.createElement("tr");
        const td1 = document.createElement("td");
        td1.textContent = ds.id_or_keyword;
        const td2 = document.createElement("td");
        td2.textContent = ds.reason;
        tr.append(td1, td2);
        bBody.appendChild(tr);
      });
      if ((blocked.blocked_license_tokens || []).length) {
        const tr = document.createElement("tr");
        const td1 = document.createElement("td");
        td1.textContent = "Từ khóa giấy phép bị cấm";
        const td2 = document.createElement("td");
        td2.textContent = blocked.blocked_license_tokens.join(", ");
        tr.append(td1, td2);
        bBody.appendChild(tr);
      }
    } catch (err) {
      showBanner(`Lỗi tải nguồn dữ liệu: ${err.message}`, "error");
    }
  }

  async function verifySourcesOffline() {
    showBanner("Đang chạy cổng kiểm chứng pháp lý ngoại tuyến...");
    try {
      const res = await apiJson("/api/sources/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ offline: true }),
      });
      const box = $("sources-verify-result");
      box.className = res.ok ? "banner success" : "banner error";
      box.textContent = res.ok
        ? `HỢP LỆ: Đã kiểm chứng ${res.checked_count} mục ngoại tuyến (SHA-256 & giấy phép đều đạt, 0 vi phạm).`
        : `THẤT BẠI: ${JSON.stringify(res.failures)}`;
      hideBanner();
    } catch (err) {
      const box = $("sources-verify-result");
      box.className = "banner error";
      box.textContent = `Kiểm chứng thất bại: ${err.message}`;
      showBanner(`Kiểm chứng nguồn thất bại: ${err.message}`, "error");
    }
  }

  // --- WEIGHTS & TRAINING ---
  async function loadWeights() {
    try {
      const data = await apiJson("/api/weights");
      state.weightsData = data;
      const audit = data.audit || {};
      const activeMan = data.active_manifest || {};
      const decMb = activeMan.total_bytes ? (activeMan.total_bytes / 1e6).toFixed(2) : (audit.total_mb || 0).toFixed(2);
      const binMib = audit.total_mb ? Number(audit.total_mb).toFixed(2) : "0.00";
      const params = audit.total_params || activeMan.total_params || 0;
      const ceiling = audit.hard_ceiling_mb || 110.0;
      const pct = Math.min(100, (Number(binMib) / ceiling) * 100);

      $("weights-budget-summary").textContent =
        `Phiên bản đang bật: ${data.active_version || "--"} | Dung lượng: ${decMb} MB (${binMib} MiB / trần ${ceiling} MiB) | Tổng tham số: ${Number(params).toLocaleString("en-US")}`;
      const fill = $("weights-budget-fill");
      fill.style.width = `${pct.toFixed(1)}%`;
      fill.className = Number(binMib) > 100 ? "gauge-fill warn" : "gauge-fill";

      const fBody = $("weights-files-tbody");
      fBody.replaceChildren();
      (audit.files || []).forEach((f) => {
        const tr = document.createElement("tr");
        const td1 = document.createElement("td");
        td1.textContent = f.name;
        const td2 = document.createElement("td");
        td2.textContent = `${(f.size_bytes / 1e6).toFixed(2)} MB (${f.size_bytes.toLocaleString("en-US")} B)`;
        const td3 = document.createElement("td");
        const code = document.createElement("code");
        code.textContent = (activeMan.sha256_map && activeMan.sha256_map[f.name]) || "--";
        td3.appendChild(code);
        tr.append(td1, td2, td3);
        fBody.appendChild(tr);
      });

      const vBody = $("weights-versions-tbody");
      const pSel = $("train-parent-version");
      const cSel = $("compare-version-select");
      vBody.replaceChildren();
      pSel.replaceChildren();
      cSel.replaceChildren();

      const noneOpt = document.createElement("option");
      noneOpt.value = "";
      noneOpt.textContent = "(Không có)";
      pSel.appendChild(noneOpt);

      (data.versions || []).forEach((v) => {
        const o1 = document.createElement("option");
        o1.value = v.version;
        o1.textContent = v.version;
        if (v.version === data.active_version) o1.selected = true;
        pSel.appendChild(o1);

        const o2 = document.createElement("option");
        o2.value = v.version;
        o2.textContent = v.version;
        if (v.version === data.active_version) o2.selected = true;
        cSel.appendChild(o2);

        const tr = document.createElement("tr");
        const m = v.metrics || {};
        const tdVer = document.createElement("td");
        tdVer.textContent = v.is_active ? `${v.version} (ĐANG DÙNG)` : v.version;
        const tdDate = document.createElement("td");
        tdDate.textContent = v.created_at_utc || "--";
        const tdSeed = document.createElement("td");
        tdSeed.textContent = `seed=${v.seed}, epochs=${m.epochs ?? "--"}`;
        const tdSize = document.createElement("td");
        tdSize.textContent = `${m.total_decimal_mb ?? v.total_mb} MB / ${Number(v.total_params || 0).toLocaleString("en-US")} params`;
        const tdPerf = document.createElement("td");
        tdPerf.textContent = `${m.wall_time_sec ?? "--"}s / ${m.peak_rss_mb ?? "--"} MB`;
        const tdAct = document.createElement("td");
        const btnAct = document.createElement("button");
        btnAct.type = "button";
        btnAct.className = v.is_active ? "btn" : "btn primary";
        btnAct.textContent = v.is_active ? "Đang bật" : "Kích hoạt";
        btnAct.disabled = Boolean(v.is_active);
        btnAct.addEventListener("click", () => activateWeightVersion(v.version));
        tdAct.appendChild(btnAct);
        tr.append(tdVer, tdDate, tdSeed, tdSize, tdPerf, tdAct);
        vBody.appendChild(tr);
      });

      renderComparisonTable(cSel.value);
    } catch (err) {
      showBanner(`Lỗi tải thông tin trọng số: ${err.message}`, "error");
    }
  }

  function renderComparisonTable(version) {
    const tbody = $("weights-compare-tbody");
    tbody.replaceChildren();
    const comps = (state.weightsData && state.weightsData.comparisons) || [];
    const entry = comps.find((c) => c.version === version) || comps[comps.length - 1];
    if (!entry) return;

    const before = entry.before || {};
    const after = entry.after || {};
    const dBefore = entry.delta_vs_before || {};
    const dBase = entry.delta_vs_baseline || {};

    Object.keys(after).forEach((metric) => {
      const tr = document.createElement("tr");
      [
        metric,
        before[metric] ?? "--",
        after[metric] ?? "--",
        dBefore[metric] ?? "--",
        dBase[metric] ?? "--",
      ].forEach((val) => {
        const td = document.createElement("td");
        td.textContent = String(val);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  async function activateWeightVersion(version) {
    showBanner(`Đang chuyển đổi nguyên tử sang phiên bản '${version}'...`);
    try {
      await apiJson("/api/weights/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version }),
      });
      await loadWeights();
      await refreshHealth();
      showBanner(`Đã kích hoạt trọng số phiên bản '${version}' thành công.`, "success");
    } catch (err) {
      showBanner(`Lỗi chuyển đổi trọng số: ${err.message}`, "error");
    }
  }

  async function submitTrainForm(ev) {
    ev.preventDefault();
    showBanner("Đang huấn luyện lại trọng số từ đầu trên CPU (có thể mất vài phút)...");
    try {
      const payload = {
        init_mode: "scratch",
        out_version: $("train-out-version").value.trim(),
        parent_version: $("train-parent-version").value || null,
        epochs: Number($("train-epochs").value || 2),
        seed: Number($("train-seed").value || 42),
        modules: $("train-modules").value.trim() || "all",
        data_dir: $("train-data-dir").value.trim() || "data/processed/v1",
        promote: $("train-promote").checked,
      };
      const res = await apiJson("/api/weights/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await loadWeights();
      await refreshHealth();
      showBanner(`Huấn luyện xong '${res.version}' (${res.total_decimal_mb} MB, ${res.wall_time_sec}s).`, "success");
    } catch (err) {
      showBanner(`Lỗi huấn luyện: ${err.message}`, "error");
    }
  }

  // --- OPS: BACKUP / RESTORE & UI CONFIG ---
  async function createBackup() {
    showBanner("Đang đóng gói bản sao lưu kèm mã kiểm tra SHA-256...");
    try {
      const payload = {
        out_path: $("backup-out-path").value.trim() || null,
        include_binaries: $("backup-include-binaries").checked,
      };
      const res = await apiJson("/api/ops/backup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = $("ops-backup-result");
      out.classList.remove("hidden");
      out.textContent = JSON.stringify(res, null, 2);
      if (!$("restore-archive-path").value.trim() && res.archive_path) {
        $("restore-archive-path").value = res.archive_path;
      }
      showBanner(`Đã tạo bản sao lưu: ${res.archive_path}`, "success");
    } catch (err) {
      showBanner(`Lỗi sao lưu: ${err.message}`, "error");
    }
  }

  async function runRestore(dryRun) {
    const archivePath = $("restore-archive-path").value.trim();
    if (!archivePath) {
      showBanner("Vui lòng nhập đường dẫn tệp sao lưu .zip.", "error");
      return;
    }
    showBanner(dryRun ? "Đang kiểm tra tính toàn vẹn tệp sao lưu..." : "Đang khôi phục hệ thống...");
    try {
      const res = await apiJson("/api/ops/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ archive_path: archivePath, dry_run: dryRun }),
      });
      const out = $("ops-backup-result");
      out.classList.remove("hidden");
      out.textContent = JSON.stringify(res, null, 2);
      if (!dryRun) {
        await refreshHealth();
        await reloadUiConfigFromServer();
      }
      showBanner(
        dryRun
          ? `Dry-Run thành công (${res.verified_files} tệp hợp lệ, chưa ghi đè đĩa).`
          : `Khôi phục thành công! Ảnh dự phòng trước đó: ${res.pre_restore_snapshot}`,
        "success",
      );
    } catch (err) {
      showBanner(`Lỗi khôi phục: ${err.message}`, "error");
    }
  }

  function syncUiEditorControls(cfg) {
    $("ui-app-title").value = cfg.app_title || "";
    $("ui-theme").value = cfg.theme || "light";
    $("ui-default-tab").value = cfg.default_tab || "studio";
    $("ui-default-preset").value = (cfg.defaults && cfg.defaults.video_preset) || "vertical_9_16";
    $("ui-compact").checked = Boolean(cfg.compact_mode);
    $("ui-adv-params").checked = Boolean(cfg.show_advanced_params);

    const tbody = $("ui-tabs-editor-tbody");
    tbody.replaceChildren();
    (cfg.tabs || []).forEach((tab) => {
      const tr = document.createElement("tr");
      const tdId = document.createElement("td");
      tdId.textContent = `${tab.id} (${t(tab.label_key, tab.id)})`;

      const tdOrder = document.createElement("td");
      const inpOrder = document.createElement("input");
      inpOrder.type = "number";
      inpOrder.min = "1";
      inpOrder.max = "20";
      inpOrder.value = String(tab.order);
      inpOrder.setAttribute("data-tab-order", tab.id);
      tdOrder.appendChild(inpOrder);

      const tdVis = document.createElement("td");
      const inpVis = document.createElement("input");
      inpVis.type = "checkbox";
      inpVis.checked = tab.visible !== false;
      inpVis.setAttribute("data-tab-vis", tab.id);
      tdVis.appendChild(inpVis);

      tr.append(tdId, tdOrder, tdVis);
      tbody.appendChild(tr);
    });

    $("ui-raw-json").value = JSON.stringify(cfg, null, 2);
  }

  async function reloadUiConfigFromServer() {
    const res = await apiJson("/api/ui/config");
    applyUiConfig(res.config);
  }

  async function saveUiPayload(rawTextOrObj) {
    const feedback = $("ui-config-feedback");
    try {
      const body = typeof rawTextOrObj === "string" ? rawTextOrObj : JSON.stringify(rawTextOrObj);
      const res = await apiJson("/api/ui/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      });
      applyUiConfig(res.config);
      feedback.className = "";
      feedback.textContent = JSON.stringify(res, null, 2);
      showBanner(t("msg.ui_saved"), "success");
    } catch (err) {
      feedback.className = "";
      feedback.textContent = JSON.stringify(err.payload || { ok: false, error: err.message }, null, 2);
      await reloadUiConfigFromServer().catch(() => {});
      showBanner(`${t("msg.ui_rolled_back")} (${err.message})`, "error");
    }
  }

  function buildUiConfigFromForm() {
    const next = JSON.parse(JSON.stringify(state.uiConfig));
    next.app_title = $("ui-app-title").value.trim();
    next.theme = $("ui-theme").value;
    next.default_tab = $("ui-default-tab").value;
    next.compact_mode = $("ui-compact").checked;
    next.show_advanced_params = $("ui-adv-params").checked;
    next.defaults.video_preset = $("ui-default-preset").value;
    next.tabs = next.tabs.map((tab) => {
      const ordEl = document.querySelector(`[data-tab-order="${tab.id}"]`);
      const visEl = document.querySelector(`[data-tab-vis="${tab.id}"]`);
      return {
        ...tab,
        order: ordEl ? Number(ordEl.value || tab.order) : tab.order,
        visible: visEl ? visEl.checked : tab.visible,
      };
    });
    return next;
  }

  // --- DOCS VIEWER (SAFE DOM, NO innerHTML) ---
  async function loadDocsList() {
    try {
      const data = await apiJson("/api/docs");
      state.docsList = data.docs || [];
      const nav = $("docs-nav-list");
      nav.replaceChildren();
      state.docsList.forEach((doc) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn";
        btn.textContent = doc.title || doc.name;
        btn.addEventListener("click", () => loadDocContent(doc.name));
        nav.appendChild(btn);
      });
      if (state.docsList.length > 0) {
        await loadDocContent(state.docsList[0].name);
      }
    } catch (err) {
      showBanner(`Lỗi tải danh mục tài liệu: ${err.message}`, "error");
    }
  }

  async function loadDocContent(name) {
    try {
      const data = await apiJson(`/api/docs/${encodeURIComponent(name)}`);
      state.activeDocName = data.name;
      state.activeDocContent = data.content || "";
      renderSafeMarkdown(state.activeDocContent, $("docs-search").value.trim());
    } catch (err) {
      showBanner(`Lỗi mở tài liệu '${name}': ${err.message}`, "error");
    }
  }

  function renderSafeMarkdown(mdText, filterQuery = "") {
    const container = $("docs-viewer");
    container.replaceChildren();
    const lines = String(mdText || "").replace(/\r\n/g, "\n").split("\n");
    const q = filterQuery.toLowerCase();

    let inCode = false;
    let codeLines = [];
    let listEl = null;

    const flushList = () => {
      if (listEl) {
        container.appendChild(listEl);
        listEl = null;
      }
    };

    lines.forEach((line) => {
      if (line.trim().startsWith("```")) {
        flushList();
        if (inCode) {
          const pre = document.createElement("pre");
          const code = document.createElement("code");
          code.textContent = codeLines.join("\n");
          pre.appendChild(code);
          container.appendChild(pre);
          codeLines = [];
          inCode = false;
        } else {
          inCode = true;
        }
        return;
      }
      if (inCode) {
        codeLines.push(line);
        return;
      }

      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        return;
      }
      if (q && !trimmed.toLowerCase().includes(q) && !trimmed.startsWith("#")) {
        return;
      }

      if (trimmed.startsWith("### ")) {
        flushList();
        const h3 = document.createElement("h3");
        h3.textContent = trimmed.slice(4);
        container.appendChild(h3);
      } else if (trimmed.startsWith("## ")) {
        flushList();
        const h2 = document.createElement("h2");
        h2.textContent = trimmed.slice(3);
        container.appendChild(h2);
      } else if (trimmed.startsWith("# ")) {
        flushList();
        const h1 = document.createElement("h1");
        h1.textContent = trimmed.slice(2);
        container.appendChild(h1);
      } else if (trimmed.startsWith("> ")) {
        flushList();
        const bq = document.createElement("blockquote");
        bq.textContent = trimmed.slice(2);
        container.appendChild(bq);
      } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
        if (!listEl) listEl = document.createElement("ul");
        const li = document.createElement("li");
        li.textContent = trimmed.slice(2);
        listEl.appendChild(li);
      } else {
        flushList();
        const p = document.createElement("p");
        p.textContent = line;
        container.appendChild(p);
      }
    });
    flushList();
  }

  async function init() {
    try {
      const [locales, uiRes] = await Promise.all([
        apiJson("/locales/vi.json"),
        apiJson("/api/ui/config"),
      ]);
      state.locales = locales;
      applyUiConfig(uiRes.config);
      await refreshHealth();
    } catch (err) {
      showBanner(`Lỗi khởi tạo giao diện: ${err.message}`, "error");
    }

    document.querySelectorAll(".pill-btn[data-modality]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.modality = btn.getAttribute("data-modality");
        // Nano-style iterative Quick Image Edit (Before/After + Multi-turn)
    let lastQuickEditOutput = "";
    document.querySelectorAll(".qe-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if ($("qe-preset")) $("qe-preset").value = chip.dataset.preset || "cinematic_warm";
        if ($("qe-instruction")) $("qe-instruction").value = chip.dataset.instr || "";
      });
    });

    const btnQeRun = $("btn-qe-run");
    const btnQeCont = $("btn-qe-continue");
    if (btnQeRun) {
      btnQeRun.addEventListener("click", async () => {
        const src = ($("qe-source-path") && $("qe-source-path").value.trim()) || "";
        if (!src) {
          showBanner("Vui lòng nhập đường dẫn ảnh gốc (ví dụ: data/verified_raw/images/character/seed_img_char_expr_happy_1.jpg).", "error");
          return;
        }
        const instr = ($("qe-instruction") && $("qe-instruction").value.trim()) || "";
        const preset = ($("qe-preset") && $("qe-preset").value) || "cinematic_warm";
        showBanner("Đang chỉnh sửa ảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/quick-edit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_image: src, instruction: instr, style_preset: preset }),
          });
          lastQuickEditOutput = res.output_path || "";
          const grid = $("qe-compare-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["TRƯỚC (Ảnh gốc)", res.before_url],
              [`SAU (${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnQeCont && lastQuickEditOutput) btnQeCont.classList.remove("hidden");
          showBanner("Chỉnh sửa ảnh thành công! Bạn có thể bấm 'Chỉnh sửa tiếp ảnh này' để sửa lượt tiếp theo.", "success");
        } catch (err) {
          showBanner(`Lỗi chỉnh sửa ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnQeCont) {
      btnQeCont.addEventListener("click", () => {
        if (lastQuickEditOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastQuickEditOutput;
          showBanner("Đã chuyển ảnh kết quả làm ảnh đầu vào cho lượt chỉnh sửa tiếp theo!", "success");
        }
      });
    }

    // Character + Scenery Compose
    let lastComposedOutput = "";
    const btnCmpRun = $("btn-cmp-run");
    const btnCmpToQe = $("btn-cmp-to-qe");
    if (btnCmpRun) {
      btnCmpRun.addEventListener("click", async () => {
        const charPath = ($("cmp-char-path") && $("cmp-char-path").value.trim()) || "";
        const scenPath = ($("cmp-scen-path") && $("cmp-scen-path").value.trim()) || "";
        if (!charPath || !scenPath) {
          showBanner("Vui lòng nhập đủ đường dẫn ảnh nhân vật và ảnh phong cảnh.", "error");
          return;
        }
        const depth = ($("cmp-depth") && $("cmp-depth").value) || "mid";
        const matchLighting = $("cmp-match-light") ? $("cmp-match-light").checked : true;
        showBanner("Đang ghép nhân vật vào phong cảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/compose", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              character_image: charPath,
              scenery_image: scenPath,
              depth,
              match_lighting: matchLighting,
            }),
          });
          lastComposedOutput = res.output_path || "";
          const grid = $("cmp-preview-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["Nhân vật gốc", res.character_url],
              ["Phong cảnh gốc", res.scenery_url],
              [`Ảnh ghép (${res.depth}, ${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnCmpToQe && lastComposedOutput) btnCmpToQe.classList.remove("hidden");
          showBanner("Ghép nhân vật + phong cảnh thành công!", "success");
        } catch (err) {
          showBanner(`Lỗi ghép ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnCmpToQe) {
      btnCmpToQe.addEventListener("click", () => {
        if (lastComposedOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastComposedOutput;
          showBanner("Đã đưa ảnh ghép sang khung Chỉnh Sửa Nhanh ở trên!", "success");
        }
      });
    }

    // Commercial 3-pillar lock: hide technical tabs behind PIN until unlocked
    const TECH_TABS = new Set(["frames", "sources", "train", "ops", "docs"]);
    let adminUnlocked = sessionStorage.getItem("studio_admin_unlocked") === "1";

    function applyAdminLockVisibility() {
      const btnLock = $("btn-admin-lock");
      TECH_TABS.forEach((tid) => {
        const tabBtn = document.getElementById(`tab-btn-${tid}`);
        if (tabBtn) tabBtn.style.display = adminUnlocked ? "" : "none";
      });
      if (!adminUnlocked && state.activeTab && TECH_TABS.has(state.activeTab)) {
        const studioBtn = document.getElementById("tab-btn-studio");
        if (studioBtn) studioBtn.click();
      }
      if (btnLock) {
        btnLock.textContent = adminUnlocked ? "🔓 Khóa kỹ thuật" : "🔒 Kỹ thuật";
      }
      const btnChgPin = $("btn-change-pin");
      if (btnChgPin) btnChgPin.classList.toggle("hidden", !adminUnlocked);
    }

    // Unified Internal Token Wallet (LMS-TOKEN)
    async function refreshTokenBadge() {
      try {
        const w = await apiJson("/api/ops/tokens");
        if ($("badge-tokens")) {
          $("badge-tokens").textContent = `Token: ${w.balance} ${w.unit || "LMS-TOKEN"}`;
        }
      } catch (_) {}
    }
    refreshTokenBadge();

    const btnMintTok = $("btn-mint-token");
    if (btnMintTok) {
      btnMintTok.addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/ops/tokens/mint", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ amount: 1000 }),
          });
          if ($("badge-tokens")) {
            $("badge-tokens").textContent = `Token: ${res.balance} ${res.unit || "LMS-TOKEN"}`;
          }
          showBanner(`Đã cấp & nạp +${res.added_amount} ${res.unit}! Mã Token: ${res.minted_code} (Số dư: ${res.balance})`, "success");
        } catch (err) {
          showBanner(`Lỗi cấp Token: ${err.message}`, "error");
        }
      });
    }

    const btnAdminLock = $("btn-admin-lock");
    if (btnAdminLock) {
      btnAdminLock.addEventListener("click", async () => {
        if (adminUnlocked) {
          adminUnlocked = false;
          sessionStorage.removeItem("studio_admin_unlocked");
          applyAdminLockVisibility();
          showBanner("Đã khóa khu vực kỹ thuật — chỉ hiển thị 3 mục chính (Ảnh / Video / Âm nhạc).", "success");
          return;
        }
        const entered = window.prompt("Nhập mã khóa PIN kỹ thuật viên (mặc định lần đầu: 1234):", "");
        if (entered === null) return;
        try {
          const chk = await apiJson("/api/ops/pin/verify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pin: entered.trim() }),
          });
          if (chk.ok) {
            adminUnlocked = true;
            sessionStorage.setItem("studio_admin_unlocked", "1");
            applyAdminLockVisibility();
            showBanner("Đã mở khóa khu vực Kỹ thuật viên (bạn có thể bấm 'Đổi PIN' để lưu tệp mật khẩu cục bộ).", "success");
          }
        } catch (_) {
          showBanner("Sai mã khóa PIN! Khu vực kỹ thuật vẫn được bảo vệ.", "error");
        }
      });
    }

    const btnChangePin = $("btn-change-pin");
    if (btnChangePin) {
      btnChangePin.addEventListener("click", async () => {
        const curPin = window.prompt("Nhập mã PIN hiện tại:", "");
        if (curPin === null) return;
        const newPin = window.prompt("Nhập mã PIN mới (tối thiểu 4 ký tự — sẽ lưu băm SHA-256 ra tệp cục bộ, không lên GitHub):", "");
        if (newPin === null) return;
        try {
          const res = await apiJson("/api/ops/pin/change", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ current_pin: curPin.trim(), new_pin: newPin.trim() }),
          });
          showBanner(`Đã đổi mã PIN và lưu an toàn vào tệp cục bộ: ${res.saved_path} (đã chặn đẩy lên GitHub).`, "success");
        } catch (err) {
          showBanner(`Lỗi đổi mã PIN: ${err.message}`, "error");
        }
      });
    }
    setTimeout(applyAdminLockVisibility, 150);

    updateStudioVisibility();
      });
    });

    document.querySelectorAll('input[name="dual-mode"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        state.dualMode = radio.value;
        // Nano-style iterative Quick Image Edit (Before/After + Multi-turn)
    let lastQuickEditOutput = "";
    document.querySelectorAll(".qe-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if ($("qe-preset")) $("qe-preset").value = chip.dataset.preset || "cinematic_warm";
        if ($("qe-instruction")) $("qe-instruction").value = chip.dataset.instr || "";
      });
    });

    const btnQeRun = $("btn-qe-run");
    const btnQeCont = $("btn-qe-continue");
    if (btnQeRun) {
      btnQeRun.addEventListener("click", async () => {
        const src = ($("qe-source-path") && $("qe-source-path").value.trim()) || "";
        if (!src) {
          showBanner("Vui lòng nhập đường dẫn ảnh gốc (ví dụ: data/verified_raw/images/character/seed_img_char_expr_happy_1.jpg).", "error");
          return;
        }
        const instr = ($("qe-instruction") && $("qe-instruction").value.trim()) || "";
        const preset = ($("qe-preset") && $("qe-preset").value) || "cinematic_warm";
        showBanner("Đang chỉnh sửa ảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/quick-edit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_image: src, instruction: instr, style_preset: preset }),
          });
          lastQuickEditOutput = res.output_path || "";
          const grid = $("qe-compare-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["TRƯỚC (Ảnh gốc)", res.before_url],
              [`SAU (${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnQeCont && lastQuickEditOutput) btnQeCont.classList.remove("hidden");
          showBanner("Chỉnh sửa ảnh thành công! Bạn có thể bấm 'Chỉnh sửa tiếp ảnh này' để sửa lượt tiếp theo.", "success");
        } catch (err) {
          showBanner(`Lỗi chỉnh sửa ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnQeCont) {
      btnQeCont.addEventListener("click", () => {
        if (lastQuickEditOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastQuickEditOutput;
          showBanner("Đã chuyển ảnh kết quả làm ảnh đầu vào cho lượt chỉnh sửa tiếp theo!", "success");
        }
      });
    }

    // Character + Scenery Compose
    let lastComposedOutput = "";
    const btnCmpRun = $("btn-cmp-run");
    const btnCmpToQe = $("btn-cmp-to-qe");
    if (btnCmpRun) {
      btnCmpRun.addEventListener("click", async () => {
        const charPath = ($("cmp-char-path") && $("cmp-char-path").value.trim()) || "";
        const scenPath = ($("cmp-scen-path") && $("cmp-scen-path").value.trim()) || "";
        if (!charPath || !scenPath) {
          showBanner("Vui lòng nhập đủ đường dẫn ảnh nhân vật và ảnh phong cảnh.", "error");
          return;
        }
        const depth = ($("cmp-depth") && $("cmp-depth").value) || "mid";
        const matchLighting = $("cmp-match-light") ? $("cmp-match-light").checked : true;
        showBanner("Đang ghép nhân vật vào phong cảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/compose", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              character_image: charPath,
              scenery_image: scenPath,
              depth,
              match_lighting: matchLighting,
            }),
          });
          lastComposedOutput = res.output_path || "";
          const grid = $("cmp-preview-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["Nhân vật gốc", res.character_url],
              ["Phong cảnh gốc", res.scenery_url],
              [`Ảnh ghép (${res.depth}, ${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnCmpToQe && lastComposedOutput) btnCmpToQe.classList.remove("hidden");
          showBanner("Ghép nhân vật + phong cảnh thành công!", "success");
        } catch (err) {
          showBanner(`Lỗi ghép ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnCmpToQe) {
      btnCmpToQe.addEventListener("click", () => {
        if (lastComposedOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastComposedOutput;
          showBanner("Đã đưa ảnh ghép sang khung Chỉnh Sửa Nhanh ở trên!", "success");
        }
      });
    }

    // Commercial 3-pillar lock: hide technical tabs behind PIN until unlocked
    const TECH_TABS = new Set(["frames", "sources", "train", "ops", "docs"]);
    let adminUnlocked = sessionStorage.getItem("studio_admin_unlocked") === "1";

    function applyAdminLockVisibility() {
      const btnLock = $("btn-admin-lock");
      TECH_TABS.forEach((tid) => {
        const tabBtn = document.getElementById(`tab-btn-${tid}`);
        if (tabBtn) tabBtn.style.display = adminUnlocked ? "" : "none";
      });
      if (!adminUnlocked && state.activeTab && TECH_TABS.has(state.activeTab)) {
        const studioBtn = document.getElementById("tab-btn-studio");
        if (studioBtn) studioBtn.click();
      }
      if (btnLock) {
        btnLock.textContent = adminUnlocked ? "🔓 Khóa kỹ thuật" : "🔒 Kỹ thuật";
      }
      const btnChgPin = $("btn-change-pin");
      if (btnChgPin) btnChgPin.classList.toggle("hidden", !adminUnlocked);
    }

    // Unified Internal Token Wallet (LMS-TOKEN)
    async function refreshTokenBadge() {
      try {
        const w = await apiJson("/api/ops/tokens");
        if ($("badge-tokens")) {
          $("badge-tokens").textContent = `Token: ${w.balance} ${w.unit || "LMS-TOKEN"}`;
        }
      } catch (_) {}
    }
    refreshTokenBadge();

    const btnMintTok = $("btn-mint-token");
    if (btnMintTok) {
      btnMintTok.addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/ops/tokens/mint", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ amount: 1000 }),
          });
          if ($("badge-tokens")) {
            $("badge-tokens").textContent = `Token: ${res.balance} ${res.unit || "LMS-TOKEN"}`;
          }
          showBanner(`Đã cấp & nạp +${res.added_amount} ${res.unit}! Mã Token: ${res.minted_code} (Số dư: ${res.balance})`, "success");
        } catch (err) {
          showBanner(`Lỗi cấp Token: ${err.message}`, "error");
        }
      });
    }

    const btnAdminLock = $("btn-admin-lock");
    if (btnAdminLock) {
      btnAdminLock.addEventListener("click", async () => {
        if (adminUnlocked) {
          adminUnlocked = false;
          sessionStorage.removeItem("studio_admin_unlocked");
          applyAdminLockVisibility();
          showBanner("Đã khóa khu vực kỹ thuật — chỉ hiển thị 3 mục chính (Ảnh / Video / Âm nhạc).", "success");
          return;
        }
        const entered = window.prompt("Nhập mã khóa PIN kỹ thuật viên (mặc định lần đầu: 1234):", "");
        if (entered === null) return;
        try {
          const chk = await apiJson("/api/ops/pin/verify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pin: entered.trim() }),
          });
          if (chk.ok) {
            adminUnlocked = true;
            sessionStorage.setItem("studio_admin_unlocked", "1");
            applyAdminLockVisibility();
            showBanner("Đã mở khóa khu vực Kỹ thuật viên (bạn có thể bấm 'Đổi PIN' để lưu tệp mật khẩu cục bộ).", "success");
          }
        } catch (_) {
          showBanner("Sai mã khóa PIN! Khu vực kỹ thuật vẫn được bảo vệ.", "error");
        }
      });
    }

    const btnChangePin = $("btn-change-pin");
    if (btnChangePin) {
      btnChangePin.addEventListener("click", async () => {
        const curPin = window.prompt("Nhập mã PIN hiện tại:", "");
        if (curPin === null) return;
        const newPin = window.prompt("Nhập mã PIN mới (tối thiểu 4 ký tự — sẽ lưu băm SHA-256 ra tệp cục bộ, không lên GitHub):", "");
        if (newPin === null) return;
        try {
          const res = await apiJson("/api/ops/pin/change", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ current_pin: curPin.trim(), new_pin: newPin.trim() }),
          });
          showBanner(`Đã đổi mã PIN và lưu an toàn vào tệp cục bộ: ${res.saved_path} (đã chặn đẩy lên GitHub).`, "success");
        } catch (err) {
          showBanner(`Lỗi đổi mã PIN: ${err.message}`, "error");
        }
      });
    }
    setTimeout(applyAdminLockVisibility, 150);

    updateStudioVisibility();
      });
    });

    $("form-image").addEventListener("submit", submitImageForm);
    $("form-video").addEventListener("submit", submitVideoForm);
    $("form-music").addEventListener("submit", submitMusicForm);

    $("btn-theme-toggle").addEventListener("click", () => {
      if (!state.uiConfig) return;
      const next = JSON.parse(JSON.stringify(state.uiConfig));
      next.theme = next.theme === "dark" ? "light" : "dark";
      saveUiPayload(next);
    });
    $("btn-quick-reset-ui").addEventListener("click", () => saveUiPayload({ reset_default: true }));

    $("btn-load-projects").addEventListener("click", loadProjectsList);
    $("frames-project-select").addEventListener("change", (e) => {
      if (e.target.value) {
        $("frames-project-id").value = e.target.value;
        loadProjectFrames(e.target.value);
      }
    });
    $("btn-load-frames").addEventListener("click", () => loadProjectFrames());
    $("btn-render-frames").addEventListener("click", () => {
      editFrameAction({
        action: "render",
        preset: $("render-preset").value || null,
        fps: $("render-fps").value ? Number($("render-fps").value) : null,
        audio_path: $("render-audio").value.trim() || null,
        high_quality: $("render-hq").checked,
        force_fallback: $("render-fallback").checked,
      });
    });

    $("btn-dlg-replace-cancel").addEventListener("click", () => $("dlg-replace-frame").close());
    $("btn-dlg-replace-confirm").addEventListener("click", async () => {
      const idx = state.replaceTargetIndex;
      const fileInput = $("dlg-replace-file");
      const pathVal = $("dlg-replace-path").value.trim();
      $("dlg-replace-frame").close();
      if (fileInput.files && fileInput.files.length > 0) {
        const fd = new FormData();
        fd.append("action", "replace");
        fd.append("index", String(idx));
        fd.append("image", fileInput.files[0]);
        await editFrameAction(null, fd);
      } else if (pathVal) {
        await editFrameAction({ action: "replace", index: idx, image_path: pathVal });
      }
    });

    $("btn-refresh-sources").addEventListener("click", loadSources);
    $("btn-verify-sources").addEventListener("click", verifySourcesOffline);
    const btnExportOverview = $("btn-export-overview-md");
    if (btnExportOverview) {
      btnExportOverview.addEventListener("click", async () => {
        showBanner("Đang xuất Bảng Tổng Hợp Nguồn & Trọng Số tiếng Việt...");
        try {
          const res = await apiJson("/api/summary/export-md", { method: "POST" });
          showBanner(`Đã xuất báo cáo thành công tại: ${res.path}`, "success");
        } catch (err) {
          showBanner(`Lỗi xuất báo cáo: ${err.message}`, "error");
        }
      });
    }
    $("compare-version-select").addEventListener("change", (e) => renderComparisonTable(e.target.value));
    $("form-train").addEventListener("submit", submitTrainForm);

    $("btn-create-backup").addEventListener("click", createBackup);
    $("btn-restore-dry-run").addEventListener("click", () => runRestore(true));
    $("btn-restore-apply").addEventListener("click", () => {
      const arch = $("restore-archive-path").value.trim();
      if (!arch) {
        showBanner("Vui lòng nhập đường dẫn tệp .zip trước khi khôi phục.", "error");
        return;
      }
      $("dlg-restore-archive-label").textContent = arch;
      $("dlg-confirm-restore").showModal();
    });
    $("btn-dlg-restore-cancel").addEventListener("click", () => $("dlg-confirm-restore").close());
    $("btn-dlg-restore-confirm").addEventListener("click", () => {
      $("dlg-confirm-restore").close();
      runRestore(false);
    });

    $("btn-ui-save-form").addEventListener("click", () => saveUiPayload(buildUiConfigFromForm()));
    $("btn-ui-reset").addEventListener("click", () => saveUiPayload({ reset_default: true }));
    $("btn-ui-save-json").addEventListener("click", () => saveUiPayload($("ui-raw-json").value));
    $("btn-ui-test-invalid").addEventListener("click", () => {
      const badJson = JSON.stringify({ theme: "invalid_neon_theme", broken: true }, null, 2);
      $("ui-raw-json").value = badJson;
      saveUiPayload(badJson);
    });

    $("docs-search").addEventListener("input", (e) => {
      renderSafeMarkdown(state.activeDocContent, e.target.value.trim());
    });

    // Multi-language offline auto-detect & selector
    async function applyLocalePack(langChoice) {
      const supported = ["vi", "en", "ja", "ko", "zh"];
      let lang = langChoice;
      if (!lang || lang === "auto") {
        const nav = (navigator.language || "vi").toLowerCase().slice(0, 2);
        lang = supported.includes(nav) ? nav : "vi";
      }
      if (!supported.includes(lang)) lang = "vi";
      try {
        const resp = await fetch(`/locales/${lang}.json`);
        if (!resp.ok) return;
        const pack = await resp.json();
        if (pack.app_title && $("app-title")) $("app-title").textContent = pack.app_title;
        if (pack.subtitle && $("app-subtitle")) $("app-subtitle").textContent = pack.subtitle;
        if (pack.tabs) {
          Object.entries(pack.tabs).forEach(([tabId, label]) => {
            const btn = document.getElementById(`tab-btn-${tabId}`);
            if (btn) btn.textContent = label;
          });
        }
        if (pack.update && pack.update.check_btn && $("btn-check-update")) {
          $("btn-check-update").textContent = pack.update.check_btn;
        }
        document.documentElement.lang = lang;
      } catch (_) {}
    }

    const langSel = $("lang-selector");
    if (langSel) {
      const savedLang = localStorage.getItem("studio_lang") || "auto";
      langSel.value = savedLang;
      applyLocalePack(savedLang);
      langSel.addEventListener("change", (e) => {
        const chosen = e.target.value;
        localStorage.setItem("studio_lang", chosen);
        applyLocalePack(chosen);
      });
    }

    const btnUpdate = $("btn-check-update");
    if (btnUpdate) {
      btnUpdate.addEventListener("click", async () => {
        const allow = window.confirm(
          "Bạn có cho phép App kết nối mạng (GitHub) để kiểm tra bản cập nhật mới không?\n(Mặc định App luôn chạy 100% ngoại tuyến.)"
        );
        if (!allow) return;
        showBanner("Đang kiểm tra bản cập nhật mới...");
        try {
          const chk = await apiJson("/api/ops/update/check", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ allow_network: true, auto_update_on_idle: true }),
          });
          if (!chk.update_available) {
            showBanner(`App đang ở phiên bản mới nhất (${chk.local_commit || "main"}).`, "success");
          } else {
            const doApply = window.confirm(
              `Có ${chk.behind_count} bản cập nhật mới (${chk.local_commit} -> ${chk.remote_commit}).\nBạn muốn cập nhật ngay bây giờ không? (Nếu chọn Hủy, App sẽ ghi nhớ để cập nhật sau khi bạn hoàn thành công việc.)`
            );
            if (doApply) {
              const applied = await apiJson("/api/ops/update/apply", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ user_approved: true }),
              });
              showBanner(`Đã cập nhật thành công lên ${applied.local_commit || "mới nhất"}! Hãy mở lại App để áp dụng.`, "success");
            } else {
              showBanner("Đã ghi nhớ bản cập nhật — sẽ tự động áp dụng khi bạn dừng hẳn công việc.", "success");
            }
          }
        } catch (err) {
          showBanner(`Lỗi kiểm tra cập nhật: ${err.message}`, "error");
        }
      });
    }

    // Nano-style iterative Quick Image Edit (Before/After + Multi-turn)
    let lastQuickEditOutput = "";
    document.querySelectorAll(".qe-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        if ($("qe-preset")) $("qe-preset").value = chip.dataset.preset || "cinematic_warm";
        if ($("qe-instruction")) $("qe-instruction").value = chip.dataset.instr || "";
      });
    });

    const btnQeRun = $("btn-qe-run");
    const btnQeCont = $("btn-qe-continue");
    if (btnQeRun) {
      btnQeRun.addEventListener("click", async () => {
        const src = ($("qe-source-path") && $("qe-source-path").value.trim()) || "";
        if (!src) {
          showBanner("Vui lòng nhập đường dẫn ảnh gốc (ví dụ: data/verified_raw/images/character/seed_img_char_expr_happy_1.jpg).", "error");
          return;
        }
        const instr = ($("qe-instruction") && $("qe-instruction").value.trim()) || "";
        const preset = ($("qe-preset") && $("qe-preset").value) || "cinematic_warm";
        showBanner("Đang chỉnh sửa ảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/quick-edit", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_image: src, instruction: instr, style_preset: preset }),
          });
          lastQuickEditOutput = res.output_path || "";
          const grid = $("qe-compare-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["TRƯỚC (Ảnh gốc)", res.before_url],
              [`SAU (${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnQeCont && lastQuickEditOutput) btnQeCont.classList.remove("hidden");
          showBanner("Chỉnh sửa ảnh thành công! Bạn có thể bấm 'Chỉnh sửa tiếp ảnh này' để sửa lượt tiếp theo.", "success");
        } catch (err) {
          showBanner(`Lỗi chỉnh sửa ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnQeCont) {
      btnQeCont.addEventListener("click", () => {
        if (lastQuickEditOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastQuickEditOutput;
          showBanner("Đã chuyển ảnh kết quả làm ảnh đầu vào cho lượt chỉnh sửa tiếp theo!", "success");
        }
      });
    }

    // Character + Scenery Compose
    let lastComposedOutput = "";
    const btnCmpRun = $("btn-cmp-run");
    const btnCmpToQe = $("btn-cmp-to-qe");
    if (btnCmpRun) {
      btnCmpRun.addEventListener("click", async () => {
        const charPath = ($("cmp-char-path") && $("cmp-char-path").value.trim()) || "";
        const scenPath = ($("cmp-scen-path") && $("cmp-scen-path").value.trim()) || "";
        if (!charPath || !scenPath) {
          showBanner("Vui lòng nhập đủ đường dẫn ảnh nhân vật và ảnh phong cảnh.", "error");
          return;
        }
        const depth = ($("cmp-depth") && $("cmp-depth").value) || "mid";
        const matchLighting = $("cmp-match-light") ? $("cmp-match-light").checked : true;
        showBanner("Đang ghép nhân vật vào phong cảnh ngoại tuyến...");
        try {
          const res = await apiJson("/api/image/compose", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              character_image: charPath,
              scenery_image: scenPath,
              depth,
              match_lighting: matchLighting,
            }),
          });
          lastComposedOutput = res.output_path || "";
          const grid = $("cmp-preview-grid");
          if (grid) {
            grid.replaceChildren();
            [
              ["Nhân vật gốc", res.character_url],
              ["Phong cảnh gốc", res.scenery_url],
              [`Ảnh ghép (${res.depth}, ${res.width}x${res.height})`, res.after_url],
            ].forEach(([label, url]) => {
              const box = document.createElement("div");
              box.className = "preview-item";
              const cap = document.createElement("div");
              cap.className = "muted";
              cap.textContent = label;
              const img = document.createElement("img");
              img.src = url;
              img.alt = label;
              img.style.maxWidth = "100%";
              box.append(cap, img);
              grid.appendChild(box);
            });
          }
          if (btnCmpToQe && lastComposedOutput) btnCmpToQe.classList.remove("hidden");
          showBanner("Ghép nhân vật + phong cảnh thành công!", "success");
        } catch (err) {
          showBanner(`Lỗi ghép ảnh: ${err.message}`, "error");
        }
      });
    }
    if (btnCmpToQe) {
      btnCmpToQe.addEventListener("click", () => {
        if (lastComposedOutput && $("qe-source-path")) {
          $("qe-source-path").value = lastComposedOutput;
          showBanner("Đã đưa ảnh ghép sang khung Chỉnh Sửa Nhanh ở trên!", "success");
        }
      });
    }

    // Commercial 3-pillar lock: hide technical tabs behind PIN until unlocked
    const TECH_TABS = new Set(["frames", "sources", "train", "ops", "docs"]);
    let adminUnlocked = sessionStorage.getItem("studio_admin_unlocked") === "1";

    function applyAdminLockVisibility() {
      const btnLock = $("btn-admin-lock");
      TECH_TABS.forEach((tid) => {
        const tabBtn = document.getElementById(`tab-btn-${tid}`);
        if (tabBtn) tabBtn.style.display = adminUnlocked ? "" : "none";
      });
      if (!adminUnlocked && state.activeTab && TECH_TABS.has(state.activeTab)) {
        const studioBtn = document.getElementById("tab-btn-studio");
        if (studioBtn) studioBtn.click();
      }
      if (btnLock) {
        btnLock.textContent = adminUnlocked ? "🔓 Khóa kỹ thuật" : "🔒 Kỹ thuật";
      }
      const btnChgPin = $("btn-change-pin");
      if (btnChgPin) btnChgPin.classList.toggle("hidden", !adminUnlocked);
    }

    // Unified Internal Token Wallet (LMS-TOKEN)
    async function refreshTokenBadge() {
      try {
        const w = await apiJson("/api/ops/tokens");
        if ($("badge-tokens")) {
          $("badge-tokens").textContent = `Token: ${w.balance} ${w.unit || "LMS-TOKEN"}`;
        }
      } catch (_) {}
    }
    refreshTokenBadge();

    const btnMintTok = $("btn-mint-token");
    if (btnMintTok) {
      btnMintTok.addEventListener("click", async () => {
        try {
          const res = await apiJson("/api/ops/tokens/mint", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ amount: 1000 }),
          });
          if ($("badge-tokens")) {
            $("badge-tokens").textContent = `Token: ${res.balance} ${res.unit || "LMS-TOKEN"}`;
          }
          showBanner(`Đã cấp & nạp +${res.added_amount} ${res.unit}! Mã Token: ${res.minted_code} (Số dư: ${res.balance})`, "success");
        } catch (err) {
          showBanner(`Lỗi cấp Token: ${err.message}`, "error");
        }
      });
    }

    const btnAdminLock = $("btn-admin-lock");
    if (btnAdminLock) {
      btnAdminLock.addEventListener("click", async () => {
        if (adminUnlocked) {
          adminUnlocked = false;
          sessionStorage.removeItem("studio_admin_unlocked");
          applyAdminLockVisibility();
          showBanner("Đã khóa khu vực kỹ thuật — chỉ hiển thị 3 mục chính (Ảnh / Video / Âm nhạc).", "success");
          return;
        }
        const entered = window.prompt("Nhập mã khóa PIN kỹ thuật viên (mặc định lần đầu: 1234):", "");
        if (entered === null) return;
        try {
          const chk = await apiJson("/api/ops/pin/verify", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pin: entered.trim() }),
          });
          if (chk.ok) {
            adminUnlocked = true;
            sessionStorage.setItem("studio_admin_unlocked", "1");
            applyAdminLockVisibility();
            showBanner("Đã mở khóa khu vực Kỹ thuật viên (bạn có thể bấm 'Đổi PIN' để lưu tệp mật khẩu cục bộ).", "success");
          }
        } catch (_) {
          showBanner("Sai mã khóa PIN! Khu vực kỹ thuật vẫn được bảo vệ.", "error");
        }
      });
    }

    const btnChangePin = $("btn-change-pin");
    if (btnChangePin) {
      btnChangePin.addEventListener("click", async () => {
        const curPin = window.prompt("Nhập mã PIN hiện tại:", "");
        if (curPin === null) return;
        const newPin = window.prompt("Nhập mã PIN mới (tối thiểu 4 ký tự — sẽ lưu băm SHA-256 ra tệp cục bộ, không lên GitHub):", "");
        if (newPin === null) return;
        try {
          const res = await apiJson("/api/ops/pin/change", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ current_pin: curPin.trim(), new_pin: newPin.trim() }),
          });
          showBanner(`Đã đổi mã PIN và lưu an toàn vào tệp cục bộ: ${res.saved_path} (đã chặn đẩy lên GitHub).`, "success");
        } catch (err) {
          showBanner(`Lỗi đổi mã PIN: ${err.message}`, "error");
        }
      });
    }
    setTimeout(applyAdminLockVisibility, 150);

    updateStudioVisibility();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
