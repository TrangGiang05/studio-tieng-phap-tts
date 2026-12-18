(() => {
  const PIN_STORAGE_KEY = "studio_tieng_phap_pin";

  const dialogueInput = document.getElementById("dialogueInput");
  const charCounter = document.getElementById("charCounter");
  const clearBtn = document.getElementById("clearBtn");
  const levelSelect = document.getElementById("levelSelect");
  const speedSelect = document.getElementById("speedSelect");
  const toneSelect = document.getElementById("toneSelect");
  const modeSelect = document.getElementById("modeSelect");
  const skipTitleToggle = document.getElementById("skipTitleToggle");
  const normalModeBtn = document.getElementById("normalModeBtn");
  const proModeBtn = document.getElementById("proModeBtn");

  const generateBtn = document.getElementById("generateBtn");
  const generateIcon = document.getElementById("generateIcon");
  const generateLabel = document.getElementById("generateLabel");
  const statusBox = document.getElementById("statusBox");
  const statusMsg = document.getElementById("statusMsg");
  const quotaFallbackRow = document.getElementById("quotaFallbackRow");
  const switchToNormalBtn = document.getElementById("switchToNormalBtn");
  const catMascot = document.getElementById("catMascot");

  const playerBar = document.getElementById("playerBar");
  const audioEl = document.getElementById("audioElement");
  const playToggleBtn = document.getElementById("playToggleBtn");
  const playIcon = document.getElementById("playIcon");
  const pauseIcon = document.getElementById("pauseIcon");
  const timeDisplay = document.getElementById("timeDisplay");
  const seekRange = document.getElementById("seekRange");
  const muteBtn = document.getElementById("muteBtn");
  const volOnIcon = document.getElementById("volOnIcon");
  const volOffIcon = document.getElementById("volOffIcon");
  const downloadBtn = document.getElementById("downloadBtn");

  const castPanel = document.getElementById("castPanel");
  const castMeta = document.getElementById("castMeta");
  const sceneSummary = document.getElementById("sceneSummary");
  const speakerList = document.getElementById("speakerList");
  const regenVoiceBtn = document.getElementById("regenVoiceBtn");

  const infoBtn = document.getElementById("infoBtn");
  const infoDialog = document.getElementById("infoDialog");
  const pinDialog = document.getElementById("pinDialog");
  const pinForm = document.getElementById("pinForm");
  const pinInput = document.getElementById("pinInput");
  const pinError = document.getElementById("pinError");

  let availableVoices = [];
  let passcodeRequired = false;
  let savedPin = localStorage.getItem(PIN_STORAGE_KEY) || "";
  let isGenerating = false;
  let selectedTtsModel = "gemini-3.8-flash-lite-tts";
  let lastUsedOverrides = false;
  let currentAudioId = null;
  let currentAudioMeta = null;

  // Fallback light-dismiss cho trình duyệt chưa hỗ trợ <dialog closedby="any"> (như Safari cũ)
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dlg.addEventListener("pointerdown", (e) => {
        pressedOutside = isOutside(e, dlg);
      });
      dlg.addEventListener("pointerup", (e) => {
        if (pressedOutside && isOutside(e, dlg)) {
          dlg.close();
        }
      });
    }
  }

  function formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  }

  function updateCharCounter() {
    charCounter.textContent = `${dialogueInput.value.length} / 3000`;
  }

  function showStatus(text, type = "info", showQuotaFallback = false) {
    statusMsg.textContent = text;
    statusMsg.className = `status-msg is-${type}`;
    quotaFallbackRow.hidden = !showQuotaFallback;
    statusBox.hidden = false;
  }

  function hideStatus() {
    statusBox.hidden = true;
    quotaFallbackRow.hidden = true;
  }

  function setQualityMode(modelName) {
    selectedTtsModel = modelName;
    const isPro = modelName === "gemini-3.8-flash-tts";
    normalModeBtn.classList.toggle("is-active", !isPro);
    normalModeBtn.setAttribute("aria-pressed", String(!isPro));
    proModeBtn.classList.toggle("is-active", isPro);
    proModeBtn.setAttribute("aria-pressed", String(isPro));
  }

  function setBusy(busy) {
    isGenerating = busy;
    generateBtn.disabled = busy;
    regenVoiceBtn.disabled = busy;
    if (busy) {
      generateIcon.textContent = "⏳";
      generateLabel.textContent = "Mèo đang thu âm...";
      catMascot.classList.add("is-vibing");
    } else {
      generateIcon.textContent = "▶";
      generateLabel.textContent = "Tạo & Nghe Audio";
      if (audioEl.paused) {
        catMascot.classList.remove("is-vibing");
      }
    }
  }

  function updateSeekVisual() {
    const duration = audioEl.duration || 0;
    const current = audioEl.currentTime || 0;
    const pct = duration > 0 ? Math.min(100, (current / duration) * 100) : 0;
    seekRange.value = String(pct);
    seekRange.style.setProperty("--progress", `${pct}%`);
    timeDisplay.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
  }

  function updatePlayButtonUI() {
    const playing = !audioEl.paused && !audioEl.ended;
    playIcon.hidden = playing;
    pauseIcon.hidden = !playing;
    if (playing || isGenerating) {
      catMascot.classList.add("is-vibing");
    } else {
      catMascot.classList.remove("is-vibing");
    }
  }

  function parseListenMode() {
    const val = modeSelect.value;
    if (val.startsWith("delf-")) {
      return {
        delf_mode: true,
        delf_pause_sec: Number(val.split("-")[1]) || 6,
      };
    }
    return { delf_mode: false, delf_pause_sec: 6 };
  }

  function collectVoiceOverrides() {
    const overrides = {};
    const selects = speakerList.querySelectorAll("select[data-speaker]");
    for (const sel of selects) {
      const speaker = sel.getAttribute("data-speaker");
      if (speaker && sel.value) {
        overrides[speaker] = sel.value;
      }
    }
    return overrides;
  }

  function formatSpeedLabel(speedVal) {
    const num = Number(speedVal);
    return `${Number.isInteger(num) ? num.toFixed(1) : num.toString()}x`;
  }

  function renderCast(data, usedModel, speedVal) {
    sceneSummary.textContent = data.scene_summary || "";
    const modeTag = data.delf_mode ? "DELF 2 lần" : "1 lần";
    const qualityTag = usedModel === "gemini-3.8-flash-tts" ? "Pro ✨" : "Normal";
    const speedTag = formatSpeedLabel(speedVal);
    castMeta.textContent = `${data.duration_sec}s · ${speedTag} · ${modeTag} · ${qualityTag}`;

    speakerList.innerHTML = "";
    for (const sp of data.speakers || []) {
      const card = document.createElement("div");
      card.className = "speaker-item";

      const info = document.createElement("div");
      info.className = "speaker-info";

      const nameEl = document.createElement("span");
      nameEl.className = "speaker-name";
      nameEl.textContent = sp.name;

      const roleEl = document.createElement("span");
      roleEl.className = "speaker-role";
      roleEl.textContent = sp.role_summary || "";

      info.append(nameEl, roleEl);

      const select = document.createElement("select");
      select.className = "pill-select speaker-voice-select";
      select.setAttribute("data-speaker", sp.name);
      select.setAttribute("aria-label", `Chọn giọng cho ${sp.name}`);

      for (const v of availableVoices) {
        const opt = document.createElement("option");
        opt.value = v.name;
        const genderIcon = v.gender === "male" ? "♂" : "♀";
        opt.textContent = `${genderIcon} ${v.name}`;
        if (v.name === sp.voice) opt.selected = true;
        select.appendChild(opt);
      }

      card.append(info, select);
      speakerList.appendChild(card);
    }

    castPanel.hidden = false;
  }

  async function generateAudio(useOverrides = false) {
    const text = dialogueInput.value.trim();
    if (!text) {
      showStatus("Hãy dán đoạn hội thoại tiếng Pháp vào ô phía trên trước nhé!", "error");
      dialogueInput.focus();
      return;
    }

    lastUsedOverrides = useOverrides;
    const usedModel = selectedTtsModel;
    const speedVal = Number(speedSelect.value) || 0.85;
    const { delf_mode, delf_pause_sec } = parseListenMode();
    const payload = {
      text,
      level: levelSelect.value,
      tone: toneSelect.value,
      speed: speedVal,
      include_title: !skipTitleToggle.checked,
      delf_mode,
      delf_pause_sec,
      tts_model: usedModel,
      voice_overrides: useOverrides ? collectVoiceOverrides() : {},
    };

    const headers = { "Content-Type": "application/json" };
    if (savedPin) {
      headers["X-App-Passcode"] = savedPin;
    }

    setBusy(true);
    const modeLabel = usedModel === "gemini-3.8-flash-tts" ? "Pro Mode ✨" : "Normal Mode";
    showStatus(
      `Đang phân vai & thu âm (${modeLabel} · ${formatSpeedLabel(speedVal)}) (~10–20 giây)...`,
      "info"
    );

    try {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });

      const data = await res.json().catch(() => ({}));

      if (res.status === 401) {
        savedPin = "";
        localStorage.removeItem(PIN_STORAGE_KEY);
        openPinDialog("Mã PIN đã thay đổi hoặc chưa đúng, vui lòng nhập lại.");
        hideStatus();
        return;
      }

      if (!res.ok) {
        const canFallbackToNormal =
          res.status === 429 && usedModel === "gemini-3.8-flash-tts";
        showStatus(
          data.detail || "Có lỗi xảy ra khi tạo audio. Vui lòng thử lại.",
          "error",
          canFallbackToNormal
        );
        return;
      }

      currentAudioId = data.audio_id;
      currentAudioMeta = { data, usedModel };

      audioEl.src = data.audio_url;
      audioEl.load();

      playerBar.dataset.ready = "true";
      playToggleBtn.disabled = false;
      seekRange.disabled = false;
      muteBtn.disabled = false;
      downloadBtn.href = data.download_url;
      downloadBtn.setAttribute("download", data.filename || "tieng_phap.mp3");
      downloadBtn.classList.remove("is-disabled");
      downloadBtn.setAttribute("aria-disabled", "false");

      renderCast(data, usedModel, speedVal);

      showStatus(
        `Xong rồi! Audio dài ${data.duration_sec} giây (${formatSpeedLabel(speedVal)} · ${data.delf_mode ? "lặp 2 lần chuẩn DELF" : "nghe 1 lần"} · ${modeLabel}) ✨`,
        "success"
      );

      // Tự động phát nghe thử (trình duyệt di động có thể yêu cầu bấm nút Play nếu chặn autoplay)
      audioEl.play().catch(() => {});
    } catch {
      showStatus("Không kết nối được tới máy chủ. Vui lòng kiểm tra mạng và thử lại.", "error");
    } finally {
      setBusy(false);
    }
  }

  function applySpeedToCurrentAudio() {
    if (!currentAudioId || isGenerating) return;
    const speedVal = Number(speedSelect.value) || 0.85;
    const speedParam = speedVal.toFixed(2);
    const speedText = formatSpeedLabel(speedVal);

    const wasPlaying = !audioEl.paused && !audioEl.ended;
    audioEl.pause();
    audioEl.src = `/api/audio/${currentAudioId}?speed=${speedParam}`;
    audioEl.load();

    downloadBtn.href = `/api/audio/${currentAudioId}?speed=${speedParam}&download=1`;
    downloadBtn.setAttribute("download", `tieng_phap_${speedText}.mp3`);

    if (currentAudioMeta) {
      const { data, usedModel } = currentAudioMeta;
      const modeTag = data.delf_mode ? "DELF 2 lần" : "1 lần";
      const qualityTag = usedModel === "gemini-3.8-flash-tts" ? "Pro ✨" : "Normal";
      castMeta.textContent = `${speedText} · ${modeTag} · ${qualityTag}`;
    }

    showStatus(
      `Đã đổi tốc độ sang ${speedText} (giữ nguyên biểu cảm & không tốn thêm quota) ⚡`,
      "info"
    );

    if (wasPlaying) {
      audioEl.play().catch(() => {});
    }
  }

  function openPinDialog(errorText = "") {
    if (errorText) {
      pinError.textContent = errorText;
      pinError.hidden = false;
    } else {
      pinError.hidden = true;
    }
    if (!pinDialog.open) {
      pinDialog.showModal();
    }
    pinInput.focus();
  }

  async function initConfig() {
    try {
      const res = await fetch("/api/config");
      const cfg = await res.json();
      availableVoices = cfg.voices || [];
      passcodeRequired = Boolean(cfg.passcode_required);

      if (passcodeRequired) {
        if (savedPin) {
          const check = await fetch("/api/verify-passcode", {
            method: "POST",
            headers: { "X-App-Passcode": savedPin },
          });
          if (!check.ok) {
            savedPin = "";
            localStorage.removeItem(PIN_STORAGE_KEY);
            openPinDialog();
          }
        } else {
          openPinDialog();
        }
      }
    } catch {
      showStatus("Không tải được cấu hình từ máy chủ.", "error");
    }
  }

  // Sự kiện giao diện
  dialogueInput.addEventListener("input", updateCharCounter);

  clearBtn.addEventListener("click", () => {
    dialogueInput.value = "";
    updateCharCounter();
    hideStatus();
    dialogueInput.focus();
  });

  speedSelect.addEventListener("change", applySpeedToCurrentAudio);

  normalModeBtn.addEventListener("click", () => {
    setQualityMode("gemini-3.8-flash-lite-tts");
  });

  proModeBtn.addEventListener("click", () => {
    setQualityMode("gemini-3.8-flash-tts");
  });

  switchToNormalBtn.addEventListener("click", () => {
    setQualityMode("gemini-3.8-flash-lite-tts");
    generateAudio(lastUsedOverrides);
  });

  generateBtn.addEventListener("click", () => generateAudio(false));
  regenVoiceBtn.addEventListener("click", () => generateAudio(true));

  infoBtn.addEventListener("click", () => infoDialog.showModal());

  pinForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const candidate = pinInput.value.trim();
    if (!candidate) return;

    try {
      const res = await fetch("/api/verify-passcode", {
        method: "POST",
        headers: { "X-App-Passcode": candidate },
      });
      if (res.ok) {
        savedPin = candidate;
        localStorage.setItem(PIN_STORAGE_KEY, savedPin);
        pinError.hidden = true;
        pinDialog.close();
      } else {
        pinError.textContent = "Mã PIN chưa đúng, thử lại nhé!";
        pinError.hidden = false;
        pinInput.select();
      }
    } catch {
      pinError.textContent = "Lỗi kết nối máy chủ.";
      pinError.hidden = false;
    }
  });

  // Sự kiện trình phát audio
  playToggleBtn.addEventListener("click", () => {
    if (!audioEl.src) return;
    if (audioEl.paused) {
      audioEl.play().catch(() => {});
    } else {
      audioEl.pause();
    }
  });

  muteBtn.addEventListener("click", () => {
    audioEl.muted = !audioEl.muted;
    volOnIcon.hidden = audioEl.muted;
    volOffIcon.hidden = !audioEl.muted;
  });

  seekRange.addEventListener("input", () => {
    if (!Number.isFinite(audioEl.duration) || audioEl.duration <= 0) return;
    const target = (Number(seekRange.value) / 100) * audioEl.duration;
    audioEl.currentTime = target;
    updateSeekVisual();
  });

  audioEl.addEventListener("loadedmetadata", updateSeekVisual);
  audioEl.addEventListener("timeupdate", updateSeekVisual);
  audioEl.addEventListener("play", updatePlayButtonUI);
  audioEl.addEventListener("pause", updatePlayButtonUI);
  audioEl.addEventListener("ended", () => {
    updatePlayButtonUI();
    updateSeekVisual();
  });

  updateCharCounter();
  initConfig();
})();
