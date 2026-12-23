(() => {
  const PIN_STORAGE_KEY = "studio_tieng_phap_pin";

  const dialogueInput = document.getElementById("dialogueInput");
  const charCounter = document.getElementById("charCounter");
  const charMeterFill = document.getElementById("charMeterFill");
  const clearBtn = document.getElementById("clearBtn");
  const levelSelect = document.getElementById("levelSelect");
  const speedSelect = document.getElementById("speedSelect");
  const toneSelect = document.getElementById("toneSelect");
  const modeSelect = document.getElementById("modeSelect");
  const skipTitleToggle = document.getElementById("skipTitleToggle");
  const modeSwitch = document.getElementById("modeSwitch");
  const normalModeBtn = document.getElementById("normalModeBtn");
  const proModeBtn = document.getElementById("proModeBtn");

  const generateBtn = document.getElementById("generateBtn");
  const generateIcon = document.getElementById("generateIcon");
  const generateLabel = document.getElementById("generateLabel");
  const statusBox = document.getElementById("statusBox");
  const statusMsg = document.getElementById("statusMsg");
  const quotaFallbackRow = document.getElementById("quotaFallbackRow");
  const switchToNormalBtn = document.getElementById("switchToNormalBtn");
  const brandWave = document.getElementById("brandWave");
  const catMascot = document.getElementById("catMascot");
  const catBurst = document.getElementById("catBurst");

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
    const len = dialogueInput.value.length;
    charCounter.textContent = `${len} / 3000`;
    charCounter.classList.toggle("is-near-limit", len >= 2700);
    if (charMeterFill) {
      const pct = Math.min(100, (len / 3000) * 100);
      charMeterFill.style.width = `${pct}%`;
    }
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
    if (modeSwitch) {
      modeSwitch.dataset.active = isPro ? "pro" : "normal";
    }
  }

  function syncActiveAnimations() {
    const playing = !audioEl.paused && !audioEl.ended;
    const active = playing || isGenerating;
    if (catMascot) {
      catMascot.classList.toggle("is-vibing", active);
    }
    if (brandWave) {
      brandWave.classList.toggle("is-active", active);
    }
    if (playerBar) {
      playerBar.classList.toggle("is-playing", playing);
    }
  }

  function setBusy(busy) {
    isGenerating = busy;
    generateBtn.disabled = busy;
    regenVoiceBtn.disabled = busy;
    if (busy) {
      generateIcon.textContent = "⏳";
      generateLabel.textContent = "Mèo đang thu âm...";
    } else {
      generateIcon.textContent = "▶";
      generateLabel.textContent = "Tạo & Nghe Audio";
    }
    syncActiveAnimations();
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
    syncActiveAnimations();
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

  // Hiệu ứng vuốt ve bé mèo vui vẻ (nhún nhẹ + thả tim/nốt nhạc pastel)
  let catHappyTimer = null;
  function petCat() {
    if (!catMascot) return;
    catMascot.classList.remove("is-happy");
    // Trigger reflow nhẹ để phát lại hiệu ứng mượt khi bấm liên tiếp
    void catMascot.offsetWidth;
    catMascot.classList.add("is-happy");
    clearTimeout(catHappyTimer);
    catHappyTimer = setTimeout(() => {
      catMascot.classList.remove("is-happy");
    }, 600);

    if (!catBurst) return;
    const symbols = [
      { ch: "♥", color: "#f485b1" },
      { ch: "♪", color: "#8c6eeb" },
      { ch: "✦", color: "#f5be4f" },
    ];
    for (let i = 0; i < 3; i++) {
      const pick = symbols[i % symbols.length];
      const el = document.createElement("span");
      el.className = "cat-burst-particle";
      el.textContent = pick.ch;
      el.style.color = pick.color;
      const spread = (i - 1) * 24 + (Math.random() * 10 - 5);
      el.style.setProperty("--dx", `${spread * 0.55}px`);
      el.style.setProperty("--dx2", `${spread}px`);
      el.style.setProperty("--rot", `${Math.round(spread * 0.6)}deg`);
      el.style.animationDelay = `${i * 0.06}s`;
      catBurst.appendChild(el);
      setTimeout(() => el.remove(), 1100);
    }
  }

  if (catMascot) {
    catMascot.addEventListener("click", petCat);
    catMascot.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        petCat();
      }
    });
  }

  // Hiệu ứng tuyết rơi nhẹ nhàng kiểu pastel (không rối mắt, tự tạm dừng khi ẩn tab)
  function initSnowfall() {
    const canvas = document.getElementById("snowCanvas");
    const toggleBtn = document.getElementById("snowToggleBtn");
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const SNOW_PREF_KEY = "studio_tieng_phap_snow";
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let enabled = localStorage.getItem(SNOW_PREF_KEY) !== "off" && !reducedMotion;
    let width = 0;
    let height = 0;
    let rafId = null;
    let flakes = [];
    let windTarget = 0;
    let wind = 0;

    function createFlake(randomY = true) {
      const isSparkFlake = Math.random() < 0.16;
      const palette = [
        { core: "rgba(255, 255, 255, 0.96)", glow: "rgba(155, 130, 236, 0.42)" },
        { core: "rgba(255, 255, 255, 0.92)", glow: "rgba(176, 152, 245, 0.36)" },
        { core: "rgba(255, 248, 252, 0.94)", glow: "rgba(244, 152, 192, 0.34)" },
      ];
      const tone = palette[Math.floor(Math.random() * palette.length)];
      return {
        x: Math.random() * width,
        y: randomY ? Math.random() * height : -12 - Math.random() * 24,
        r: isSparkFlake ? 3.2 + Math.random() * 1.8 : 1.7 + Math.random() * 2.7,
        vy: 0.32 + Math.random() * 0.65,
        swayAmp: 0.18 + Math.random() * 0.45,
        swayFreq: 0.008 + Math.random() * 0.012,
        phase: Math.random() * Math.PI * 2,
        alpha: 0.55 + Math.random() * 0.4,
        rot: Math.random() * Math.PI,
        rotSpeed: (Math.random() - 0.5) * 0.015,
        isSparkFlake,
        tone,
      };
    }

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const targetCount = width < 600 ? 24 : 42;
      if (flakes.length < targetCount) {
        while (flakes.length < targetCount) flakes.push(createFlake(true));
      } else if (flakes.length > targetCount) {
        flakes.length = targetCount;
      }
    }

    function drawCrystal(f) {
      ctx.save();
      ctx.translate(f.x, f.y);
      ctx.rotate(f.rot);
      ctx.strokeStyle = f.tone.glow;
      ctx.lineWidth = 1.6;
      ctx.lineCap = "round";
      for (let i = 0; i < 3; i++) {
        ctx.beginPath();
        ctx.moveTo(-f.r, 0);
        ctx.lineTo(f.r, 0);
        ctx.stroke();
        ctx.rotate(Math.PI / 3);
      }
      ctx.fillStyle = f.tone.core;
      ctx.beginPath();
      ctx.arc(0, 0, f.r * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    function tick() {
      if (!enabled || document.hidden) {
        rafId = null;
        return;
      }
      ctx.clearRect(0, 0, width, height);
      wind += (windTarget - wind) * 0.02;

      for (const f of flakes) {
        f.phase += f.swayFreq;
        f.y += f.vy;
        f.x += Math.sin(f.phase) * f.swayAmp + wind * (f.r * 0.14);
        f.rot += f.rotSpeed;

        if (f.y > height + 14) {
          Object.assign(f, createFlake(false));
        } else if (f.x < -14) {
          f.x = width + 10;
        } else if (f.x > width + 14) {
          f.x = -10;
        }

        const edgeFade = Math.min(1, f.y / 60, Math.max(0, (height - f.y) / 90));
        ctx.globalAlpha = f.alpha * Math.max(0.15, edgeFade);

        if (f.isSparkFlake) {
          drawCrystal(f);
        } else {
          // Viền ánh oải hương dịu để bông tuyết trắng nổi rõ trên nền sáng
          ctx.fillStyle = f.tone.glow;
          ctx.beginPath();
          ctx.arc(f.x, f.y, f.r + 1.15, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = f.tone.core;
          ctx.beginPath();
          ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1;
      rafId = requestAnimationFrame(tick);
    }

    function syncSnowState() {
      canvas.classList.toggle("is-hidden", !enabled);
      if (toggleBtn) {
        toggleBtn.classList.toggle("is-on", enabled);
        toggleBtn.setAttribute("aria-pressed", String(enabled));
      }
      if (enabled && !document.hidden) {
        if (!rafId) rafId = requestAnimationFrame(tick);
      } else {
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        ctx.clearRect(0, 0, width, height);
      }
    }

    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", (e) => {
      if (!width) return;
      windTarget = ((e.clientX / width) - 0.5) * 0.65;
    }, { passive: true });
    document.addEventListener("visibilitychange", syncSnowState);

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        enabled = !enabled;
        localStorage.setItem(SNOW_PREF_KEY, enabled ? "on" : "off");
        syncSnowState();
      });
    }

    resize();
    syncSnowState();
  }

  updateCharCounter();
  initConfig();
  initSnowfall();
})();
