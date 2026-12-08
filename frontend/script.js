"use strict";

const API_BASE = window.location.origin;
const PREDICT_URL = `${API_BASE}/predict`;
const WEATHER_URL = `${API_BASE}/weather`;
const CHAT_URL = `${API_BASE}/chat`;
const HEALTH_URL = `${API_BASE}/health`;

const MAX_SIDE = 1280;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp"]);

const $ = (id) => document.getElementById(id);

const el = {
  navToggle: $("navToggle"),
  navLinks: $("navLinks"),
  statusDot: $("statusDot"),
  statusText: $("statusText"),
  frame: $("cameraFrame"),
  video: $("cameraVideo"),
  image: $("capturedImage"),
  placeholder: $("cameraPlaceholder"),
  guide: $("guideText"),
  loading: $("loadingOverlay"),
  loadingStep: $("loadingStepText"),
  message: $("cameraMessage"),
  canvas: $("captureCanvas"),
  startBtn: $("startCameraBtn"),
  fileInput: $("fileUploadInput"),
  captureBtn: $("captureBtn"),
  analyzeBtn: $("analyzeBtn"),
  retakeBtn: $("retakeBtn"),
  stopBtn: $("stopCameraBtn"),
  envSelect: $("environmentSelect"),
  gpsBtn: $("gpsBtn"),
  weatherLocate: $("weatherLocate"),
  gpsStatus: $("gpsStatus"),
  reportSection: $("reportSection"),
  rejectionBanner: $("rejectionBanner"),
  healthBadge: $("healthBadge"),
  certaintyBadge: $("certaintyBadge"),
  plantCommonName: $("plantCommonName"),
  plantScientificName: $("plantScientificName"),
  hybridSummary: $("hybridSummary"),
  hybridExplanation: $("hybridExplanation"),
  modelApplicableBox: $("modelApplicableBox"),
  modelAbstainedBox: $("modelAbstainedBox"),
  modelAbstainedTitle: $("modelAbstainedTitle"),
  modelAbstainedReason: $("modelAbstainedReason"),
  modelPredClass: $("modelPredClass"),
  confidenceValue: $("confidenceValue"),
  confidenceTrack: $("confidenceTrack"),
  confidenceBar: $("confidenceBar"),
  topPredictions: $("topPredictions"),
  modelNote: $("modelNote"),
  weatherMeta: $("weatherMeta"),
  weatherStatusBadge: $("weatherStatusBadge"),
  weatherMetrics: $("weatherMetrics"),
  weatherSuitability: $("weatherSuitability"),
  detailedReportGrid: $("detailedReportGrid"),
  chatMessages: $("chatMessages"),
  chatChips: $("chatChips"),
  chatError: $("chatError"),
  chatForm: $("chatForm"),
  chatInput: $("chatInput"),
  chatSendBtn: $("chatSendBtn"),
};

const state = {
  stream: null,
  starting: false,
  blob: null,
  filename: "leaf.jpg",
  previewUrl: null,
  busy: false,
  weatherPending: false,
  chatRequest: null,
  coords: null, // Transient only; never stored in localStorage/cookies.
  latestReportContext: null,
  chatHistory: [],
  chatBusy: false,
};

// ---------- Generic UI helpers ----------

function showMessage(text, kind = "error") {
  el.message.textContent = text;
  el.message.dataset.kind = kind;
  el.message.hidden = false;
}

function clearMessage() {
  el.message.hidden = true;
  el.message.textContent = "";
}

function setMode(mode) {
  const live = mode === "live";
  const captured = mode === "captured";

  el.frame.dataset.mode = mode;
  el.video.hidden = !live;
  el.image.hidden = !captured;
  el.placeholder.hidden = live || captured;
  el.guide.hidden = !live;
  el.startBtn.hidden = live || captured;
  el.captureBtn.hidden = !live;
  el.stopBtn.hidden = !live;
  el.analyzeBtn.hidden = !captured;
  el.retakeBtn.hidden = !captured;
}

function setBusy(busy, stepText = "Analyzing plant…") {
  state.busy = busy;
  el.loading.hidden = !busy;
  el.loadingStep.textContent = stepText;

  [el.analyzeBtn, el.retakeBtn, el.captureBtn, el.startBtn, el.gpsBtn].forEach((b) => {
    b.disabled = busy;
  });
  el.gpsBtn.disabled = busy || state.weatherPending;
  el.weatherLocate.disabled = busy || state.weatherPending;
  el.analyzeBtn.textContent = busy ? "Analyzing…" : "Analyze plant";
}

// ---------- Camera & Upload ----------

function cameraSupported() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function describeCameraError(err) {
  switch (err && err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera access was blocked. Allow camera permission in browser settings or upload a photo instead.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No camera was found on this device. You can upload an existing photo instead.";
    case "NotReadableError":
    case "TrackStartError":
      return "The camera is in use by another app. Close it or upload a photo instead.";
    default:
      return "Could not start the camera. Try uploading a photo or reloading the page.";
  }
}

async function startCamera() {
  if (state.stream || state.starting) return;
  clearMessage();

  if (!window.isSecureContext) {
    showMessage("Camera access requires HTTPS. Open this site via your secure Cloudflare URL or localhost.");
    return;
  }
  if (!cameraSupported()) {
    showMessage("This browser does not support camera access. Use Upload photo instead.");
    return;
  }

  state.starting = true;
  el.startBtn.disabled = true;
  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
    } catch (err) {
      if (err && err.name === "OverconstrainedError") {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw err;
      }
    }
    state.stream = stream;
    el.video.srcObject = stream;
    await el.video.play();
    setMode("live");
  } catch (err) {
    stopCamera();
    setMode("idle");
    showMessage(describeCameraError(err));
  } finally {
    state.starting = false;
    el.startBtn.disabled = false;
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  el.video.srcObject = null;
}

function resetPlantContext() {
  state.latestReportContext = null;
  state.chatHistory = [];
  state.chatRequest?.abort();
  const greeting = el.chatMessages.firstElementChild;
  if (greeting) el.chatMessages.replaceChildren(greeting);
  el.chatError.hidden = true;
}

function setSelectedBlob(blob, filename = "leaf.jpg") {
  if (state.busy) return;
  resetPlantContext();
  el.reportSection.hidden = true;
  state.blob = blob;
  state.filename = filename;
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = URL.createObjectURL(blob);
  el.image.src = state.previewUrl;
  stopCamera();
  setMode("captured");
}

function canvasToBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}

async function capturePhoto() {
  clearMessage();
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  if (!state.stream || !vw || !vh) {
    showMessage("The camera is not ready yet. Wait a moment and try again.");
    return;
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(vw, vh));
  el.canvas.width = Math.round(vw * scale);
  el.canvas.height = Math.round(vh * scale);
  el.canvas.getContext("2d").drawImage(el.video, 0, 0, el.canvas.width, el.canvas.height);

  const blob = await canvasToBlob(el.canvas);
  if (!blob) {
    showMessage("The photo could not be captured. Please try again.");
    return;
  }
  setSelectedBlob(blob, "camera_capture.jpg");
}

function handleFileSelection(file) {
  clearMessage();
  if (!file) return;
  if (file.size > MAX_UPLOAD_BYTES) {
    showMessage("Image is too large. Maximum allowed size is 10 MB.");
    return;
  }
  const extOk = /\.(jpe?g|png|webp|bmp)$/i.test(file.name || "");
  if (!ALLOWED_TYPES.has(file.type) && !extOk) {
    showMessage("Unsupported format. Please upload JPG, JPEG, PNG, BMP, or WEBP.");
    return;
  }
  setSelectedBlob(file, file.name || "upload.jpg");
}

function clearPhoto() {
  resetPlantContext();
  state.blob = null;
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  el.image.removeAttribute("src");
  el.fileInput.value = "";
  el.reportSection.hidden = true;
  setMode("idle");
}

// ---------- GPS & Weather ----------

function setWeatherPending(pending) {
  state.weatherPending = pending;
  el.gpsBtn.disabled = pending || state.busy;
  el.weatherLocate.disabled = pending || state.busy;
}

async function requestGpsWeather() {
  if (state.weatherPending || state.busy) return;
  if (!navigator.geolocation) {
    el.gpsStatus.textContent = "GPS is not supported by this browser. Analysis will continue without weather.";
    return;
  }
  setWeatherPending(true);
  el.gpsStatus.textContent = "Requesting GPS permission…";

  navigator.geolocation.getCurrentPosition(
    async (pos) => {
      state.coords = {
        latitude: pos.coords.latitude,
        longitude: pos.coords.longitude,
      };
      el.gpsStatus.textContent = "Location obtained transiently. Fetching Open-Meteo weather…";
      try {
        const params = new URLSearchParams({
          latitude: String(state.coords.latitude),
          longitude: String(state.coords.longitude),
          growing_environment: el.envSelect.value,
        });
        const res = await fetch(`${WEATHER_URL}?${params.toString()}`);
        const data = await res.json();
        if (res.status === 429 && typeof data.detail === "string") {
          renderWeatherCard({status:"unavailable", reason:data.detail}, {});
          el.gpsStatus.textContent = data.detail;
          return;
        }
        if (res.ok && data.weather && data.weather.status === "available") {
          const w = data.weather;
          renderWeatherCard(w, {});
          el.gpsStatus.textContent = `Weather ready: ${w.temperature_c ?? "—"}°C, ${w.relative_humidity_pct ?? "—"}% RH (${w.weather_summary || "Open-Meteo"})`;
        } else {
          renderWeatherCard({status:"unavailable", reason:"Weather service unavailable."}, {});
          el.gpsStatus.textContent = "Weather service unavailable; plant analysis will still work.";
        }
      } catch {
        renderWeatherCard({status:"unavailable", reason:"Weather lookup failed."}, {});
        el.gpsStatus.textContent = "Weather lookup failed; plant analysis will still work.";
      } finally {
        setWeatherPending(false);
      }
    },
    (err) => {
      state.coords = null;
      renderWeatherCard({status:"skipped", reason:"GPS was not shared."}, {});
      setWeatherPending(false);
      el.gpsStatus.textContent =
        err.code === 1
          ? "Location permission denied. Visual plant analysis will continue without weather."
          : "Could not determine location. Continuing without weather.";
    },
    { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 }
  );
}

// ---------- Analysis & Rendering ----------

async function checkHealth() {
  try {
    const res = await fetch(HEALTH_URL, { cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    el.statusDot.dataset.state = "online";
    el.statusText.textContent = "System online";
  } catch {
    el.statusDot.dataset.state = "offline";
    el.statusText.textContent = "System offline";
  }
}

async function readAnalysis(res) {
  if (res.ok && res.body && res.headers.get("content-type")?.includes("application/x-ndjson")) {
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    try {
      while (true) {
        const {value, done} = await reader.read();
        if (done) throw new Error("Analysis connection ended. Please try again.");
        pending += value;
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) {
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.stage) el.loadingStep.textContent = event.stage;
          if (event.error) throw new Error(event.error);
          if (event.result) return event.result;
        }
      }
    } finally {
      await reader.cancel();
    }
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || !data) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "Analysis failed. Please try again.");
  }
  return data;
}

async function analyzePlant() {
  if (!state.blob || state.busy) return;
  clearMessage();
  el.reportSection.hidden = true;
  setBusy(true, "Uploading image…");

  try {
    const formData = new FormData();
    formData.append("file", state.blob, state.filename);
    formData.append("growing_environment", el.envSelect.value);
    formData.append("root_zone", $("rootZone").value);
    if (state.coords) {
      formData.append("latitude", String(state.coords.latitude));
      formData.append("longitude", String(state.coords.longitude));
    }

    const res = await fetch(PREDICT_URL, {
      method: "POST",
      headers: {Accept: "application/x-ndjson"},
      body: formData,
    });
    const data = await readAnalysis(res);

    state.latestReportContext = {
      hybrid_decision: data.hybrid_decision,
      report: data.report,
    };
    el.loadingStep.textContent = "Preparing your report…";
    $("reportPhoto").src = state.previewUrl;
    const renderStarted = performance.now();
    renderAnalysisReport(data);
    performance.measure("plant-report-render", {start: renderStarted});
  } catch (err) {
    showMessage(err.message || "Could not analyze image. Please retry.");
  } finally {

    setBusy(false);
  }
}

function prettifyClass(raw) {
  return String(raw || "")
    .replace(/___/g, " — ")
    .replace(/_+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function healthTone(status) {
  if (status === "Appears healthy") return "healthy";
  if (status === "Possible stress") return "stress";
  if (status === "Appears unhealthy") return "unhealthy";
  return "inconclusive";
}

function renderAnalysisReport(data) {
  const report = data.report;
  const decision = data.hybrid_decision;

  if (data.image_rejected) {
    el.rejectionBanner.textContent =
      data.rejection_reason || "This image does not appear to show a plant or leaf.";
    el.rejectionBanner.hidden = false;
  } else {
    el.rejectionBanner.hidden = true;
  }

  el.healthBadge.textContent = report.overall_health_assessment;
  el.healthBadge.dataset.tone = healthTone(report.overall_health_assessment);
  el.certaintyBadge.textContent = `ID certainty: ${report.identification_certainty}`;

  el.plantCommonName.textContent = report.plant_identification.common_name;
  el.plantScientificName.textContent = report.plant_identification.scientific_name;
  el.hybridSummary.textContent = decision.summary;
  el.hybridExplanation.textContent = decision.explanation;

  const mp = report.model_prediction;
  if (mp.applicable && mp.predicted_class) {
    el.modelApplicableBox.hidden = false;
    el.modelAbstainedBox.hidden = true;
    el.modelPredClass.textContent = prettifyClass(mp.predicted_class);
    const pct = Number(mp.confidence || 0);
    el.confidenceValue.textContent = `${pct.toFixed(1)}%`;
    el.confidenceTrack.setAttribute("aria-valuenow", String(Math.round(pct)));
    el.confidenceBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    renderTopPredictions(mp.top_predictions || []);
  } else {
    el.modelApplicableBox.hidden = true;
    el.modelAbstainedBox.hidden = false;
    el.modelAbstainedTitle.textContent =
      decision.routing_mode === "general_ai_vision"
        ? "General AI Vision used (outside trained crops)"
        : "Trained classifier abstained";
    el.modelAbstainedReason.textContent =
      mp.abstained_reason || "MobileNet prediction was not applied to this image.";
  }
  el.modelNote.textContent = mp.note;

  renderConditions(report.environmental_suitability);
  renderWeatherCard(report.current_environmental_conditions, report.environmental_suitability);
  renderDetailedSections(report);

  el.reportSection.hidden = false;
  el.reportSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderTopPredictions(list) {
  el.topPredictions.replaceChildren();
  list.forEach((item) => {
    const li = document.createElement("li");
    const row = document.createElement("div");
    row.className = "top-row";
    const label = document.createElement("span");
    label.textContent = prettifyClass(item.class_name);
    const val = document.createElement("span");
    const pct = Number(item.confidence || 0);
    val.textContent = `${pct.toFixed(1)}%`;
    row.append(label, val);

    const bar = document.createElement("div");
    bar.className = "mini-bar";
    const fill = document.createElement("div");
    fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    bar.appendChild(fill);
    li.append(row, bar);
    el.topPredictions.appendChild(li);
  });
}

function renderWeatherCard(weather, suitability) {
  $("forecastPlot").replaceChildren();
  el.weatherMetrics.replaceChildren();
  el.weatherSuitability.replaceChildren();

  el.weatherStatusBadge.textContent =
    weather.status === "available"
      ? "Live Open-Meteo"
      : weather.status === "skipped"
      ? "GPS not shared"
      : "Unavailable";

  if (weather.status === "available") {
    el.weatherMeta.textContent = `${weather.weather_summary || "Current weather"} • ${weather.timestamp || ""} (${weather.timezone || ""}) • ${weather.attribution}`;
    const tiles = [
      ["Temperature", weather.temperature_c != null ? `${weather.temperature_c}°C` : "—"],
      ["Humidity", weather.relative_humidity_pct != null ? `${weather.relative_humidity_pct}%` : "—"],
      ["Recent precipitation", weather.recent_rainfall_mm != null ? `${weather.recent_rainfall_mm} mm` : "—"],
      ["Precipitation probability", weather.precipitation_probability_pct != null ? `${weather.precipitation_probability_pct}%` : "—"],
      ["Wind speed", weather.wind_speed_kmh != null ? `${weather.wind_speed_kmh} km/h` : "—"],
      ["Solar radiation", weather.solar_radiation_wm2 != null ? `${weather.solar_radiation_wm2} W/m²` : "—"],
      ["24h ET0", weather.evapotranspiration_mm != null ? `${weather.evapotranspiration_mm} mm` : "—"],
    ];
    if (weather.forecast && weather.forecast.next_24h_temp_max_c != null) {
      tiles.push([
        "24h Forecast",
        `${weather.forecast.next_24h_temp_min_c ?? "—"}–${weather.forecast.next_24h_temp_max_c}°C`,
      ]);
    }
    if (weather.forecast?.next_24h_precip_prob_max_pct != null) {
      tiles.push(["24h max precipitation probability", `${weather.forecast.next_24h_precip_prob_max_pct}%`]);
    }
    if (weather.forecast?.next_24h_precip_sum_mm != null) {
      tiles.push(["24h precipitation", `${weather.forecast.next_24h_precip_sum_mm} mm`]);
    }
    for (const [label, key, unit] of [
      ["Feels like", "apparent_temperature_c", "°C"], ["Current-hour UV index", "uv_index", ""],
      ["Past 24h rain estimate", "rain_previous_24h_mm", " mm"], ["Today’s forecast low", "daily_min_c", "°C"],
      ["Today’s forecast high", "daily_max_c", "°C"], ["Today’s sunshine forecast", "sunshine_hours", " h"],
    ]) tiles.push([label, weather[key] == null ? "Unavailable" : weather[key] + unit]);
    drawForecast(weather.hourly_temperature || []);
    const groups = [
      ["Current outdoor estimates", ["Temperature", "Feels like", "Humidity", "Wind speed", "Solar radiation", "Current-hour UV index", "Precipitation probability"]],
      ["Recent conditions", ["Recent precipitation", "Past 24h rain estimate"]],
      ["Today’s forecast", ["Today’s forecast low", "Today’s forecast high", "Today’s sunshine forecast"]],
      ["Next 24 hours", ["24h Forecast", "24h max precipitation probability", "24h precipitation", "24h ET0"]],
    ];
    for (const [title, names] of groups) {
      const groupTitle = addText(el.weatherMetrics, "h4", title);
      const grid = document.createElement("div");
      grid.className = "metric-group";
      groupTitle.after(grid);
      for (const name of names) {
      const metric = tiles.find(([label]) => label === name);
      if (!metric) continue;
      const [label, val] = metric;
      const tile = document.createElement("div");
      tile.className = "metric-tile";
      const s = document.createElement("span");
      s.textContent = label;
      const st = document.createElement("strong");
      st.textContent = val;
      tile.append(s, st);
      grid.appendChild(tile);
      }
    }
  } else {
    el.weatherMeta.textContent = weather.reason || "Weather data not included.";
  }

  el.weatherSuitability.hidden = !suitability.summary;
  const suitTitle = document.createElement("strong");
  suitTitle.textContent = suitability.summary || "Environmental suitability";
  el.weatherSuitability.appendChild(suitTitle);

  const listItems = [...(suitability.findings || []), ...(suitability.caveats || [])];
  if (listItems.length) {
    const ul = document.createElement("ul");
    listItems.forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      ul.appendChild(li);
    });
    el.weatherSuitability.appendChild(ul);
  }
}

function createReportCard(title, items) {
  const card = document.createElement("details");
  card.className = "card report-card";
  const h3 = document.createElement("summary");
  h3.textContent = title;
  card.appendChild(h3);

  const clean = (Array.isArray(items) ? items : [items]).filter(Boolean);
  if (!clean.length) {
    const p = document.createElement("p");
    p.textContent = "None reported.";
    card.appendChild(p);
    return card;
  }

  const ul = document.createElement("ul");
  clean.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = String(item);
    ul.appendChild(li);
  });
  card.appendChild(ul);
  return card;
}

function renderDetailedSections(report) {
  el.detailedReportGrid.replaceChildren();
  const sym = report.visible_symptoms_and_evidence || {};
  const sev = report.severity_assessment || {};

  const identity = report.plant_identification;
  const candidates = (identity.plantnet?.candidates || []).map((candidate) => {
    const names = candidate.common_names.length ? ` (${candidate.common_names.join(", ")})` : "";
    return `${candidate.scientific_name}${names} - Pl@ntNet score ${Number(candidate.score).toFixed(2)}`;
  });
  const services = Object.entries(report.service_status || {}).map(([service, status]) =>
    `${service}: ${status.replaceAll("_", " ")}`
  );
  const sections = [
    ["Identification evidence", [
      `Comparison: ${identity.comparison || "unconfirmed"}`,
      ...(identity.contributors?.length ? [`Contributors: ${identity.contributors.join(", ")}`] : []),
      ...(identity.gemini_scientific_name ? [`Gemini: ${identity.gemini_scientific_name}`] : []),
      ...candidates,
      ...(candidates.length ? ["Powered by Pl@ntNet (plantnet.org). Scores are provider estimates."] : []),
    ]],
    ["Service status", services],
    ["Temperature considerations", report.temperature_considerations],
    ["Visible symptoms", sym.visible_symptoms || []],
    ["Observed visual evidence", sym.observed_evidence || []],
    ["Possible diseases or problems", report.possible_diseases_or_problems],
    ["Possible causes", report.possible_causes],
    ["Severity assessment", [`Level: ${sev.level || "undetermined"}`, sev.note || ""]],
    ["Watering recommendations", report.watering_recommendations],
    ["Sunlight recommendations", report.sunlight_recommendations],
    ["Humidity considerations", report.humidity_considerations],
    ["Soil & drainage advice", report.soil_and_drainage_advice],
    ["Nutrient considerations", report.nutrient_considerations],
    ["Treatment recommendations", report.treatment_recommendations],
    ["Prevention & maintenance", report.prevention_and_maintenance],
    ["Monitoring & follow-up", report.monitoring_and_follow_up],
    ["Limitations & uncertainty", report.limitations_and_uncertainty],
    ["Questions to narrow assessment", report.additional_questions],
  ];

  sections.forEach(([title, items]) => {
    el.detailedReportGrid.appendChild(createReportCard(title, items));
  });
}

// ---------- Contextual Chatbot (Safe DOM rendering) ----------

function appendChatMessage(role, text) {
  const box = document.createElement("div");
  box.className = `chat-msg ${role === "user" ? "chat-msg-user" : "chat-msg-model"}`;
  const speaker = document.createElement("strong");
  speaker.textContent = role === "user" ? "You" : "AI Plant Doctor";
  const body = document.createElement("p");
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g)) {
    const bold = part.startsWith("**") && part.endsWith("**");
    const code = part.startsWith(String.fromCharCode(96)) && part.endsWith(String.fromCharCode(96));
    if (bold || code) {
      const inline = document.createElement(bold ? "strong" : "code");
      inline.textContent = part.slice(bold ? 2 : 1, bold ? -2 : -1);
      body.append(inline);
    } else body.append(document.createTextNode(part));
  }
  box.append(speaker, body);
  el.chatMessages.appendChild(box);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

async function sendChatMessage(text) {
  const clean = text.trim();
  if (!clean || state.chatBusy) return;

  el.chatError.hidden = true;
  state.chatBusy = true;
  const controller = new AbortController();
  state.chatRequest = controller;
  el.chatSendBtn.disabled = true;
  el.chatSendBtn.textContent = "Sending…";

  appendChatMessage("user", clean);
  el.chatInput.value = "";

  try {
    const res = await fetch(CHAT_URL, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: clean,
        plant_context: state.latestReportContext,
        history: state.chatHistory.slice(-10),
      }),
    });

    let data = null;
    try {
      data = await res.json();
    } catch {
      // ignore
    }

    if (!res.ok || !data || !data.reply) {
      const detail = data && typeof data.detail === "string" ? data.detail : "";
      throw new Error(detail || "Plant-care chat could not respond right now.");
    }

    if (controller.signal.aborted) return;
    appendChatMessage("model", data.reply);
    state.chatHistory.push({ role: "user", content: clean });
    state.chatHistory.push({ role: "model", content: Array.from(data.reply).slice(0, 2000).join("") });
    state.chatHistory = state.chatHistory.slice(-10);
  } catch (err) {
    if (controller.signal.aborted) return;
    el.chatError.textContent = err.message || "Chat error. Please try again.";
    el.chatError.hidden = false;
    el.chatInput.value = clean;
    el.chatInput.focus();
  } finally {
    state.chatRequest = null;
    state.chatBusy = false;
    el.chatSendBtn.disabled = false;
    el.chatSendBtn.textContent = "Send";
  }
}

// ---------- Events ----------

el.startBtn.addEventListener("click", startCamera);
el.stopBtn.addEventListener("click", () => {
  stopCamera();
  setMode("idle");
});
el.captureBtn.addEventListener("click", capturePhoto);
el.retakeBtn.addEventListener("click", clearPhoto);
el.analyzeBtn.addEventListener("click", analyzePlant);
el.gpsBtn.addEventListener("click", requestGpsWeather);

el.fileInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFileSelection(e.target.files[0]);
  }
});

el.frame.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.frame.classList.add("drag-over");
});
el.frame.addEventListener("dragleave", () => el.frame.classList.remove("drag-over"));
el.frame.addEventListener("drop", (e) => {
  e.preventDefault();
  el.frame.classList.remove("drag-over");
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileSelection(e.dataTransfer.files[0]);
  }
});

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(el.chatInput.value);
});

el.chatChips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip && chip.dataset.prompt) {
    sendChatMessage(chip.dataset.prompt);
  }
});

el.navToggle.addEventListener("click", () => {
  const open = el.navLinks.classList.toggle("open");
  el.navToggle.setAttribute("aria-expanded", String(open));
});

el.navLinks.addEventListener("click", (e) => {
  if (e.target.closest("a")) {
    el.navLinks.classList.remove("open");
    el.navToggle.setAttribute("aria-expanded", "false");
  }
});

window.addEventListener("pagehide", stopCamera);
window.addEventListener("beforeunload", stopCamera);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && el.frame.dataset.mode === "live") {
    stopCamera();
    setMode("idle");
  }
});

setMode("idle");
checkHealth();
setInterval(checkHealth, 30000);


function addText(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

function drawForecast(points) {
  const host = $("forecastPlot");
  if (points.length < 2) return;
  addText(host, "h4", "Hourly temperature forecast");
  const values = points.map(p => p[1]);
  const low = Math.min(...values), high = Math.max(...values);
  const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  chart.setAttribute("viewBox", "0 0 600 78");
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", "Outdoor hourly temperature forecast, " + low + " to " + high + " degrees Celsius");
  const line = document.createElementNS(chart.namespaceURI, "polyline");
  line.setAttribute("points", values.map((v, i) =>
    (4 + i * 592 / (values.length - 1)) + "," + (high === low ? 40 : 68 - (v-low)*58/(high-low))).join(" "));
  for (const [y, value] of [[10, high], [68, low]]) {
    const guide = document.createElementNS(chart.namespaceURI, "line");
    for (const [key, number] of Object.entries({x1:0,x2:600,y1:y,y2:y})) guide.setAttribute(key, number);
    guide.setAttribute("stroke", "currentColor");
    guide.setAttribute("opacity", ".18");
    chart.append(guide);
  }
  chart.append(line);
  host.append(chart);
  addText(host, "p", points[0][0].replace("T", " ") + " → " + points.at(-1)[0].replace("T", " ") + " · " + low + "–" + high + "°C");
}

function renderConditions(assessment) {
  const host = $("conditions");
  host.replaceChildren();
  addText(host, "p", assessment.summary);
  for (const c of assessment.comparisons || []) {
    const row = document.createElement("div");
    row.className = "range-row";
    addText(row, "strong", c.label);
    addText(row, "span", c.current == null ? "Outdoor value unavailable" : c.current + c.unit + " outdoors");
    addText(row, "span", c.low == null ? "Species range unavailable" : "Approximate guide " + c.low + "–" + c.high + c.unit);
    addText(row, "small", c.assessment);
    if (c.current != null && c.low != null) {
      const meter = document.createElement("meter");
      meter.min = Math.min(c.current, c.low) - 1;
      meter.max = Math.max(c.current, c.high) + 1;
      meter.low = c.low; meter.high = c.high; meter.optimum = (c.high+c.low)/2; meter.value = c.current;
      meter.setAttribute("aria-label", c.label + " compared with guide range");
      row.append(meter);
    }
    host.append(row);
  }
  addText(host, "h4", "What to check first");
  for (const a of assessment.actions || []) {
    const item = document.createElement("div");
    item.className = "action-item";
    addText(item, "strong", a.action);
    addText(item, "p", a.observation + ". " + a.evidence + " " + a.possibility);
    host.append(item);
  }
  const source = assessment.cultivation_reference;
  if (source) {
    addText(host, "p", source.guidance);
    const ref = addText(host, "a", source.source + " ↗");
    ref.href = source.url;
  }
}

$("uploadPicker").addEventListener("click", () => el.fileInput.click());
el.weatherLocate.addEventListener("click", requestGpsWeather);
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("themeToggle").setAttribute("aria-label", "Switch to " + (theme === "dark" ? "light" : "dark") + " theme");
}
let theme = "light";
try { localStorage.removeItem("plant-theme"); theme = localStorage.getItem("plant-theme-folio") === "dark" ? "dark" : "light"; } catch {}
applyTheme(theme);
$("themeToggle").addEventListener("click", () => {
  theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(theme);
  try { localStorage.setItem("plant-theme-folio", theme); } catch {}
});
