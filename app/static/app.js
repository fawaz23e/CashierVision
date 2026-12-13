// CashierVision front end: capture a photo, ask the model, show suggestions, build a ticket.

const $ = (selector) => document.querySelector(selector);
const el = {
  stage: $("#stage"), dropzone: $("#dropzone"), viewer: $("#viewer"), camera: $("#camera"),
  photo: $("#photo"), imgWrap: $("#img-wrap"), focusBox: $("#focus-box"), scan: $("#scan"),
  video: $("#video"), fileInput: $("#file-input"), meta: $("#meta"),
  focusBtn: $("#tb-focus"), clearBtn: $("#tb-clear"),
  resultEmpty: $("#result-empty"), result: $("#result"), banner: $("#banner"), bannerText: $("#banner-text"),
  topCard: $("#top-card"), topName: $("#top-name"), topCategory: $("#top-category"), topRing: $("#top-ring"),
  topPct: $("#top-pct"), topPlus: $("#top-plus"), alts: $("#alts"),
  search: $("#search"), searchResults: $("#search-results"),
  ticket: $("#ticket"), ticketEmpty: $("#ticket-empty"), ticketCount: $("#ticket-count"), ticketLines: $("#ticket-lines"),
  status: $("#status"), statusText: $("#status-text"),
  samples: $("#samples"), samplesBackdrop: $("#samples-backdrop"), sampleGrid: $("#sample-grid"),
  toasts: $("#toasts"), help: $("#help"),
};

const state = {
  file: null,          // the Blob being analysed
  sourceNote: "",      // e.g. "Store photo · Royal-Gala"
  focus: null,         // {x, y, w, h} as fractions of the image, or null
  focusing: false,
  result: null,
  catalog: [],
  requestId: 0,
  stream: null,
  ticket: JSON.parse(localStorage.getItem("cv-ticket") || "[]"),
};

const icon = (name) => `<svg><use href="#i-${name}"/></svg>`;
const pct = (value) => `${Math.round(value * 100)}%`;
const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function toast(message, kind = "ok") {
  const node = document.createElement("div");
  node.className = `toast ${kind}`;
  node.innerHTML = `${icon(kind === "ok" ? "check" : "alert")}<span>${escapeHtml(message)}</span>`;
  el.toasts.append(node);
  setTimeout(() => node.remove(), 2600);
}

// ---------------------------------------------------------------- startup
async function init() {
  try {
    const health = await fetch("/api/health").then((r) => r.json());
    el.status.dataset.state = "ok";
    el.statusText.textContent = `Model ready · ${health.classes} items · ${health.device.toUpperCase()}`;
    el.status.title = health.model;
    state.catalog = await fetch("/api/catalog").then((r) => r.json());
    el.search.placeholder = `Not right? Search ${state.catalog.length} items or type a PLU…`;
  } catch {
    el.status.dataset.state = "error";
    el.statusText.textContent = "Server offline";
  }
  renderTicket();
}

// ---------------------------------------------------------------- image in
function fitPhoto() {
  // Scale the photo (up or down) to fill the stage without distortion.
  const { naturalWidth: w, naturalHeight: h } = el.photo;
  if (!w || !h || el.viewer.hidden) return;
  const box = el.viewer.getBoundingClientRect();
  const scale = Math.min((box.width - 24) / w, (box.height - 24) / h);
  el.photo.style.width = `${Math.round(w * scale)}px`;
  el.photo.style.height = `${Math.round(h * scale)}px`;
}
el.photo.addEventListener("load", fitPhoto);
window.addEventListener("resize", fitPhoto);

function setMode(mode) {
  el.stage.dataset.mode = mode;
  el.dropzone.hidden = mode !== "empty";
  el.viewer.hidden = mode !== "image";
  el.camera.hidden = mode !== "camera";
  el.clearBtn.disabled = mode === "empty";
  el.focusBtn.disabled = mode !== "image";
}

async function handleFile(blob, note = "") {
  if (!blob) return;
  if (blob.size > 25 * 1024 * 1024) return toast("That image is over 25 MB", "err");
  stopCamera();
  state.file = blob;
  state.sourceNote = note;
  state.focus = null;
  setFocusing(false);
  el.focusBox.hidden = true;
  setMode("image");

  const needsPreview = /hei[cf]/i.test(blob.type) || /\.hei[cf]$/i.test(blob.name || "") || !blob.type;
  if (!needsPreview) {
    const url = URL.createObjectURL(blob);
    el.photo.addEventListener("load", () => URL.revokeObjectURL(url), { once: true });
    el.photo.src = url;
  } else {
    el.photo.removeAttribute("src");
  }
  await analyze(needsPreview);
}

async function analyze(withPreview = false) {
  if (!state.file) return;
  const id = ++state.requestId;
  el.scan.hidden = false;
  el.meta.textContent = "Analysing…";
  const params = new URLSearchParams({ mode: "full" });
  if (state.focus) params.set("crop", [state.focus.x, state.focus.y, state.focus.w, state.focus.h].map((v) => v.toFixed(4)).join(","));
  if (withPreview) params.set("preview", "true");
  try {
    const response = await fetch(`/api/predict?${params}`, { method: "POST", body: state.file, headers: { "Content-Type": "application/octet-stream" } });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction failed");
    if (id !== state.requestId) return; // a newer photo replaced this one
    if (data.preview) el.photo.src = data.preview;
    state.result = data;
    renderResult(data);
    if (window.matchMedia("(max-width: 860px)").matches) el.result.scrollIntoView({ behavior: "smooth", block: "start" });
    const parts = [`${data.image_size[0]}×${data.image_size[1]}`, `${data.views_used} views`, `${data.elapsed_ms} ms`];
    if (state.focus) parts.unshift("focused");
    if (state.sourceNote) parts.unshift(state.sourceNote);
    el.meta.textContent = parts.join(" · ");
  } catch (error) {
    if (id !== state.requestId) return;
    el.meta.textContent = "";
    toast(error.message, "err");
    if (!state.result) setMode("empty");
  } finally {
    if (id === state.requestId) el.scan.hidden = true;
  }
}

function clearAll() {
  stopCamera();
  state.file = null;
  state.result = null;
  state.focus = null;
  state.requestId++;
  setFocusing(false);
  el.photo.removeAttribute("src");
  el.meta.textContent = "";
  el.scan.hidden = true;
  setMode("empty");
  el.result.hidden = true;
  el.resultEmpty.hidden = false;
}

// ---------------------------------------------------------------- results
const LEVEL_ICON = { high: "check", medium: "alert", low: "alert" };
const LEVEL_COLOR = { high: "var(--accent)", medium: "var(--amber)", low: "var(--red)" };

function pluButtons(suggestion) {
  if (!suggestion.plu_codes.length) {
    return `<div class="no-plu">No reliable PLU on file. Look it up manually.</div>`;
  }
  return suggestion.plu_codes.map((record, i) => `
    <button class="plu ${record.plu_type === "organic" ? "organic" : ""}" type="button" data-label="${suggestion.label}" data-index="${i}">
      <span class="code">${record.plu_code}${icon("plus")}</span>
      <span class="note">${escapeHtml(record.notes)}</span>
    </button>`).join("");
}

function renderResult(data) {
  el.resultEmpty.hidden = true;
  el.result.hidden = false;
  const [top, ...rest] = data.suggestions;

  el.banner.dataset.level = data.confidence_level;
  el.banner.querySelector("use").setAttribute("href", `#i-${LEVEL_ICON[data.confidence_level]}`);
  el.bannerText.textContent = data.message;

  el.topCard.dataset.level = data.confidence_level;
  el.topCard.style.animation = "none"; void el.topCard.offsetWidth; el.topCard.style.animation = "";
  el.topName.textContent = top.display_name;
  el.topCategory.textContent = top.category;
  el.topCategory.dataset.cat = top.category;
  el.topRing.style.setProperty("--p", top.confidence.toFixed(3));
  el.topRing.style.setProperty("--ring", LEVEL_COLOR[data.confidence_level]);
  el.topPct.textContent = pct(top.confidence);
  el.topPlus.innerHTML = pluButtons(top);

  el.alts.innerHTML = rest.map((s, i) => `
    <li class="alt" data-label="${s.label}" style="animation-delay:${i * 40}ms" title="Add ${escapeHtml(s.display_name)} to the ticket">
      <span class="rank">${i + 2}</span>
      <span class="name">${escapeHtml(s.display_name)}</span>
      <span class="pct">${s.confidence < 0.01 ? "<1%" : pct(s.confidence)}</span>
      <span class="bar"><i style="width:${Math.max(1, s.confidence * 100).toFixed(1)}%"></i></span>
      <span class="codes">${s.plu_codes.map((r) => r.plu_code).join(" · ") || "no PLU on file"}</span>
    </li>`).join("");
}

function suggestionByLabel(label) {
  return state.result?.suggestions.find((s) => s.label === label) || catalogItem(label);
}
function catalogItem(label) {
  return state.catalog.find((c) => c.label === label);
}

el.topPlus.addEventListener("click", (event) => {
  const button = event.target.closest(".plu");
  if (!button) return;
  const item = suggestionByLabel(button.dataset.label);
  addToTicket(item, item.plu_codes[Number(button.dataset.index)]);
});
el.alts.addEventListener("click", (event) => {
  const row = event.target.closest(".alt");
  if (!row) return;
  const item = suggestionByLabel(row.dataset.label);
  addToTicket(item, item.plu_codes[0]);
});

// ---------------------------------------------------------------- manual search
let searchMatches = [];
let searchActive = 0;
function runSearch() {
  const query = el.search.value.trim().toLowerCase();
  if (!query) { el.searchResults.hidden = true; return; }
  searchMatches = state.catalog
    .map((item) => {
      const name = item.display_name.toLowerCase();
      const codeHit = item.plu_codes.some((r) => r.plu_code.startsWith(query));
      const score = name.startsWith(query) ? 0 : name.includes(query) ? 1 : item.label.includes(query.replace(/\s+/g, "_")) ? 2 : codeHit ? 3 : 9;
      return { item, score };
    })
    .filter((m) => m.score < 9)
    .sort((a, b) => a.score - b.score || a.item.display_name.localeCompare(b.item.display_name))
    .slice(0, 8)
    .map((m) => m.item);
  searchActive = 0;
  el.searchResults.innerHTML = searchMatches.length
    ? searchMatches.map((item, i) => `<li data-i="${i}" class="${i === 0 ? "active" : ""}"><span>${escapeHtml(item.display_name)}</span><span class="codes">${item.plu_codes.map((r) => r.plu_code).join(" · ") || "—"}</span></li>`).join("")
    : `<li><span class="muted">No match</span></li>`;
  el.searchResults.hidden = false;
}
function pickSearch(i) {
  const item = searchMatches[i];
  if (!item) return;
  addToTicket(item, item.plu_codes[0]);
  el.search.value = "";
  el.searchResults.hidden = true;
}
el.search.addEventListener("input", runSearch);
el.search.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    searchActive = (searchActive + (event.key === "ArrowDown" ? 1 : -1) + searchMatches.length) % Math.max(1, searchMatches.length);
    [...el.searchResults.children].forEach((li, i) => li.classList.toggle("active", i === searchActive));
  } else if (event.key === "Enter") {
    pickSearch(searchActive);
  } else if (event.key === "Escape") {
    el.search.value = ""; el.searchResults.hidden = true; el.search.blur();
  }
});
el.searchResults.addEventListener("mousedown", (event) => {
  const li = event.target.closest("li[data-i]");
  if (li) { event.preventDefault(); pickSearch(Number(li.dataset.i)); }
});
el.search.addEventListener("blur", () => setTimeout(() => (el.searchResults.hidden = true), 120));

// ---------------------------------------------------------------- ticket
function addToTicket(item, record) {
  if (!item) return;
  const code = record?.plu_code || "—";
  const existing = state.ticket.find((t) => t.label === item.label && t.code === code);
  if (existing) existing.qty += 1;
  else state.ticket.unshift({ label: item.label, name: item.display_name, code, note: record?.notes || "", qty: 1 });
  saveTicket();
  toast(`Added ${item.display_name}${record ? ` · ${code}` : ""}`);
}
function saveTicket() {
  localStorage.setItem("cv-ticket", JSON.stringify(state.ticket));
  renderTicket();
}
function renderTicket() {
  el.ticket.innerHTML = state.ticket.map((t, i) => `
    <li>
      <span class="t-name">${escapeHtml(t.name)}</span>
      <span class="qty">
        <button type="button" data-act="dec" data-i="${i}" aria-label="One less">${icon("minus")}</button>
        <span>${t.qty}</span>
        <button type="button" data-act="inc" data-i="${i}" aria-label="One more">${icon("plus")}</button>
      </span>
      <span class="t-code">PLU ${escapeHtml(t.code)}</span>
    </li>`).join("");
  const count = state.ticket.reduce((n, t) => n + t.qty, 0);
  el.ticketEmpty.hidden = state.ticket.length > 0;
  el.ticketCount.textContent = count;
  el.ticketLines.textContent = `${state.ticket.length} line${state.ticket.length === 1 ? "" : "s"}`;
}
el.ticket.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-act]");
  if (!button) return;
  const line = state.ticket[Number(button.dataset.i)];
  line.qty += button.dataset.act === "inc" ? 1 : -1;
  if (line.qty <= 0) state.ticket.splice(Number(button.dataset.i), 1);
  saveTicket();
});
$("#clear-ticket").addEventListener("click", () => { state.ticket = []; saveTicket(); });

// ---------------------------------------------------------------- focus box
function setFocusing(on) {
  state.focusing = on;
  el.stage.classList.toggle("focusing", on);
  el.focusBtn.setAttribute("aria-pressed", String(on || !!state.focus));
}
el.focusBtn.addEventListener("click", () => {
  if (state.focus) { // second press removes the focus and re-runs on the full photo
    state.focus = null;
    el.focusBox.hidden = true;
    setFocusing(false);
    analyze();
    return;
  }
  setFocusing(!state.focusing);
  if (state.focusing) toast("Drag a box around the item");
});

let drag = null;
el.imgWrap.addEventListener("pointerdown", (event) => {
  if (!state.focusing) return;
  const rect = el.photo.getBoundingClientRect();
  drag = { rect, x0: event.clientX - rect.left, y0: event.clientY - rect.top };
  el.imgWrap.setPointerCapture(event.pointerId);
  event.preventDefault();
});
el.imgWrap.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const { rect, x0, y0 } = drag;
  const x1 = Math.min(Math.max(event.clientX - rect.left, 0), rect.width);
  const y1 = Math.min(Math.max(event.clientY - rect.top, 0), rect.height);
  drag.box = { left: Math.min(x0, x1), top: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) };
  Object.assign(el.focusBox.style, Object.fromEntries(Object.entries(drag.box).map(([k, v]) => [k, `${v}px`])));
  el.focusBox.hidden = false;
});
el.imgWrap.addEventListener("pointerup", () => {
  if (!drag) return;
  const { rect, box } = drag;
  drag = null;
  if (!box || box.width < 16 || box.height < 16) { el.focusBox.hidden = !state.focus; return; }
  state.focus = { x: box.left / rect.width, y: box.top / rect.height, w: box.width / rect.width, h: box.height / rect.height };
  Object.assign(el.focusBox.style, {
    left: `${state.focus.x * 100}%`, top: `${state.focus.y * 100}%`, width: `${state.focus.w * 100}%`, height: `${state.focus.h * 100}%`,
  });
  setFocusing(false);
  analyze();
});

// ---------------------------------------------------------------- camera
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) return el.fileInput.click();
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
    el.video.srcObject = state.stream;
    await el.video.play();
    setMode("camera");
  } catch {
    toast("Camera unavailable. Upload a photo instead.", "err");
  }
}
function stopCamera() {
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  el.video.srcObject = null;
  if (el.stage.dataset.mode === "camera") setMode(state.file ? "image" : "empty");
}
function takePhoto() {
  if (!state.stream) return;
  const canvas = document.createElement("canvas");
  canvas.width = el.video.videoWidth;
  canvas.height = el.video.videoHeight;
  canvas.getContext("2d").drawImage(el.video, 0, 0);
  canvas.toBlob((blob) => handleFile(blob, "Camera"), "image/jpeg", 0.92);
}
$("#shutter").addEventListener("click", takePhoto);
$("#stop-camera").addEventListener("click", stopCamera);

// ---------------------------------------------------------------- samples
async function loadSamples() {
  el.sampleGrid.innerHTML = "";
  try {
    const list = await fetch("/api/samples?count=12").then((r) => r.json());
    el.sampleGrid.innerHTML = list.map((s) => `
      <button class="sample" type="button" data-name="${encodeURI(s.name)}" data-truth="${escapeHtml(s.truth)}">
        <img src="/api/samples/${encodeURI(s.name)}" alt="Store photo of ${escapeHtml(s.truth)}" loading="lazy">
        <span>${escapeHtml(s.truth.replaceAll("-", " "))}</span>
      </button>`).join("");
  } catch {
    el.sampleGrid.innerHTML = `<p class="muted">Couldn't load samples.</p>`;
  }
}
function openSamples() {
  el.samples.hidden = false; el.samplesBackdrop.hidden = false;
  if (!el.sampleGrid.children.length) loadSamples();
}
function closeSamples() { el.samples.hidden = true; el.samplesBackdrop.hidden = true; }
el.sampleGrid.addEventListener("click", async (event) => {
  const button = event.target.closest(".sample");
  if (!button) return;
  closeSamples();
  const blob = await fetch(`/api/samples/${button.dataset.name}`).then((r) => r.blob());
  handleFile(blob, `Store photo · ${button.dataset.truth.replaceAll("-", " ")}`);
});
$("#open-samples").addEventListener("click", openSamples);
$("#close-samples").addEventListener("click", closeSamples);
$("#more-samples").addEventListener("click", loadSamples);
el.samplesBackdrop.addEventListener("click", closeSamples);

// ---------------------------------------------------------------- inputs & shortcuts
const pickFile = () => el.fileInput.click();
$("#pick-file").addEventListener("click", pickFile);
$("#tb-upload").addEventListener("click", pickFile);
$("#start-camera").addEventListener("click", startCamera);
$("#tb-camera").addEventListener("click", () => (state.stream ? takePhoto() : startCamera()));
el.clearBtn.addEventListener("click", clearAll);
$("#open-help").addEventListener("click", () => el.help.showModal());
el.fileInput.addEventListener("change", () => { handleFile(el.fileInput.files[0], "Upload"); el.fileInput.value = ""; });

["dragenter", "dragover"].forEach((type) => el.stage.addEventListener(type, (event) => { event.preventDefault(); el.stage.classList.add("dragging"); }));
["dragleave", "drop"].forEach((type) => el.stage.addEventListener(type, (event) => { event.preventDefault(); el.stage.classList.remove("dragging"); }));
el.stage.addEventListener("drop", (event) => {
  const file = [...event.dataTransfer.files].find((f) => f.type.startsWith("image/") || /\.hei[cf]$/i.test(f.name));
  if (file) handleFile(file, "Upload");
  else toast("Drop an image file", "err");
});
window.addEventListener("paste", (event) => {
  const item = [...(event.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) handleFile(item.getAsFile(), "Pasted");
});

window.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName);
  if (typing || el.help.open) return;
  const key = event.key.toLowerCase();
  if (key === "escape") {
    if (!el.samples.hidden) return closeSamples();
    if (state.focusing) return setFocusing(false);
    if (state.stream) return stopCamera();
    return clearAll();
  }
  if (key === "u") pickFile();
  else if (key === "c") state.stream ? takePhoto() : startCamera();
  else if (key === "f" && !el.focusBtn.disabled) el.focusBtn.click();
  else if (key === "s") openSamples();
  else if (key === "/") { event.preventDefault(); el.search.focus(); }
  else if (key === "?") el.help.showModal();
  else if (/^[1-5]$/.test(key) && state.result) {
    const suggestion = state.result.suggestions[Number(key) - 1];
    if (suggestion) addToTicket(suggestion, suggestion.plu_codes[0]);
  }
});

init();
