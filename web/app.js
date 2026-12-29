"use strict";

const ACTIVE_STATUSES = new Set(["starting", "loading_model", "running"]);
const POLL_INTERVAL_MS = 1000;

const state = {
  pollTimer: null,
  modalTargetInputId: null,
  modalCurrentPath: "",
  modalParentPath: null,
};

const elements = {};

/**
 * Envía una petición HTTP JSON al servidor local y lanza error legible si falla.
 * @param {string} url - Ruta del endpoint.
 * @param {RequestInit} [options] - Opciones para fetch.
 * @returns {Promise<object>} Respuesta JSON parseada.
 */
async function apiRequest(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Error HTTP ${response.status}`);
  }
  return data;
}

/**
 * Muestra u oculta el aviso de error del formulario principal.
 * @param {string} message - Texto del error; cadena vacía para ocultar.
 */
function showFormError(message) {
  elements.formError.textContent = message;
  elements.formError.hidden = !message;
}

/**
 * Formatea un tamaño en bytes a una cadena legible (KB, MB, GB).
 * @param {number} bytes - Cantidad de bytes.
 * @returns {string} Tamaño formateado.
 */
function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 1024) {
    return `${bytes || 0} B`;
  }
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(1)} ${units[unitIndex]}`;
}

/**
 * Devuelve el modo de trabajo seleccionado ("stems" o "karaoke").
 * @returns {string} Modo actual.
 */
function getSelectedMode() {
  const checked = document.querySelector('input[name="job-mode"]:checked');
  return checked ? checked.value : "stems";
}

/**
 * Muestra u oculta controles y etiquetas según el modo activo (pistas o karaoke).
 */
function syncModeUI() {
  const isKaraoke = getSelectedMode() === "karaoke";
  elements.karaokeOptions.hidden = !isKaraoke;
  elements.karaokeSummary.hidden = !isKaraoke;
  elements.stemsSummary.hidden = isKaraoke;
  elements.guitarOptionLabel.hidden = isKaraoke;
  elements.inputDirLabel.textContent = isKaraoke
    ? "Carpeta de canciones o archivo de audio (entrada)"
    : "Carpeta de canciones (entrada)";
  elements.btnStart.textContent = isKaraoke ? "Generar videoclips karaoke" : "Separar canciones";
}

/**
 * Actualiza el indicador visual de la pista de guitarra según la casilla.
 */
function syncGuitarChip() {
  const enabled = elements.includeGuitar.checked;
  elements.guitarChip.classList.toggle("track-chip-off", !enabled);
}

/**
 * Consulta /api/system y actualiza la insignia de GPU/CPU en la cabecera.
 */
async function loadSystemInfo() {
  try {
    const info = await apiRequest("/api/system");
    if (info.cuda_available) {
      elements.deviceBadge.textContent = `GPU: ${info.device_name}`;
      elements.deviceBadge.className = "badge badge-gpu";
    } else {
      elements.deviceBadge.textContent = "CPU (sin CUDA)";
      elements.deviceBadge.className = "badge badge-cpu";
    }
    if (info.default_background && !elements.backgroundPath.value.trim()) {
      elements.backgroundPath.value = info.default_background;
    }
  } catch (error) {
    elements.deviceBadge.textContent = "Hardware desconocido";
    elements.deviceBadge.className = "badge badge-neutral";
  }
}

/**
 * Renderiza la tabla de canciones usando textContent para evitar inyección HTML.
 * @param {Array<{name: string, detail: string, status: string, isError?: boolean}>} rows - Filas a mostrar.
 */
function renderSongList(rows) {
  elements.songsTbody.textContent = "";

  if (!rows.length) {
    const emptyRow = document.createElement("tr");
    emptyRow.className = "empty-row";
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.textContent = "Sin canciones cargadas todavía.";
    emptyRow.appendChild(cell);
    elements.songsTbody.appendChild(emptyRow);
    return;
  }

  for (const row of rows) {
    const tr = document.createElement("tr");

    const nameCell = document.createElement("td");
    nameCell.textContent = row.name;

    const detailCell = document.createElement("td");
    detailCell.className = row.isError ? "cell-detail cell-detail-error" : "cell-detail";
    detailCell.textContent = row.detail;

    const statusCell = document.createElement("td");
    const pill = document.createElement("span");
    pill.className = `pill pill-${row.status}`;
    pill.textContent = row.status;
    statusCell.appendChild(pill);

    tr.appendChild(nameCell);
    tr.appendChild(detailCell);
    tr.appendChild(statusCell);
    elements.songsTbody.appendChild(tr);
  }
}

/**
 * Escanea la carpeta de entrada indicada y previsualiza las canciones detectadas.
 */
async function scanInputDirectory() {
  const inputDir = elements.inputDir.value.trim();
  showFormError("");
  if (!inputDir) {
    showFormError("Introduce o explora primero una carpeta de entrada.");
    return;
  }

  try {
    const mode = getSelectedMode();
    const data = await apiRequest(
      `/api/scan?dir=${encodeURIComponent(inputDir)}&mode=${encodeURIComponent(mode)}`
    );
    elements.inputDir.value = data.dir;
    elements.progressCounter.textContent = `0 / ${data.count}`;
    elements.progressFill.style.width = "0%";
    elements.statusMessage.textContent = data.count
      ? `Encontradas ${data.count} canciones en ${data.dir}.`
      : `No hay archivos de audio compatibles en ${data.dir}.`;

    const rows = data.files.map((file) => ({
      name: file.name,
      detail: formatBytes(file.size_bytes),
      status: "pendiente",
    }));
    renderSongList(rows);
  } catch (error) {
    showFormError(error.message);
  }
}

/**
 * Envía la solicitud POST /api/start e inicia el sondeo periódico de estado.
 */
async function startSeparation() {
  showFormError("");
  const inputDir = elements.inputDir.value.trim();
  if (!inputDir) {
    showFormError("Debes seleccionar una carpeta de entrada.");
    return;
  }

  const mode = getSelectedMode();
  const payload = {
    mode,
    input_dir: inputDir,
    output_dir: elements.outputDir.value.trim(),
    include_guitar: elements.includeGuitar.checked,
    bitrate: elements.bitrate.value,
    skip_existing: elements.skipExisting.checked,
    background_path: elements.backgroundPath.value.trim(),
    lyrics_source: elements.lyricsSource.value,
  };

  try {
    const result = await apiRequest("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    updateJobUI(result.status);
    startPolling();
  } catch (error) {
    showFormError(error.message);
  }
}

/**
 * Solicita al servidor detener el proceso actual tras acabar la canción en curso.
 */
async function cancelSeparation() {
  try {
    await apiRequest("/api/cancel", { method: "POST" });
    await pollStatus();
  } catch (error) {
    showFormError(error.message);
  }
}

/**
 * Arranca el intervalo de consulta de progreso si no está activo.
 */
function startPolling() {
  if (state.pollTimer !== null) {
    return;
  }
  state.pollTimer = window.setInterval(pollStatus, POLL_INTERVAL_MS);
}

/**
 * Detiene el intervalo de consulta de progreso.
 */
function stopPolling() {
  if (state.pollTimer !== null) {
    window.clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

/**
 * Consulta /api/status y refleja el estado en la interfaz.
 */
async function pollStatus() {
  try {
    const snapshot = await apiRequest("/api/status");
    updateJobUI(snapshot);
    if (!ACTIVE_STATUSES.has(snapshot.status)) {
      stopPolling();
    }
  } catch (error) {
    stopPolling();
    showFormError(`No se pudo actualizar el estado: ${error.message}`);
  }
}

/**
 * Actualiza controles, barra de progreso, tabla de canciones y registro.
 * @param {object} snapshot - Estado devuelto por /api/status.
 */
function updateJobUI(snapshot) {
  const isRunning = ACTIVE_STATUSES.has(snapshot.status);
  elements.btnStart.disabled = isRunning;
  elements.btnScan.disabled = isRunning;
  elements.btnCancel.disabled = !isRunning;

  const total = snapshot.total || 0;
  const processed = snapshot.processed || 0;
  const percent = total > 0 ? Math.round((processed / total) * 100) : 0;

  elements.progressCounter.textContent = `${processed} / ${total}`;
  elements.progressFill.style.width = `${percent}%`;
  const progressBar = elements.progressFill.parentElement;
  progressBar.setAttribute("aria-valuenow", String(percent));
  elements.statusMessage.textContent = snapshot.message || "";

  if (snapshot.songs && snapshot.songs.length) {
    const rows = snapshot.songs.map((song) => ({
      name: song.name,
      detail: song.error ? song.error : song.output_dir,
      status: song.status,
      isError: Boolean(song.error),
    }));
    renderSongList(rows);
  }

  elements.logsOutput.textContent = (snapshot.logs || []).join("\n");
  elements.logsOutput.scrollTop = elements.logsOutput.scrollHeight;
}

/**
 * Abre el diálogo selector de carpetas vinculado a un campo de texto.
 * @param {string} targetInputId - ID del input que recibirá la carpeta elegida.
 * @param {string} title - Título del modal.
 */
async function openFolderModal(targetInputId, title) {
  state.modalTargetInputId = targetInputId;
  elements.modalTitle.textContent = title;
  elements.modalError.hidden = true;

  const currentVal = document.getElementById(targetInputId).value.trim();
  if (!elements.folderDialog.open) {
    elements.folderDialog.showModal();
  }
  await loadFolderEntries(currentVal);
}

/**
 * Carga y dibuja las subcarpetas de una ruta usando /api/browse.
 * @param {string} dirPath - Ruta a explorar (vacía para carpeta personal).
 */
async function loadFolderEntries(dirPath) {
  elements.modalError.hidden = true;
  try {
    const includeFiles =
      state.modalTargetInputId === "input-dir" && getSelectedMode() === "karaoke" ? "1" : "0";
    const data = await apiRequest(
      `/api/browse?dir=${encodeURIComponent(dirPath)}&include_files=${includeFiles}`
    );
    state.modalCurrentPath = data.current;
    state.modalParentPath = data.parent;

    elements.modalCurrentPath.textContent = data.current;
    elements.btnModalUp.disabled = !data.parent;
    elements.modalList.textContent = "";

    const files = includeFiles === "1" ? data.files || [] : [];
    if (!data.directories.length && !files.length) {
      const emptyItem = document.createElement("li");
      emptyItem.className = "folder-empty";
      emptyItem.textContent = "No hay subcarpetas ni audios compatibles aquí.";
      elements.modalList.appendChild(emptyItem);
      return;
    }

    for (const folder of data.directories) {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "folder-item";
      button.textContent = folder.name;
      button.addEventListener("click", () => loadFolderEntries(folder.path));
      li.appendChild(button);
      elements.modalList.appendChild(li);
    }

    for (const file of files) {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "folder-item folder-item-file";
      button.textContent = `♪ ${file.name}`;
      button.addEventListener("click", () => selectAudioFile(file.path));
      li.appendChild(button);
      elements.modalList.appendChild(li);
    }
  } catch (error) {
    elements.modalError.textContent = error.message;
    elements.modalError.hidden = false;
  }
}

/**
 * Selecciona un único archivo de audio desde el diálogo y lo previsualiza.
 * @param {string} filePath - Ruta absoluta del archivo de audio elegido.
 */
function selectAudioFile(filePath) {
  if (state.modalTargetInputId) {
    const input = document.getElementById(state.modalTargetInputId);
    input.value = filePath;
    if (state.modalTargetInputId === "input-dir") {
      scanInputDirectory();
    }
  }
  elements.folderDialog.close();
}

/**
 * Asigna la carpeta seleccionada en el diálogo al campo correspondiente.
 */
function selectCurrentFolder() {
  if (state.modalTargetInputId && state.modalCurrentPath) {
    const input = document.getElementById(state.modalTargetInputId);
    input.value = state.modalCurrentPath;
    if (state.modalTargetInputId === "input-dir") {
      scanInputDirectory();
    }
  }
  elements.folderDialog.close();
}

/**
 * Enlaza referencias del DOM, registra eventos e inicializa el estado de la página.
 */
function initApp() {
  elements.deviceBadge = document.getElementById("device-badge");
  elements.inputDir = document.getElementById("input-dir");
  elements.inputDirLabel = document.getElementById("input-dir-label");
  elements.outputDir = document.getElementById("output-dir");
  elements.includeGuitar = document.getElementById("include-guitar");
  elements.guitarOptionLabel = document.getElementById("guitar-option-label");
  elements.skipExisting = document.getElementById("skip-existing");
  elements.bitrate = document.getElementById("bitrate");
  elements.guitarChip = document.getElementById("guitar-chip");
  elements.karaokeOptions = document.getElementById("karaoke-options");
  elements.backgroundPath = document.getElementById("background-path");
  elements.lyricsSource = document.getElementById("lyrics-source");
  elements.stemsSummary = document.getElementById("stems-summary");
  elements.karaokeSummary = document.getElementById("karaoke-summary");
  elements.modeRadios = document.querySelectorAll('input[name="job-mode"]');
  elements.btnBrowseInput = document.getElementById("btn-browse-input");
  elements.btnBrowseOutput = document.getElementById("btn-browse-output");
  elements.btnScan = document.getElementById("btn-scan");
  elements.btnStart = document.getElementById("btn-start");
  elements.btnCancel = document.getElementById("btn-cancel");
  elements.formError = document.getElementById("form-error");
  elements.progressCounter = document.getElementById("progress-counter");
  elements.progressFill = document.getElementById("progress-fill");
  elements.statusMessage = document.getElementById("status-message");
  elements.songsTbody = document.getElementById("songs-tbody");
  elements.logsOutput = document.getElementById("logs-output");

  elements.folderDialog = document.getElementById("folder-dialog");
  elements.modalTitle = document.getElementById("modal-title");
  elements.modalCurrentPath = document.getElementById("modal-current-path");
  elements.modalList = document.getElementById("modal-list");
  elements.modalError = document.getElementById("modal-error");
  elements.btnModalUp = document.getElementById("btn-modal-up");
  elements.btnModalClose = document.getElementById("btn-modal-close");
  elements.btnModalSelect = document.getElementById("btn-modal-select");

  elements.includeGuitar.addEventListener("change", syncGuitarChip);
  for (const radio of elements.modeRadios) {
    radio.addEventListener("change", syncModeUI);
  }
  elements.btnScan.addEventListener("click", scanInputDirectory);
  elements.btnStart.addEventListener("click", startSeparation);
  elements.btnCancel.addEventListener("click", cancelSeparation);
  elements.btnBrowseInput.addEventListener("click", () =>
    openFolderModal("input-dir", "Seleccionar carpeta de entrada")
  );
  elements.btnBrowseOutput.addEventListener("click", () =>
    openFolderModal("output-dir", "Seleccionar carpeta de salida")
  );
  elements.btnModalUp.addEventListener("click", () => {
    if (state.modalParentPath) {
      loadFolderEntries(state.modalParentPath);
    }
  });
  elements.btnModalClose.addEventListener("click", () => elements.folderDialog.close());
  elements.btnModalSelect.addEventListener("click", selectCurrentFolder);

  syncModeUI();
  syncGuitarChip();
  loadSystemInfo();
  pollStatus().then(() => {
    if (elements.btnCancel.disabled === false) {
      startPolling();
    }
  });
}

document.addEventListener("DOMContentLoaded", initApp);
