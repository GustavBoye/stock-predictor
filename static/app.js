const currency = new Intl.NumberFormat(undefined, { style: "currency", currency: "USD" });
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 });
const signedPercent = new Intl.NumberFormat(undefined, { style: "percent", signDisplay: "always", maximumFractionDigits: 2 });
const settingsKey = "marketLensJointSettings";
const tickersKey = "marketLensTickers";
const evaluatedSnapshotKey = "marketLensEvaluatedSnapshot";
const trendRunsKey = "marketLensTrendRuns";
const workflowTitles = {
  dashboard: "Step 1 · Data",
  settings: "Step 2 · Define models",
  evaluation: "Step 3 · Evaluate on hidden months",
  final: "Step 4 · Train final models",
  information: "Project information",
};
const selectControls = {
  period: "period", horizon: "horizon", "validation-fraction": "validation_fraction", patience: "patience",
  "max-epochs": "max_epochs", "batch-size": "batch_size", "learning-rate": "learning_rate",
  "conv-width": "conv_width", "kernel-size": "kernel_size", stride: "stride",
  "skip-threshold": "skip_threshold", "skip-after-epochs": "skip_after_epochs",
};
const rangeControls = {
  "spatial-dropout": { key: "spatial_dropout", min: 0, max: 0.95, integer: false },
  dropout: { key: "dropout", min: 0, max: 0.9, integer: false },
  "conv-blocks": { key: "conv_blocks", min: 1, max: 5, integer: true },
  "dense-units": { key: "dense_units", min: 4, max: 256, integer: true },
};
const checkControls = {
  "augment-inverted": "augment_inverted", "randomize-architecture": "randomize_architecture",
  "input-dropout-enabled": "input_dropout_enabled",
};
const $ = (selector) => document.querySelector(selector);

// ------------------------------------------------------------------ settings

function tickers() {
  return [...new Set($("#tickers").value.split(",").map((ticker) => ticker.trim().toUpperCase()).filter(Boolean))];
}

function contextWindows() {
  return [...new Set($("#context-windows").value.split(",").map((value) => value.trim()).filter(Boolean).map(Number))];
}

function selectedFields() {
  return ["close", ...[...document.querySelectorAll("input[data-field]")]
    .filter((input) => input.checked && input.dataset.field !== "close").map((input) => input.dataset.field)];
}

function testMonths() {
  const checked = $("input[name='test-months']:checked");
  return checked ? Number(checked.value) : 3;
}

function config() {
  const settings = {
    period: $("#period").value,
    target_type: $("input[name='target-type']:checked").value,
    context_windows: contextWindows(),
    ensemble_members: Number($("#ensemble-members").value),
    fields: selectedFields(),
    refresh_data: false,
    trends_enabled: trendsEnabled(),
    trend_terms: trendsEnabled() ? trendTerms() : [],
    trends_compare: trendsEnabled() && $("#trends-compare").checked,
  };
  for (const [id, key] of Object.entries(selectControls)) {
    if (key !== "period") settings[key] = Number($(`#${id}`).value);
  }
  for (const [id, key] of Object.entries(checkControls)) settings[key] = $(`#${id}`).checked;
  for (const [id, range] of Object.entries(rangeControls)) {
    settings[range.key] = [Number($(`#${id}-min`).value), Number($(`#${id}-max`).value)];
  }
  return settings;
}

function saveSettings() {
  localStorage.setItem(settingsKey, JSON.stringify({
    ...config(), context_windows: $("#context-windows").value, test_months: testMonths(),
    trend_terms_text: $("#trend-terms").value, trends_compare_choice: $("#trends-compare").checked,
  }));
}

function restoreSettings() {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(settingsKey) || "{}");
  } catch {
    saved = {};
  }
  for (const [id, key] of Object.entries(selectControls)) {
    const select = $(`#${id}`);
    if (saved[key] !== undefined && [...select.options].some((option) => option.value === String(saved[key]))) {
      select.value = String(saved[key]);
    }
  }
  for (const [id, key] of Object.entries(checkControls)) {
    if (typeof saved[key] === "boolean") $(`#${id}`).checked = saved[key];
  }
  for (const [id, range] of Object.entries(rangeControls)) {
    if (Array.isArray(saved[range.key]) && saved[range.key].length === 2) {
      $(`#${id}-min`).value = String(saved[range.key][0]);
      $(`#${id}-max`).value = String(saved[range.key][1]);
    }
  }
  if (Array.isArray(saved.fields)) {
    document.querySelectorAll("input[data-field]").forEach((input) => {
      if (input.dataset.field !== "close") input.checked = saved.fields.includes(input.dataset.field);
    });
  }
  if (["average", "final"].includes(saved.target_type)) {
    $(`input[name="target-type"][value="${saved.target_type}"]`).checked = true;
  }
  if (typeof saved.context_windows === "string" && saved.context_windows.trim()) $("#context-windows").value = saved.context_windows;
  if (Number.isInteger(saved.ensemble_members)) $("#ensemble-members").value = String(saved.ensemble_members);
  const months = $(`input[name="test-months"][value="${saved.test_months}"]`);
  if (months) months.checked = true;
  const previousTickers = localStorage.getItem(tickersKey);
  if (previousTickers) $("#tickers").value = previousTickers;
  $("#trend-terms").value = typeof saved.trend_terms_text === "string" && saved.trend_terms_text.trim()
    ? saved.trend_terms_text : window.SUGGESTED_TERMS.join("\n");
  if (typeof saved.trends_enabled === "boolean") $("#trends-enabled").checked = saved.trends_enabled;
  if (typeof saved.trends_compare_choice === "boolean") $("#trends-compare").checked = saved.trends_compare_choice;
}

function contextWindowProblem() {
  const raw = $("#context-windows").value.split(",").map((value) => value.trim()).filter(Boolean);
  if (!raw.length) return "Step 2: enter at least one context window, for example 32.";
  const bad = raw.filter((value) => !/^\d+$/.test(value) || Number(value) < 8 || Number(value) > 120);
  if (bad.length) {
    return `Step 2: context window${bad.length === 1 ? "" : "s"} “${bad.join(", ")}” ${bad.length === 1 ? "is" : "are"} not allowed. `
      + "Use whole numbers of trading days from 8 to 120, separated by commas (for example 16, 32, 64).";
  }
  if (new Set(raw.map(Number)).size > 5) return "Step 2: use at most 5 different context windows.";
  return null;
}

function architectureProblem() {
  for (const [id, range] of Object.entries(rangeControls)) {
    const low = Number($(`#${id}-min`).value);
    const high = Number($(`#${id}-max`).value);
    const name = id.replace("-", " ");
    if (!Number.isFinite(low) || !Number.isFinite(high) || low < range.min || high > range.max || low > high
        || (range.integer && (!Number.isInteger(low) || !Number.isInteger(high)))) {
      return `Step 2: ${name} must be ${range.integer ? "whole numbers " : ""}between ${range.min} and ${range.max}, with “from” not above “to”.`;
    }
  }
  return null;
}


// ------------------------------------------------------------------ network shape & speed window

const shapeState = { show: "middle", summary: null, measured: null, request: 0, timer: null };
const formatCount = (value) => (value >= 1e6 ? `${(value / 1e6).toFixed(2)}M` : value >= 1e3 ? `${(value / 1e3).toFixed(1)}k` : String(value));

function setControl(id, value) {
  const control = $(`#${id}`);
  if (control.type === "checkbox") control.checked = Boolean(value);
  else control.value = String(value);
  control.dispatchEvent(new Event("change", { bubbles: true }));
}

const presets = {
  notebook: { "conv-width": 0, "kernel-size": 3, stride: 2, "input-dropout-enabled": true, "conv-blocks-min": 2, "conv-blocks-max": 4, "dense-units-min": 16, "dense-units-max": 64 },
  fast: { "conv-width": 64, "kernel-size": 3, stride: 2, "input-dropout-enabled": false, "conv-blocks-min": 2, "conv-blocks-max": 3, patience: 8 },
};

function scheduleSummary() {
  clearTimeout(shapeState.timer);
  shapeState.timer = setTimeout(() => fetchSummary(false), 450);
}

async function fetchSummary(measure) {
  const error = $("#shape-error");
  const fields = selectedFields().length;
  const problem = contextWindowProblem() || architectureProblem();
  if (dataState.ready.length < 2 || problem) {
    error.textContent = problem || "Step 1: at least two stocks with saved data are needed to show the network.";
    error.hidden = false;
    return;
  }
  error.hidden = true;
  const request = ++shapeState.request;
  const button = $("#measure-speed");
  if (measure) {
    button.disabled = true;
    button.textContent = "Measuring…";
  }
  try {
    const response = await fetch("/api/model/summary", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...config(), channels: channelCount(), outputs: dataState.ready.length, show: shapeState.show, measure }),
    });
    const summary = await response.json();
    if (!response.ok) throw new Error(summary.error || "Could not describe the network.");
    if (request !== shapeState.request && !measure) return;
    shapeState.summary = summary;
    if (measure) shapeState.measured = { ...summary, config: JSON.stringify(config()) };
    renderShape();
  } catch (failure) {
    error.textContent = failure.message;
    error.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Measure speed on this computer";
  }
}

function renderShape() {
  const summary = shapeState.summary;
  if (!summary) return;
  const cards = $("#shape-cards");
  cards.replaceChildren();
  const addCard = (label, value, detail, className = "") => {
    const box = document.createElement("div");
    box.className = `meter-card ${className}`;
    for (const [tag, text] of [["span", label], ["strong", value], ["small", detail]]) {
      const node = document.createElement(tag);
      node.textContent = text;
      box.append(node);
    }
    cards.append(box);
  };
  const rangeText = (pair) => (pair[0] === pair[1] ? "fixed by your ranges" : `${formatCount(pair[0])} – ${formatCount(pair[1])} across your ranges`);
  addCard("INPUT", `${summary.input_shape[0]} × ${summary.input_shape[1]}`, "channels × days read by every member");
  addCard("PARAMETERS", formatCount(summary.params), rangeText(summary.params_range));
  addCard("COMPUTE / EXAMPLE", `${formatCount(summary.macs)}`, `multiply-adds · ${rangeText(summary.macs_range)}`);
  const cheaper = summary.notebook_macs / summary.macs;
  addCard("VS NOTEBOOK DESIGN", cheaper >= 1.05 ? `${cheaper.toFixed(1)}× cheaper` : cheaper <= 0.95 ? `${(1 / cheaper).toFixed(1)}× costlier` : "same cost",
    `${formatCount(summary.notebook_params)} parameters, ${formatCount(summary.notebook_macs)} multiply-adds`, cheaper >= 1.05 ? "good" : cheaper <= 0.95 ? "mixed" : "");

  const body = $("#shape-body");
  body.replaceChildren();
  for (const layer of summary.layers) {
    const row = document.createElement("tr");
    const heavy = layer.macs_share >= 0.15;
    const light = layer.params === 0 && layer.macs === 0;
    if (light) row.className = "dim-row";
    const name = document.createElement("td");
    const title = document.createElement("strong");
    title.textContent = layer.layer;
    const detail = document.createElement("small");
    detail.textContent = layer.detail;
    name.append(title, detail);
    const shareCell = document.createElement("td");
    if (layer.macs) {
      const bar = document.createElement("div");
      bar.className = "share-bar";
      const fill = document.createElement("div");
      fill.className = `share-fill${heavy ? " heavy" : ""}`;
      fill.style.width = `${Math.max(2, layer.macs_share * 100)}%`;
      const label = document.createElement("span");
      label.textContent = `${(layer.macs_share * 100).toFixed(layer.macs_share < 0.1 ? 1 : 0)}%`;
      bar.append(fill);
      shareCell.append(bar, label);
    }
    row.append(name, makeCell(layer.shape.join(" × "), "mono"), makeCell(layer.params ? layer.params.toLocaleString() : "", "mono muted"), shareCell);
    body.append(row);
  }
  renderSpeed();
}

function expectedExamples(settings) {
  const years = { "1y": 1, "2y": 2, "5y": 5, "10y": 10 }[settings.period];
  const days = Math.max(60, Math.round(years * 252) - Math.max(...settings.context_windows) - settings.horizon);
  return Math.round(days * (1 - settings.validation_fraction) * (settings.augment_inverted ? 2 : 1));
}

function renderSpeed() {
  const panel = $("#speed-panel");
  panel.replaceChildren();
  const summary = shapeState.summary;
  const settings = config();
  const add = (parent, tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  };
  const measured = shapeState.measured && shapeState.measured.config === JSON.stringify(settings) ? shapeState.measured : null;
  const share = (pattern) => summary.layers.filter((layer) => pattern.test(layer.layer)).reduce((sum, layer) => sum + layer.macs_share, 0);
  const pointwiseShare = share(/pointwise/);

  if (measured) {
    const examples = expectedExamples(settings);
    const steps = Math.ceil(examples / settings.batch_size);
    const epoch = measured.step_seconds * steps;
    const networks = settings.ensemble_members * settings.context_windows.length;
    const lowEpochs = Math.min(settings.max_epochs, settings.patience + 3);
    const highEpochs = settings.max_epochs;
    const evalLow = (networks * lowEpochs * epoch) / 60;
    const evalHigh = (networks * highEpochs * epoch) / 60;
    const level = evalLow < 3 ? "good" : evalLow < 12 ? "mixed" : "bad";
    const verdict = add(panel, "div", `verdict ${level}`);
    add(verdict, "strong", "", { good: "Fast.", mixed: "Moderate.", bad: "Slow." }[level]);
    verdict.append(document.createTextNode(
      ` About ${epoch.toFixed(1)} s per epoch (${steps} steps of ${settings.batch_size} on ~${examples.toLocaleString()} examples, measured ${(measured.step_seconds * 1000).toFixed(0)} ms per step). `
      + `A member typically runs ${lowEpochs}–${highEpochs} epochs, so the Step 3 test takes roughly ${formatMinutes(evalLow)}–${formatMinutes(evalHigh)}, and Step 4 about ${formatMinutes(evalLow * 1.5)}–${formatMinutes(evalHigh * 1.5)}.`,
    ));
    const speedup = measured.notebook_step_seconds / measured.step_seconds;
    add(panel, "p", "meter-note",
      `Compared with your notebook’s design on this computer: ${speedup >= 1.05 ? `${speedup.toFixed(1)}× faster` : speedup <= 0.95 ? `${(1 / speedup).toFixed(1)}× slower` : "about the same speed"} `
      + `(${(measured.notebook_step_seconds * 1000).toFixed(0)} ms per step).`);
    add(panel, "p", "meter-note", `Training uses ${measured.cpu_threads} threads (your physical cores). Using every hyper-threaded core was measured to be several times slower for networks this small.`);
    if (measured.cpu_busy_percent !== null && measured.cpu_busy_percent > 40) {
      add(panel, "p", "meter-note bad",
        `The CPU is ${Math.round(measured.cpu_busy_percent)}% busy with other programs right now, so these times are pessimistic. Close other heavy programs for a truer number.`);
    }
  } else {
    add(panel, "p", "meter-note",
      "Click “Measure speed on this computer” for real timings: it runs a few training steps of this exact network (about a second) and estimates the time of a full test and final training.");
  }

  const tips = [];
  if (settings.conv_width === 0 && dataState.ready.length * settings.fields.length > 128 && pointwiseShare > 0.5) {
    tips.push({ text: `${Math.round(pointwiseShare * 100)}% of the multiply-adds are the channel-mixing 1×1 convolutions, which use as many filters as there are input channels (${dataState.ready.length * settings.fields.length}). 64 filters cuts parameters and compute roughly 10×. Measured speed gain is smaller — about 1.5× on this machine — because the per-channel convolutions and the optimizer step remain.`, label: "Use 64 filters", apply: () => setControl("conv-width", 64) });
  }
  if (settings.augment_inverted) {
    tips.push({ text: "Mirrored copies double the number of training examples, so every epoch takes about twice as long. Compare the Step 3 grade with and without before deciding whether they earn that.", label: "Turn mirrored copies off", apply: () => setControl("augment-inverted", false) });
  }
  if (settings.input_dropout_enabled && dataState.ready.length * settings.fields.length > 128) {
    tips.push({ text: "Element-wise dropout on the raw input draws a random number for every value of every example. In my measurements, switching it off made a step about a third faster. Channel (spatial) dropout is cheap and stays on.", label: "Turn input dropout off", apply: () => setControl("input-dropout-enabled", false) });
  }
  if (settings.patience > 8) {
    tips.push({ text: `Patience ${settings.patience} lets each member run ${settings.patience} epochs past its best one. Validation loss is noisy and usually peaks within the first few epochs, so a shorter patience saves a lot of time.`, label: "Set patience to 8", apply: () => setControl("patience", 8) });
  }
  if (settings.conv_blocks[1] > 3 && settings.conv_width === 0) {
    tips.push({ text: "Each extra conv block adds roughly half the previous block's cost (stride 2 halves the days), while the dense layer only shrinks slightly. More blocks mean slower, not faster.", label: "Allow 2–3 blocks", apply: () => { setControl("conv-blocks-max", 3); } });
  }
  if (settings.stride === 1) {
    tips.push({ text: "Stride 1 keeps all days in every block, so each block costs as much as the first one.", label: "Use stride 2", apply: () => setControl("stride", 2) });
  }
  if (tips.length) {
    add(panel, "h4", "preview-heading", "Ways to make this faster");
    const list = add(panel, "ul", "tip-list");
    for (const tip of tips) {
      const item = add(list, "li");
      add(item, "span", "", tip.text);
      const button = add(item, "button", "secondary-button", tip.label);
      button.type = "button";
      button.addEventListener("click", tip.apply);
    }
  } else {
    add(panel, "p", "meter-note good", "No obvious speed-ups left in these settings.");
  }
}

function formatMinutes(minutes) {
  return minutes < 1 ? "under a minute" : minutes < 90 ? `${Math.round(minutes)} min` : `${(minutes / 60).toFixed(1)} h`;
}

// ------------------------------------------------------------------ Google Trends (optional)

const trendsState = { states: [], timer: null, jobId: null, fetching: false, request: 0 };
const stateText = {
  saved: ["✓ Saved", "text-good"],
  stale: ["Saved · older than a week", "text-warn"],
  missing: ["Not fetched yet", "text-bad"],
  low_volume: ["Saved · too little search volume, ignored", "text-warn"],
};

function trendsEnabled() {
  return $("#trends-enabled").checked;
}

function trendTerms() {
  const seen = new Set();
  const terms = [];
  for (const raw of $("#trend-terms").value.split(/[\n,;]+/)) {
    const term = raw.replace(/\s+/g, " ").trim();
    if (term && !seen.has(term.toLowerCase())) {
      seen.add(term.toLowerCase());
      terms.push(term);
    }
  }
  return terms;
}

function trendCount(name) {
  return trendsState.states.filter((item) => item.state === name).length;
}

function usableTrendCount() {
  return trendsEnabled() ? trendCount("saved") + trendCount("stale") : 0;
}

function trendsProblem() {
  if (!trendsEnabled()) return null;
  if (!trendTerms().length) return "Step 1: Google Trends is on but has no search terms. Add some, or switch it off.";
  if (trendCount("missing")) return `Step 1: Google Trends is on, but ${trendCount("missing")} search term${trendCount("missing") === 1 ? " is" : "s are"} not fetched yet. Fetch them, or switch Google Trends off.`;
  if (!usableTrendCount()) return "Step 1: none of the saved search terms has enough search volume to use. Try other terms or switch Google Trends off.";
  return null;
}

function applyTrendsSwitch() {
  const on = trendsEnabled();
  $("#trends-body").hidden = !on;
  $("#trends-switch-text").textContent = on ? "On" : "Off";
  $("#trends-card").classList.toggle("on", on);
  $("#trends-blurb").textContent = on
    ? "On: the search terms below are downloaded from Google once, saved on this computer, and added as extra input channels in Steps 3 and 4. Switch it off at any time to go back to prices and volumes only."
    : "Adds how much people search for words like “recession” or “layoffs” as extra inputs next to the stock prices, so the model can look for early signals. Off by default — while it is off, nothing in Steps 2–4 changes.";
  $("#trends-compare-field").hidden = !on;
  $("#trends-field").checked = on;
}

function scheduleTrendsStatus() {
  clearTimeout(trendsState.timer);
  trendsState.timer = setTimeout(refreshTrendsStatus, 400);
}

async function refreshTrendsStatus() {
  if (!trendsEnabled()) {
    trendsState.states = [];
    onSettingsChanged();
    return;
  }
  const terms = trendTerms();
  $("#trends-term-count").textContent = `${terms.length} of up to 60 terms${terms.length > 60 ? " — too many, remove some" : ""}`;
  $("#trends-term-count").classList.toggle("field-error", terms.length > 60);
  if (!terms.length) {
    trendsState.request += 1;  // drop any answer still on its way for an older version of the list
    trendsState.states = [];
    renderTrendsPanel();
    onSettingsChanged();
    return;
  }
  const request = ++trendsState.request;
  try {
    const response = await fetch(`/api/trends/status?${new URLSearchParams({ terms: terms.join("\n") })}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not read the saved search terms.");
    if (request !== trendsState.request) return;  // a newer edit of the list is already being checked
    trendsState.states = data.terms;
    renderTrendsPanel();
  } catch (error) {
    if (request !== trendsState.request) return;
    trendsState.states = [];
    showError("trends-status", error.message);
  }
  onSettingsChanged();
}

function renderTrendsPanel() {
  const states = trendsState.states;
  const body = $("#trends-body-rows");
  body.replaceChildren();
  for (const item of states) {
    const [label, className] = stateText[item.state];
    const age = item.age_days === null ? "—" : item.age_days < 1 ? "today" : `${Math.round(item.age_days)} day${Math.round(item.age_days) === 1 ? "" : "s"} ago`;
    const row = document.createElement("tr");
    row.dataset.term = item.term;
    row.append(makeCell(item.term, "mono"), makeCell(item.weeks ? String(item.weeks) : "—", "mono muted"), makeCell(age, "mono muted"), makeCell(label, `mono ${className}`));
    if (item.state !== "missing") {
      row.className = "clickable-row";
      row.title = `Show the weekly search interest for “${item.term}” and compare it with a stock`;
      row.addEventListener("click", () => openTrendPreview(item.term));
    }
    body.append(row);
  }
  const missing = trendCount("missing");
  const banner = $("#trends-banner");
  banner.replaceChildren();
  const lead = document.createElement("strong");
  let text;
  if (!states.length) {
    banner.className = "verdict mixed";
    lead.textContent = "No search terms yet.";
    text = " Add some above, or use the suggested list.";
  } else if (missing) {
    banner.className = "verdict mixed";
    lead.textContent = `${missing} of ${states.length} terms still need to be fetched.`;
    text = ` Fetching is slow on purpose because Google limits requests: about 15 seconds per term, so roughly ${Math.max(1, Math.round(missing * 15 / 60))} min. You can stop at any time — whatever is saved is kept and the next fetch continues from there.`;
  } else if (!usableTrendCount()) {
    banner.className = "verdict bad";
    lead.textContent = "No usable terms.";
    text = " All saved terms have too little search volume (Google reports zeros). Try other, more popular terms.";
  } else {
    banner.className = "verdict good";
    lead.textContent = `✓ ${usableTrendCount()} of ${states.length} terms are ready.`;
    const notes = [];
    if (trendCount("low_volume")) notes.push(`${trendCount("low_volume")} will be ignored for low search volume`);
    if (trendCount("stale")) notes.push(`${trendCount("stale")} are older than a week — refresh if you like`);
    text = ` They are saved on this computer and will be added as input channels in Steps 3 and 4${notes.length ? `; ${notes.join("; ")}` : ""}.`;
  }
  banner.append(lead, document.createTextNode(text));
  const fetchButton = $("#trends-fetch");
  fetchButton.hidden = trendsState.fetching || !missing;
  fetchButton.querySelector(".button-label").textContent = `Fetch ${missing} missing term${missing === 1 ? "" : "s"}`;
  $("#trends-refresh").hidden = trendsState.fetching || !states.length;
  $("#trends-stop").hidden = !trendsState.fetching;
  renderTermGroups();
}

async function fetchTrends(refresh) {
  const terms = trendTerms();
  if (!terms.length || trendsState.fetching) return;
  trendsState.fetching = true;
  renderTrendsPanel();
  const progress = $("#trends-progress");
  const fill = $("#trends-progress-fill");
  const text = $("#trends-progress-text");
  progress.hidden = false;
  fill.style.width = "0%";
  text.textContent = "Starting…";
  setStatus("trends-status", "Downloading from Google Trends…");
  try {
    const startResponse = await fetch("/api/trends/fetch", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ terms, refresh }),
    });
    const started = await startResponse.json();
    if (!startResponse.ok) throw new Error(started.error || "Could not start the download.");
    trendsState.jobId = started.job_id;
    const total = started.total_networks;
    let next = 0;
    let done = 0;
    let final = null;
    while (!final) {
      const response = await fetch(`/api/jobs/${started.job_id}?since=${next}`);
      const status = await response.json();
      if (!response.ok) throw new Error(status.error || "Lost contact with the download.");
      next = status.next;
      for (const event of status.events) {
        if (event.type === "trend_start") text.textContent = `Fetching “${event.term}” (${event.position} of ${event.total})…`;
        if (event.type === "trend_wait") text.textContent = `Google asked us to slow down — waiting ${event.seconds} s before trying “${event.term}” again…`;
        if (event.type === "trend_saved") {
          done += 1;
          fill.style.width = `${Math.round((done / total) * 100)}%`;
          text.textContent = `Saved “${event.term}” (${event.weeks} weeks). ${done} of ${total} done.`;
        }
      }
      if (status.status !== "running") final = status;
      else await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    if (final.status === "error") throw new Error(final.error || "The download failed.");
    if (final.status === "cancelled") {
      setStatus("trends-status", "Stopped. The terms already downloaded are saved; fetch again to continue.");
    } else {
      const result = final.response;
      if (result.stopped_by_limit) {
        showError("trends-status", `Google is limiting requests right now. ${result.saved.length} term${result.saved.length === 1 ? " was" : "s were"} saved; try the rest again in a few minutes.`);
      } else if (result.failed.length) {
        showError("trends-status", `${result.saved.length} saved. ${result.failed.length} failed: ${result.failed.map((item) => `“${item.term}” (${item.error})`).join("; ")}`);
      } else {
        setStatus("trends-status", `Done — ${result.saved.length} term${result.saved.length === 1 ? "" : "s"} saved.`);
      }
    }
  } catch (error) {
    showError("trends-status", error instanceof Error ? error.message : "The download failed.");
  } finally {
    trendsState.fetching = false;
    trendsState.jobId = null;
    $("#trends-progress").hidden = true;
    invalidateEvaluation();
    await refreshTrendsStatus();
  }
}

async function stopTrendsFetch() {
  if (!trendsState.jobId) return;
  $("#trends-stop").disabled = true;
  $("#trends-progress-text").textContent = "Stopping after the current term…";
  await fetch(`/api/jobs/${trendsState.jobId}/cancel`, { method: "POST" });
  $("#trends-stop").disabled = false;
}

// ---- Suggested term groups (one-click add) and the click-a-term preview
function setTerms(list) {
  $("#trend-terms").value = list.join("\n");
  invalidateEvaluation();
  renderTermGroups();
  scheduleTrendsStatus();
}

function renderTermGroups() {
  const host = $("#trend-groups");
  if (!host) return;
  host.replaceChildren();
  const current = trendTerms();
  const have = new Set(current.map((term) => term.toLowerCase()));
  const known = new Map(trendsState.states.map((item) => [item.term.toLowerCase(), item.state]));
  for (const [name, group] of Object.entries(window.TERM_GROUPS || {})) {
    const inList = group.terms.filter((term) => have.has(term.toLowerCase())).length;
    const card = document.createElement("div");
    card.className = `group-card${inList === group.terms.length ? " full" : inList ? " partial" : ""}`;
    const head = document.createElement("div");
    head.className = "group-card-head";
    const title = document.createElement("strong");
    title.textContent = name;
    const count = document.createElement("small");
    count.textContent = `${inList} of ${group.terms.length} in your list`;
    head.append(title, count);
    const description = document.createElement("p");
    description.textContent = group.description;
    const chips = document.createElement("div");
    chips.className = "term-chips";
    for (const term of group.terms) {
      const chip = document.createElement("button");
      chip.type = "button";
      const on = have.has(term.toLowerCase());
      chip.className = `term-chip${on ? " on" : ""}`;
      const state = known.get(term.toLowerCase());
      chip.textContent = `${on && (state === "saved" || state === "stale") ? "✓ " : ""}${term}`;
      chip.title = on ? "In your list — click to remove" : "Click to add";
      chip.addEventListener("click", () => {
        setTerms(on ? current.filter((item) => item.toLowerCase() !== term.toLowerCase()) : [...current, term]);
      });
      chips.append(chip);
    }
    const actions = document.createElement("div");
    actions.className = "group-actions";
    const addAll = document.createElement("button");
    addAll.type = "button";
    addAll.className = "member-button keep";
    addAll.textContent = inList === group.terms.length ? "All added" : "Add all";
    addAll.disabled = inList === group.terms.length;
    addAll.addEventListener("click", () => setTerms([...current, ...group.terms.filter((term) => !have.has(term.toLowerCase()))]));
    const removeAll = document.createElement("button");
    removeAll.type = "button";
    removeAll.className = "member-button drop";
    removeAll.textContent = "Remove all";
    removeAll.hidden = inList === 0;
    removeAll.addEventListener("click", () => {
      const drop = new Set(group.terms.map((term) => term.toLowerCase()));
      setTerms(current.filter((term) => !drop.has(term.toLowerCase())));
    });
    actions.append(addAll, removeAll);
    card.append(head, description, chips, actions);
    host.append(card);
  }
}

const trendPreview = { term: null, ticker: null, request: 0 };

async function openTrendPreview(term) {
  trendPreview.term = term;
  const panel = $("#trend-preview");
  panel.hidden = false;
  document.querySelectorAll("#trends-body-rows tr").forEach((row) => row.classList.toggle("selected-row", row.dataset.term === term));
  const select = $("#tp-stock");
  if (!select.options.length) {
    for (const ticker of dataState.ready) {
      const option = document.createElement("option");
      option.value = ticker;
      option.textContent = ticker;
      select.append(option);
    }
  }
  if (!trendPreview.ticker || ![...select.options].some((option) => option.value === trendPreview.ticker)) trendPreview.ticker = select.options[0] ? select.options[0].value : null;
  if (trendPreview.ticker) select.value = trendPreview.ticker;
  await loadTrendPreview();
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function leadLagArgs(stock, term) {
  return { lags: stock.lags, correlations: stock.correlation, band: stock.noise_band, ticker: stock.ticker, term };
}

function leadLagSentence(stock, term) {
  const ahead = stock.lags.map((lag, index) => ({ lag, value: stock.correlation[index] })).filter((item) => item.lag > 0 && item.value !== null);
  if (!ahead.length) return `Not enough overlapping weeks between “${term}” and ${stock.ticker} yet.`;
  const best = ahead.reduce((a, b) => (Math.abs(b.value) > Math.abs(a.value) ? b : a));
  if (Math.abs(best.value) <= stock.noise_band) {
    return `No offset stands out from noise: with ${stock.samples} weeks, the noise band is ±${stock.noise_band.toFixed(2)} and the strongest reading when searching comes first is only ${best.value >= 0 ? "+" : ""}${best.value.toFixed(2)} (${best.lag} week${best.lag === 1 ? "" : "s"} later).`;
  }
  return `Strongest link when searches come first: ${best.lag} week${best.lag === 1 ? "" : "s"} later, correlation ${best.value >= 0 ? "+" : ""}${best.value.toFixed(2)} — `
    + `${best.value > 0 ? `weeks with unusually high “${term}” searching were followed by higher ${stock.ticker} returns` : `weeks with unusually high “${term}” searching were followed by lower ${stock.ticker} returns`}. `
    + `The noise band is ±${stock.noise_band.toFixed(2)} (${stock.samples} weeks), but 4 offsets are checked, so one bar crossing it by chance is not surprising: treat it as a hint to test, not a signal.`;
}

async function loadTrendPreview() {
  const term = trendPreview.term;
  if (!term) return;
  const request = ++trendPreview.request;
  $("#tp-title").textContent = `🔍 “${term}” · loading…`;
  try {
    const query = new URLSearchParams({ term });
    if (trendPreview.ticker) query.set("ticker", trendPreview.ticker);
    const response = await fetch(`/api/trends/series?${query}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load this search term.");
    if (request !== trendPreview.request) return;
    const passed = data.checks.filter((check) => check.ok).length;
    $("#tp-title").textContent = `🔍 “${term}” · weekly search interest`;
    $("#tp-subtitle").textContent = `${data.dates.length} weeks from ${data.dates[0]} to ${data.dates[data.dates.length - 1]} · ${passed} of ${data.checks.length} checks passed`;
    drawTermCharts(data, { interest: $("#tp-interest"), z: $("#tp-z") });
    const checks = $("#tp-checks");
    checks.replaceChildren();
    for (const check of data.checks) {
      const item = document.createElement("li");
      item.className = check.ok ? "ok" : "warn";
      const title = document.createElement("strong");
      title.textContent = `${check.ok ? "✓" : "⚠"} ${check.label}`;
      const detail = document.createElement("small");
      detail.textContent = check.detail;
      item.append(title, detail);
      checks.append(item);
    }
    const compare = $(".tp-compare");
    compare.hidden = !data.stock;
    if (data.stock) {
      $("#tp-stock-name").textContent = data.stock.ticker;
      drawWeeklySeries($("#tp-stock-chart"), {
        dates: data.dates, values: data.stock.close, color: chartColors.actual, label: `${data.stock.ticker} weekly close`,
        format: (value) => currency.format(value).replace(/\.00$/, ""),
      });
      drawLeadLag($("#tp-leadlag"), leadLagArgs(data.stock, term));
      $("#tp-summary").textContent = leadLagSentence(data.stock, term);
      $("#tp-summary").className = "chart-summary";
    }
  } catch (error) {
    $("#tp-title").textContent = `“${term}”: ${error.message}`;
  }
}

function drawTermCharts(data, boxes) {
  const usable = (index) => `Usable by the model from ${data.available[index]}`;
  if (boxes.interest) {
    drawWeeklySeries(boxes.interest, {
      dates: data.dates, values: data.value, color: chartColors.predicted, label: "Search interest",
      format: (value) => value.toFixed(0), extra: usable,
    });
  }
  drawWeeklySeries(boxes.z, {
    dates: data.dates, values: data.z, color: "#8a70d6", label: "How unusual", height: 170,
    guides: [{ value: 1, label: "+1 unusually high" }, { value: 0, label: "typical" }, { value: -1, label: "−1 unusually low" }],
    format: (value) => `${value > 0 ? "+" : ""}${value.toFixed(1)}`, extra: usable,
  });
}

function validateInputs() {
  if (dataState.ready.length < 2) return "Step 1: at least two stocks with saved data are needed.";
  if (dataState.ready.length > 150) return "Step 1: choose no more than 150 stocks.";
  const members = Number($("#ensemble-members").value);
  if (!Number.isInteger(members) || members < 1 || members > 20) return "Step 2: choose 1 to 20 ensemble members.";
  return trendsProblem() || contextWindowProblem() || architectureProblem();
}

// ------------------------------------------------------------------ helpers

function showError(elementId, message) {
  const element = $(`#${elementId}`);
  element.textContent = message;
  element.classList.add("is-error");
  element.hidden = false;
}

function setStatus(elementId, message) {
  const element = $(`#${elementId}`);
  element.classList.remove("is-error");
  element.textContent = message;
  element.hidden = false;
}

function makeCell(text, className = "") {
  const cell = document.createElement("td");
  cell.textContent = text;
  if (className) cell.className = className;
  return cell;
}

function formatAge(hours) {
  if (hours === null || hours === undefined) return "unknown";
  if (hours < 1) return `${Math.max(1, Math.round(hours * 60))} min ago`;
  if (hours < 48) return `${Math.round(hours)} h ago`;
  return `${Math.round(hours / 24)} days ago`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.round(seconds);
  const minutes = Math.floor(total / 60);
  return minutes ? `${minutes}m ${String(total % 60).padStart(2, "0")}s` : `${total}s`;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function renderErrors(containerId, failures) {
  const container = $(`#${containerId}`);
  container.replaceChildren();
  container.hidden = failures.length === 0;
  for (const failure of failures) {
    const line = document.createElement("p");
    const ticker = document.createElement("strong");
    ticker.textContent = `${failure.ticker}: `;
    line.append(ticker, document.createTextNode(failure.error));
    container.append(line);
  }
  if (failures.length) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary-button";
    button.textContent = `Remove ${failures.length} stock${failures.length === 1 ? "" : "s"} from the watchlist`;
    button.addEventListener("click", () => {
      const failed = new Set(failures.map((failure) => failure.ticker));
      $("#tickers").value = tickers().filter((ticker) => !failed.has(ticker)).join(", ");
      localStorage.setItem(tickersKey, $("#tickers").value);
      container.replaceChildren();
      container.hidden = true;
      onSettingsChanged();
      refreshDataStatus();
    });
    container.append(button);
  }
}

// ------------------------------------------------------------------ step 1: data

const dataState = { key: null, ready: [], status: null, missing: [] };
let statusTimer = null;

function dataFingerprint() {
  return JSON.stringify({ tickers: tickers(), period: $("#period").value });
}

function updateCacheStatus(cache) {
  const symbols = Number(cache.tickers).toLocaleString();
  const rows = Number(cache.rows).toLocaleString();
  $("#cache-tickers").textContent = symbols;
  $("#cache-rows").textContent = rows;
  $("#cache-latest").textContent = cache.latest_date ? `Latest saved price: ${cache.latest_date}` : "No price history saved yet";
  $("#cache-badge").textContent = cache.rows ? `${symbols} symbols saved · ${rows} daily rows` : "No saved history yet";
  $("#sidebar-cache").textContent = cache.rows ? `${symbols} symbols saved locally` : "No prices saved yet";
}

function scheduleDataStatus() {
  clearTimeout(statusTimer);
  statusTimer = setTimeout(refreshDataStatus, 450);
}

async function refreshDataStatus() {
  const symbols = tickers();
  const key = dataFingerprint();
  if (!symbols.length) {
    Object.assign(dataState, { key, ready: [], status: null, missing: [] });
    renderDataTable();
    return;
  }
  try {
    const query = new URLSearchParams({ tickers: symbols.join(","), period: $("#period").value });
    const response = await fetch(`/api/data/status?${query}`);
    const status = await response.json();
    if (!response.ok) throw new Error(status.error || "Could not read the saved data.");
    if (key !== dataFingerprint()) return;
    const ready = status.results.filter((item) => item.covers_period).map((item) => item.ticker);
    const needsMore = status.results.filter((item) => !item.covers_period).map((item) => item.ticker);
    Object.assign(dataState, { key, ready, status, missing: [...status.missing, ...needsMore] });
    updateCacheStatus(status.cache);
    renderDataTable();
  } catch (error) {
    showError("request-status", error.message);
  }
  onSettingsChanged();
}

function renderDataTable() {
  const body = $("#fetch-body");
  body.replaceChildren();
  const status = dataState.status;
  const byTicker = new Map((status ? status.results : []).map((item) => [item.ticker, item]));
  for (const ticker of tickers()) {
    const item = byTicker.get(ticker);
    const row = document.createElement("tr");
    row.dataset.ticker = ticker;
    const state = !item ? ["Not saved yet", "text-bad"] : item.covers_period ? ["✓ Ready", "text-good"] : ["Needs older data", "text-warn"];
    row.append(
      makeCell(ticker, "mono"),
      makeCell(item ? Number(item.rows).toLocaleString() : "—", "mono"),
      makeCell(item ? item.first_date : "—", "mono muted"),
      makeCell(item ? item.data_as_of : "—", "mono muted"),
      makeCell(item ? formatAge(item.age_hours) : "—", "mono muted"),
      makeCell(state[0], `mono ${state[1]}`),
    );
    if (item) {
      row.className = "clickable-row";
      row.title = `Show ${ticker}'s saved prices and data checks`;
      row.addEventListener("click", () => openPreview(ticker));
    }
    body.append(row);
  }
  if (!tickers().length) {
    const row = document.createElement("tr");
    row.className = "empty-row";
    const cell = makeCell("Enter some stock symbols above.");
    cell.colSpan = 6;
    row.append(cell);
    body.append(row);
  }
  $("#fetch-count").textContent = `${dataState.ready.length} of ${tickers().length} ready`;
  renderDataBanner();
}

function renderDataBanner() {
  const banner = $("#data-banner");
  const status = dataState.status;
  const button = $("#fetch-data");
  const label = button.querySelector(".button-label");
  banner.replaceChildren();
  if (!status) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  const lead = document.createElement("strong");
  let text;
  let action = null;
  const stale = status.unknown_age > 0 || (status.oldest_fetch_hours !== null && status.oldest_fetch_hours > status.stale_after_hours);
  if (dataState.missing.length) {
    banner.className = "verdict mixed";
    lead.textContent = `${dataState.missing.length} stock${dataState.missing.length === 1 ? "" : "s"} need data.`;
    text = ` ${dataState.ready.length} are loaded from your saved data. Fetch the rest from Yahoo (${dataState.missing.slice(0, 8).join(", ")}${dataState.missing.length > 8 ? "…" : ""}).`;
    label.textContent = `Fetch ${dataState.missing.length} missing`;
    button.dataset.mode = "missing";
  } else if (stale) {
    banner.className = "verdict mixed";
    lead.textContent = "Saved data may be out of date.";
    text = status.oldest_fetch_hours !== null
      ? ` All ${dataState.ready.length} stocks are loaded, but the oldest was last updated ${formatAge(status.oldest_fetch_hours)}. Refresh to include the latest prices?`
      : ` All ${dataState.ready.length} stocks are loaded, but when some were last updated is unknown. Refresh to include the latest prices?`;
    action = "Refresh now";
    label.textContent = "Refresh from Yahoo";
    button.dataset.mode = "refresh";
  } else {
    banner.className = "verdict good";
    lead.textContent = "✓ Data loaded.";
    text = ` All ${dataState.ready.length} stocks come from your saved data, updated ${formatAge(status.oldest_fetch_hours)}. No need to fetch again. Click a stock below to check it.`;
    label.textContent = "Refresh from Yahoo";
    button.dataset.mode = "refresh";
  }
  banner.append(lead, document.createTextNode(text));
  if (action) {
    const refresh = document.createElement("button");
    refresh.type = "button";
    refresh.className = "secondary-button banner-action";
    refresh.textContent = action;
    refresh.addEventListener("click", () => fetchData(true));
    banner.append(refresh);
  }
}

async function fetchData(forceRefresh = false) {
  const button = $("#fetch-data");
  const label = button.querySelector(".button-label");
  const original = label.textContent;
  const refresh = forceRefresh || button.dataset.mode === "refresh";
  const symbols = refresh ? tickers() : dataState.missing;
  if (!symbols.length) return;
  button.disabled = true;
  label.textContent = refresh ? "Refreshing…" : "Fetching…";
  setStatus("request-status", refresh
    ? `Downloading the latest prices for ${symbols.length} stocks from Yahoo Finance…`
    : `Downloading ${symbols.length} stocks from Yahoo Finance…`);
  $("#fetch-failures").hidden = true;
  try {
    const response = await fetch("/api/fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tickers: symbols, period: $("#period").value, refresh_data: refresh }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The download failed.");
    renderErrors("fetch-failures", data.failures);
    setStatus("request-status", data.failures.length
      ? `${data.results.length} of ${data.requested} saved. ${data.failures.length} could not be downloaded (listed below).`
      : `${data.results.length} stock${data.results.length === 1 ? "" : "s"} saved.`);
    invalidateEvaluation();
    await refreshDataStatus();
  } catch (error) {
    showError("request-status", error.message);
  } finally {
    button.disabled = false;
    if (label.textContent.endsWith("…")) label.textContent = original;
  }
}

async function openPreview(ticker) {
  const panel = $("#data-preview");
  panel.hidden = false;
  $("#preview-title").textContent = `${ticker} · loading…`;
  document.querySelectorAll("#fetch-body tr").forEach((row) => row.classList.toggle("selected-row", row.dataset.ticker === ticker));
  try {
    const response = await fetch(`/api/data/history/${encodeURIComponent(ticker)}?period=${$("#period").value}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load this stock.");
    const passed = data.checks.filter((check) => check.ok).length;
    $("#preview-title").textContent = `${ticker} · saved daily prices`;
    $("#preview-subtitle").textContent =
      `${data.dates.length.toLocaleString()} trading days from ${data.dates[0]} to ${data.dates[data.dates.length - 1]} · ${passed} of ${data.checks.length} checks passed`;
    drawPriceChart($("#preview-price"), data);
    drawVolumeChart($("#preview-volume"), data);
    const checks = $("#preview-checks");
    checks.replaceChildren();
    for (const check of data.checks) {
      const item = document.createElement("li");
      item.className = check.ok ? "ok" : "warn";
      const title = document.createElement("strong");
      title.textContent = `${check.ok ? "✓" : "⚠"} ${check.label}`;
      const detail = document.createElement("small");
      detail.textContent = check.detail;
      item.append(title, detail);
      checks.append(item);
    }
    const recent = $("#preview-recent");
    recent.replaceChildren();
    for (const day of data.recent) {
      const row = document.createElement("tr");
      const price = (value) => (value === null ? "—" : currency.format(value));
      row.append(
        makeCell(day.date, "mono"), makeCell(price(day.high), "mono"),
        makeCell(price(day.low), "mono"), makeCell(price(day.close), "mono"),
        makeCell(day.volume === null ? "—" : Math.round(day.volume).toLocaleString(), "mono muted"),
      );
      recent.append(row);
    }
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    $("#preview-title").textContent = `${ticker}: ${error.message}`;
  }
}

// ------------------------------------------------------------------ step 2: models

function channelCount(settings = config()) {
  return dataState.ready.length * settings.fields.length + usableTrendCount();
}

function sampleArchitecture(settings) {
  const between = (range, integer) => {
    const [low, high] = range;
    if (!settings.randomize_architecture) return integer ? Math.floor((low + high) / 2) : (low + high) / 2;
    return integer ? low + Math.floor(Math.random() * (high - low + 1)) : low + Math.random() * (high - low);
  };
  const [unitsLow, unitsHigh] = settings.dense_units;
  const extra = settings.randomize_architecture && Math.random() < 0.5;
  return {
    spatial: between(settings.spatial_dropout).toFixed(2),
    dropout: between(settings.dropout).toFixed(2),
    blocks: between(settings.conv_blocks, true),
    dense1: between(settings.dense_units, true),
    dense2: between([Math.max(4, Math.floor(unitsLow / 2)), unitsHigh], true),
    extra: extra ? between([Math.max(4, Math.floor(unitsLow / 2)), unitsHigh], true) : 0,
  };
}

function renderArchitecture(settings) {
  const diagram = $("#arch-diagram");
  diagram.replaceChildren();
  const windows = settings.context_windows.filter((value) => value >= 8 && value <= 120);
  const range = (pair, digits = 2) => (pair[0] === pair[1] ? `${pair[0]}` : `${Number(pair[0]).toFixed(digits)}–${Number(pair[1]).toFixed(digits)}`);
  const blocks = [
    ["INPUT", `${windows.length ? windows.join(" / ") : "N"} days × ${channelCount(settings) || "—"} channels`],
    ["SPATIAL DROPOUT", range(settings.spatial_dropout)],
    ["DROPOUT", settings.input_dropout_enabled ? range(settings.dropout) : "input off"],
    ["SEPARABLE CONV", `${settings.conv_blocks[0] === settings.conv_blocks[1] ? settings.conv_blocks[0] : `${settings.conv_blocks[0]}–${settings.conv_blocks[1]}`} blocks · ${settings.conv_width ? `${settings.conv_width} filters` : "full width"} · k${settings.kernel_size}/s${settings.stride}`],
    ["DENSE HEAD", `${settings.dense_units[0]}–${settings.dense_units[1]} units · dropout`],
    ["OUTPUT", `${dataState.ready.length || "—"} changes (one per stock)`],
  ];
  blocks.forEach(([label, detail], index) => {
    if (index) {
      const arrow = document.createElement("span");
      arrow.className = "arch-arrow";
      arrow.textContent = "→";
      diagram.append(arrow);
    }
    const block = document.createElement("div");
    block.className = "arch-block";
    const small = document.createElement("small");
    small.textContent = label;
    const text = document.createElement("strong");
    text.textContent = detail;
    block.append(small, text);
    diagram.append(block);
  });
}

function drawSamples() {
  const settings = config();
  const list = $("#arch-samples");
  list.replaceChildren();
  for (let number = 1; number <= 3; number += 1) {
    const arch = sampleArchitecture(settings);
    const item = document.createElement("li");
    item.textContent = `Member ${number}: SpatialDropout ${arch.spatial} → Dropout ${arch.dropout} → ${arch.blocks}× SeparableConv1D `
      + `→ Dense ${arch.dense1} → Dense ${arch.dense2}${arch.extra ? ` → Dense ${arch.extra}` : ""} → ${dataState.ready.length} outputs`;
    list.append(item);
  }
}

function estimateMinutes(settings) {
  const years = { "1y": 1, "2y": 2, "5y": 5, "10y": 10 }[settings.period];
  const batchFactor = { 6: 3.5, 16: 1.6, 32: 1, 64: 0.7 }[settings.batch_size] || 1;
  const perEpoch = 2.6 * (channelCount(settings) / 464) * (years / 5) * batchFactor * (settings.augment_inverted ? 1 : 0.55);
  const networks = settings.ensemble_members * settings.context_windows.length * (settings.trends_compare ? 2 : 1);
  return [networks * 20 * perEpoch / 60, networks * Math.min(60, settings.max_epochs) * perEpoch / 60];
}

function durationRange(fast, slow) {
  const low = Math.round(fast);
  const high = Math.round(slow);
  if (high < 1) return "under a minute";
  if (low === high || low < 1) return `about ${Math.max(1, high)} min`;
  return `roughly ${low}–${high} min`;
}

function onSettingsChanged() {
  const settings = config();
  const fields = settings.fields.length;
  const stocks = dataState.ready.length;
  const windowProblem = contextWindowProblem();
  const archProblem = architectureProblem();
  $("#context-warning").textContent = windowProblem || "";
  $("#context-warning").hidden = !windowProblem;
  $("#arch-warning").textContent = archProblem || "";
  $("#arch-warning").hidden = !archProblem;
  const terms = usableTrendCount();
  $("#channel-summary").textContent =
    `${stocks} stocks × ${fields} field${fields === 1 ? "" : "s"} (${settings.fields.join(", ")})${terms ? ` + ${terms} Google Trends term${terms === 1 ? "" : "s"}` : ""} = ${stocks * fields + terms} input channels per day. `
    + `The network outputs ${stocks} forecasts at once.`;
  const trendsNote = $("#trends-step2-note");
  trendsNote.hidden = !trendsEnabled();
  trendsNote.textContent = trendsEnabled()
    ? (trendsProblem() || `Google Trends is on: ${terms} search term${terms === 1 ? " is" : "s are"} added as extra input channels, scored as “how unusual is searching this week”. Change this in Step 1.`)
    : "";
  $("#trends-field-note").textContent = !trendsEnabled()
    ? "Off. Adds search interest for terms like “recession” as extra inputs."
    : trendsProblem() ? "On, but the terms need to be set up in Step 1." : `On · ${terms} search term${terms === 1 ? "" : "s"} added as inputs.`;
  $("#setup-trends").textContent = trendsEnabled() ? (trendsProblem() ? "Needs data" : `On · ${terms} term${terms === 1 ? "" : "s"}`) : "Off";
  renderArchitecture(settings);

  const windows = settings.context_windows;
  const networks = settings.ensemble_members * windows.length;
  const runs = settings.trends_compare ? 2 : 1;
  $("#settings-detail-summary").textContent = `${settings.target_type === "average" ? "Average price" : "Final-day close"} · ${settings.fields.join(", ")}`;
  $("#setup-stocks").textContent = String(stocks);
  $("#setup-channels").textContent = String(stocks * fields + terms);
  $("#setup-horizon").textContent = `${settings.horizon} trading days`;
  $("#setup-context").textContent = windowProblem ? "Fix windows" : `${windows.join(", ")} days`;
  $("#setup-members").textContent = `${settings.ensemble_members} × ${windows.length} = ${networks}`;
  $("#setup-period").textContent = { "1y": "1 year", "2y": "2 years", "5y": "5 years", "10y": "10 years" }[settings.period];
  $("#sidebar-model").textContent = `Joint conv ensemble · ${networks} network${networks === 1 ? "" : "s"}`;
  $("#watchlist-count").textContent = `${tickers().length} symbols · ${stocks} ready`;

  const months = testMonths();
  const timeline = $("#timeline");
  timeline.replaceChildren();
  for (const [className, flex, text] of [
    ["timeline-train", 6, "Model learns from all of this"],
    ["timeline-fold", months, `Hidden from training: last ${months} month${months === 1 ? "" : "s"}`],
  ]) {
    const block = document.createElement("div");
    block.className = className;
    block.style.flex = String(flex);
    block.textContent = text;
    timeline.append(block);
  }
  const today = document.createElement("div");
  today.className = "timeline-today";
  today.textContent = "today";
  timeline.append(today);
  $("#timeline-caption").textContent = "The networks train only on the grey part, then forecast every day of the hidden part for every stock. "
    + "Those forecasts are compared with the real prices. Step 4 afterwards trains on everything.";
  const problem = validateInputs();
  const [fast, slow] = estimateMinutes(settings);
  $("#evaluation-estimate").textContent = problem
    ? problem
    : `${networks * runs} network${networks * runs === 1 ? "" : "s"}${runs === 2 ? ` (${networks} with Google Trends + ${networks} without, for the comparison)` : ""}, each reading all ${stocks} stocks · ${durationRange(fast, slow)}`;
  $("#final-config").textContent =
    `${stocks} stocks${terms ? ` + ${terms} Google Trends terms` : ""} · ${windows.join(", ")}-day context · ${settings.ensemble_members} members · ${settings.horizon}-day forecast · ${durationRange(fast * 1.6 / (settings.trends_compare ? 2 : 1), slow * 1.6 / (settings.trends_compare ? 2 : 1))} (each member also retrains on all data)`;
  saveSettings();
  scheduleSummary();
  updateFinalNote();
}

function evaluationFingerprint() {
  return JSON.stringify({ tickers: dataState.ready, model: config(), test_months: testMonths() });
}

function invalidateEvaluation() {
  localStorage.removeItem(evaluatedSnapshotKey);
  updateFinalNote();
  $("#evaluation-results").hidden = true;
}

// ------------------------------------------------------------------ live jobs (steps 3 and 4)

const liveJobs = {};

function liveEl(prefix, name) {
  return $(`#${prefix}-${name}`);
}

function liveKey(phase, windowSize, number) {
  return `${phase}|${windowSize}|${number}`;
}

const armLabels = { evaluate: "with Google Trends", baseline: "without Google Trends (comparison)", final: "" };

function handleLiveEvent(live, event) {
  const member = live.members.get(liveKey(event.phase, event.context_window, event.member));
  if (event.type === "data_ready") {
    live.text = `Data ready: ${event.stocks} stocks. Building training windows…`;
  } else if (event.type === "comparison_start") {
    live.text = "The main ensemble is done. Now training the comparison ensemble without Google Trends on the same days…";
  } else if (event.type === "member_start") {
    if (!member) return;
    Object.assign(member, {
      architecture: event.architecture, training_samples: event.training_samples, validation_samples: event.validation_samples,
      val_loss: [], train_loss: [], best_epoch: 0, active: true, state: "active", step: "validate", refit_epoch: 0,
    });
    live.current = member;
    live.contextWindow = event.context_window;
    live.phase = event.phase;
  } else if (event.type === "epoch") {
    if (!member) return;
    if (event.step === "refit") {
      member.step = "refit";
      member.refit_epoch = event.epoch;
    } else {
      member.val_loss.push(event.val_loss);
      member.train_loss.push(event.train_loss);
      member.best_epoch = event.best_epoch;
    }
    member.learning_rate = event.learning_rate;
    member.waited = event.waited;
    member.patience = event.patience;
    member.best_val_loss = event.best_val_loss;
  } else if (event.type === "member") {
    if (!member) return;
    Object.assign(member, {
      active: false, state: "done", val_loss: event.val_loss, train_loss: event.train_loss,
      best_epoch: event.best_epoch, validation_mae: event.validation_mae,
    });
    live.done += 1;
    live.stops.push(event.best_epoch);
  } else if (event.type === "member_skipped") {
    if (!member) return;
    Object.assign(member, { active: false, state: "skipped", skipBy: event.by, skipReason: event.reason });
    live.done += 1;
  }
}

function renderMeter(live, member) {
  const meter = liveEl(live.prefix, "meter");
  const log = liveEl(live.prefix, "epochlog");
  meter.replaceChildren();
  log.replaceChildren();
  if (!member) return;
  const add = (parent, tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  };
  if (member.step === "refit") {
    add(meter, "p", "meter-note",
      `Member ${member.member} is retraining from scratch on ALL data for ${member.best_epoch} epochs — the number its earlier early-stopping run found best. `
      + "There is no validation set in this pass, so no validation loss is shown (epoch "
      + `${member.refit_epoch} of ${member.best_epoch}).`);
    return;
  }
  const losses = member.val_loss;
  if (!losses.length) return;
  const now = losses[losses.length - 1];
  const best = losses[member.best_epoch - 1];
  const worse = now - best;
  const waited = member.waited ?? 0;
  const patience = member.patience ?? live.patience;
  const state = waited === 0 ? "good" : waited >= patience - 1 ? "bad" : "mixed";
  const cards = add(meter, "div", "meter-cards");
  const card = (label, value, detail, className = "") => {
    const box = add(cards, "div", `meter-card ${className}`);
    add(box, "span", "", label);
    add(box, "strong", "", value);
    add(box, "small", "", detail);
  };
  card("VALIDATION LOSS NOW", now.toFixed(4), `epoch ${losses.length}${member.active ? "" : " (last)"}`);
  card("BEST SO FAR", best.toFixed(4), `epoch ${member.best_epoch} — these weights are kept`);
  card("COMPARED WITH BEST", `${worse > 0 ? "+" : ""}${worse.toFixed(4)}`,
    worse <= 0 ? "new best this epoch" : "above the best — getting worse", worse <= 0 ? "good" : "bad");
  card("PATIENCE USED", `${waited} / ${patience}`,
    member.active ? `${patience - waited} more epoch${patience - waited === 1 ? "" : "s"} without a new best, then it stops` : "stopped", state);
  const bar = add(meter, "div", "patience-bar");
  const fill = add(bar, "div", `patience-fill ${state}`);
  fill.style.width = `${Math.min(100, (waited / patience) * 100)}%`;
  add(meter, "p", `meter-note ${state}`,
    waited === 0
      ? `Member ${member.member}: validation loss is still improving.`
      : worse > 0
        ? `Member ${member.member}: validation loss has not beaten epoch ${member.best_epoch} for ${waited} epoch${waited === 1 ? "" : "s"}. `
          + (member.active ? `If that reaches ${patience} the member stops and epoch ${member.best_epoch} is restored.` : "")
        : `Member ${member.member}: validation loss is back at its best.`);

  if (live.skipThreshold && member.active) {
    const limit = live.skipThreshold;
    const epochNow = losses.length;
    add(meter, "p", `meter-note ${best > limit ? "bad" : ""}`,
      best > limit
        ? `Auto-skip: best validation loss ${best.toFixed(3)} is above your ${limit.toFixed(2)} limit. ${epochNow >= live.skipAfter ? "This member will be discarded now." : `It is discarded at epoch ${live.skipAfter} if it is still above.`}`
        : `Auto-skip: best validation loss ${best.toFixed(3)} is under your ${limit.toFixed(2)} limit — this member is safe.`);
  }
  const table = add(log, "table", "epoch-table");
  const head = add(add(table, "thead"), "tr");
  for (const title of ["EPOCH", "VALIDATION", "TRAINING", "VS BEST", ""]) add(head, "th", "", title);
  const body = add(table, "tbody");
  let runningBest = Infinity;
  const rows = losses.map((value, index) => {
    const isBest = value < runningBest - 1e-4;
    if (isBest) runningBest = value;
    return { epoch: index + 1, value, train: member.train_loss[index], isBest, gap: value - runningBest };
  });
  for (const row of rows.slice(-8).reverse()) {
    const tr = add(body, "tr", row.isBest ? "best-row" : "");
    add(tr, "td", "mono", String(row.epoch));
    add(tr, "td", "mono", row.value.toFixed(4));
    add(tr, "td", "mono muted", row.train === undefined ? "—" : row.train.toFixed(4));
    add(tr, "td", `mono ${row.isBest ? "text-good" : "text-bad"}`, row.isBest ? "★ best" : `+${row.gap.toFixed(4)}`);
    add(tr, "td", "mono muted", row.epoch === member.best_epoch ? "kept" : "");
  }
}

function renderLive(live, elapsed) {
  const current = live.current && live.current.active ? live.current : null;
  let partial = 0;
  if (current) {
    const validating = Math.min(1, current.val_loss.length / live.maxEpochs);
    partial = live.refits
      ? (current.step === "refit" ? 0.5 + 0.5 * current.refit_epoch / Math.max(current.best_epoch, 1) : 0.5 * validating)
      : validating;
  }
  const share = live.total ? Math.min(1, (live.done + partial) / live.total) : 0;
  liveEl(live.prefix, "progress-fill").style.width = `${Math.round(share * 100)}%`;
  liveEl(live.prefix, "networks").textContent = `${live.done} / ${live.total}`;
  liveEl(live.prefix, "time").textContent = formatDuration(elapsed);
  liveEl(live.prefix, "eta").textContent = share > 0.03 && share < 1
    ? `Roughly ${formatDuration(elapsed / share - elapsed)} left` : share >= 1 ? "Finishing up…" : "Estimating…";
  liveEl(live.prefix, "stop").textContent = live.stops.length
    ? `${(live.stops.reduce((sum, value) => sum + value, 0) / live.stops.length).toFixed(1)}` : "—";
  if (current) {
    const epoch = current.step === "refit" ? current.refit_epoch : current.val_loss.length;
    liveEl(live.prefix, "epoch").textContent = `Member ${current.member} · epoch ${epoch}`;
    liveEl(live.prefix, "epoch-detail").textContent = current.step === "refit"
      ? `Retraining on all data for ${current.best_epoch} epochs`
      : `${current.context_window}-day context · best so far: epoch ${current.best_epoch || "—"}`;
    liveEl(live.prefix, "progress-text").textContent = current.step === "refit"
      ? `Member ${current.member} of ${live.perWindow}: retraining from scratch on all data (epoch ${current.refit_epoch} of ${current.best_epoch})…`
      : `Member ${current.member} of ${live.perWindow}: training on ${current.training_samples.toLocaleString()} examples, validating on its own random ${current.validation_samples.toLocaleString()}…`;
  } else if (live.text) {
    liveEl(live.prefix, "progress-text").textContent = live.text;
  }
  renderMeter(live, current || (live.current && live.current.state === "done" ? live.current : null));
  const activeWindow = live.contextWindow;
  const members = [...live.members.values()].filter((member) => member.context_window === activeWindow && member.phase === live.phase);
  const arm = liveEl(live.prefix, "arm");
  arm.hidden = live.phases.length < 2;
  if (!arm.hidden) {
    const runNumber = live.phases.indexOf(live.phase) + 1;
    arm.textContent = `Run ${runNumber} of ${live.phases.length}: ${live.phase === "baseline" ? "comparison ensemble WITHOUT Google Trends" : "main ensemble WITH Google Trends"}`;
  }
  if (members.length && activeWindow) {
    const finished = members.filter((member) => member.state === "done").length;
    const dropped = members.filter((member) => member.state === "skipped").length;
    liveEl(live.prefix, "loss-title").textContent =
      `Validation loss per epoch · ${activeWindow}-day context${live.phases.length > 1 ? ` · ${armLabels[live.phase]}` : ""} · ${finished} of ${live.perWindow} members finished${dropped ? ` (${dropped} skipped)` : ""}`;
    drawLossCurves(liveEl(live.prefix, "loss"), members.filter((member) => member.state !== "skipped"));
  }
  const list = liveEl(live.prefix, "members");
  list.replaceChildren();
  const button = (parent, text, action, member, className) => {
    const node = document.createElement("button");
    node.type = "button";
    node.className = `member-button ${className}`;
    node.textContent = text;
    node.dataset.action = action;
    node.dataset.window = member.context_window;
    node.dataset.phase = member.phase;
    node.dataset.member = member.member;
    node.disabled = Boolean(member.requested);
    parent.append(node);
  };
  for (const member of live.members.values()) {
    const row = document.createElement("div");
    row.className = `member-row ${member.state}`;
    const title = document.createElement("strong");
    const icon = { pending: "⏸", active: "⏳", done: "✓", skipped: "⏭" }[member.state];
    title.textContent = `${icon} Member ${member.member}${live.windows > 1 ? ` · ${member.context_window}d` : ""}${live.phases.length > 1 ? ` · ${member.phase === "baseline" ? "no trends" : "with trends"}` : ""}`;
    const state = document.createElement("span");
    if (member.state === "pending") {
      state.textContent = member.requested ? "will be skipped when its turn comes" : "waiting for its turn";
    } else if (member.state === "active") {
      state.textContent = member.requested === "stop" ? "stopping — keeping its best weights…"
        : member.requested === "discard" ? "discarding…"
          : (member.step === "refit" ? `retraining on all data · epoch ${member.refit_epoch}/${member.best_epoch}` : `training · epoch ${member.val_loss.length}`);
    } else if (member.state === "skipped") {
      state.textContent = `skipped ${member.skipBy === "auto" ? "automatically" : "by you"} — ${member.skipReason}`;
    } else {
      state.textContent = `stopped at epoch ${member.best_epoch} of ${member.val_loss.length} · validation miss ${percent.format(member.validation_mae)}`;
    }
    const actions = document.createElement("div");
    actions.className = "member-actions";
    if (member.state === "active" && !member.requested) button(actions, "Stop & keep best", "stop", member, "keep");
    if ((member.state === "active" || member.state === "pending") && !member.requested) button(actions, "Discard", "discard", member, "drop");
    row.append(title, state, actions);
    if (member.architecture) {
      const arch = document.createElement("small");
      arch.textContent = member.architecture;
      row.append(arch);
    }
    list.append(row);
  }
}

async function runJob({ prefix, endpoint, body, statusId, button, refits, onFinished, onPartial, phases }) {
  const settings = config();
  const live = {
    prefix, jobId: null, total: 0, done: 0, maxEpochs: settings.max_epochs, refits,
    perWindow: settings.ensemble_members, windows: settings.context_windows.length, patience: settings.patience,
    skipThreshold: settings.skip_threshold, skipAfter: settings.skip_after_epochs,
    members: new Map(), stops: [], current: null, contextWindow: null, text: "Loading data…",
    phases, phase: phases[0],
  };
  for (const phase of phases) {
    for (const windowSize of settings.context_windows) {
      for (let number = 1; number <= settings.ensemble_members; number += 1) {
        live.members.set(liveKey(phase, windowSize, number), {
          member: number, context_window: windowSize, phase, architecture: "", val_loss: [], train_loss: [],
          best_epoch: 0, active: false, state: "pending", step: "validate", refit_epoch: 0,
        });
      }
    }
  }
  const label = button.querySelector(".button-label");
  const original = label.textContent;
  button.disabled = true;
  label.textContent = "Training…";
  setStatus(statusId, "Starting…");
  const section = liveEl(prefix, "live");
  section.hidden = false;
  const title = liveEl(prefix, "title");
  title.dataset.heading = title.dataset.heading || title.textContent;
  title.textContent = title.dataset.heading;
  liveEl(prefix, "kicker").textContent = "LIVE · TRAINING";
  liveEl(prefix, "loss").replaceChildren();
  liveEl(prefix, "meter").replaceChildren();
  liveEl(prefix, "epochlog").replaceChildren();
  liveEl(prefix, "loss-title").textContent = "Validation loss per epoch";
  const cancel = liveEl(prefix, "cancel");
  cancel.hidden = false;
  cancel.disabled = false;
  renderLive(live, 0);
  section.scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    const startResponse = await fetch(endpoint, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const started = await startResponse.json();
    if (!startResponse.ok) throw new Error(started.error || "The run could not start.");
    live.jobId = started.job_id;
    live.total = started.total_networks;
    liveJobs[prefix] = live;
    setStatus(statusId, "Training — follow along below. Preliminary results appear as soon as the first member finishes.");
    let next = 0;
    let partialSeen = 0;
    let final = null;
    while (!final) {
      const response = await fetch(`/api/jobs/${live.jobId}?since=${next}&partial_since=${partialSeen}`);
      const status = await response.json();
      if (!response.ok) throw new Error(status.error || "Lost contact with the run.");
      next = status.next;
      status.events.forEach((event) => handleLiveEvent(live, event));
      if (status.partial) {
        partialSeen = status.partial_version;
        onPartial(status.partial);
      }
      live.elapsed = status.elapsed;
      renderLive(live, status.elapsed);
      if (status.status !== "running") final = status;
      else await new Promise((resolve) => setTimeout(resolve, 800));
    }
    cancel.hidden = true;
    if (final.status === "error") throw new Error(final.error || "The run failed.");
    if (final.status === "cancelled") {
      liveEl(prefix, "kicker").textContent = "STOPPED";
      title.textContent = "Training stopped";
      liveEl(prefix, "progress-text").textContent = "Stopped. The preliminary result below is from the members that had finished.";
      setStatus(statusId, "Stopped. Run it again for a complete result.");
      return;
    }
    const skipped = [...live.members.values()].filter((member) => member.state === "skipped").length;
    live.text = null;
    live.current = null;
    renderLive(live, final.elapsed);
    liveEl(prefix, "kicker").textContent = "DONE";
    title.textContent = "Training finished";
    liveEl(prefix, "progress-fill").style.width = "100%";
    liveEl(prefix, "progress-text").textContent =
      `${live.total - skipped} of ${live.total} members trained in ${formatDuration(final.elapsed)}${skipped ? ` (${skipped} skipped)` : ""}.`;
    liveEl(prefix, "epoch").textContent = "Finished";
    liveEl(prefix, "epoch-detail").textContent = "";
    liveEl(prefix, "eta").textContent = "";
    onFinished(final.response);
  } catch (error) {
    showError(statusId, error instanceof Error ? error.message : "The run failed.");
    cancel.hidden = true;
  } finally {
    delete liveJobs[prefix];
    button.disabled = false;
    label.textContent = original;
  }
}

async function skipMember(prefix, button) {
  const live = liveJobs[prefix];
  if (!live || !live.jobId) return;
  const member = live.members.get(liveKey(button.dataset.phase, button.dataset.window, button.dataset.member));
  if (!member) return;
  member.requested = button.dataset.action;
  renderLive(live, live.elapsed || 0);
  await fetch(`/api/jobs/${live.jobId}/skip`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ context_window: member.context_window, member: member.member, phase: member.phase, action: button.dataset.action }),
  });
}

async function cancelJob(prefix) {
  const live = liveJobs[prefix];
  if (!live || !live.jobId) return;
  liveEl(prefix, "cancel").disabled = true;
  liveEl(prefix, "progress-text").textContent = "Stopping after the current epoch…";
  await fetch(`/api/jobs/${live.jobId}/cancel`, { method: "POST" });
}

function jobBody() {
  return { tickers: dataState.ready, ...config() };
}

// ------------------------------------------------------------------ step 3: evaluation

let evaluationState = { entries: [], selected: null, data: null };

function evaluateModels() {
  const problem = validateInputs();
  if (problem) {
    showError("evaluation-status", problem);
    return;
  }
  invalidateEvaluation();
  $("#evaluation-failures").hidden = true;
  runJob({
    prefix: "eval",
    endpoint: "/api/evaluate/start",
    body: { ...jobBody(), test_months: testMonths() },
    statusId: "evaluation-status",
    button: $("#evaluate-models"),
    refits: false,
    phases: trendsEnabled() && $("#trends-compare").checked ? ["evaluate", "baseline"] : ["evaluate"],
    onPartial: (partial) => renderEvaluation(partial.response, partial),
    onFinished: (data) => {
      renderErrors("evaluation-failures", data.failures);
      renderEvaluation(data);
      if (!data.results.length) {
        showError("evaluation-status", "No stock could be tested. See the messages above.");
        return;
      }
      setStatus("evaluation-status", data.failures.length
        ? `Done. ${data.failures.length} stock${data.failures.length === 1 ? " was" : "s were"} left out (listed above). The grade is below.`
        : "Done. The hidden months were never used for training — the grade is below.");
      localStorage.setItem(evaluatedSnapshotKey, evaluationFingerprint());
      updateFinalNote();
      $("#evaluation-results").scrollIntoView({ behavior: "smooth", block: "start" });
    },
  });
}

// ---- Which stocks does a prediction rely on?
function pearson(a, b) {
  const n = a.length;
  if (n < 3) return 0;
  const meanA = a.reduce((sum, value) => sum + value, 0) / n;
  const meanB = b.reduce((sum, value) => sum + value, 0) / n;
  let covariance = 0, varianceA = 0, varianceB = 0;
  for (let index = 0; index < n; index += 1) {
    covariance += (a[index] - meanA) * (b[index] - meanB);
    varianceA += (a[index] - meanA) ** 2;
    varianceB += (b[index] - meanB) ** 2;
  }
  return varianceA > 0 && varianceB > 0 ? covariance / Math.sqrt(varianceA * varianceB) : 0;
}

function dependenceRow(parent, { ticker, value, scale, note, correlation, isSelf, isTerm, tooltip, rightText, rightClass, onClick, selected }) {
  const row = document.createElement("div");
  row.className = `dep-row${isSelf ? " self" : ""}${isTerm ? " term" : ""}${onClick ? " clickable" : ""}${selected ? " selected" : ""}`;
  if (tooltip) row.title = tooltip;
  if (onClick) row.addEventListener("click", onClick);
  const name = document.createElement("strong");
  name.textContent = isTerm ? `🔍 ${ticker}` : ticker;
  const barCell = document.createElement("div");
  barCell.className = "dep-bar-cell";
  const bar = document.createElement("div");
  bar.className = "dep-bar";
  const fill = document.createElement("div");
  fill.className = "dep-fill";
  fill.style.width = `${Math.max(1.5, (value / scale) * 100)}%`;
  bar.append(fill);
  const label = document.createElement("span");
  label.textContent = note;
  barCell.append(bar, label);
  const corr = document.createElement("span");
  const signed = correlation === undefined ? "" : correlation >= 0 ? "text-good" : "text-bad";
  corr.className = `dep-corr ${rightClass !== undefined ? rightClass : signed}`;
  corr.textContent = rightText !== undefined ? rightText : correlation === undefined ? "" : `${correlation >= 0 ? "+" : ""}${correlation.toFixed(2)}`;
  row.append(name, barCell, corr);
  parent.append(row);
}

function renderDependence(entry) {
  const group = ((evaluationState.data && evaluationState.data.members) || []).find((item) => item.context_window === entry.context_window);
  const dependence = group && group.dependence;
  const summary = $("#dep-summary");
  const target = $("#dep-target");
  const global = $("#dep-global");
  target.replaceChildren();
  global.replaceChildren();
  $("#dep-target-title").textContent = `What ${entry.ticker}’s prediction relies on`;
  if (!dependence) {
    summary.className = "verdict mixed";
    summary.textContent = "This is measured when all members have finished training — it needs the complete ensemble.";
    $("#dep-caveat").textContent = "";
    return;
  }
  const index = dependence.tickers.indexOf(entry.ticker);
  if (index < 0) return;
  const count = dependence.tickers.length;
  const terms = dependence.terms || [];
  const sourceCount = count + terms.length;
  const even = 1 / sourceCount;
  const shares = dependence.share[index];
  const correlations = dependence.correlation[index];
  const termCorrelations = terms.length ? dependence.trend_correlation[index] : [];
  const name = (source) => (source < count ? dependence.tickers[source] : terms[source - count]);
  const order = shares.map((_, source) => source).sort((a, b) => shares[b] - shares[a]);
  const own = shares[index];
  const others = order.filter((source) => source !== index);
  const topFive = others.slice(0, 5).reduce((sum, source) => sum + shares[source], 0);
  const stockSources = others.filter((source) => source < count);
  const agreement = pearson(stockSources.map((source) => shares[source]), stockSources.map((source) => Math.abs(correlations[source])));
  const strongest = shares[others[0]] / even;
  const termShare = terms.reduce((sum, _, term) => sum + shares[count + term], 0);

  summary.className = `verdict ${strongest >= 2.5 ? "good" : "mixed"}`;
  summary.replaceChildren();
  const lead = document.createElement("strong");
  lead.textContent = strongest >= 2.5 ? `${entry.ticker} leans on specific inputs.` : `No input stands out for ${entry.ticker}.`;
  let text = ` ${percent.format(own)} of its prediction comes from its own prices (an even split across ${sourceCount} inputs would give ${percent.format(even)} each). `
    + `Its five most relied-on other inputs account for ${percent.format(topFive)}; the biggest, ${name(others[0])}${others[0] >= count ? " (a search term)" : ""}, gets ${strongest.toFixed(1)}× an even share. `
    + `Across the other stocks, the model’s reliance and how closely they move with ${entry.ticker} `
    + `${Math.abs(agreement) < 0.15 ? "are essentially unrelated" : agreement > 0 ? "go together" : "point opposite ways"} (r = ${agreement.toFixed(2)}).`;
  if (terms.length) {
    text += ` The ${terms.length} Google Trends terms together account for ${percent.format(termShare)} (an even split would be ${percent.format(terms.length * even)}).`;
  }
  summary.append(lead, document.createTextNode(text));

  const top = order.slice(0, 12);
  const scale = Math.max(...top.map((source) => shares[source]), even);
  for (const source of top) {
    const isTerm = source >= count;
    dependenceRow(target, {
      ticker: name(source), value: shares[source], scale, isTerm,
      note: `${percent.format(shares[source])} · ${(shares[source] / even).toFixed(1)}× even${source === index ? " · itself" : ""}`,
      correlation: source === index ? undefined : isTerm ? termCorrelations[source - count] : correlations[source],
      isSelf: source === index,
      tooltip: isTerm ? `Search term. The number on the right is the correlation between how unusual its searching was and ${entry.ticker}’s next-5-day return.` : undefined,
    });
  }

  const average = shares.map((_, source) => {
    let total = 0;
    let used = 0;
    for (let targetIndex = 0; targetIndex < count; targetIndex += 1) {
      if (targetIndex !== source) { total += dependence.share[targetIndex][source]; used += 1; }
    }
    return total / Math.max(used, 1);
  });
  const leaders = average.map((_, source) => source).sort((a, b) => average[b] - average[a]).slice(0, 10);
  const leaderScale = Math.max(...leaders.map((source) => average[source]), even);
  for (const source of leaders) {
    dependenceRow(global, {
      ticker: name(source), value: average[source], scale: leaderScale, isTerm: source >= count,
      note: `${percent.format(average[source])} · ${(average[source] / even).toFixed(1)}× even`,
    });
  }
  $("#dep-caveat").textContent =
    `Based on ${dependence.samples} sample windows from the hidden months. “Share” is the part of a stock’s total prediction movement caused by shuffling that one input; an even split would be ${percent.format(even)} each, so values near 1× mean nothing in particular. `
    + "It shows what the trained model uses, not that one company or search term drives a stock, and inputs that move alike can substitute for each other. "
    + "Strong channel dropout in training also spreads reliance out on purpose. For stocks, the right-hand number is the plain daily-return correlation; for 🔍 search terms it is the correlation between how unusual the searching was and the stock’s next-5-day return. "
    + (terms.length ? "With many terms and only ~260 weekly points each, some will look important by chance — compare the with/without grades before trusting one." : "");
}

const contributionState = { term: null, request: 0 };

function renderContribution(entry) {
  const panel = $("#contribution-panel");
  const group = ((evaluationState.data && evaluationState.data.members) || []).find((item) => item.context_window === entry.context_window);
  const dependence = group && group.dependence;
  const terms = (dependence && dependence.terms) || [];
  panel.hidden = !terms.length;
  if (!terms.length) return;
  const count = dependence.tickers.length;
  const sources = count + terms.length;
  const even = 1 / sources;
  const effect = dependence.term_effect;
  const averages = terms.map((_, term) => dependence.share.reduce((sum, row) => sum + row[count + term], 0) / count);
  const totalShare = averages.reduce((sum, value) => sum + value, 0);
  const evenTotal = terms.length * even;
  const useful = effect ? effect.per_term.filter((item) => item.relative > 0.001).length : 0;
  const order = averages.map((_, term) => term).sort((a, b) => averages[b] - averages[a]);
  if (contributionState.term === null || !terms.includes(contributionState.term)) contributionState.term = terms[order[0]];

  // cards
  const cards = $("#contribution-cards");
  cards.replaceChildren();
  const card = (label, value, detail, className = "") => {
    const box = document.createElement("div");
    box.className = `meter-card ${className}`;
    for (const [tag, text] of [["span", label], ["strong", value], ["small", detail]]) {
      const node = document.createElement(tag);
      node.textContent = text;
      box.append(node);
    }
    cards.append(box);
  };
  card("SHARE OF ALL PREDICTIONS", percent.format(totalShare), `${terms.length} terms together · an even split would be ${percent.format(evenTotal)} (${(totalShare / evenTotal).toFixed(1)}×)`);
  if (effect) {
    const all = effect.all;
    card("ERROR IF ALL TERMS SHUFFLED", `${all.relative >= 0 ? "+" : ""}${(all.relative * 100).toFixed(2)}%`,
      `${all.hurt} of ${count} stocks got worse. Positive = the terms were helping.`, all.relative > 0.005 ? "good" : all.relative < 0 ? "bad" : "mixed");
    card("TERMS THAT HELPED", `${useful} of ${terms.length}`, "terms whose shuffling raised the error at all (some by chance)");
  }
  card("MOST RELIED-ON TERM", terms[order[0]], `${percent.format(averages[order[0]])} on average · ${(averages[order[0]] / even).toFixed(1)}× an even share`);

  // verdict
  const verdict = $("#contribution-verdict");
  verdict.replaceChildren();
  const lead = document.createElement("strong");
  let text;
  if (!effect) {
    verdict.className = "verdict mixed";
    lead.textContent = "Reliance only.";
    text = ` The search terms made up ${percent.format(totalShare)} of how the predictions moved.`;
  } else if (effect.all.relative > 0.005 && effect.all.hurt >= 0.6 * count) {
    verdict.className = "verdict good";
    lead.textContent = "The model used them, and the error got worse without them.";
    text = ` Shuffling all ${terms.length} search terms raised the hidden-months error by ${(effect.all.relative * 100).toFixed(2)}% (worse for ${effect.all.hurt} of ${count} stocks). `
      + "That is a sign they carried real information in this run — but one run can’t confirm it. Repeat it, and compare with the “without Google Trends” run above.";
  } else if (effect.all.relative < 0.001) {
    verdict.className = "verdict bad";
    lead.textContent = "No sign the search terms helped.";
    text = ` They made up ${percent.format(totalShare)} of how predictions moved (an even split would be ${percent.format(evenTotal)}), but shuffling them did not make the hidden-months error worse (${effect.all.relative >= 0 ? "+" : ""}${(effect.all.relative * 100).toFixed(2)}%). The model leaned on them without that paying off.`;
  } else {
    verdict.className = "verdict mixed";
    lead.textContent = "A small effect, close to noise.";
    text = ` Shuffling all search terms raised the error by only ${(effect.all.relative * 100).toFixed(2)}% (worse for ${effect.all.hurt} of ${count} stocks). That is within what chance can produce, so don’t read much into it.`;
  }
  verdict.append(lead, document.createTextNode(text));

  // term list
  const list = $("#contribution-terms");
  list.replaceChildren();
  const scale = Math.max(...averages, even);
  for (const term of order) {
    const change = effect ? effect.per_term[term].relative : null;
    dependenceRow(list, {
      ticker: terms[term], value: averages[term], scale, isTerm: true,
      note: `${percent.format(averages[term])} · ${(averages[term] / even).toFixed(1)}× even`,
      rightText: change === null ? "" : `${change >= 0 ? "+" : ""}${(change * 100).toFixed(1)}%`,
      rightClass: change === null ? "" : change > 0.001 ? "text-good" : "muted",
      tooltip: effect ? `Shuffling “${terms[term]}” changed the error by ${(change * 100).toFixed(2)}% (worse for ${effect.per_term[term].hurt} of ${count} stocks). Positive means it was helping.` : undefined,
      selected: terms[term] === contributionState.term,
      onClick: () => { contributionState.term = terms[term]; renderContribution(entry); },
    });
  }

  // stocks that lean on the selected term
  const selected = terms.indexOf(contributionState.term);
  $("#contribution-term-title").textContent = `Stocks that lean on “${contributionState.term}”`;
  const stockList = $("#contribution-stocks");
  stockList.replaceChildren();
  const byStock = dependence.tickers.map((ticker, index) => ({ ticker, share: dependence.share[index][count + selected], correlation: dependence.trend_correlation[index][selected] }))
    .sort((a, b) => b.share - a.share).slice(0, 12);
  const stockScale = Math.max(...byStock.map((item) => item.share), even);
  for (const item of byStock) {
    dependenceRow(stockList, {
      ticker: item.ticker, value: item.share, scale: stockScale,
      note: `${percent.format(item.share)} · ${(item.share / even).toFixed(1)}× even`, correlation: item.correlation,
    });
  }
  $("#contribution-caveat").textContent =
    `Measured on ${effect ? effect.samples : dependence.samples} windows from the hidden months, ${effect ? effect.repeats : 1} different shuffles averaged. “If shuffled” is the change in each stock’s mean absolute error, averaged over stocks, when only that term’s values are scrambled across examples; positive means the model needed it. `
    + "A term with large reliance but no error change was used without paying off. With ~260 weekly points per term, a single positive number can easily be chance — compare across several runs. "
    + "The right-hand number for stocks is the plain correlation between how unusual the term’s searching was and the stock’s next-5-day return.";

  // charts for the selected term against the stock chosen above
  drawContributionCharts(contributionState.term, entry.ticker);
}

async function drawContributionCharts(term, ticker) {
  const request = ++contributionState.request;
  try {
    const response = await fetch(`/api/trends/series?${new URLSearchParams({ term, ticker })}`);
    const data = await response.json();
    if (!response.ok || request !== contributionState.request) return;
    $("#contrib-z-label").textContent = `“${term}”: how unusual the searching was each week (what the model sees)`;
    drawTermCharts(data, { z: $("#contribution-z") });
    if (data.stock) drawLeadLag($("#contribution-leadlag"), leadLagArgs(data.stock, term));
  } catch {
    /* the charts are a bonus: the tables above already carry the result */
  }
}

function selectEvaluation(key) {
  evaluationState.selected = key;
  const entry = evaluationState.entries.find((item) => item.key === key);
  if (!entry) return;
  $("#chart-select").value = key;
  drawLineChart($("#chart-line"), entry);
  drawScatter($("#chart-scatter"), entry);
  drawSkillBars($("#chart-bars"), evaluationState.entries, key, selectEvaluation);
  const summary = $("#chart-summary");
  const better = entry.skill > 0;
  summary.textContent =
    `${entry.ticker}: on average the model missed by ${percent.format(entry.test_mae)}, versus ${percent.format(entry.baseline_mae)} `
    + `for guessing “no change” — ${better ? `${percent.format(entry.skill)} better` : `${percent.format(Math.abs(entry.skill))} worse`}. `
    + `It called the direction right ${percent.format(entry.direction_accuracy)} of the time across ${entry.test_samples} forecasts.`;
  summary.className = `chart-summary ${better ? "good" : "bad"}`;
  document.querySelectorAll("#evaluation-body tr").forEach((row) => row.classList.toggle("selected-row", row.dataset.key === key));
  renderDependence(entry);
  renderContribution(entry);
}

function partialNote(prefix, partial, what) {
  const note = $(`#${prefix}-partial`);
  note.hidden = !partial;
  if (!partial) return;
  note.replaceChildren();
  const lead = document.createElement("strong");
  const allDone = partial.members_done >= partial.members;
  lead.textContent = allDone ? "Main run finished." : "Preliminary.";
  const comparing = prefix === "eval" && trendsEnabled() && $("#trends-compare").checked;
  note.append(lead, document.createTextNode(
    allDone
      ? ` ${what} from all ${partial.members} members${comparing ? ". The comparison ensemble without Google Trends is still training; it only adds the “Do Google Trends help?” panel and the final numbers" : ". Final touches are being added"}.`
      : ` ${what} from the ${partial.members_done} of ${partial.members} members that have finished so far${partial.members_done === 1 ? "" : " (their average)"}. `
        + "It updates each time another member finishes — you don't have to wait for all of them.",
  ));
}

function renderTrendsResult(data) {
  const panel = $("#trends-result-panel");
  const baseline = data.baseline || [];
  panel.hidden = !(data.trends && data.trends.compare && baseline.length);
  if (panel.hidden) return;
  const plain = new Map(baseline.map((item) => [`${item.ticker}|${item.context_window}`, item]));
  const skill = (item) => (item.baseline_mae > 0 ? 1 - item.test_mae / item.baseline_mae : 0);
  const pairs = data.results.filter((item) => plain.has(`${item.ticker}|${item.context_window}`)).map((item) => {
    const other = plain.get(`${item.ticker}|${item.context_window}`);
    return { withTrends: item, without: other, withSkill: skill(item), withoutSkill: skill(other) };
  });
  if (!pairs.length) {
    panel.hidden = true;
    return;
  }
  const summarize = (items, pick) => ({
    beat: items.filter((item) => pick(item).skill > 0).length,
    median: median(items.map((item) => pick(item).skill)),
    direction: items.reduce((sum, item) => sum + pick(item).direction, 0) / items.length,
    miss: items.reduce((sum, item) => sum + pick(item).miss, 0) / items.length,
  });
  const withStats = summarize(pairs, (pair) => ({ skill: pair.withSkill, direction: pair.withTrends.direction_accuracy, miss: pair.withTrends.test_mae }));
  const withoutStats = summarize(pairs, (pair) => ({ skill: pair.withoutSkill, direction: pair.without.direction_accuracy, miss: pair.without.test_mae }));
  const wins = pairs.filter((pair) => pair.withSkill > pair.withoutSkill).length;
  const count = pairs.length;
  const difference = withStats.median - withoutStats.median;
  const points = difference * 100;

  const body = $("#trends-result-body");
  body.replaceChildren();
  for (const [label, stats, className] of [["With Google Trends", withStats, "subset-best"], ["Without (comparison)", withoutStats, "subset-all"]]) {
    const row = document.createElement("tr");
    row.className = className;
    row.append(
      makeCell(label, "mono"), makeCell(`${stats.beat} of ${count}`, "mono"),
      makeCell(signedPercent.format(stats.median), `mono ${stats.median > 0 ? "text-good" : "text-bad"}`),
      makeCell(percent.format(stats.direction), "mono"), makeCell(percent.format(stats.miss), "mono muted"),
    );
    body.append(row);
  }

  // One comparison of two randomly trained ensembles is never proof, so even a clear gap is worded as "in this run".
  let level, headline;
  if (Math.abs(points) < 0.5) { level = "mixed"; headline = "No clear difference."; }
  else if (points > 0) { level = "mixed"; headline = "Better with Google Trends in this run — not proof yet."; }
  else { level = "bad"; headline = "Worse with Google Trends in this run."; }
  const verdict = $("#trends-verdict");
  verdict.className = `verdict ${level}`;
  verdict.replaceChildren();
  const lead = document.createElement("strong");
  lead.textContent = headline;
  verdict.append(lead, document.createTextNode(
    ` Typical improvement over “no change”: ${signedPercent.format(withStats.median)} with versus ${signedPercent.format(withoutStats.median)} without `
    + `(${points >= 0 ? "+" : ""}${points.toFixed(2)} points). The Trends run was better for ${wins} of ${count} stocks — but that is not ${count} separate tests, because one network predicts all of them together.`,
  ));

  // Keep a tally of repeated comparisons with the same settings: a real effect should keep showing up.
  const runKey = JSON.stringify({ terms: data.trends.terms, months: data.test_months, horizon: data.horizon, members: data.ensemble_members });
  let history = {};
  try { history = JSON.parse(localStorage.getItem(trendRunsKey) || "{}"); } catch { history = {}; }
  if (!data.recorded) {
    data.recorded = true;
    history[runKey] = [...(history[runKey] || []), points].slice(-10);
    try { localStorage.setItem(trendRunsKey, JSON.stringify(history)); } catch { /* storage unavailable: skip the tally */ }
  }
  const runs = history[runKey] || [points];
  const ahead = runs.filter((value) => value > 0.5).length;
  const behind = runs.filter((value) => value < -0.5).length;
  const average = runs.reduce((sum, value) => sum + value, 0) / runs.length;
  $("#trends-repeats").textContent = runs.length < 2
    ? "This is the first comparison with these exact settings. Run it again (the networks start from new random weights each time) — a real effect should show up again."
    : `Comparisons with these exact settings so far: ${runs.length}. Google Trends was clearly ahead in ${ahead}, clearly behind in ${behind}, and about even in ${runs.length - ahead - behind}; `
      + `the average difference is ${average >= 0 ? "+" : ""}${average.toFixed(2)} points (individual runs: ${runs.map((value) => `${value >= 0 ? "+" : ""}${value.toFixed(1)}`).join(", ")}).`;
  const used = data.trends.terms || [];
  const dropped = Object.keys(data.trends.dropped || {});
  $("#trends-result-caveat").textContent =
    `Both runs used the identical ${data.trends.start}-onward days and the same hidden months; only the ${used.length} search-term input${used.length === 1 ? "" : "s"} differ (${used.slice(0, 8).join(", ")}${used.length > 8 ? "…" : ""}`
    + `${dropped.length ? `; left out: ${dropped.join(", ")}` : ""}). Two ensembles trained with identical settings can differ by a point or more by luck alone (compare the rows of the best-members table), so only trust a gain that keeps showing up. `
    + "The “which stocks does this prediction rely on” panel below shows which search terms the model leans on most.";
}

function renderSubsets(data) {
  const panel = $("#subset-panel");
  const groups = (data.members || []).filter((group) => group.subsets && group.subsets.length);
  panel.hidden = groups.length === 0;
  if (!groups.length) return;
  const multiple = data.context_windows.length > 1;
  document.querySelectorAll(".subset-context").forEach((node) => { node.hidden = !multiple; });
  const body = $("#subset-body");
  body.replaceChildren();
  let headline = null;
  for (const group of groups) {
    const rows = group.subsets;
    const all = rows[rows.length - 1];
    const bestSkill = Math.max(...rows.map((row) => row.median_skill));
    for (const row of rows) {
      const tr = document.createElement("tr");
      if (row === all) tr.className = "subset-all";
      else if (row.median_skill === bestSkill) tr.className = "subset-best";
      const delta = row.median_skill - all.median_skill;
      const contextCell = makeCell(`${group.context_window} days`, "mono muted subset-context");
      contextCell.hidden = !multiple;
      tr.append(
        contextCell,
        makeCell(row === all ? `all ${row.kept}` : `best ${row.kept} of ${all.kept}`, "mono"),
        makeCell(row.members.map((number) => `#${number}`).join(" "), "mono muted"),
        makeCell(`${row.beat} of ${row.stocks}`, "mono"),
        makeCell(signedPercent.format(row.median_skill), `mono ${row.median_skill > 0 ? "text-good" : "text-bad"}`),
        makeCell(row === all ? "—" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(2)} pts`, `mono ${row === all ? "muted" : delta > 0 ? "text-good" : delta < 0 ? "text-bad" : "muted"}`),
        makeCell(percent.format(row.direction), "mono"),
        makeCell(row.worst_kept_val_loss.toFixed(4), "mono muted"),
      );
      body.append(tr);
    }
    if (!headline || group === groups[0]) headline = { all, half: rows.find((row) => row.kept === Math.max(1, Math.round(all.kept / 2))), best: rows.find((row) => row.median_skill === bestSkill), rows };
  }
  const verdict = $("#subset-verdict");
  const { all, half, best } = headline;
  const change = half.median_skill - all.median_skill;
  verdict.className = `verdict ${Math.abs(change) < 0.002 ? "mixed" : change > 0 ? "good" : "bad"}`;
  verdict.replaceChildren();
  const lead = document.createElement("strong");
  lead.textContent = Math.abs(change) < 0.002 ? "About the same." : change > 0 ? "Keeping the best half helped." : "Keeping the best half did not help.";
  verdict.append(lead, document.createTextNode(
    ` Using only the best ${half.kept} of ${all.kept} members (ranked by validation loss) gave a typical improvement of ${signedPercent.format(half.median_skill)}, `
    + `versus ${signedPercent.format(all.median_skill)} with all ${all.kept} (${change >= 0 ? "+" : ""}${(change * 100).toFixed(2)} points).`,
  ));
  $("#subset-caveat").textContent =
    `Validation loss is measured on a different random 20% for every member, so the ranking is rough. `
    + `Picking the best-looking row after seeing these test numbers would be hindsight (the highlighted row is ${best.kept === all.kept ? "all members" : `best ${best.kept}`}); `
    + "a fair rule is to decide in advance, for example “keep the best half”, and judge that. With only a few members and one test period, small differences are mostly noise.";
}

function renderEvaluation(data, partial = null) {
  const previousKey = evaluationState.selected;
  const entries = data.results.map((item) => ({
    ...item,
    key: `${item.ticker}|${item.context_window}`,
    skill: item.baseline_mae > 0 ? 1 - item.test_mae / item.baseline_mae : 0,
  })).sort((a, b) => b.skill - a.skill);
  evaluationState = { entries, selected: null, data };
  $("#evaluation-results").hidden = entries.length === 0;
  if (!entries.length) return;
  partialNote("eval", partial, "This grade is based on forecasts");

  const beat = entries.filter((item) => item.skill > 0).length;
  const share = beat / entries.length;
  const typical = median(entries.map((item) => item.skill));
  const direction = entries.reduce((sum, item) => sum + item.direction_accuracy, 0) / entries.length;
  document.querySelectorAll(".eval-horizon").forEach((node) => { node.textContent = data.horizon; });
  $("#eval-tested").textContent = String(new Set(entries.map((item) => item.ticker)).size);
  $("#eval-tested-detail").textContent = `Trained without the last ${data.test_months} month${data.test_months === 1 ? "" : "s"}`;
  $("#eval-beat").textContent = `${beat} of ${entries.length}`;
  $("#eval-skill").textContent = signedPercent.format(typical);
  $("#eval-direction").textContent = percent.format(direction);

  const verdict = $("#eval-verdict");
  const level = share >= 0.6 && typical > 0 ? "good" : share >= 0.4 ? "mixed" : "bad";
  verdict.className = `verdict ${level}`;
  verdict.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = { good: "Promising.", mixed: "Mixed results.", bad: "Not better than guessing." }[level];
  verdict.append(title, document.createTextNode(
    ` The ensemble forecast the hidden months more accurately than a “no change” guess for ${beat} of ${entries.length} stocks (${percent.format(share)}). `
    + `Typical improvement: ${signedPercent.format(typical)}. A good grade on past months is encouraging but no guarantee about the future.`,
  ));

  const select = $("#chart-select");
  select.replaceChildren();
  const multiple = data.context_windows.length > 1;
  for (const entry of entries) {
    const option = document.createElement("option");
    option.value = entry.key;
    option.textContent = `${entry.ticker}${multiple ? ` · ${entry.context_window}d` : ""} · ${signedPercent.format(entry.skill)} vs no change`;
    select.append(option);
  }

  const body = $("#evaluation-body");
  body.replaceChildren();
  for (const item of entries) {
    const row = document.createElement("tr");
    row.dataset.key = item.key;
    row.className = "clickable-row";
    const better = item.skill > 0;
    const verdictCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `badge ${better ? "good" : "bad"}`;
    badge.textContent = better ? "✓ Beat the guess" : "✗ Worse than guess";
    verdictCell.append(badge);
    row.append(
      makeCell(item.ticker, "mono"),
      makeCell(`${item.context_window} days`, "mono"),
      verdictCell,
      makeCell(percent.format(item.test_mae), "mono"),
      makeCell(percent.format(item.baseline_mae), "mono muted"),
      makeCell(signedPercent.format(item.skill), `mono ${better ? "text-good" : "text-bad"}`),
      makeCell(percent.format(item.direction_accuracy), "mono"),
      makeCell(Number(item.test_samples).toLocaleString(), "mono muted"),
    );
    row.addEventListener("click", () => {
      selectEvaluation(item.key);
      $("#chart-line").scrollIntoView({ behavior: "smooth", block: "center" });
    });
    body.append(row);
  }
  $("#evaluation-count").textContent = partial
    ? `preliminary · ${partial.members_done} of ${partial.members} members`
    : `${data.test_months} hidden month${data.test_months === 1 ? "" : "s"} · ${data.ensemble_members} networks per window`;
  renderSubsets(data);
  renderTrendsResult(data);
  populateStrategyControls();
  renderStrategy();
  selectEvaluation(entries.some((entry) => entry.key === previousKey) ? previousKey : entries[0].key);
}

// ---- "What if we had followed the model's best picks"
const strategyColors = { top: "#0d9f70", all: "#8a999c", bottom: "#dd9b35", best: "#8a70d6" };

function strategyKOptions(count) {
  return [1, 3, 5, 10, 20, 30].filter((value) => value <= Math.floor(count / 2));
}

function populateStrategyControls() {
  const data = evaluationState.data;
  const contextSelect = $("#strategy-context");
  const previousContext = contextSelect.value;
  const previousK = $("#strategy-k").value;
  contextSelect.replaceChildren();
  for (const windowSize of data.context_windows) {
    const option = document.createElement("option");
    option.value = String(windowSize);
    option.textContent = `${windowSize} days`;
    contextSelect.append(option);
  }
  $("#strategy-context-field").hidden = data.context_windows.length < 2;
  if ([...contextSelect.options].some((option) => option.value === previousContext)) contextSelect.value = previousContext;
  populateStrategyK();
  const kSelect = $("#strategy-k");
  if (previousK && [...kSelect.options].some((option) => option.value === previousK)) kSelect.value = previousK;
}

function populateStrategyK() {
  const context = Number($("#strategy-context").value);
  const count = evaluationState.entries.filter((entry) => entry.context_window === context).length;
  const options = strategyKOptions(count);
  const select = $("#strategy-k");
  select.replaceChildren();
  for (const value of options) {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = `${value} stock${value === 1 ? "" : "s"}`;
    select.append(option);
  }
  const preferred = options.filter((value) => value <= Math.max(1, Math.floor(count / 4))).pop() || options[0];
  if (preferred) select.value = String(preferred);
}

function computeStrategy(entries, k, horizon) {
  const byDate = new Map();
  for (const entry of entries) {
    entry.series.dates.forEach((date, index) => {
      if (!byDate.has(date)) byDate.set(date, []);
      byDate.get(date).push({ pred: entry.series.predicted[index], actual: entry.series.actual[index] });
    });
  }
  const mean = (rows) => rows.reduce((sum, row) => sum + row.actual, 0) / rows.length;
  const stats = [];
  for (const date of [...byDate.keys()].sort()) {
    const rows = byDate.get(date);
    const size = Math.min(k, Math.floor(rows.length / 2));
    if (size < 1) continue;
    const byPrediction = [...rows].sort((a, b) => b.pred - a.pred);
    const byOutcome = [...rows].sort((a, b) => b.actual - a.actual);
    const picks = byPrediction.slice(0, size);
    stats.push({
      date, size, picks: size,
      top: mean(picks), all: mean(rows), bottom: mean(byPrediction.slice(-size)), best: mean(byOutcome.slice(0, size)),
      up: picks.filter((row) => row.actual > 0).length,
    });
  }
  const average = (key) => stats.reduce((sum, stat) => sum + stat[key], 0) / stats.length;
  const periods = stats.filter((_, index) => index % horizon === 0);
  const growth = {};
  for (const key of ["top", "all", "bottom", "best"]) {
    growth[key] = [10000];
    for (const period of periods) growth[key].push(growth[key][growth[key].length - 1] * (1 + period[key]));
  }
  return {
    dates: stats.length, size: stats.length ? stats[0].size : 0,
    means: { top: average("top"), all: average("all"), bottom: average("bottom"), best: average("best") },
    hitRate: stats.reduce((sum, stat) => sum + stat.up, 0) / stats.reduce((sum, stat) => sum + stat.picks, 0),
    periods, growth,
  };
}

function renderStrategy() {
  const panel = $("#strategy-panel");
  const data = evaluationState.data;
  const context = Number($("#strategy-context").value);
  const entries = evaluationState.entries.filter((entry) => entry.context_window === context);
  const k = Number($("#strategy-k").value);
  if (!data || !k || entries.length < 2) {
    panel.hidden = true;
    return;
  }
  const horizon = data.horizon;
  const result = computeStrategy(entries, k, horizon);
  if (!result.dates) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const { means } = result;
  const stocks = entries.length;

  const headline = $("#strategy-headline");
  const level = means.top > means.all && means.top > means.bottom ? "good" : means.top < means.all ? "bad" : "mixed";
  headline.className = `verdict ${level}`;
  headline.replaceChildren();
  const lead = document.createElement("strong");
  lead.textContent = level === "good" ? "The model’s picks paid off." : level === "bad" ? "The model’s picks lagged the market." : "Inconclusive.";
  headline.append(lead, document.createTextNode(
    ` Buying the ${result.size} stock${result.size === 1 ? "" : "s"} the model liked most on every forecast date and holding ${horizon} trading days averaged ${signedPercent.format(means.top)} per window, `
    + `versus ${signedPercent.format(means.all)} for buying all ${stocks} stocks (${signedPercent.format(means.top - means.all)} difference). `
    + `Its ${result.size} least-liked picks averaged ${signedPercent.format(means.bottom)}, and perfect hindsight would have averaged ${signedPercent.format(means.best)}. `
    + `${percent.format(result.hitRate)} of the top picks actually rose.`,
  ));

  const legend = $("#strategy-legend");
  legend.replaceChildren();
  for (const [key, text] of [["top", `Model’s top ${result.size}`], ["all", `All ${stocks} stocks equally`], ["bottom", `Model’s bottom ${result.size}`], ["best", `Hindsight best ${result.size} (ceiling)`]]) {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = strategyColors[key];
    item.append(swatch, document.createTextNode(text));
    legend.append(item);
  }

  const growthBox = $("#chart-growth");
  const growthNote = $("#growth-note");
  if (result.periods.length >= 2) {
    const labels = [{ short: "start", long: "Start: $10,000 invested" }];
    result.periods.forEach((period, index) => labels.push({
      short: `after ${index + 1}`,
      long: `After window ${index + 1} (bought ${period.date}, held ${horizon} trading days)`,
    }));
    drawGrowth(growthBox, labels, [
      { name: `Model’s top ${result.size}`, color: strategyColors.top, values: result.growth.top },
      { name: "All stocks", color: strategyColors.all, values: result.growth.all },
      { name: `Model’s bottom ${result.size}`, color: strategyColors.bottom, values: result.growth.bottom },
      { name: "Hindsight best (ceiling)", color: strategyColors.best, values: result.growth.best, dashed: true },
    ]);
    growthNote.textContent = `$10,000 reinvested every ${horizon} trading days (${result.periods.length} non-overlapping windows).`;
  } else {
    growthBox.replaceChildren();
    const message = document.createElement("p");
    message.className = "chart-empty";
    message.textContent = `Only ${result.periods.length} non-overlapping ${horizon}-day window fits in the hidden months, which is too few for a growth curve. Hide more months or use a shorter forecast window.`;
    growthBox.append(message);
    growthNote.textContent = "";
  }

  const detail = `Average ${horizon}-day change across ${result.dates} forecast dates`;
  drawStrategyBars($("#chart-strategy-bars"), [
    { label: `Top ${result.size}\npicks`, value: means.top, color: strategyColors.top, detail },
    { label: `All ${stocks}\nstocks`, value: means.all, color: strategyColors.all, detail },
    { label: `Bottom ${result.size}\npicks`, value: means.bottom, color: strategyColors.bottom, detail },
    { label: "Hindsight\nbest", value: means.best, color: strategyColors.best, detail },
  ]);
  $("#strategy-caveat").textContent =
    (data.target_type === "average"
      ? `Your forecast target is the average price over the next ${horizon} days, so these returns compare that average with today’s price, not an exact sale price. Choose “Final day close” in Step 2 for exact buy-and-hold returns. `
      : "")
    + "Ignores trading costs, taxes and slippage and assumes each purchase is made at the close of its forecast date. The hidden months are a short sample, so a few lucky windows can dominate. This is a research simulation, not advice.";
}

// ------------------------------------------------------------------ step 4: final

let finalState = null;

function trainFinal() {
  const problem = validateInputs();
  if (problem) {
    showError("final-status", problem);
    return;
  }
  $("#final-failures").hidden = true;
  $("#final-results").hidden = true;
  runJob({
    prefix: "final",
    endpoint: "/api/train/start",
    body: jobBody(),
    statusId: "final-status",
    button: $("#train-final"),
    refits: true,
    phases: ["final"],
    onPartial: (partial) => renderFinal(partial.response, partial),
    onFinished: (data) => {
      renderErrors("final-failures", data.failures);
      renderFinal(data);
      setStatus("final-status", localStorage.getItem(evaluatedSnapshotKey) === evaluationFingerprint()
        ? "Final ensemble trained on all available history. Forecasts are below."
        : "Final ensemble trained on all available history. Step 3 wasn't run for these settings, so there is no hidden-months grade behind these forecasts.");
      updateCacheStatus(data.cache);
      $("#final-results").scrollIntoView({ behavior: "smooth", block: "start" });
    },
  });
}

function renderFinal(data, partial = null) {
  finalState = data;
  $("#final-results").hidden = !data.results.length;
  partialNote("final", partial, "These forecasts come");
  const contextSelect = $("#final-context");
  const previousContext = contextSelect.value;
  contextSelect.replaceChildren();
  for (const windowSize of data.context_windows) {
    const option = document.createElement("option");
    option.value = String(windowSize);
    option.textContent = `${windowSize} days`;
    contextSelect.append(option);
  }
  $("#final-context-field").hidden = data.context_windows.length < 2;
  if ([...contextSelect.options].some((option) => option.value === previousContext)) contextSelect.value = previousContext;
  const body = $("#final-body");
  body.replaceChildren();
  for (const item of [...data.results].sort((a, b) => b.predicted_change - a.predicted_change)) {
    const row = document.createElement("tr");
    row.dataset.key = `${item.ticker}|${item.context_window}`;
    row.append(
      makeCell(item.ticker, "mono"),
      makeCell(`${item.context_window} days`, "mono"),
      makeCell(currency.format(item.current_price), "mono"),
      makeCell(signedPercent.format(item.predicted_change), `mono ${item.predicted_change >= 0 ? "text-good" : "text-bad"}`),
      makeCell(currency.format(item.forecast_price), "mono"),
      makeCell(percent.format(item.prediction_spread), "mono muted"),
      makeCell(item.data_as_of, "mono muted"),
    );
    body.append(row);
  }
  $("#final-count").textContent = partial
    ? `preliminary · ${partial.members_done} of ${partial.members} members`
    : `${data.results.length} forecasts · ${data.horizon}-day horizon · trained on all history`;
  renderFinalBars();
}

function renderFinalBars(selectedKey = null) {
  if (!finalState) return;
  const context = Number($("#final-context").value);
  const items = finalState.results.filter((item) => item.context_window === context).map((item) => ({
    ...item, key: `${item.ticker}|${item.context_window}`, value: item.predicted_change,
  }));
  drawRankedBars($("#final-bars"), items, selectedKey, (key) => {
    renderFinalBars(key);
    const row = [...document.querySelectorAll("#final-body tr")].find((candidate) => candidate.dataset.key === key);
    document.querySelectorAll("#final-body tr").forEach((candidate) => candidate.classList.toggle("selected-row", candidate === row));
    if (row) row.scrollIntoView({ behavior: "smooth", block: "center" });
  }, (item) => [
    `${item.ticker} · ${item.context_window}-day context`,
    `Forecast ${signedPercent.format(item.predicted_change)} → ${currency.format(item.forecast_price)}`,
    `Members disagree by ±${percent.format(item.prediction_spread)}`,
  ]);
}

// ------------------------------------------------------------------ navigation

function switchView(name) {
  document.querySelectorAll(".view-panel").forEach((panel) => {
    const active = panel.id === `view-${name}`;
    panel.classList.toggle("active", active);
    panel.hidden = !active;
  });
  document.querySelectorAll(".workflow-step").forEach((step) => step.classList.toggle("active", step.dataset.stepView === name));
  document.querySelectorAll(".side-link").forEach((link) => {
    link.classList.toggle("active", name === "information" ? link.dataset.view === "information" : link.dataset.view === "dashboard");
  });
  $("#breadcrumb-page").textContent = workflowTitles[name];
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// Every step can be opened from anywhere. Missing prerequisites are explained where they matter
// (a note at the top of the step, and a clear message when you press its run button) - never by blocking.
function changeViewForStep(name) {
  switchView(name);
  updateFinalNote();
}

function updateFinalNote() {
  const note = $("#final-skip-note");
  const tested = localStorage.getItem(evaluatedSnapshotKey) === evaluationFingerprint();
  note.hidden = tested;
  if (tested) return;
  note.replaceChildren();
  const lead = document.createElement("strong");
  lead.textContent = "Step 3 hasn't been run for these exact settings.";
  note.append(lead, document.createTextNode(
    " You can train anyway — no hidden-months grade will back these forecasts, so you are trusting the setup without a test. "
    + "Changing any stock, input or model setting after a test also lands here.",
  ));
}

// ------------------------------------------------------------------ wiring

restoreSettings();
applyTrendsSwitch();
renderTermGroups();
switchView("dashboard");
refreshDataStatus();
refreshTrendsStatus();

document.querySelectorAll(".workflow-step").forEach((button) =>
  button.addEventListener("click", () => changeViewForStep(button.dataset.stepView)));
document.querySelectorAll(".side-link").forEach((button) =>
  button.addEventListener("click", () => (button.dataset.view === "information" ? switchView("information") : changeViewForStep("dashboard"))));
document.querySelectorAll("[data-next-step]").forEach((button) =>
  button.addEventListener("click", () => changeViewForStep(button.dataset.nextStep)));
document.querySelectorAll("[data-previous-step]").forEach((button) =>
  button.addEventListener("click", () => changeViewForStep(button.dataset.previousStep)));

$("#fetch-data").addEventListener("click", () => fetchData());
$("#preview-close").addEventListener("click", () => {
  $("#data-preview").hidden = true;
  document.querySelectorAll("#fetch-body tr").forEach((row) => row.classList.remove("selected-row"));
});
$("#tickers").addEventListener("input", (event) => {
  localStorage.setItem(tickersKey, event.target.value);
  invalidateEvaluation();
  scheduleDataStatus();
});
$("#period").addEventListener("change", () => {
  invalidateEvaluation();
  refreshDataStatus();
});
$("#draw-samples").addEventListener("click", drawSamples);
$("#trends-field").addEventListener("change", (event) => {
  $("#trends-enabled").checked = event.target.checked;
  $("#trends-enabled").dispatchEvent(new Event("change"));
});
$("#trends-enabled").addEventListener("change", () => {
  applyTrendsSwitch();
  invalidateEvaluation();
  refreshTrendsStatus();
});
$("#trend-terms").addEventListener("input", () => {
  invalidateEvaluation();
  renderTermGroups();
  scheduleTrendsStatus();
});
$("#tp-close").addEventListener("click", () => {
  $("#trend-preview").hidden = true;
  document.querySelectorAll("#trends-body-rows tr").forEach((row) => row.classList.remove("selected-row"));
});
$("#tp-stock").addEventListener("change", (event) => {
  trendPreview.ticker = event.target.value;
  loadTrendPreview();
});
$("#trends-suggested").addEventListener("click", () => setTerms(window.SUGGESTED_TERMS));
$("#trends-clear").addEventListener("click", () => setTerms([]));
$("#trends-fetch").addEventListener("click", () => fetchTrends(false));
$("#trends-refresh").addEventListener("click", () => fetchTrends(true));
$("#trends-stop").addEventListener("click", stopTrendsFetch);
$("#trends-compare").addEventListener("change", () => {
  invalidateEvaluation();
  onSettingsChanged();
});
$("#measure-speed").addEventListener("click", () => fetchSummary(true));
document.querySelectorAll(".seg").forEach((button) => button.addEventListener("click", () => {
  shapeState.show = button.dataset.show;
  document.querySelectorAll(".seg").forEach((other) => other.classList.toggle("active", other === button));
  fetchSummary(false);
}));
document.querySelectorAll("[data-preset]").forEach((button) => button.addEventListener("click", () => {
  for (const [id, value] of Object.entries(presets[button.dataset.preset])) setControl(id, value);
}));
$("#evaluate-models").addEventListener("click", evaluateModels);
$("#train-final").addEventListener("click", trainFinal);
for (const prefix of ["eval", "final"]) {
  liveEl(prefix, "members").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (button) skipMember(prefix, button);
  });
}
$("#eval-cancel").addEventListener("click", () => cancelJob("eval"));
$("#final-cancel").addEventListener("click", () => cancelJob("final"));
$("#chart-select").addEventListener("change", (event) => selectEvaluation(event.target.value));
$("#strategy-k").addEventListener("change", renderStrategy);
$("#strategy-context").addEventListener("change", () => { populateStrategyK(); renderStrategy(); });
$("#final-context").addEventListener("change", () => renderFinalBars());

const settingInputs = [
  ...Object.keys(selectControls).filter((id) => id !== "period").map((id) => `#${id}`),
  ...Object.keys(checkControls).map((id) => `#${id}`),
  ...Object.keys(rangeControls).flatMap((id) => [`#${id}-min`, `#${id}-max`]),
  "#context-windows", "#ensemble-members", "input[data-field]", "input[name='target-type']", "input[name='test-months']",
].join(", ");
document.querySelectorAll(settingInputs).forEach((control) => {
  const handler = () => {
    if (control.name !== "test-months") invalidateEvaluation();
    onSettingsChanged();
  };
  control.addEventListener("change", handler);
  if (control.tagName === "INPUT" && control.type !== "checkbox" && control.type !== "radio") control.addEventListener("input", handler);
});
