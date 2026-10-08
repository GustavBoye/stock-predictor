// Plain-SVG charts. Series colours: blue = what really happened, amber = what the
// model predicted (a colour-blind-safe pair).
const SVG_NS = "http://www.w3.org/2000/svg";
const chartColors = { actual: "#5388d7", predicted: "#dd9b35", good: "#0c9b6a", bad: "#d96570" };
const axisPercent = new Intl.NumberFormat(undefined, { style: "percent", signDisplay: "exceptZero", maximumFractionDigits: 1 });
const tipPercent = new Intl.NumberFormat(undefined, { style: "percent", signDisplay: "always", maximumFractionDigits: 2 });
const tipCurrency = new Intl.NumberFormat(undefined, { style: "currency", currency: "USD" });

function svgNode(tag, attributes = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (parent) parent.append(node);
  return node;
}

function niceTicks(minimum, maximum, count = 5) {
  const span = maximum - minimum || 1;
  const rough = span / (count - 1);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((value) => value >= rough);
  const first = Math.floor(minimum / step) * step;
  const ticks = [];
  for (let value = first; value <= maximum + step * 0.999; value += step) ticks.push(Number(value.toFixed(10)));
  return ticks;
}

function percentTicks(ticks) {
  const step = Math.abs((ticks[1] ?? ticks[0]) - ticks[0]) || 0.01;
  const digits = Math.min(3, Math.max(0, Math.ceil(-Math.log10(step * 100))));
  const format = new Intl.NumberFormat(undefined, { style: "percent", signDisplay: "exceptZero", minimumFractionDigits: digits, maximumFractionDigits: digits });
  return (value) => format.format(value);
}

function chartFrame(container, width, height) {
  container.replaceChildren();
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart-svg", role: "img" });
  container.append(svg);
  const tip = document.createElement("div");
  tip.className = "chart-tip";
  tip.hidden = true;
  container.append(tip);
  return { svg, tip };
}

function showTip(container, tip, event, lines) {
  tip.replaceChildren();
  lines.forEach((line, index) => {
    const row = document.createElement(index === 0 ? "strong" : "span");
    if (typeof line === "string") row.textContent = line;
    else {
      const swatch = document.createElement("i");
      swatch.style.background = line.color;
      row.append(swatch, document.createTextNode(line.text));
    }
    tip.append(row);
  });
  tip.hidden = false;
  const box = container.getBoundingClientRect();
  const x = event.clientX - box.left;
  tip.style.left = `${Math.min(x + 14, box.width - tip.offsetWidth - 4)}px`;
  tip.style.top = `${Math.max(event.clientY - box.top - tip.offsetHeight - 10, 4)}px`;
}

function drawGrid(svg, ticks, y, left, right, format) {
  for (const tick of ticks) {
    svgNode("line", {
      x1: left, x2: right, y1: y(tick), y2: y(tick),
      stroke: tick === 0 ? "#9aa9a6" : "#e8efec", "stroke-width": tick === 0 ? 1.2 : 1,
    }, svg);
    const label = svgNode("text", { x: left - 6, y: y(tick) + 3, "text-anchor": "end", class: "chart-axis" }, svg);
    label.textContent = format(tick);
  }
}

// Predicted vs actual change for one stock over the hidden months.
function drawLineChart(container, entry) {
  const { dates, actual, predicted, close } = entry.series;
  const width = 720, height = 280, margin = { left: 52, right: 14, top: 12, bottom: 28 };
  const { svg, tip } = chartFrame(container, width, height);
  const all = [...actual, ...predicted, 0];
  const ticks = niceTicks(Math.min(...all), Math.max(...all));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (index) => margin.left + (index / Math.max(dates.length - 1, 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, percentTicks(ticks));

  for (const index of new Set([0, Math.floor((dates.length - 1) / 2), dates.length - 1])) {
    const label = svgNode("text", {
      x: x(index), y: height - 8, class: "chart-axis",
      "text-anchor": index === 0 ? "start" : index === dates.length - 1 ? "end" : "middle",
    }, svg);
    label.textContent = dates[index];
  }
  const path = (values) => values.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join("");
  svgNode("path", { d: path(actual), fill: "none", stroke: chartColors.actual, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
  svgNode("path", { d: path(predicted), fill: "none", stroke: chartColors.predicted, "stroke-width": 2, "stroke-linejoin": "round" }, svg);

  const guide = svgNode("line", { y1: margin.top, y2: height - margin.bottom, stroke: "#9aa9a6", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const dotActual = svgNode("circle", { r: 4.5, fill: chartColors.actual, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg);
  const dotPredicted = svgNode("circle", { r: 4.5, fill: chartColors.predicted, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg);
  const overlay = svgNode("rect", { x: margin.left, y: margin.top, width: width - margin.left - margin.right, height: height - margin.top - margin.bottom, fill: "transparent" }, svg);
  overlay.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * width;
    const index = Math.max(0, Math.min(dates.length - 1, Math.round(((position - margin.left) / (width - margin.left - margin.right)) * (dates.length - 1))));
    guide.setAttribute("x1", x(index)); guide.setAttribute("x2", x(index)); guide.setAttribute("visibility", "visible");
    dotActual.setAttribute("cx", x(index)); dotActual.setAttribute("cy", y(actual[index])); dotActual.setAttribute("visibility", "visible");
    dotPredicted.setAttribute("cx", x(index)); dotPredicted.setAttribute("cy", y(predicted[index])); dotPredicted.setAttribute("visibility", "visible");
    showTip(container, tip, event, [
      `Forecast made ${dates[index]}`,
      { color: chartColors.actual, text: `Really happened ${tipPercent.format(actual[index])} (≈ ${tipCurrency.format(close[index] * (1 + actual[index]))})` },
      { color: chartColors.predicted, text: `Model said ${tipPercent.format(predicted[index])} (≈ ${tipCurrency.format(close[index] * (1 + predicted[index]))})` },
    ]);
  });
  overlay.addEventListener("mouseleave", () => {
    tip.hidden = true;
    [guide, dotActual, dotPredicted].forEach((node) => node.setAttribute("visibility", "hidden"));
  });
  svg.setAttribute("aria-label", `${entry.ticker}: predicted versus actual price change per forecast date`);
}

// Each dot is one forecast: x = what the model said, y = what happened. On the diagonal = perfect.
function drawScatter(container, entry) {
  const { dates, actual, predicted } = entry.series;
  const size = 300, margin = { left: 50, right: 12, top: 12, bottom: 34 };
  const { svg, tip } = chartFrame(container, size, size);
  const limit = Math.max(...actual.map(Math.abs), ...predicted.map(Math.abs)) || 0.01;
  const ticks = niceTicks(-limit, limit, 5);
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (value) => margin.left + ((value - low) / (high - low)) * (size - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (size - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, size - margin.right, percentTicks(ticks));
  for (const tick of ticks) {
    svgNode("line", { x1: x(tick), x2: x(tick), y1: margin.top, y2: size - margin.bottom, stroke: tick === 0 ? "#9aa9a6" : "#e8efec" }, svg);
  }
  svgNode("line", { x1: x(low), y1: y(low), x2: x(high), y2: y(high), stroke: "#8a999c", "stroke-dasharray": "4 4" }, svg);
  const diagonal = svgNode("text", { x: x(high) - 4, y: y(high) + 12, "text-anchor": "end", class: "chart-axis" }, svg);
  diagonal.textContent = "perfect forecast";
  const xLabel = svgNode("text", { x: (margin.left + size - margin.right) / 2, y: size - 6, "text-anchor": "middle", class: "chart-axis" }, svg);
  xLabel.textContent = "model said →";
  const yLabel = svgNode("text", { x: 12, y: (margin.top + size - margin.bottom) / 2, "text-anchor": "middle", class: "chart-axis", transform: `rotate(-90 12 ${(margin.top + size - margin.bottom) / 2})` }, svg);
  yLabel.textContent = "really happened →";

  predicted.forEach((value, index) => {
    const dot = svgNode("circle", { cx: x(value), cy: y(actual[index]), r: 3.5, fill: chartColors.actual, "fill-opacity": 0.75, stroke: "#fff", "stroke-width": 1.5 }, svg);
    dot.addEventListener("mousemove", (event) => showTip(container, tip, event, [
      `Forecast made ${dates[index]}`,
      `Model said ${tipPercent.format(value)}`,
      `Really happened ${tipPercent.format(actual[index])}`,
    ]));
    dot.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
  svg.setAttribute("aria-label", `${entry.ticker}: scatter of predicted versus actual change`);
}

// Ranked bars: one bar per item, highest first; green above zero, red below. Click selects.
function drawRankedBars(container, entries, selectedKey, onSelect, tooltip) {
  const items = [...entries].sort((a, b) => b.value - a.value);
  const barStep = 15;
  const margin = { left: 52, right: 10, top: 12, bottom: items.length <= 40 ? 44 : 16 };
  const width = Math.max(640, items.length * barStep + margin.left + margin.right);
  const height = 240;
  const { svg, tip } = chartFrame(container, width, height);
  svg.style.width = `${width}px`;
  svg.style.maxWidth = "none";
  const values = items.map((item) => item.value);
  const ticks = niceTicks(Math.min(...values, 0), Math.max(...values, 0));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, percentTicks(ticks));
  items.forEach((item, index) => {
    const left = margin.left + index * barStep + 2;
    const top = Math.min(y(item.value), y(0));
    const bar = svgNode("rect", {
      x: left, y: top, width: barStep - 4, height: Math.max(Math.abs(y(item.value) - y(0)), 1), rx: 2,
      fill: item.value >= 0 ? chartColors.good : chartColors.bad, class: "skill-bar",
      stroke: item.key === selectedKey ? "#1d2b32" : "none", "stroke-width": 2,
    }, svg);
    bar.addEventListener("mousemove", (event) => showTip(container, tip, event, tooltip(item)));
    bar.addEventListener("mouseleave", () => { tip.hidden = true; });
    bar.addEventListener("click", () => onSelect(item.key));
    if (items.length <= 40) {
      const label = svgNode("text", {
        x: left + (barStep - 4) / 2, y: height - margin.bottom + 12, class: "chart-axis",
        "text-anchor": "end", transform: `rotate(-55 ${left + (barStep - 4) / 2} ${height - margin.bottom + 12})`,
      }, svg);
      label.textContent = item.ticker;
    }
  });
}

// How much better (green) or worse (red) than guessing "no change", per stock.
function drawSkillBars(container, entries, selectedKey, onSelect) {
  drawRankedBars(container, entries.map((entry) => ({ ...entry, value: entry.skill })), selectedKey, onSelect, (item) => [
    `${item.ticker} · ${item.context_window}-day context`,
    `${item.value >= 0 ? "Better" : "Worse"} than "no change" by ${axisPercent.format(Math.abs(item.value))}`,
  ]);
  container.querySelector("svg").setAttribute("aria-label", "Improvement over a no-change guess for every stock, best to worst");
}

// Live training: validation loss (solid) and training loss (dashed) per ensemble member.
// The member still training is drawn dark with its best-so-far line and a red band over the
// epochs since its best one (the stretch where validation loss has not improved).
function drawLossCurves(container, members) {
  const width = 720, height = 280, margin = { left: 52, right: 14, top: 12, bottom: 32 };
  const withCurves = members.filter((member) => member.val_loss && member.val_loss.length);
  if (!withCurves.length) {
    container.replaceChildren();
    const note = document.createElement("p");
    note.className = "chart-empty";
    note.textContent = "The curve appears after the first epoch.";
    container.append(note);
    return;
  }
  const { svg, tip } = chartFrame(container, width, height);
  const longest = Math.max(2, ...withCurves.map((member) => member.val_loss.length));
  const showTrain = withCurves.length <= 4;
  const values = withCurves.flatMap((member) => [...member.val_loss, ...(showTrain ? member.train_loss : [])]);
  const ticks = niceTicks(Math.min(...values), Math.max(...values));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (epoch) => margin.left + ((epoch - 1) / (longest - 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  const focus = withCurves.find((member) => member.active) || withCurves[withCurves.length - 1];

  if (focus.best_epoch && focus.val_loss.length > focus.best_epoch) {
    svgNode("rect", {
      x: x(focus.best_epoch), y: margin.top, width: x(focus.val_loss.length) - x(focus.best_epoch),
      height: height - margin.top - margin.bottom, fill: "#fdecee", opacity: 0.9,
    }, svg);
  }
  drawGrid(svg, ticks, y, margin.left, width - margin.right, (value) => value.toFixed(3));
  if (focus.best_epoch && focus.val_loss[focus.best_epoch - 1] !== undefined) {
    const bestY = y(focus.val_loss[focus.best_epoch - 1]);
    svgNode("line", { x1: margin.left, x2: width - margin.right, y1: bestY, y2: bestY, stroke: chartColors.predicted, "stroke-dasharray": "2 3", "stroke-width": 1.2 }, svg);
  }
  const xTitle = svgNode("text", { x: (margin.left + width - margin.right) / 2, y: height - 6, "text-anchor": "middle", class: "chart-axis" }, svg);
  xTitle.textContent = "training epoch →";
  const epochTicks = longest <= 12 ? Array.from({ length: longest }, (_, index) => index + 1) : [1, Math.ceil(longest / 2), longest];
  for (const epoch of epochTicks) {
    const label = svgNode("text", { x: x(epoch), y: height - margin.bottom + 13, "text-anchor": "middle", class: "chart-axis" }, svg);
    label.textContent = String(epoch);
  }
  const path = (curve) => curve.map((value, index) => `${index ? "L" : "M"}${x(index + 1).toFixed(1)},${y(value).toFixed(1)}`).join("");
  const ordered = [...withCurves.filter((member) => member !== focus), focus];
  ordered.forEach((member) => {
    const color = member.active ? "#1d2b32" : chartColors.actual;
    if (showTrain && member.train_loss.length) {
      svgNode("path", { d: path(member.train_loss), fill: "none", stroke: member.active ? "#8a999c" : color, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.6 }, svg);
    }
    svgNode("path", { d: path(member.val_loss), fill: "none", stroke: color, "stroke-width": member === focus ? 2.8 : 1.8, "stroke-linejoin": "round", opacity: member === focus ? 1 : 0.65 }, svg);
    if (member === focus) {
      member.val_loss.forEach((value, index) => {
        const dot = svgNode("circle", { cx: x(index + 1), cy: y(value), r: 3.2, fill: color, stroke: "#fff", "stroke-width": 1.2 }, svg);
        dot.addEventListener("mousemove", (event) => showTip(container, tip, event, [
          `Member ${member.member} · epoch ${index + 1}`,
          `Validation loss ${value.toFixed(4)}`,
          member.train_loss[index] === undefined ? "" : `Training loss ${member.train_loss[index].toFixed(4)}`,
          index + 1 === member.best_epoch ? "★ best so far" : index + 1 > member.best_epoch ? `${(value - member.val_loss[member.best_epoch - 1]).toFixed(4)} above the best` : "",
        ].filter(Boolean)));
        dot.addEventListener("mouseleave", () => { tip.hidden = true; });
      });
    }
  });
  ordered.forEach((member) => {
    const best = member.best_epoch;
    if (!best || member.val_loss[best - 1] === undefined) return;
    svgNode("circle", { cx: x(best), cy: y(member.val_loss[best - 1]), r: 6, fill: chartColors.predicted, stroke: "#fff", "stroke-width": 2 }, svg);
  });
  svg.setAttribute("aria-label", "Validation loss per epoch for each ensemble member, with the early-stopping point");
}

// ---- Strategy: growth of $10,000 (few points, so markers show every rebalance).
function drawGrowth(container, labels, lines) {
  const width = 720, height = 280, margin = { left: 62, right: 16, top: 12, bottom: 30 };
  const { svg, tip } = chartFrame(container, width, height);
  const all = lines.flatMap((line) => line.values);
  const ticks = niceTicks(Math.min(...all), Math.max(...all));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (index) => margin.left + (index / Math.max(labels.length - 1, 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, (value) => tipCurrency.format(value).replace(/\.00$/, ""));
  svgNode("line", { x1: margin.left, x2: width - margin.right, y1: y(10000), y2: y(10000), stroke: "#9aa9a6", "stroke-dasharray": "2 3" }, svg);
  labels.forEach((label, index) => {
    const text = svgNode("text", { x: x(index), y: height - 8, class: "chart-axis", "text-anchor": index === 0 ? "start" : index === labels.length - 1 ? "end" : "middle" }, svg);
    text.textContent = label.short;
  });
  for (const line of lines) {
    const d = line.values.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join("");
    svgNode("path", { d, fill: "none", stroke: line.color, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-dasharray": line.dashed ? "6 4" : "none" }, svg);
    line.values.forEach((value, index) => svgNode("circle", { cx: x(index), cy: y(value), r: 4, fill: line.color, stroke: "#fff", "stroke-width": 2 }, svg));
    const last = line.values.length - 1;
    const endLabel = svgNode("text", { x: x(last) - 8, y: y(line.values[last]) - 9, class: "chart-axis", "text-anchor": "end" }, svg);
    endLabel.textContent = tipCurrency.format(line.values[last]).replace(/\.00$/, "");
  }
  const guide = svgNode("line", { y1: margin.top, y2: height - margin.bottom, stroke: "#9aa9a6", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const overlay = svgNode("rect", { x: margin.left, y: margin.top, width: width - margin.left - margin.right, height: height - margin.top - margin.bottom, fill: "transparent" }, svg);
  overlay.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * width;
    const index = Math.max(0, Math.min(labels.length - 1, Math.round(((position - margin.left) / (width - margin.left - margin.right)) * (labels.length - 1))));
    guide.setAttribute("x1", x(index)); guide.setAttribute("x2", x(index)); guide.setAttribute("visibility", "visible");
    showTip(container, tip, event, [
      labels[index].long,
      ...lines.map((line) => ({ color: line.color, text: `${line.name}: ${tipCurrency.format(line.values[index])}` })),
    ]);
  });
  overlay.addEventListener("mouseleave", () => { tip.hidden = true; guide.setAttribute("visibility", "hidden"); });
  svg.setAttribute("aria-label", "Growth of 10,000 dollars following each strategy");
}

// ---- Strategy: average return of each approach, direct-labelled.
function drawStrategyBars(container, items) {
  const width = 360, height = 280, margin = { left: 50, right: 12, top: 22, bottom: 52 };
  const { svg, tip } = chartFrame(container, width, height);
  const values = items.map((item) => item.value);
  const ticks = niceTicks(Math.min(...values, 0), Math.max(...values, 0));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, percentTicks(ticks));
  const slot = (width - margin.left - margin.right) / items.length;
  items.forEach((item, index) => {
    const left = margin.left + index * slot + slot * 0.18;
    const bar = svgNode("rect", {
      x: left, y: Math.min(y(item.value), y(0)), width: slot * 0.64, height: Math.max(Math.abs(y(item.value) - y(0)), 1),
      rx: 3, fill: item.color,
    }, svg);
    bar.addEventListener("mousemove", (event) => showTip(container, tip, event, [item.label.replace("\n", " "), item.detail]));
    bar.addEventListener("mouseleave", () => { tip.hidden = true; });
    const value = svgNode("text", { x: left + slot * 0.32, y: (item.value >= 0 ? y(item.value) - 6 : y(item.value) + 14), "text-anchor": "middle", class: "chart-axis", "font-weight": 600 }, svg);
    value.textContent = axisPercent.format(item.value);
    item.label.split("\n").forEach((part, line) => {
      const label = svgNode("text", { x: left + slot * 0.32, y: height - margin.bottom + 16 + line * 11, "text-anchor": "middle", class: "chart-axis" }, svg);
      label.textContent = part;
    });
  });
}

// ---- Data preview: close with the daily high-low band, and volume underneath (separate axis, separate chart).
function drawPriceChart(container, data) {
  const width = 720, height = 230, margin = { left: 58, right: 12, top: 10, bottom: 24 };
  const { svg, tip } = chartFrame(container, width, height);
  const count = data.dates.length;
  const ticks = niceTicks(Math.min(...data.low), Math.max(...data.high));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (index) => margin.left + (index / Math.max(count - 1, 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, (value) => tipCurrency.format(value).replace(/\.00$/, ""));
  const upper = data.high.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join("");
  const lower = data.low.map((value, index) => `L${x(count - 1 - index).toFixed(1)},${y(data.low[count - 1 - index]).toFixed(1)}`).join("");
  svgNode("path", { d: `${upper}${lower}Z`, fill: "#c9dbf3", opacity: 0.8 }, svg);
  svgNode("path", { d: data.close.map((value, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(""), fill: "none", stroke: chartColors.actual, "stroke-width": 1.6 }, svg);
  for (const index of [0, Math.floor((count - 1) / 2), count - 1]) {
    const label = svgNode("text", { x: x(index), y: height - 6, class: "chart-axis", "text-anchor": index === 0 ? "start" : index === count - 1 ? "end" : "middle" }, svg);
    label.textContent = data.dates[index];
  }
  const guide = svgNode("line", { y1: margin.top, y2: height - margin.bottom, stroke: "#9aa9a6", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const dot = svgNode("circle", { r: 4, fill: chartColors.actual, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg);
  const overlay = svgNode("rect", { x: margin.left, y: margin.top, width: width - margin.left - margin.right, height: height - margin.top - margin.bottom, fill: "transparent" }, svg);
  overlay.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * width;
    const index = Math.max(0, Math.min(count - 1, Math.round(((position - margin.left) / (width - margin.left - margin.right)) * (count - 1))));
    guide.setAttribute("x1", x(index)); guide.setAttribute("x2", x(index)); guide.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(index)); dot.setAttribute("cy", y(data.close[index])); dot.setAttribute("visibility", "visible");
    showTip(container, tip, event, [
      data.dates[index],
      `Close ${tipCurrency.format(data.close[index])}`,
      `High ${tipCurrency.format(data.high[index])} · Low ${tipCurrency.format(data.low[index])}`,
      `Volume ${Math.round(data.volume[index]).toLocaleString()}`,
    ]);
  });
  overlay.addEventListener("mouseleave", () => { tip.hidden = true; guide.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  svg.setAttribute("aria-label", `${data.ticker} daily close price`);
}

function drawVolumeChart(container, data) {
  const width = 720, height = 90, margin = { left: 58, right: 12, top: 6, bottom: 8 };
  const { svg } = chartFrame(container, width, height);
  const count = data.volume.length;
  const peak = Math.max(...data.volume, 1);
  const x = (index) => margin.left + (index / Math.max(count - 1, 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - value / peak) * (height - margin.top - margin.bottom);
  const base = y(0);
  svgNode("path", { d: data.volume.map((value, index) => `M${x(index).toFixed(1)},${base.toFixed(1)}V${y(value).toFixed(1)}`).join(""), stroke: "#8a999c", "stroke-width": Math.max(0.6, (width - margin.left - margin.right) / count * 0.7) }, svg);
  const label = svgNode("text", { x: margin.left - 6, y: margin.top + 8, "text-anchor": "end", class: "chart-axis" }, svg);
  label.textContent = new Intl.NumberFormat(undefined, { notation: "compact" }).format(peak);
  svg.setAttribute("aria-label", `${data.ticker} daily volume`);
}

// ---- Weekly series with gaps, optional guide lines (used for Google Trends and weekly stock prices).
function drawWeeklySeries(container, { dates, values, color, format, guides = [], extra, height = 190, label }) {
  const width = 720, margin = { left: 58, right: 12, top: 10, bottom: 24 };
  const { svg, tip } = chartFrame(container, width, height);
  const finite = values.filter((value) => value !== null && value !== undefined);
  if (!finite.length) {
    container.replaceChildren();
    const note = document.createElement("p");
    note.className = "chart-empty";
    note.textContent = "No data to draw yet.";
    container.append(note);
    return;
  }
  const ticks = niceTicks(Math.min(...finite, ...guides.map((guide) => guide.value)), Math.max(...finite, ...guides.map((guide) => guide.value)));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const x = (index) => margin.left + (index / Math.max(dates.length - 1, 1)) * (width - margin.left - margin.right);
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, format);
  for (const guide of guides) {
    svgNode("line", { x1: margin.left, x2: width - margin.right, y1: y(guide.value), y2: y(guide.value), stroke: guide.color || "#9aa9a6", "stroke-dasharray": "4 3", "stroke-width": 1.2 }, svg);
    const text = svgNode("text", { x: width - margin.right - 2, y: y(guide.value) - 3, "text-anchor": "end", class: "chart-axis" }, svg);
    text.textContent = guide.label;
  }
  for (const index of new Set([0, Math.floor((dates.length - 1) / 2), dates.length - 1])) {
    const text = svgNode("text", { x: x(index), y: height - 6, class: "chart-axis", "text-anchor": index === 0 ? "start" : index === dates.length - 1 ? "end" : "middle" }, svg);
    text.textContent = dates[index];
  }
  let path = "";
  let drawing = false;
  values.forEach((value, index) => {
    if (value === null || value === undefined) { drawing = false; return; }
    path += `${drawing ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)}`;
    drawing = true;
  });
  svgNode("path", { d: path, fill: "none", stroke: color, "stroke-width": 1.8, "stroke-linejoin": "round" }, svg);
  const guide = svgNode("line", { y1: margin.top, y2: height - margin.bottom, stroke: "#9aa9a6", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
  const dot = svgNode("circle", { r: 4, fill: color, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg);
  const overlay = svgNode("rect", { x: margin.left, y: margin.top, width: width - margin.left - margin.right, height: height - margin.top - margin.bottom, fill: "transparent" }, svg);
  overlay.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * width;
    let index = Math.round(((position - margin.left) / (width - margin.left - margin.right)) * (dates.length - 1));
    index = Math.max(0, Math.min(dates.length - 1, index));
    if (values[index] === null || values[index] === undefined) { tip.hidden = true; return; }
    guide.setAttribute("x1", x(index)); guide.setAttribute("x2", x(index)); guide.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(index)); dot.setAttribute("cy", y(values[index])); dot.setAttribute("visibility", "visible");
    showTip(container, tip, event, [`Week of ${dates[index]}`, `${label}: ${format(values[index])}`, ...(extra ? [extra(index)] : [])]);
  });
  overlay.addEventListener("mouseleave", () => { tip.hidden = true; guide.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
  svg.setAttribute("aria-label", label);
}

// ---- Lead-lag: correlation between a search term's score and a stock's return k weeks later.
function drawLeadLag(container, { lags, correlations, band, ticker, term }) {
  const width = 480, height = 240, margin = { left: 52, right: 12, top: 16, bottom: 44 };
  const { svg, tip } = chartFrame(container, width, height);
  const finite = correlations.filter((value) => value !== null);
  const limit = Math.max(band * 1.6, ...finite.map(Math.abs), 0.2);
  const ticks = niceTicks(-limit, limit, 5);
  const low = ticks[0], high = ticks[ticks.length - 1];
  const y = (value) => margin.top + (1 - (value - low) / (high - low)) * (height - margin.top - margin.bottom);
  drawGrid(svg, ticks, y, margin.left, width - margin.right, (value) => (value > 0 ? "+" : "") + value.toFixed(2));
  svgNode("rect", { x: margin.left, y: y(band), width: width - margin.left - margin.right, height: y(-band) - y(band), fill: "#e9eeec", opacity: 0.85 }, svg);
  const bandLabel = svgNode("text", { x: width - margin.right - 4, y: y(band) - 3, "text-anchor": "end", class: "chart-axis" }, svg);
  bandLabel.textContent = `noise band ±${band.toFixed(2)}`;
  const slot = (width - margin.left - margin.right) / lags.length;
  lags.forEach((lag, index) => {
    const value = correlations[index];
    const centre = margin.left + index * slot + slot / 2;
    const text = svgNode("text", { x: centre, y: height - margin.bottom + 14, "text-anchor": "middle", class: "chart-axis" }, svg);
    text.textContent = lag === 0 ? "same" : `${lag > 0 ? "+" : "−"}${Math.abs(lag)}w`;
    if (value === null) return;
    const strong = Math.abs(value) > band;
    const bar = svgNode("rect", {
      x: centre - slot * 0.32, y: Math.min(y(value), y(0)), width: slot * 0.64, height: Math.max(Math.abs(y(value) - y(0)), 1), rx: 2,
      fill: lag > 0 ? chartColors.predicted : "#8a999c", opacity: strong ? 1 : 0.4,
    }, svg);
    bar.addEventListener("mousemove", (event) => showTip(container, tip, event, [
      lag === 0 ? "Same week" : lag > 0 ? `Search first, return ${lag} week${lag === 1 ? "" : "s"} later` : `Return first, search ${-lag} week${lag === -1 ? "" : "s"} later`,
      `Correlation ${value >= 0 ? "+" : ""}${value.toFixed(3)}`,
      strong ? "Outside the noise band" : "Inside the noise band: could be chance",
    ]));
    bar.addEventListener("mouseleave", () => { tip.hidden = true; });
  });
  const axis = svgNode("text", { x: (margin.left + width - margin.right) / 2, y: height - 6, "text-anchor": "middle", class: "chart-axis" }, svg);
  axis.textContent = `← ${ticker} moved first      “${term}” searches moved first →`;
  svg.setAttribute("aria-label", `Correlation between ${term} search interest and ${ticker} weekly return at different time offsets`);
}
