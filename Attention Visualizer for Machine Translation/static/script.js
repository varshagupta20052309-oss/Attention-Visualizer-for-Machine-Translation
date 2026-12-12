const sourceInput = document.getElementById("source-input");
const translateBtn = document.getElementById("translate-btn");
const translationOutput = document.getElementById("translation-output");
const statusBadge = document.getElementById("status-badge");
const errorBanner = document.getElementById("error-banner");
const heatmapCard = document.getElementById("heatmap-card");
const heatmapContainer = document.getElementById("heatmap-container");
const hoverReadout = document.getElementById("hover-readout");
const cellTooltip = document.getElementById("cell-tooltip");

function weightToColors(weight) {
  const w = Math.max(0, Math.min(1, weight));
  // Perceptual blue-indigo ramp matching the legend
  let r, g, b;
  if (w < 0.35) {
    const t = w / 0.35;
    r = Math.round(248 + (147 - 248) * t);
    g = Math.round(250 + (197 - 250) * t);
    b = Math.round(252 + (253 - 252) * t);
  } else if (w < 0.7) {
    const t = (w - 0.35) / 0.35;
    r = Math.round(147 + (37 - 147) * t);
    g = Math.round(197 + (99 - 197) * t);
    b = Math.round(253 + (235 - 253) * t);
  } else {
    const t = (w - 0.7) / 0.3;
    r = Math.round(37 + (30 - 37) * t);
    g = Math.round(99 + (27 - 99) * t);
    b = Math.round(235 + (75 - 235) * t);
  }
  const textColor = w >= 0.45 ? "#ffffff" : "#0f172a";
  return { bg: `rgb(${r}, ${g}, ${b})`, fg: textColor };
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.hidden = true;
}

function renderHeatmap(sourceTokens, targetTokens, attention) {
  heatmapContainer.innerHTML = "";
  if (!sourceTokens.length || !targetTokens.length || !attention.length) {
    heatmapCard.hidden = true;
    return;
  }

  const table = document.createElement("table");
  table.className = "heatmap-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");

  const corner = document.createElement("th");
  corner.className = "axis-corner";
  corner.textContent = "Target \\ Source";
  headRow.appendChild(corner);

  const colHeaders = sourceTokens.map((tok) => {
    const th = document.createElement("th");
    th.className = "x-axis-label";
    th.textContent = tok;
    headRow.appendChild(th);
    return th;
  });

  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  const rowHeaders = [];

  targetTokens.forEach((tgtTok, rowIdx) => {
    const tr = document.createElement("tr");
    const rowTh = document.createElement("th");
    rowTh.className = "y-axis-label";
    rowTh.textContent = tgtTok;
    tr.appendChild(rowTh);
    rowHeaders.push(rowTh);

    const weights = attention[rowIdx] || [];
    sourceTokens.forEach((srcTok, colIdx) => {
      const weight = Number(weights[colIdx] ?? 0);
      const td = document.createElement("td");
      td.className = "heatmap-cell";
      const colors = weightToColors(weight);
      td.style.backgroundColor = colors.bg;
      td.style.color = colors.fg;
      td.textContent = weight.toFixed(2);

      td.addEventListener("mouseenter", (event) => {
        td.classList.add("is-hovered");
        rowTh.classList.add("is-active");
        colHeaders[colIdx].classList.add("is-active");

        const pct = (weight * 100).toFixed(1);
        hoverReadout.innerHTML =
          `Source: <strong>${escapeHtml(srcTok)}</strong> &rarr; ` +
          `Target: <strong>${escapeHtml(tgtTok)}</strong> &nbsp;|&nbsp; ` +
          `Attention weight: <strong>${weight.toFixed(4)}</strong> (${pct}%)`;

        cellTooltip.innerHTML =
          `${escapeHtml(srcTok)} &rarr; ${escapeHtml(tgtTok)}: <strong>${weight.toFixed(4)}</strong> (${pct}%)`;
        cellTooltip.hidden = false;
        positionTooltip(event);
      });

      td.addEventListener("mousemove", positionTooltip);

      td.addEventListener("mouseleave", () => {
        td.classList.remove("is-hovered");
        rowTh.classList.remove("is-active");
        colHeaders[colIdx].classList.remove("is-active");
        cellTooltip.hidden = true;
      });

      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });

  table.appendChild(tbody);
  heatmapContainer.appendChild(table);
  heatmapCard.hidden = false;
  hoverReadout.innerHTML =
    "Hover over a heatmap cell to inspect <strong>source &rarr; target</strong> attention weight.";
}

function positionTooltip(event) {
  const offset = 14;
  cellTooltip.style.left = `${event.clientX + offset}px`;
  cellTooltip.style.top = `${event.clientY + offset}px`;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function runTranslation() {
  clearError();
  const text = sourceInput.value.trim();
  if (!text) {
    showError("Please enter an English sentence to translate.");
    return;
  }

  translateBtn.disabled = true;
  statusBadge.hidden = false;

  try {
    const response = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Translation failed.");
    }

    translationOutput.textContent = data.translation || "(empty translation)";
    renderHeatmap(data.source_tokens || [], data.target_tokens || [], data.attention || []);
  } catch (err) {
    showError(err.message || "Unable to reach the translation API.");
  } finally {
    translateBtn.disabled = false;
    statusBadge.hidden = true;
  }
}

translateBtn.addEventListener("click", runTranslation);

sourceInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    runTranslation();
  }
});

document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    sourceInput.value = chip.dataset.text || "";
    runTranslation();
  });
});
