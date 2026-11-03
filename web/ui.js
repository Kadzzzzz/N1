// Small UI helpers shared by the page: tooltips, error toast, file download / upload.

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Tooltips: any element with a data-tip attribute shows it after 300 ms of hover
// ---------------------------------------------------------------------------

export function initTooltips() {
  const tip = $("tooltip");
  let timer = null;
  let target = null;
  let mouse = { x: 0, y: 0 };

  const place = () => {
    const x = Math.min(mouse.x + 12, window.innerWidth - tip.offsetWidth - 8);
    const y = Math.min(mouse.y + 16, window.innerHeight - tip.offsetHeight - 8);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  };
  const hide = () => {
    clearTimeout(timer);
    tip.hidden = true;
    target = null;
  };

  document.addEventListener("pointerover", (event) => {
    const element = event.target.closest?.("[data-tip]");
    if (element === target) return;
    hide();
    if (!element || !element.dataset.tip) return;
    target = element;
    timer = setTimeout(() => {
      tip.textContent = element.dataset.tip;
      tip.hidden = false;
      place();
    }, 300);
  });
  document.addEventListener("pointermove", (event) => {
    mouse = { x: event.clientX, y: event.clientY };
    if (!tip.hidden) place();
  });
  document.addEventListener("pointerdown", hide);
  document.addEventListener("keydown", hide);
}

// ---------------------------------------------------------------------------
// Error toast: one-line message, Python traceback behind "Details"
// ---------------------------------------------------------------------------

export function initToast() {
  $("toast-close").addEventListener("click", hideToast);
  $("toast-details-button").addEventListener("click", () => {
    $("toast-details").hidden = !$("toast-details").hidden;
  });
}

export function showError(message, details = "") {
  $("toast-text").textContent = message;
  $("toast-details").textContent = details;
  $("toast-details").hidden = true;
  $("toast-details-button").hidden = !details;
  $("toast").hidden = false;
}

export function hideToast() {
  $("toast").hidden = true;
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

// Lets the user save `text` as a file named `filename`
export function downloadText(filename, text, type = "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// "Set A (UR16e, Hubert 2025a)" -> "set-a-ur16e-hubert-2025a"
export function slug(text) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "arm";
}
