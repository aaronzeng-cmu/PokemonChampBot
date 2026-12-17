// Small DOM helpers: escaping, lookups, toast, accessible modal with focus trap, confirm dialog.
import { t } from "./i18n.js";

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const $ = (id) => document.getElementById(id);
export const $q = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

let toastTimer = null;
export function toast(text, ms = 2600) {
  const el = $("toast");
  el.textContent = text;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
}

const FOCUSABLE = "button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea, [tabindex]:not([tabindex='-1'])";
let opener = null;
let onClose = null;

export const modalOpen = () => !$("modal").classList.contains("hidden");

export function showModal(html, { onClosed } = {}) {
  opener = document.activeElement;
  onClose = onClosed || null;
  $("modal-body").innerHTML = html;
  $("modal").classList.remove("hidden");
  const first = $q(".modal-card [data-autofocus]") || $("modal-close");
  first.focus();
}
export function hideModal() {
  if (!modalOpen()) return;
  $("modal").classList.add("hidden");
  $("modal-body").innerHTML = "";
  const cb = onClose; onClose = null;
  if (opener && opener.isConnected) opener.focus();
  opener = null;
  if (cb) cb();
}

/** Localized replacement for window.confirm. Resolves true/false. */
export function confirmDialog(message, { okLabel, cancelLabel, danger = true } = {}) {
  return new Promise((resolve) => {
    let answered = false;
    const done = (v) => { if (answered) return; answered = true; resolve(v); };
    showModal(`<h2 id="modal-title" style="font-size:18px">${esc(message)}</h2>
      <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:18px;flex-wrap:wrap">
        <button class="btn" type="button" data-confirm="no" data-autofocus>${esc(cancelLabel || t("cancel"))}</button>
        <button class="btn ${danger ? "danger-fill" : "primary"}" type="button" data-confirm="yes">${esc(okLabel || t("forfeit"))}</button>
      </div>`, { onClosed: () => done(false) });
    // Listen on this dialog's own buttons (new elements every time), never on the shared modal body:
    // a body listener would survive and close the next dialog as "cancel".
    $$("[data-confirm]", $("modal-body")).forEach((b) => b.addEventListener("click", () => {
      done(b.dataset.confirm === "yes");
      hideModal();
    }, { once: true }));
  });
}

// Focus trap + Esc + backdrop click.
document.addEventListener("keydown", (e) => {
  if (!modalOpen()) return;
  if (e.key === "Escape") { e.preventDefault(); hideModal(); return; }
  if (e.key !== "Tab") return;
  const items = $$(FOCUSABLE, $q(".modal-card")).filter((x) => x.offsetParent !== null);
  if (!items.length) return;
  const first = items[0], last = items[items.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});
document.addEventListener("click", (e) => { if (e.target.id === "modal") hideModal(); });

/** True when keyboard shortcuts must not fire (modal open, typing in a field). */
export function shortcutsBlocked(e) {
  if (modalOpen()) return true;
  const tag = (e.target && e.target.tagName) || "";
  return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable);
}
