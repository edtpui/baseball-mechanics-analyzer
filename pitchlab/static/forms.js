// What the pitching and swing upload forms share: numbers checked in the units they are typed in, before a clip
// of several hundred MB is uploaded, and the panel that analyses a stored clip again.

const isBlank = v => v === null || v === undefined || String(v).trim() === "";

/** Feet and inches -> cm, or null when both are empty. Throws an Error worded for the form. */
export function heightFromFeet(feet, inches) {
  if (isBlank(feet) && isBlank(inches)) return null;
  const ft = isBlank(feet) ? 0 : Number(feet), inch = isBlank(inches) ? 0 : Number(inches);
  if (!Number.isInteger(ft) || ft < 0) throw new Error("Height: enter whole feet in the first box and inches in the second (5 ft 11 in, not 5.11).");
  if (!isFinite(inch) || inch < 0 || (ft > 0 && inch >= 12)) throw new Error("Height: inches go from 0 to 11.9.");
  const total = ft * 12 + inch;               // the inches box alone also takes a height like 71
  if (total < 48 || total > 90) throw new Error("Height must be between 4 ft 0 in and 7 ft 6 in.");
  return total * 2.54;
}

/** A number in the given range, or null when empty. */
export function inRange(value, lo, hi, name, unit) {
  if (isBlank(value)) return null;
  const v = Number(value);
  if (!isFinite(v) || v < lo || v > hi) throw new Error(`${name} must be between ${lo} and ${hi}${unit ? ` ${unit}` : ""}.`);
  return v;
}

export function checkTrim(start, end) {
  const a = inRange(start, 0, 36000, "Trim start", "seconds"), b = inRange(end, 0, 36000, "Trim end", "seconds");
  if (a !== null && b !== null && b <= a) throw new Error("Trim: the end must be after the start.");
}

// A number box holding text reads as empty, so without this the typed value would be dropped silently.
export function checkTyped(form) {
  for (const i of form.querySelectorAll("input[type=number]")) {
    if (!i.hidden && i.validity?.badInput) { i.focus(); throw new Error(`${i.getAttribute("aria-label") || "One of the fields"}: that is not a number.`); }
  }
}

export const CAPTURE_HELP = "Leave empty unless the clip is a slow-motion export that plays slowed down; then enter the rate it was filmed at (e.g. 240). " +
  "If it starts at normal speed and then slows down (a slow-motion ramp, as phones export it), first trim it below to the slowed part only: one frame rate cannot be right for both.";

/** Height (ft + in, or cm) and weight (lb or kg) rows. read() -> {height_cm, weight_kg}, null where empty. */
export function bodyFields(el) {
  const num = (label, attrs) => el("input", { type: "number", step: "any", "aria-label": label, ...attrs });
  const feet = num("Height, feet", { min: 4, max: 7, step: 1 }), inches = num("Height, inches", { min: 0, max: 11.9 });
  const cm = num("Height, centimetres", { min: 120, max: 230, hidden: true });
  const ftText = el("span", { class: "muted small", text: "ft" }), inText = el("span", { class: "muted small", text: "in" });
  const heightUnit = el("select", { "aria-label": "Height unit" }, el("option", { value: "ft", text: "ft + in" }), el("option", { value: "cm", text: "cm" }));
  heightUnit.addEventListener("change", () => {
    const metric = heightUnit.value === "cm";
    for (const e of [feet, inches, ftText, inText]) e.hidden = metric;
    cm.hidden = !metric;
  });
  const weight = num("Weight", {});
  const weightUnit = el("select", { "aria-label": "Weight unit" }, el("option", { value: "lb", text: "lb" }), el("option", { value: "kg", text: "kg" }));
  return {
    height: el("div", { class: "row" }, feet, ftText, inches, inText, cm, heightUnit),
    weight: el("div", { class: "row" }, weight, weightUnit),
    read() {
      const kg = weightUnit.value === "kg";
      const w = kg ? inRange(weight.value, 30, 200, "Weight", "kg") : inRange(weight.value, 67, 440, "Weight", "lb");
      return {
        height_cm: heightUnit.value === "cm" ? inRange(cm.value, 120, 230, "Height", "cm") : heightFromFeet(feet.value, inches.value),
        weight_kg: w === null || kg ? w : w * 0.45359237,
      };
    },
  };
}

/**
 * "Analyse this clip again" with changed settings. o: { meta, url, side: {name, label, options}, discards: bool
 * (there are corrected events or a Claude report to lose), open, onStarted }.
 */
export function rerunPanel(h, o) {
  const { el, api, radioGroup } = h;
  const was = o.meta.options || {};
  const num = (name, label, attrs = {}) => el("input", { type: "number", step: "any", name, "aria-label": label, value: was[name] == null ? "" : String(was[name]), ...attrs });
  const pick = (name, label, options) => el("select", { name, "aria-label": label }, options.map(([v, t]) => el("option", { value: v, text: t, selected: v === was[name] })));
  const status = el("span", { class: "small muted", role: "status" });
  const go = el("button", { type: "submit", text: "Re-run with these settings" });
  const form = el("form", { class: "fields", novalidate: true, style: "margin-top:10px" },
    el("label", { class: "f", text: o.side.label }), radioGroup(o.side.name, o.side.options, was[o.side.name] || "auto"),
    el("label", { class: "f", text: "Camera position" }), pick("alignment", "Camera position", [["square", "Square"], ["angled", "Angled / not sure"]]),
    el("label", { class: "f", text: "Capture frame rate" }), el("div", { class: "row" }, num("capture_fps", "Capture frame rate", { placeholder: "from file" }), el("span", { class: "muted small", text: "fps" })),
    el("div", { class: "help", text: CAPTURE_HELP }),
    el("label", { class: "f", text: "Trim (seconds)" }), el("div", { class: "row" }, num("trim_start_s", "Trim start", { placeholder: "start" }), "to", num("trim_end_s", "Trim end", { placeholder: "end" })),
    el("label", { class: "f", text: "Pose model" }), pick("model", "Pose model", [["full", "Full"], ["heavy", "Heavy - most accurate"], ["lite", "Lite - fastest"]]),
    (o.extra || []).flatMap(([name, label, unit, , , hint]) => [el("label", { class: "f", text: label }), el("div", { class: "row" }, num(name, label, { placeholder: hint }), el("span", { class: "muted small", text: unit }))]),
    el("div", {}), el("div", { class: "row" }, go, status),
    el("div", { class: "help", text: "Starts over from the stored video. Event corrections and the Claude report of the current result are discarded." }));
  form.addEventListener("submit", async e => {
    e.preventDefault();
    const fd = new FormData(form), body = {};
    try {
      checkTyped(form);
      inRange(fd.get("capture_fps"), 15, 2000, "Capture frame rate", "fps");
      checkTrim(fd.get("trim_start_s"), fd.get("trim_end_s"));
      for (const [name, label, unit, lo, hi] of o.extra || []) inRange(fd.get(name), lo, hi, label, unit);
    } catch (err) { status.textContent = err.message; return; }
    for (const k of [o.side.name, "alignment", "model"]) body[k] = fd.get(k);
    for (const k of ["capture_fps", "trim_start_s", "trim_end_s", ...(o.extra || []).map(x => x[0])]) body[k] = isBlank(fd.get(k)) ? null : Number(fd.get(k));
    await startRerun(api, o, body, go, status);
  });
  return el("details", { open: !!o.open }, el("summary", { text: "Re-run this clip with other settings" }), form);
}

async function startRerun(api, o, body, button, status) {
  if (o.discards && !confirm("Re-run this analysis? Your corrections and the Claude report will be discarded.")) return;
  button.disabled = true;
  status.textContent = "Starting…";
  try {
    await api(`${o.url}/${o.meta.id}/rerun`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    o.onStarted();
  } catch (e) {
    status.textContent = e.message;
    button.disabled = false;
  }
}

/** Shown above results that an older version of the app computed. */
export function outdatedNotice(h, o) {
  const status = h.el("span", { class: "small muted", role: "status" });
  const go = h.el("button", { text: "Re-run", onclick: () => startRerun(h.api, o, {}, go, status) });
  return h.el("div", { class: "notice", role: "note" },
    h.el("p", {}, h.el("strong", { text: "Computed with an older version. " }),
      "Tracking and measurements have improved since. Re-run it from the stored video to get the current numbers. Event corrections and the Claude report of this result are discarded."),
    h.el("div", { class: "row" }, go, status));
}

/** "throwing arm 12, legs 3" from quality.tracking.reconstructed_frames; null for results without it. */
export function reconstructedText(tracking) {
  if (!tracking) return null;
  if (!tracking.prior_used) return "None: the motion model was not used on this clip. Gaps were bridged from the frames around them.";
  const rows = Object.entries(tracking.reconstructed_frames || {}).filter(([, n]) => n > 0);
  return rows.length ? rows.map(([limb, n]) => `${limb} ${n} frame${n === 1 ? "" : "s"}`).join(", ") : "None: every limb was tracked";
}

/** The line under the player that explains the overlay; null for overlays drawn before limbs could be dashed. */
export function overlayLegend(el, tracking, bat = false) {
  if (!tracking) return null;
  return el("p", { class: "small muted overlay-legend" },
    el("span", { class: "limb-key" }), "tracked in the video", el("span", { class: "limb-key dashed" }),
    "blurred or hidden, so reconstructed: from how athletes in the Driveline data move, or from the frames around it",
    bat ? [el("span", { class: "limb-key bat" }), "the bat, with its sweet spot (dot) and the path of its end"] : null);
}
