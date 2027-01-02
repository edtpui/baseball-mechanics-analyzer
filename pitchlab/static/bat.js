// The bat on a swing result: numbers, the barrel's path in 3D from three sides, charts, and marking the bat by hand
// where it was not followed. The data comes from pitchlab/swing/bat_track.py.
import { bulletStrip, lineChart } from "./charts.js";

const NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs, parent, text) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  if (parent) parent.append(n);
  return n;
};

/** One flat view of the path. `pick` maps a 3D point to [right, up] in metres. */
function pathView(el, path, title, note, pick, ends) {
  const box = el("figure", { class: "bat-view" });
  const W = 320, H = 260, pad = 26;
  const all = [...path.tip, ...path.knob].map(pick);
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
  const X = p => W / 2 + (p[0] - (x0 + x1) / 2) * s, Y = p => H / 2 - (p[1] - (y0 + y1) / 2) * s;
  const at = p => { const q = pick(p); return `${X(q).toFixed(1)},${Y(q).toFixed(1)}`; };
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}: path of the barrel` });
  svg("text", { x: 4, y: H - 6, class: "bat-end" }, root, ends[0]);
  svg("text", { x: W - 4, y: H - 6, class: "bat-end", "text-anchor": "end" }, root, ends[1]);
  const n = path.t_ms.length;
  const first = Math.max(0, path.t_ms.findIndex(t => t >= path.start_ms));
  const hit = path.t_ms.findIndex(t => t >= 0);
  for (let i = hit; i >= first; i -= 3) {              // the bat every 12 ms
    const a = pick(path.knob[i]), b = pick(path.tip[i]);
    svg("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), class: "bat-ghost" }, root);
  }
  const line = (i, j, cls) => svg("polyline", { points: path.tip.slice(i, j + 1).map(at).join(" "), class: cls }, root);
  line(0, first, "bat-trace faint");
  line(first, hit, "bat-trace");
  line(hit, n - 1, "bat-trace faint");
  const a = pick(path.knob[hit]), b = pick(path.tip[hit]), c = pick(path.sweet[hit]);
  svg("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), class: "bat-hit" }, root);
  svg("circle", { cx: X(c), cy: Y(c), r: 4, class: "bat-sweet" }, root);
  const now = svg("line", { class: "bat-now", visibility: "hidden" }, root);
  box.append(root, el("figcaption", {}, el("strong", { text: title }), el("span", { class: "muted", text: note })));
  return { node: box, setPlayhead(ms) {
    const i = ms === null ? -1 : path.t_ms.findIndex(t => t >= ms - 2);
    const ok = i >= 0 && ms >= path.t_ms[0] - 2;
    now.setAttribute("visibility", ok ? "visible" : "hidden");
    if (!ok) return;
    const p = pick(path.knob[i]), q = pick(path.tip[i]);
    now.setAttribute("x1", X(p)); now.setAttribute("y1", Y(p)); now.setAttribute("x2", X(q)); now.setAttribute("y2", Y(q));
  } };
}

/** Where the picture sits inside the player, which adds bars when the shapes differ: {x, y, w, h} in its pixels. */
export function pictureBox(boxW, boxH, picW, picH) {
  const s = Math.min(boxW / picW, boxH / picH);
  const w = picW * s, h = picH * s;
  return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h };
}

const tagged = node => { node.dataset.tour = "bat"; return node; };      // a stop of the tour (tour.js)
const unsent = new Map();       // swing id -> marks not measured yet, so that a recompute of the events does not lose them

/** Click the knob, then the end of the barrel, in a few frames. Marks are fractions of the picture. The buttons sit under the
 *  player (`bar`), the explanation in the bat section (`node`). */
function markTool(h, o) {
  const { el, api } = h;
  const [W, H] = o.r.video.analysis_size;
  const sent = (o.r.bat.marks || []).map(m => [m.sample, { sample: m.sample, knob: [m.knob[0] / W, m.knob[1] / H], tip: [m.tip[0] / W, m.tip[1] / H] }]);
  const marks = unsent.get(o.id) || new Map(sent);
  const had = sent.length > 0;
  const status = el("span", { class: "small", role: "status" });
  const list = el("span", { class: "small muted" });
  const go = el("button", { type: "button", text: "Measure with these marks" });
  const pick = el("button", { type: "button", class: "secondary", text: "Mark the bat in this frame" });
  const cancel = el("button", { type: "button", class: "ghost", text: "Cancel (Esc)", hidden: true });
  const clear = el("button", { type: "button", class: "ghost", text: "Remove all marks" });
  const bar = el("div", { class: "mark-bar", hidden: true }, el("div", { class: "row" }, pick, cancel, clear, go), el("div", { class: "row" }, status, list));
  let at = null, knob = null, busy = false, aim = [0.5, 0.5];
  const layer = el("canvas", { class: "mark-layer", hidden: true, role: "application", "aria-label": "Mark the bat: move the cross with the arrow keys, Enter places a point, Escape cancels" });
  o.frame.append(layer);

  const draw = () => {
    layer.width = layer.clientWidth; layer.height = layer.clientHeight;
    const g = layer.getContext("2d"), b = pictureBox(layer.width, layer.height, W, H), to = p => [b.x + p[0] * b.w, b.y + p[1] * b.h];
    const m = at === null ? marks.get(o.current()) : null;
    const pts = (m ? [m.knob, m.tip] : knob ? [knob] : []).map(to);
    g.clearRect(0, 0, layer.width, layer.height);
    g.strokeStyle = g.fillStyle = "#ffffff"; g.lineWidth = 2;
    if (pts.length === 2) { g.beginPath(); g.moveTo(...pts[0]); g.lineTo(...pts[1]); g.stroke(); }
    for (const p of pts) { g.beginPath(); g.arc(p[0], p[1], 5, 0, 7); g.fill(); }
    if (at !== null && document.activeElement === layer) {
      const [x, y] = to(aim);
      g.beginPath(); g.moveTo(x - 9, y); g.lineTo(x + 9, y); g.moveTo(x, y - 9); g.lineTo(x, y + 9); g.stroke();
    }
  };
  const refresh = () => {
    const ks = [...marks.keys()].sort((a, b) => a - b), on = at !== null;
    layer.style.pointerEvents = on ? "auto" : "none";      // the player's own controls stay usable
    layer.tabIndex = on ? 0 : -1;
    list.textContent = ks.length ? `Marked: ${ks.map(k => `frame ${k + 1}`).join(", ")}` : "No frames marked yet.";
    go.disabled = busy || on || (!ks.length && !had);
    pick.disabled = busy || on;
    clear.disabled = busy;
    clear.hidden = on || !ks.length;
    cancel.hidden = !on;
    draw();
  };
  const stop = text => { at = knob = null; status.textContent = text; refresh(); };
  const place = p => {
    if (p.some(v => v < 0 || v > 1)) { status.textContent = "That is outside the picture. Click on the bat."; return; }
    if (!knob) { knob = p; status.textContent = "Now click the end of the barrel. If it is a blur, click the middle of the blur."; draw(); return; }
    marks.set(at, { sample: at, knob, tip: p });
    unsent.set(o.id, marks);
    stop("Marked. Step to another frame and mark it there too.");
  };
  pick.addEventListener("click", () => {
    const k = o.current(), [a, b] = o.r.bat.markable;
    if (k < a || k > b) { status.textContent = `Go to a frame between ${a + 1} and ${b + 1} first.`; return; }
    o.seek(k);                                             // pauses
    at = k; knob = null;
    layer.hidden = false;
    status.textContent = "Click the knob (the bottom of the handle).";
    refresh();
    layer.focus({ preventScroll: true });
  });
  layer.addEventListener("click", e => {
    if (at === null) return;
    const r = layer.getBoundingClientRect(), b = pictureBox(r.width, r.height, W, H);
    place([(e.clientX - r.left - b.x) / b.w, (e.clientY - r.top - b.y) / b.h]);
  });
  layer.addEventListener("keydown", e => {
    const step = e.shiftKey ? 0.002 : 0.01, move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (move) aim = aim.map((v, i) => Math.min(1, Math.max(0, v + move[i])));
    else if (e.key === "Enter") place([...aim]);
    else if (e.key === "Escape") stop("Cancelled.");
    else return;
    e.preventDefault();
    draw();
  });
  cancel.addEventListener("click", () => stop("Cancelled."));
  clear.addEventListener("click", () => { marks.clear(); unsent.set(o.id, marks); stop(""); });
  go.addEventListener("click", async () => {
    busy = true;
    refresh();
    status.textContent = "Measuring and redrawing the video… about half a minute.";
    try {
      const out = await api(`/api/swings/${o.id}/bat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ marks: [...marks.values()] }) });
      unsent.delete(o.id);
      if (bar.isConnected) o.onResult(out);
    } catch (e) { busy = false; status.textContent = e.message; refresh(); }
  });
  const box = el("details", { class: "bat-mark", open: !o.r.bat.available || unsent.has(o.id) },
    el("summary", { text: o.r.bat.available ? "The drawn bat is off? Mark it yourself" : "Mark the bat yourself" }),
    el("p", { class: "small", text: "The buttons are now under the video. Step to a frame where you can see the bat, press “Mark the bat in this frame”, then click its two ends. Six or more frames spread over the swing are best, including two or three right before contact." }),
    el("p", {}, el("button", { type: "button", class: "secondary", text: "Go to the video", onclick: () => o.frame.scrollIntoView({ block: "center" }) })));
  const show = () => { layer.hidden = bar.hidden = !box.open; if (!box.open) at = knob = null; refresh(); };
  box.addEventListener("toggle", show);
  const sized = new ResizeObserver(() => { if (!layer.hidden) draw(); });
  sized.observe(layer);
  show();
  return { node: box, bar, destroy: () => sized.disconnect(), setPlayhead() {
    if (at !== null && o.current() !== at) stop("The frame changed. Press the button again to mark this one.");
    else if (!layer.hidden) draw();
  } };
}

/** h: app helpers; o: {id, r, seek, current, frame (element around the video), onResult(response)}.
 *  Returns {section, tile, charts, bar} or null for results from before the bat was tracked. */
export function batBlock(h, o) {
  const { el, section, badge, stackTable, fmtNum, fmtVal, fmtRange, ordinal } = h;
  const bat = o.r.bat;
  if (!bat) return null;
  const mark = bat.markable ? markTool(h, o) : null;
  if (!bat.available) {
    return { section: section("Bat path", "not measured in this clip", el("p", { text: bat.reason }),
      el("p", { class: "small muted", text: "It works best with a bat that stands out from the background, a still camera, 240 fps and the whole swing in the picture." }), mark ? mark.node : null),
      tile: null, charts: mark ? [mark] : [], bar: mark?.bar };
  }
  const by = Object.fromEntries(bat.metrics.map(m => [m.key, m]));
  const speed = by.bat_speed;
  const tile = el("div", { class: "tile" }, el("div", { class: "label", text: "Bat speed, measured" }),
    el("div", { class: "value", text: `${fmtNum(speed.value, 1)} mph` }),
    el("div", { class: "sub", text: `±${fmtNum(speed.sd, 1)} mph at the sweet spot, at contact${bat.bat_length_assumed ? " · assumes a 33 in bat" : ""}` }));

  const table = stackTable(el("table", { class: "metrics-table" },
    el("thead", {}, el("tr", {}, [["Bat"], ["You", "num"], ["Typical (25th-75th)", "num"], ["Distribution"], ["Percentile", "num"], ["Confidence"]].map(([t, c]) => el("th", { class: c || null, text: t })))),
    el("tbody", {}, bat.metrics.map(m => el("tr", {},
      el("td", {}, el("span", { text: m.label }), el("span", { class: "desc", text: m.description })),
      el("td", { class: "num" }, el("strong", { text: fmtVal(m.value, m.unit, m.decimals) }), el("span", { class: "desc", text: `±${fmtNum(m.sd, m.decimals)}` })),
      el("td", { class: "num", text: fmtRange(m.typical["25"], m.typical["75"], m.unit, m.decimals) }),
      el("td", {}, bulletStrip(m.typical, m.value, `Median ${fmtVal(m.typical["50"], m.unit, m.decimals)}`)),
      el("td", { class: "num", text: ordinal(m.percentile) }),
      el("td", {}, badge(m.rating)))))), 0, [3]);

  const left = o.r.athlete.bats === "L" ? -1 : 1;      // stored as a right-hander; turn a left-hander's views back
  const views = [
    pathView(el, bat.path, "From the side", "facing the hitter", p => [left * p[0], p[2]], left > 0 ? ["catcher", "pitcher"] : ["pitcher", "catcher"]),
    pathView(el, bat.path, "From above", "pitcher at the top", p => [-left * p[1], p[0]], left > 0 ? ["hitter's box", "plate side"] : ["plate side", "hitter's box"]),
    pathView(el, bat.path, "From behind", "the catcher's view", p => [-left * p[1], p[2]], left > 0 ? ["hitter's box", "plate side"] : ["plate side", "hitter's box"])];
  const s = bat.series, events = [{ label: "CONTACT", x: 0 }], onPick = i => o.seek(s.sample[i]);
  const speeds = lineChart({ title: "Bat speed", x: s.t_ms, xUnit: "ms", xLabel: "ms from contact", yUnit: "mph", height: 240, decimals: 1, events, onPick, peakLabels: true,
    series: [{ name: "Sweet spot", values: s.bat_speed, color: "var(--s1)", measured: s.seen }, { name: "Hands", values: s.hand_speed, color: "var(--s2)", measured: s.seen }] });
  const angles = lineChart({ title: "Angles", x: s.t_ms, xUnit: "ms", xLabel: "ms from contact", yUnit: "deg", height: 240, decimals: 0, events, onPick,
    series: [{ name: "Path of the sweet spot (up +)", values: s.attack_angle, color: "var(--s1)", measured: s.seen }, { name: "Barrel below the hands", values: s.bat_angle, color: "var(--s2)", measured: s.seen }] });
  const assumed = bat.bat_length_assumed;
  // the page counts from the contact frame, the bat from the contact it found between frames
  const shift = (o.r.events.contact.t_s - bat.contact_s) * 1000;
  const shifted = c => ({ setPlayhead: ms => c.setPlayhead(ms === null ? null : ms + shift), destroy: () => c.destroy?.() });
  return {
    tile, bar: mark?.bar, charts: [...[...views, speeds, angles].map(shifted), ...(mark ? [mark] : [])],
    section: tagged(section("Bat path", `followed in ${Math.round(bat.seen_share * 100)}% of the frames around contact`,
      el("div", { class: "bat-views" }, views.map(v => v.node)),
      el("p", { class: "small muted", text: "The line is the end of the barrel from the start of the swing to contact, with the bat every 12 ms; the thick bat is contact and the dot its sweet spot. The moving bat follows the video." }),
      el("div", { class: "table-wrap" }, table),
      el("p", { class: "small muted", text: `± is one standard deviation. Values are at the moment of contact, which is how bat sensors report speed. Compared with Driveline's bat-marker data. ${assumed ? "A 33-inch bat was assumed, which the ± does not include: one inch more or less changes bat speed by about 3 mph and swing length by 3%. Enter the length under “Re-run this clip”." : `Scaled with your ${fmtNum(bat.bat_length_in, 1)}-inch bat.`}` }),
      el("div", { class: "multiples" }, el("div", {}, el("h3", { text: "Speed through the swing" }), speeds.node), el("div", {}, el("h3", { text: "Path and bat angle" }), angles.node)),
      mark ? mark.node : null)),
  };
}
