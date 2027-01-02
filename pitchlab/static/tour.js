// The first-visit tour. Two short ones: "intro" on the first page anyone opens, "results" on the first finished result.
// Each shows once per browser and can be replayed with the header's Tour button.

const KEY = { intro: "bma-tour-intro", results: "bma-tour-results" };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return "blocked"; } },     // no storage: never nag on every visit
  set(k) { try { localStorage.setItem(k, "seen"); } catch { /* private window */ } },
};

const newPage = hash => /^#\/(swings\/|flights\/)?new$/.test(hash);

// `at`: what to point at (none: a card in the middle). `go`: the page it is on, opened only if we are not on one like it.
export const INTRO = [
  { title: "Welcome", text: "This app measures a pitch or a swing from a phone video and compares it with lab data from Driveline athletes. The tour takes about a minute." },
  { at: ".topbar nav", title: "Three tools", text: "Pitching mechanics follows the body, Swing mechanics the body and the bat. Pitch tracking follows the ball: speed, break and spin. Each needs its own kind of clip." },
  { go: "#/new", at: ".tips", title: "Film it right", text: "This matters most. Use slow motion (240 fps if your phone has it) and a tripod, film from the side and keep the whole body in the picture. Every upload page has its own checklist.",
    flight: "This matters most. For pitch tracking use 240 fps and a tripod just behind the pitcher, aimed at the catcher, with home plate in the picture. The checklist here has the details." },
  { go: "#/new", at: ".dropzone", title: "Add your clip", text: "One pitch or one swing per clip. Trim off everything else if you can.",
    flight: "One pitch per clip, filmed until the ball is in the glove." },
  { go: "#/new", at: "[data-tour=capture]", title: "Slow-motion clips", text: "Leave this empty for most clips. Fill it in only if the video plays in slow motion, with the rate it was filmed at. If it is wrong, every speed is wrong." },
  { go: "#/new", at: "[data-tour=body]", title: "Height and weight", text: "Optional. With them the app can also estimate velocity or bat speed." },
  { title: "Ready when you are", text: "Upload a clip and the app takes it from there, usually in under a minute. The first time you open a result, a second short tour explains how to read it." },
];

export const RESULTS = [
  { title: "Your first result", text: "Here is how to read this page, from top to bottom." },
  { at: "[data-tour=player]", title: "Check the video first", text: "The lines should sit on the body. Dashed lines were too blurred to see, so they were filled in from how athletes usually move.", flight: "Step through the clip and check that the drawn path follows the ball." },
  { at: "[data-tour=events]", title: "Are the moments right?", text: "The app finds the key moments by itself. If one is on the wrong frame, step to the right one, choose Set to current frame, then recompute. Many numbers depend on these.", flight: "If the release is on the wrong frame, step to the right one and choose Set release here. The speed depends on it." },
  { at: "[data-tour=warnings]", title: "Read the warnings", text: "They say what the app could not see and which numbers to be careful with." },
  { at: "[data-tour=bat]", title: "The bat", text: "Its path from three sides, and its numbers at contact: bat speed, attack angle and more. If the drawn bat is off, you can mark it yourself at the end of this part." },
  { at: "[data-tour=metrics]", title: "You against the lab group", text: "Percentile shows where you fall; it is not a grade. Confidence shows how far to trust a number: give Low ones little weight." },
  { at: "[data-tour=drills]", title: "What to work on", text: "Drills from Driveline and Tread Athletics for each number that is off. Start with the first ones: those marked Low confidence may not be real. Then film again from the same spot." },
];

let open = null;

function placeCard(card, box) {
  const m = 12, w = card.offsetWidth, h = card.offsetHeight, vw = document.documentElement.clientWidth, vh = window.innerHeight;
  if (!box) { card.style.left = `${(vw - w) / 2}px`; card.style.top = `${Math.max(m, (vh - h) / 2)}px`; return; }
  const left = Math.min(Math.max(m, box.left), Math.max(m, vw - w - m));
  let top = box.bottom + m;
  if (top + h > vh - m) top = box.top - h - m;            // no room below: above
  if (top < m) top = vh - h - m;                          // nor above (a tall target): over its lower part
  card.style.left = `${left}px`; card.style.top = `${Math.max(m, top)}px`;
}

const visible = e => !!e && e.getClientRects().length > 0;

async function waitFor(selector, ms = 2500) {
  const end = performance.now() + ms;
  for (;;) {
    const e = document.querySelector(selector);
    if (visible(e)) return e;
    if (performance.now() > end) return null;
    await new Promise(r => setTimeout(r, 50));
  }
}

export function startTour(el, name) {
  if (open) return;
  let steps = name === "intro" ? INTRO : RESULTS.filter(s => !s.at || visible(document.querySelector(s.at)));
  const from = location.hash || "#/", before = document.activeElement;
  let i = 0, target = null, turn = 0, forward = true;

  const hole = el("div", { class: "tour-hole", "aria-hidden": "true" });
  const title = el("h2", { id: "tour-title", tabindex: -1 }), text = el("p", { id: "tour-text" }), count = el("span", { class: "small muted" });
  const back = el("button", { type: "button", class: "secondary", text: "Back", onclick: () => show(i - 1) });
  const next = el("button", { type: "button", onclick: () => (i === steps.length - 1 ? close(true) : show(i + 1)) });
  const skip = el("button", { type: "button", class: "ghost", text: "Skip tour", onclick: () => close(false) });
  const card = el("div", { class: "tour-card", role: "dialog", "aria-modal": "true", "aria-labelledby": "tour-title", "aria-describedby": "tour-text" },
    count, title, text, el("div", { class: "tour-actions" }, skip, el("span", { class: "row" }, back, next)));
  const root = el("div", { class: "tour" }, hole, card);
  const rest = [...document.body.children].filter(e => e.tagName !== "SCRIPT");

  const place = () => {
    const r = target && target.isConnected ? target.getBoundingClientRect() : null;
    const pad = 6;
    const box = r && { left: r.left - pad, top: r.top - pad, right: r.right + pad, bottom: r.bottom + pad };
    hole.classList.toggle("none", !box);
    if (box) Object.assign(hole.style, { left: `${box.left}px`, top: `${box.top}px`, width: `${box.right - box.left}px`, height: `${box.bottom - box.top}px` });
    placeCard(card, box);
  };
  const onKey = e => {
    if (e.key === "Escape") { e.preventDefault(); close(false); }
    else if (e.key === "ArrowRight") { e.preventDefault(); next.click(); }
    else if (e.key === "ArrowLeft" && i > 0) { e.preventDefault(); show(i - 1); }
    else if (e.key === "Tab") {                             // the page behind is inert; keep Tab off the browser's own bars
      const f = [skip, back, next].filter(b => !b.hidden), at = f.indexOf(document.activeElement);
      e.preventDefault();
      f[(at + (e.shiftKey ? -1 : 1) + f.length) % f.length].focus();
    }
    e.stopPropagation();                                    // the player's own keys must not move the video
  };

  async function show(k) {
    forward = k >= i;
    i = k;
    const mine = ++turn, s = steps[i];
    const opening = s.go && !newPage(location.hash);
    if (opening) location.hash = s.go;                       // never leaves an upload form someone has started
    const found = s.at ? await waitFor(s.at, opening ? 2500 : 0) : null;
    if (mine !== turn || !open) return;
    if (s.at && !found) {                                    // not on this page: go on in the same direction
      steps = steps.filter(x => x !== s);
      return show(Math.max(0, Math.min(steps.length - 1, forward ? i : i - 1)));
    }
    target = found;
    count.textContent = `${i + 1} of ${steps.length}`;
    title.textContent = s.title;
    text.textContent = location.hash.startsWith("#/f") && s.flight ? s.flight : s.text;
    back.hidden = i === 0;
    skip.hidden = i === steps.length - 1;
    next.textContent = i === steps.length - 1 ? "Done" : i === 0 ? "Start" : "Next";
    if (target) {
      const tall = target.getBoundingClientRect().height > window.innerHeight * 0.6;
      target.scrollIntoView({ block: tall ? "start" : "center", behavior: "instant" });
    }
    place();
    title.focus({ preventScroll: true });
  }
  function close(finished) {
    turn++;
    store.set(KEY[name]);
    document.removeEventListener("keydown", onKey, true);
    window.removeEventListener("resize", place);
    window.removeEventListener("scroll", place, true);
    window.removeEventListener("popstate", onLeave);
    observer.disconnect();
    rest.forEach(e => { e.inert = false; });
    root.remove();
    open = null;
    // finishing the intro leaves you on the upload page; skipping it puts you back where you were
    if (!finished && name === "intro" && !newPage(from) && location.hash !== from) location.hash = from;
    if (before?.isConnected) before.focus({ preventScroll: true });
  }
  const onLeave = () => { if (name === "results" && location.hash !== from) close(false); };       // browser Back
  const observer = new ResizeObserver(place);                // charts and pictures load late and move things

  open = close;
  rest.forEach(e => { e.inert = true; });
  document.body.append(root);
  document.addEventListener("keydown", onKey, true);
  window.addEventListener("resize", place);
  window.addEventListener("scroll", place, true);
  window.addEventListener("popstate", onLeave);
  observer.observe(document.getElementById("view"));
  show(0);
}

const onResult = () => /^#\/[asf]\//.test(location.hash) && !!document.querySelector("[data-tour=player]");

/** Called when a page has been drawn: starts the tour that belongs to it, once per browser. */
export function autoTour(el) {
  if (open) return;
  const name = onResult() ? "results" : /^(#\/?|#\/(swings|flights)|#\/((swings|flights)\/)?new)?$/.test(location.hash) ? "intro" : null;
  if (name && !store.get(KEY[name])) startTour(el, name);
}

/** The header button: the tour of the page you are on. */
export function replayTour(el) { startTour(el, onResult() ? "results" : "intro"); }
