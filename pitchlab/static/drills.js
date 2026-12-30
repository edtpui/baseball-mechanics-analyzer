// Recommended drills on a pitching or swing result. The server picks them from the numbers (pitchlab/drills.py); every
// drill comes from Driveline Baseball or Tread Athletics and links to where they teach it.

const EVENT_BUTTON = { fp: "Go to foot plant", mer: "Go to max layback", br: "Go to release", load: "Go to the load", contact: "Go to contact" };

const isVideo = url => /youtube\.com|youtu\.be/.test(url);

function drillCard(el, d, open) {
  return el("details", { class: "drill", open },
    el("summary", {}, el("span", { class: "drill-name", text: d.name }), el("span", { class: "drill-dose", text: `${d.org} · ${d.kind}` })),
    d.related ? el("p", { class: "small muted", text: `Neither source has enough drills for this number itself. This one is for a closely related fault: ${d.related.toLowerCase()}.` }) : null,
    el("p", { class: "small" }, d.why, d.basis === "inferred" ? el("span", { class: "muted", text: " (Our reading: the source does not name this purpose.)" }) : null),
    el("p", { class: "small muted", text: [d.gear, d.dose].filter(Boolean).join(" · ") }),
    el("ol", {}, d.steps.map(s => el("li", { text: s }))),
    d.cue ? el("p", { class: "small" }, el("strong", { text: "Feel: " }), d.cue) : null,
    d.caution ? el("p", { class: "small" }, el("strong", { text: "Careful: " }), d.caution) : null,
    el("p", { class: "small" }, el("a", { href: d.url, target: "_blank", rel: "noopener noreferrer", text: `${isVideo(d.url) ? "Watch" : "Read"}: ${d.source_title}` }), ` (${d.org})`));
}

/** h: {el, section, fmtVal, fmtRange, ordinal}; goTo(event) moves the video to that event. */
export function drillsBlock(h, data, goTo) {
  const { el, section, fmtVal, fmtRange, ordinal } = h;
  if (!data) return null;                               // an older server
  const n = data.focus.length, low = data.focus.filter(f => f.low_confidence).length;
  const wrap = body => { const s = section("Recommended drills", n ? `${n} ${n === 1 ? "thing" : "things"} outside the typical range${low ? `, ${low} of them low confidence` : ""}` : null, ...body); s.dataset.tour = "drills"; return s; };
  if (!n) {
    return wrap([el("p", { class: "muted", text: data.measured
      ? `No drills this time: none of the ${data.measured} numbers measured in this clip (of ${data.metrics}) is off in a way that needs work.`
      : "No drills this time: nothing could be measured in this clip." })]);
  }
  const area = (f, i) => el("div", { class: `drill-area ${f.low_confidence ? "unsure" : ""}` },
    el("div", {},
      el("h3", { text: `${i + 1}. ${f.title}` }),
      f.low_confidence ? el("p", { class: "drill-low" }, el("span", { class: "badge low", text: "Low confidence" }),
        " The app cannot measure this number well from video, so these drills may not be what you need.") : null,
      el("dl", { class: "drill-why" },
        el("dt", { text: "Now" }), el("dd", { text: `${fmtVal(f.value, f.unit, f.decimals)} (${ordinal(f.percentile)} percentile)` }),
        f.typical ? [el("dt", { text: "Typical" }), el("dd", { text: fmtRange(f.typical[0], f.typical[1], f.unit, f.decimals) })] : null,
        el("dt", { text: "Number" }), el("dd", { class: "text", text: f.label })),
      f.check ? el("div", { class: "drill-check" }, el("p", { class: "small", text: f.check.text }),
        el("div", { class: "row" }, f.check.events.map(e => el("button", { class: "secondary", type: "button", text: EVENT_BUTTON[e], onclick: () => goTo(e) })))) : null),
    el("div", {}, f.note ? el("p", { class: "small drill-note" }, el("a", { href: f.note.url, target: "_blank", rel: "noopener noreferrer", text: "Note" }), `: ${f.note.text}`) : null,
      f.drills.map((d, k) => drillCard(el, d, i === 0 && k === 0)),
      f.also.length ? el("p", { class: "small muted drill-also", text: `Already listed above, and also for this: ${f.also.map(a => `${a.name} (under ${a.focus})`).join(", ")}.` }) : null,));
  return wrap([...data.focus.map(area),
    el("p", { class: "small muted drill-foot", text: "Up to three drills for each number outside the middle half of the lab group, on the side that is usually a fault. A drill that fits more than " +
      "one is listed once. All of them are taught by Driveline Baseball or Tread Athletics, described here in our own words: follow the link before trying one. Neither organisation is connected " +
      "with this app, and the app cannot tell whether a drill will change your numbers. Pick one or two things at a time, warm up, count drill throws toward your throwing total, and stop if anything hurts." })]);
}
