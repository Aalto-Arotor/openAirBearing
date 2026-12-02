// Workbench front end. No physics here: forms are generated from /api/kinds,
// a study request is posted to /api/jobs, and the result document is plotted.
// All stored values are SI; a field shows value × scale in its display unit.

const SERIES = 6; // plot colours --s1..--s6 in style.css, in the order bearings are listed

// Pictograms, one per bearing kind, drawn to one rule: the bearing (the porous
// part) is solid, what it carries (shaft, collar, ball) is an outline with a
// light tint, a thin gap between the two stands for the film, and the
// symmetry is marked as on a machine drawing: a small centre mark on a view
// along the axis, a dash-dot centre line on a section. Flat faces are seen
// from above, where the surface they carry would only hide them, so it is
// left out; a journal, the spherical bearing and the thrust bushing are
// sections along the axis; journal pads are seen from the end of the shaft.
// part of a ring about (cx, cy) between two radii, from angle a0 to a1 (degrees, clockwise from +x)
function sector(cx, cy, r1, r2, a0, a1) {
  const at = (r, a) => `${(cx + r * Math.cos(a * Math.PI / 180)).toFixed(2)} ${(cy + r * Math.sin(a * Math.PI / 180)).toFixed(2)}`;
  const large = a1 - a0 > 180 ? 1 : 0;
  return `M${at(r2, a0)}A${r2} ${r2} 0 ${large} 1 ${at(r2, a1)}L${at(r1, a1)}A${r1} ${r1} 0 ${large} 0 ${at(r1, a0)}Z`;
}
const ring = (cx, cy, r1, r2) => [r2, r1].filter(Boolean).map((r) => `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`).join("");
// three pads of 100° around (15, 15), the first one on top
const pads = (r1, r2) => [0, 120, 240].map((turn) => sector(15, 15, r1, r2, turn - 140, turn - 40)).join("");
// The centre mark of a view along the axis: small enough for the hole of an annular pad.
const MARK = "M12 15h6M15 12v6";
// The axis of a section, along y = 15 from x0 to x1: the ends of the parts
// plus the same overhang. Its dash-dot pattern is fitted to its length, so
// that it starts and ends on a long dash and is the same from both ends:
// `dashes` long dashes with a dot between each two.
function axis(x0, x1, dashes = 3) {
  const gap = 1.3, dot = 1;
  const long = (x1 - x0 - (dashes - 1) * (2 * gap + dot)) / dashes;
  return { d: `M${x0} 15H${x1}`, pattern: `${long.toFixed(3)} ${gap} ${dot} ${gap}` };
}
const OVERHANG = 1.5; // of an axis beyond the parts, at both ends
// bearing: path of the solid part; counter: shapes of what it carries;
// axis: the centre line of a section (without one, the view gets the centre mark)
const ICON = {
  circular_pad: { bearing: ring(15, 15, 0, 11) },
  annular_pad: { bearing: ring(15, 15, 4.5, 11) },
  rectangular_pad: { bearing: "M3 7.5h24v15h-24Z" },
  thrust_pads: { bearing: pads(4.5, 11.5) },
  journal: { counter: '<path d="M1.5 11.5h27v7h-27Z"/>', bearing: "M6 3.5h18v6h-18ZM6 20.5h18v6h-18Z", axis: axis(1.5 - OVERHANG, 28.5 + OVERHANG) },
  journal_pads: { counter: '<circle cx="15" cy="15" r="6.5"/>', bearing: pads(8.5, 12.5) },
  // a ball in its seat, the seat open at the pole; the axis lies as that of the journals.
  // Four dashes, so that a dash and not a dot crosses the outline of the ball.
  spherical_bearing: { counter: '<circle cx="17.5" cy="15" r="8"/>', bearing: sector(17.5, 15, 9.75, 14, 102, 168) + sector(17.5, 15, 9.75, 14, 192, 258), axis: axis(3.5 - OVERHANG, 25.5 + OVERHANG, 4) },
  // a shaft with its thrust collar, in the bushing that carries both
  thrust_bushing: { counter: '<path d="M1.5 11.5h19v-8.5h5v24h-5v-8.5h-19Z"/>', bearing: "M4.5 3.5h14v6h-14ZM4.5 20.5h14v6h-14Z", axis: axis(1.5 - OVERHANG, 25.5 + OVERHANG) },
};
let pictograms = 0; // every drawn pictogram needs an id of its own for its clip path
const icon = (kind) => {
  const { bearing = "", counter = "", axis: line = null } = ICON[kind] || {};
  const clip = `pictogram-${pictograms += 1}`;
  const centre = line ? `class="centre" stroke-dasharray="${line.pattern}" d="${line.d}"` : `class="centre" d="${MARK}"`;
  const t = document.createElement("template");
  // A centre line runs in the colour of the pictogram, and in the colour of
  // the background where it crosses the solid bearing.
  t.innerHTML = `<svg class="pictogram" viewBox="0 0 30 30" aria-hidden="true">
    <clipPath id="${clip}"><path clip-rule="evenodd" d="${bearing}"/></clipPath>
    ${counter.replace(/^<(\w+)/, '<$1 class="counter"')}
    <path ${centre}/>
    <path class="bearing" fill-rule="evenodd" d="${bearing}"/>
    <path ${centre.replace('"centre"', '"centre over"')} clip-path="url(#${clip})"/></svg>`;
  return t.content.firstChild;
};
const STORE = "oab-workbench-v3";
const $ = (sel, root = document) => root.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) node.append(c);
  return node;
}

// Shortest decimal that keeps 6 significant digits.
const show = (v) => (Number.isFinite(v) ? String(Number(v.toPrecision(6))) : "");
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

let KINDS = {};   // kind -> {title, fields, position}
let SERVER = {};  // /api/version: versions and limits of this server
let state = null; // see defaultState()
let result = null;
let job = null;   // id of the running job

// ------------------------------------------------------------------ state

function newBearing(kind, name) {
  return { id: crypto.randomUUID(), name, kind, values: {}, position: {} };
}

function defaultState() {
  const first = newBearing("circular_pad", "A");
  return {
    bearings: [first],
    active: first.id,
    sweeps: [{ path: "position.h", from: 2, to: 15, n: 14 }, { path: "", from: 0, to: 1, n: 3 }],
    stiffness: false,
    outputs: null, // chosen plots; null = defaults
    colourBy: "bearing", // with two sweeps: what colour distinguishes ("bearing" or "sweep")
    xAxis: 0,
  };
}

function save() {
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* private window */ }
}

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE));
    if (s && Array.isArray(s.bearings) && s.bearings.length && s.bearings.every((b) => KINDS[b.kind])) return s;
  } catch { /* fall through */ }
  return null;
}

// A study can be shared as a link: the state travels in the URL fragment.
function fromLink() {
  const m = location.hash.match(/^#s=([^&]+)/);
  if (!m) return null;
  try {
    const s = JSON.parse(decodeURIComponent(m[1]));
    if (Array.isArray(s.bearings) && s.bearings.length && s.bearings.every((b) => KINDS[b.kind])) {
      return { ...defaultState(), ...s, active: s.active || s.bearings[0].id };
    }
  } catch { /* not a study link */ }
  return null;
}

const studyLink = () => `${location.origin}${location.pathname}#s=${encodeURIComponent(JSON.stringify(state))}&run`;

const fieldsOf = (b) => KINDS[b.kind].fields;
// A field that follows another one (the bore pressure of an annular pad
// follows the ambient pressure) has that one's value until it is given.
const followedBy = (b, f) => (f.follows ? fieldsOf(b).find((x) => x.path === f.follows) : null);
const valueOf = (b, f) => {
  if (f.path in b.values) return b.values[f.path];
  const followed = followedBy(b, f);
  return followed ? valueOf(b, followed) : f.default;
};
const positionOf = (b, p) => (p.name in b.position ? b.position[p.name] : p.default);
const sweptPaths = () => state.sweeps.map((s) => s.path).filter(Boolean);

// Thrust faces keep their nominal film thickness as the field "gap"; the position h follows it.
function caseDocument(b) {
  const doc = { kind: b.kind };
  for (const [path, value] of Object.entries(b.values)) {
    const parts = path.split(".");
    let node = doc;
    for (const p of parts.slice(0, -1)) node = node[p] ??= {};
    node[parts.at(-1)] = value;
  }
  return doc;
}

// ------------------------------------------------------------------ bearing cards

// deviations of the faces from their ideal shape, shown as a group of their own
const FORM_ERRORS = [
  "form_error", "form_error_type", "taper", "taper_radial", "taper_axial",
  "conicity", "roundness", "lobes", "lobe_angle", "crowning",
];

function group(f) {
  if (f.path.startsWith("porous_thrust.")) return "Thrust face restrictor";
  if (f.path.startsWith("porous.")) return "Porous restrictor";
  if (["gas", "temperature", "real_gas"].includes(f.path)) return "Gas";
  // mesh resolution, as opposed to whole numbers that describe the bearing
  // (number of pads, number of lobes)
  if (/^(mesh_|nx$|ny$|n_(circ|radial|axial|theta|journal|thrust|polar)$)/.test(f.path)) return "Mesh";
  if (["ps", "pa", "p_inner"].includes(f.path)) return "Supply";
  if (FORM_ERRORS.includes(f.path)) return "Form errors";
  return "Geometry and operation";
}
const GROUP_ORDER = ["Geometry and operation", "Form errors", "Supply", "Porous restrictor", "Thrust face restrictor", "Gas", "Mesh"];
const FOLDED_GROUPS = ["Gas", "Mesh"]; // whole groups that start closed

// Options of a restrictor that most studies leave alone, folded under headings of their own.
const RESTRICTOR_FOLDS = [
  { name: "Corrections", fields: ["slip", "slip_coefficient", "equivalent_clearance", "inertial_resistance", "knudsen_resistance"],
    help: "Departures from no-slip flow in the film and from Darcy flow in the restrictor, a Knudsen skin at its face among them. All are off by default." },
  { name: "Surface layer", fields: ["layer_flow_reduction", "layer_thickness"],
    help: "A layer of lower permeability at the film face." },
  { name: "Restrictor model", fields: ["model", "inplane_ratio", "rim_open", "rim_open_depth"],
    help: "Flow through the thickness only, or in the whole restrictor body." },
];
const restrictorOf = (f) => (/^porous(_thrust)?\./.test(f.path) ? f.path.split(".")[0] : null);
const foldOf = (f) => (restrictorOf(f) ? RESTRICTOR_FOLDS.find((x) => x.fields.includes(f.path.split(".")[1])) : null) || null;

// Folds the user has opened, so that redrawing a card does not close them.
const openFolds = new Set();
// a field that follows another one is changed as soon as it is given at all
const isChanged = (b, f) => f.path in b.values && (Boolean(f.follows) || b.values[f.path] !== f.default);

// A closed group says when something inside it is not at its default.
function fold(b, name, fields, rows, help = null) {
  const key = `${b.id}|${fields[0].path}`;
  const node = el("details", { class: "fold", open: openFolds.has(key) },
    el("summary", {},
      el("span", { class: help ? "has-help" : null, "data-help": help, "data-help-title": help ? name : null }, name),
      el("span", { class: "changed", title: "Some of these are not at their defaults", hidden: !fields.some((f) => isChanged(b, f)) }, "changed")),
    rows);
  node.addEventListener("toggle", () => { if (node.open) openFolds.add(key); else openFolds.delete(key); });
  node.refresh = () => { $(".changed", node).hidden = !fields.some((f) => isChanged(b, f)); };
  return node;
}

// One floating tooltip serves every label that carries help.
const tip = el("div", { id: "tip", role: "tooltip", hidden: true });
let tipFor = null;
function showTip(target) {
  if (tipFor === target) return;
  tipFor = target;
  tip.replaceChildren(el("strong", {}, target.dataset.helpTitle || target.textContent), target.dataset.help || "",
    target.dataset.idle ? el("p", { class: "idle-note" }, `No effect as the bearing stands. ${target.dataset.idle}`) : null);
  tip.hidden = false;
  const box = target.getBoundingClientRect(), gap = 6;
  const width = Math.min(340, innerWidth - 16);
  tip.style.width = `${width}px`;
  tip.style.left = `${Math.max(8, Math.min(box.left, innerWidth - width - 8))}px`;
  const below = box.bottom + gap + tip.offsetHeight <= innerHeight;
  tip.style.top = `${below ? box.bottom + gap : Math.max(8, box.top - gap - tip.offsetHeight)}px`;
}
function hideTip() { tipFor = null; tip.hidden = true; }
function helpTarget(node) {
  const direct = node.closest?.(".has-help");
  if (direct) return direct;
  // focus in an input shows the help of its row
  const row = node.matches?.("input, select") ? node.closest(".field") : null;
  return row ? $(".has-help", row) : null;
}
function wireTips(root) {
  document.body.append(tip);
  root.addEventListener("mouseover", (e) => { const t = helpTarget(e.target); if (t && e.target.closest(".has-help")) showTip(t); });
  root.addEventListener("mouseout", (e) => { if (e.target.closest?.(".has-help")) hideTip(); });
  root.addEventListener("focusin", (e) => { const t = helpTarget(e.target); if (t) showTip(t); else hideTip(); });
  root.addEventListener("focusout", hideTip);
  root.addEventListener("scroll", hideTip, true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });
}

// Free flow: the flow through the bare restrictor from a supply pressure to
// ambient, the usual permeability measurement. The pressure of the
// measurement belongs to the measurement, not to the bearing: it is kept
// beside the bearing's values (b.measuredAt, restrictor -> Pa) and does not
// follow the supply pressure the bearing runs at. The server computes the
// flow from the bearing as it stands, and the permeability from a flow typed here.
const FREE_FLOW_HELP = "Flow through the bare restrictor from the pressure on the row below straight to ambient, as free gas at ambient pressure: the usual way permeability is measured. Typing a measured flow sets the permeability. The flow shown follows the permeability, the gas, the thickness and the size of the face, not the supply pressure the bearing runs at.";
const MEASURED_AT_HELP = "Absolute supply pressure of the free-flow measurement. It only relates the free flow to the permeability: the bearing runs at its own supply pressure.";
let flowUnit = { display: "L/min", scale: 6e4 };
let flowTimer = null, flowAsked = 0;

const supplyField = (b) => fieldsOf(b).find((f) => f.path === "ps");
const measuredAt = (b, restrictor) => b.measuredAt?.[restrictor] ?? supplyField(b).default;
// pressure of the measurement for every restrictor of the bearing
const measuredAtAll = (b) => Object.fromEntries(
  fieldsOf(b).filter((f) => f.path.endsWith(".kappa") && restrictorOf(f)).map((f) => [restrictorOf(f), measuredAt(b, restrictorOf(f))]));

function measuredAtRow(b, restrictor) {
  const id = `${b.id}-${restrictor}-measured-at`, ps = supplyField(b);
  return el("div", { class: "field sub" },
    el("label", { for: id, class: "has-help", "data-help": MEASURED_AT_HELP }, "measured at (abs)"),
    el("input", {
      id, type: "number", step: "any", value: show(measuredAt(b, restrictor) * ps.scale), "aria-describedby": `${id}-help`,
      onchange: (e) => {
        const shown = parseFloat(e.target.value);
        if (!Number.isFinite(shown)) { e.target.value = show(measuredAt(b, restrictor) * ps.scale); return; }
        // the permeability stays; the free flow is shown for the new pressure
        b.measuredAt = { ...(b.measuredAt || {}), [restrictor]: shown / ps.scale }; save();
        refreshFreeFlow(b, 0);
      },
    }),
    el("span", { class: "unit" }, ps.display),
    el("span", { id: `${id}-help`, hidden: true }, MEASURED_AT_HELP));
}

function freeFlowRow(b, restrictor) {
  const id = `${b.id}-${restrictor}-free-flow`;
  const swept = sweptPaths().includes(`${restrictor}.kappa`);
  const input = el("input", {
    id, type: "number", step: "any", class: "free-flow", disabled: true, "data-restrictor": restrictor,
    "data-swept": swept ? "1" : null, "aria-describedby": `${id}-help`,
    onchange: async (e) => {
      const shown = parseFloat(e.target.value);
      if (!Number.isFinite(shown)) { refreshFreeFlow(b, 0); return; }
      try {
        const { kappa } = await api("/api/permeability", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ case: caseDocument(b), restrictor, flow: shown / flowUnit.scale, measured_at: measuredAt(b, restrictor) }),
        });
        message(""); // a refusal of an earlier flow no longer applies
        b.values[`${restrictor}.kappa`] = kappa; save(); markStale();
        const shownKappa = document.getElementById(`${b.id}-${restrictor}.kappa`);
        if (shownKappa) shownKappa.value = show(kappa);
      } catch (err) {
        message(err.message);
      }
      refreshFreeFlow(b, 0);
    },
  });
  return el("div", { class: `field${swept ? " swept" : ""}` },
    el("label", { for: id, class: "has-help", "data-help": FREE_FLOW_HELP }, "Free flow"), input,
    el("span", { class: "unit" }, flowUnit.display),
    el("span", { id: `${id}-help`, hidden: true }, FREE_FLOW_HELP));
}

// Fill the free-flow fields of the open card, shortly after the last edit.
function refreshFreeFlow(b, delay = 200) {
  clearTimeout(flowTimer);
  flowTimer = setTimeout(async () => {
    const asked = ++flowAsked;
    let answer = null, problem = null;
    try {
      answer = await api("/api/free_flow", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ case: caseDocument(b), measured_at: measuredAtAll(b) }),
      });
    } catch (err) { problem = err.message; }
    if (asked !== flowAsked) return; // a later edit has asked again
    if (answer) flowUnit = { display: answer.display, scale: answer.scale };
    for (const input of document.querySelectorAll(`#cards input.free-flow[id^="${b.id}-"]`)) {
      const value = answer?.values[input.dataset.restrictor];
      input.value = value == null ? "" : show(value * flowUnit.scale);
      input.disabled = value == null || Boolean(input.dataset.swept);
      input.title = problem || (input.dataset.swept ? "The permeability is swept" : "");
      input.nextElementSibling.textContent = flowUnit.display;
    }
  }, delay);
}

// A field can be without effect as the bearing stands: an option of a model
// that is not chosen, a shape of an error that is zero. The server says when
// (study.idle_rules); such a row is greyed and its tooltip says why.
function idleReason(b, f) {
  for (const rule of f?.idle || []) {
    const other = fieldsOf(b).find((x) => x.path === rule.path);
    if (other && rule.is.includes(valueOf(b, other))) return rule.why;
  }
  return null;
}

function markIdle(b, f, row) {
  const reason = idleReason(b, f), label = $("label", row), note = $("span[hidden]", row);
  row.classList.toggle("idle", Boolean(reason));
  label.classList.toggle("has-help", Boolean(f.help || reason));
  if (reason) label.dataset.idle = reason; else delete label.dataset.idle;
  // without help or a reason, the label only shows its full text if it is cut short
  if (f.help || reason) label.removeAttribute("title"); else label.title = f.label;
  if (note) note.textContent = [f.help, reason && `No effect as the bearing stands. ${reason}`].filter(Boolean).join(" ");
}

// After an edit: the rows of the open card whose effect depends on the edited field.
function refreshIdle(b, edited) {
  const depends = (f) => f.idle?.some((rule) => rule.path === edited.path);
  if (!fieldsOf(b).some(depends)) return;
  for (const f of fieldsOf(b).filter(depends)) {
    const row = document.getElementById(`${b.id}-${f.path}`)?.closest(".field");
    if (row) markIdle(b, f, row);
  }
  renderSweeps(); // the sweep menu marks them too
}

function fieldRow(b, f) {
  const id = `${b.id}-${f.path}`;
  const swept = sweptPaths().includes(f.path) || (f.path === "gap" && sweptPaths().includes("position.h"));
  const set = (v) => {
    // null: a field that follows another one is cleared and follows it again
    if (v === null) delete b.values[f.path]; else b.values[f.path] = v;
    save(); markStale();
    document.getElementById(id)?.closest(".fold")?.refresh();
    // fields that follow this one and are not given show its new value
    for (const g of fieldsOf(b)) {
      if (g.follows !== f.path || g.path in b.values) continue;
      const other = document.getElementById(`${b.id}-${g.path}`);
      if (other) other.value = show(valueOf(b, g) * g.scale);
    }
    refreshFreeFlow(b);
    refreshMesh(b); // an open mesh view follows the form as it is edited
    refreshIdle(b, f);
  };
  let input;
  if (f.type === "bool") {
    input = el("input", { id, type: "checkbox", checked: valueOf(b, f), onchange: (e) => set(e.target.checked) });
  } else if (f.choices) {
    // a choice between numbers (for example the number of lobes) stays a number
    const pick = (text) => (f.type === "int" || f.type === "float" ? Number(text) : text);
    input = el("select", { id, onchange: (e) => set(pick(e.target.value)) },
      f.choices.map((c) => el("option", { value: c, selected: c === valueOf(b, f) }, c)));
  } else {
    input = el("input", {
      id, type: "number", step: "any", value: show(valueOf(b, f) * f.scale), disabled: swept,
      title: swept ? "This quantity is swept" : null,
      onchange: (e) => {
        const shown = parseFloat(e.target.value);
        if (!Number.isFinite(shown)) {
          // emptying a field that follows another one makes it follow again
          // (a number input also reports "" for text that is no number)
          if (f.follows && e.target.value.trim() === "" && !e.target.validity.badInput) set(null);
          e.target.value = show(valueOf(b, f) * f.scale);
          return;
        }
        set(f.type === "int" ? Math.round(shown / f.scale) : shown / f.scale);
      },
    });
  }
  const described = f.help || f.idle; // what a screen reader is told with the field
  if (described) input.setAttribute("aria-describedby", `${id}-help`);
  const wide = input.tagName === "SELECT";
  const row = el("div", { class: `field${swept ? " swept" : ""}` },
    el("label", { for: id, "data-help": f.help || null }, f.label), input,
    wide ? null : el("span", { class: "unit" }, f.type === "bool" ? "" : f.display),
    described ? el("span", { id: `${id}-help`, hidden: true }, f.help || "") : null);
  markIdle(b, f, row); // also sets up the label's tooltip
  return row;
}

function positionRow(b, p) {
  const id = `${b.id}-position-${p.name}`;
  const swept = sweptPaths().includes(`position.${p.name}`);
  return el("div", { class: `field${swept ? " swept" : ""}` },
    el("label", { for: id }, p.label),
    el("input", {
      id, type: "number", step: "any", value: show(positionOf(b, p) * p.scale), disabled: swept,
      title: swept ? "This quantity is swept" : null,
      onchange: (e) => {
        const shown = parseFloat(e.target.value);
        if (Number.isFinite(shown)) { b.position[p.name] = shown / p.scale; save(); markStale(); }
        else e.target.value = show(positionOf(b, p) * p.scale);
      },
    }),
    el("span", { class: "unit" }, p.display));
}

function cardBody(b) {
  // group name -> its fields, the rows shown at once, and its folds (name -> fields and rows)
  const groups = new Map();
  for (const f of fieldsOf(b)) {
    const g = group(f);
    if (!groups.has(g)) groups.set(g, { fields: [], rows: [], folds: new Map() });
    const entry = groups.get(g), inFold = foldOf(f);
    entry.fields.push(f);
    if (inFold) {
      if (!entry.folds.has(inFold.name)) entry.folds.set(inFold.name, { fields: [], rows: [] });
      // rows in the order the fold lists them, whatever order the fields come in
      const at = inFold.fields.indexOf(f.path.split(".")[1]), inside = entry.folds.get(inFold.name);
      const before = inside.fields.findIndex((x) => inFold.fields.indexOf(x.path.split(".")[1]) > at);
      const place = before < 0 ? inside.fields.length : before;
      inside.fields.splice(place, 0, f);
      inside.rows.splice(place, 0, fieldRow(b, f));
    } else {
      entry.rows.push(fieldRow(b, f));
      // a permeability can also be given as the free flow it was measured by
      if (restrictorOf(f) && f.path.endsWith(".kappa")) entry.rows.push(freeFlowRow(b, restrictorOf(f)), measuredAtRow(b, restrictorOf(f)));
    }
  }
  // The position h of a thrust face is its "Film thickness" field, so it is not repeated here.
  const hasGap = fieldsOf(b).some((f) => f.path === "gap");
  const position = KINDS[b.kind].position.filter((p) => !(hasGap && p.name === "h")).map((p) => positionRow(b, p));
  const body = el("div", { class: "card-body" },
    el("select", { class: "kind", "aria-label": "Bearing type", onchange: (e) => {
      b.kind = e.target.value; b.values = {}; b.position = {}; save(); markStale(); renderAll();
      refreshField(); // the open field would otherwise show the old bearing type
    } }, Object.entries(KINDS).map(([k, v]) => el("option", { value: k, selected: k === b.kind }, v.title))),
    el("details", { class: "about-kind" }, el("summary", {}, "How this bearing is described"),
      el("p", { class: "about" }, KINDS[b.kind].help)));
  for (const name of GROUP_ORDER.filter((g) => groups.has(g))) {
    const { fields, rows, folds } = groups.get(name);
    if (position.length && name === "Gas") body.append(el("fieldset", {}, el("legend", {}, "Position"), position));
    if (FOLDED_GROUPS.includes(name)) body.append(fold(b, name, fields, rows));
    else {
      const inner = RESTRICTOR_FOLDS.filter((x) => folds.has(x.name))
        .map((x) => fold(b, x.name, folds.get(x.name).fields, folds.get(x.name).rows, x.help));
      body.append(el("fieldset", {}, el("legend", {}, name), rows, inner));
    }
  }
  body.append(el("div", { class: "card-actions" },
    el("button", { class: "quiet", onclick: () => showField(b) }, "Pressure field"),
    el("button", { class: "quiet", title: "Draw the film mesh, to check the element sizes", onclick: () => showMesh(b) }, "Mesh"),
    el("span", { class: "spacer" }),
    el("button", { class: "quiet", title: "Download this bearing as a file", onclick: () => saveBearing(b) }, "Save"),
    el("button", { class: "quiet", onclick: () => duplicate(b) }, "Duplicate"),
    el("button", { class: "quiet", disabled: state.bearings.length < 2, onclick: () => remove(b) }, "Remove")));
  return body;
}

function renderCards() {
  const cards = $("#cards");
  cards.replaceChildren(...state.bearings.map((b, i) => {
    const active = b.id === state.active;
    const card = el("div", { class: `card${active ? " active" : ""}`, style: `--series: var(--s${(i % SERIES) + 1})` },
      el("div", { class: "card-head" },
        icon(b.kind),
        el("input", { type: "text", class: "name", value: b.name, "aria-label": "Bearing name", maxlength: 24,
          onchange: (e) => { b.name = e.target.value.trim() || b.name; save(); markStale(); } })),
      active ? cardBody(b)
        : el("button", { class: "card-open", onclick: () => activate(b) }, `${KINDS[b.kind].title}, open to edit`));
    return card;
  }));
  hideTip();
  const open = state.bearings.find((b) => b.id === state.active);
  if (open) refreshFreeFlow(open, 0);
}

function activate(b) {
  if (state.active === b.id) return;
  state.active = b.id; save(); renderCards();
}

function nextName() {
  const used = new Set(state.bearings.map((b) => b.name));
  for (const c of "ABCDEFGHIJKLMNOPQRSTUVWXYZ") if (!used.has(c)) return c;
  return `B${state.bearings.length + 1}`;
}

function duplicate(b) {
  const copy = { ...structuredClone(b), id: crypto.randomUUID(), name: nextName() };
  state.bearings.push(copy); state.active = copy.id; save(); markStale(); renderAll();
}

function remove(b) {
  state.bearings = state.bearings.filter((x) => x.id !== b.id);
  if (state.active === b.id) state.active = state.bearings[0].id;
  save(); markStale(); renderAll();
  refreshField(); // closes the field if it belonged to this bearing
}

// ------------------------------------------------------------------ sweeps

// Quantities every bearing in the list has: position coordinates and number fields.
function sweepOptions() {
  const common = (lists) => lists.reduce((a, b) => a.filter((x) => b.some((y) => y.key === x.key)));
  const position = common(state.bearings.map((b) => KINDS[b.kind].position.map((p) =>
    ({ key: `position.${p.name}`, label: p.label, display: p.display, scale: p.scale }))));
  const fields = common(state.bearings.map((b) => fieldsOf(b)
    .filter((f) => f.type === "float" && f.path !== "gap")
    .map((f) => ({ key: f.path, label: `${group(f)}: ${f.label}`, display: f.display, scale: f.scale }))));
  for (const option of fields) {
    const idle = state.bearings.every((b) => idleReason(b, fieldsOf(b).find((f) => f.path === option.key)));
    if (idle) option.label += " (no effect as it stands)";
  }
  return [...position, ...fields];
}

function sweepDefaults(option) {
  const b = state.bearings[0];
  if (option.key.startsWith("position.")) {
    if (option.key === "position.h") return { from: 2, to: 15, n: 14 };
    return option.display === "mrad" ? { from: 0, to: 0.1, n: 9 } : { from: 0, to: 5, n: 9 };
  }
  const f = fieldsOf(b).find((x) => x.path === option.key);
  const shown = valueOf(b, f) * f.scale;
  return shown ? { from: Number((0.5 * shown).toPrecision(3)), to: Number((1.5 * shown).toPrecision(3)), n: 7 }
    : { from: 0, to: 1, n: 7 };
}

function renderSweeps() {
  const options = sweepOptions();
  for (const s of state.sweeps) if (s.path && !options.some((o) => o.key === s.path)) s.path = "";
  $("#sweeps").replaceChildren(...state.sweeps.map((s, i) => {
    const option = options.find((o) => o.key === s.path);
    const taken = state.sweeps[1 - i].path;
    const number = (key, cls) => el("input", {
      type: "number", step: "any", class: cls, value: s[key], disabled: !option, "aria-label": key,
      onchange: (e) => {
        const v = parseFloat(e.target.value);
        s[key] = key === "n" ? Math.max(1, Math.min(200, Math.round(v) || 1)) : (Number.isFinite(v) ? v : s[key]);
        e.target.value = s[key]; save(); markStale();
      },
    });
    return el("div", { class: "sweep" },
      el("span", { class: "tag" }, i === 0 ? "Sweep" : "and"),
      el("select", { "aria-label": `Swept quantity ${i + 1}`, onchange: (e) => {
        s.path = e.target.value;
        const picked = options.find((o) => o.key === s.path);
        if (picked) Object.assign(s, sweepDefaults(picked));
        save(); markStale(); renderAll();
      } },
      el("option", { value: "" }, i === 0 ? "nothing (single point)" : "nothing"),
      options.filter((o) => o.key !== taken).map((o) => el("option", { value: o.key, selected: o.key === s.path }, o.label))),
      el("span", { class: "word" }, "from"), number("from"), el("span", { class: "word" }, "to"), number("to"),
      el("span", { class: "unit" }, option ? option.display : ""),
      el("span", { class: "word" }, "in"), number("n", "n"), el("span", { class: "word" }, "points"));
  }));
  $("#stiffness").checked = state.stiffness;
}

// ------------------------------------------------------------------ run

function buildRequest() {
  const options = sweepOptions();
  const sweep = state.sweeps.filter((s) => s.path).map((s) => {
    const { scale } = options.find((o) => o.key === s.path);
    const values = Array.from({ length: s.n }, (_, k) => (s.n === 1 ? s.from : s.from + (s.to - s.from) * k / (s.n - 1)) / scale);
    return { path: s.path, values };
  });
  return {
    cases: state.bearings.map((b) => ({ name: b.name, case: caseDocument(b), position: { ...b.position } })),
    sweep,
    stiffness: state.stiffness,
  };
}

function message(text, info = false) {
  const m = $("#message");
  m.hidden = !text; m.textContent = text || ""; m.classList.toggle("info", info);
}

function markStale() {
  if (result) message("Inputs changed since this result was computed. Press Run to update.", true);
}

function busy(on) {
  $("#run").disabled = on; $("#cancel").hidden = !on; $("#progress").hidden = !on;
  if (on) { $("#progress i").style.width = "0"; $("#progress span").textContent = "starting"; }
}

// Tells the server which browser asked, so cancelling here does not stop a
// study that someone else is waiting for.
const CLIENT = (() => {
  try {
    let id = localStorage.getItem("oab-client");
    if (!id) { id = crypto.randomUUID(); localStorage.setItem("oab-client", id); }
    return id;
  } catch { return crypto.randomUUID(); }
})();

async function api(path, options = {}) {
  options = { ...options, headers: { ...(options.headers || {}), "X-Client": CLIENT } };
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `${response.status} ${response.statusText}`);
  return body;
}

async function run() {
  const names = state.bearings.map((b) => b.name);
  if (new Set(names).size !== names.length) { message("Give every bearing a different name."); return; }
  message(""); busy(true);
  try {
    const { id } = await api("/api/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildRequest()),
    });
    job = id;
    for (;;) {
      const s = await api(`/api/jobs/${id}`);
      if (s.total) {
        $("#progress i").style.width = `${(100 * s.done) / s.total}%`;
        $("#progress span").textContent = `${s.done} / ${s.total} points`;
      }
      if (s.status === "done") {
        result = s.result; renderResult();
        // A field of a listed bearing is recomputed with the study; a field
        // of a point of the previous result no longer belongs to anything shown.
        if (fieldOf == null) closeField(); else refreshField();
        break;
      }
      if (s.status === "failed") throw new Error(s.error);
      if (s.status === "cancelled") { message("Cancelled.", true); break; }
      await new Promise((r) => setTimeout(r, 250));
    }
  } catch (err) {
    message(err.message);
  } finally {
    job = null; busy(false);
  }
}

// ------------------------------------------------------------------ result

// Output menu order: forces, moments, stiffnesses, coupling stiffnesses, flows, the rest.
function outputGroup(key) {
  const [head, a, b] = key.split(".");
  if (head === "force") return /^r[xyz]$/.test(a) ? 1 : 0;
  if (head === "stiffness") return a === b ? 2 : 3;
  if (head === "flow_normal") return 4;
  if (head === "flow_supply") return 5;
  if (head === "flow_out") return 6;
  if (head === "h_min") return 7;
  return 8;
}
const byGroup = (a, b) => outputGroup(a) - outputGroup(b); // the sort is stable within a group

function defaultOutputs(keys) {
  const forces = keys.filter((k) => k.startsWith("force."));
  const diag = keys.filter((k) => /^stiffness\.(\w+)\.\1$/.test(k));
  const picked = [forces[0], ...diag.slice(0, 1), "flow_normal", "h_min"];
  const swept = result.axes.map((a) => a.path.replace("position.", ""));
  for (const name of swept) { // a swept position coordinate brings its own force and stiffness
    for (const key of [`stiffness.${name}.${name}`, `force.${name}`]) if (keys.includes(key)) picked.splice(1, 0, key);
  }
  return [...new Set(picked.filter((k) => keys.includes(k)))];
}

function plotLayout(xTitle, yTitle) {
  const ink = css("--ink"), rule = css("--rule"), soft = css("--rule-soft");
  // Boxed axes with ticks inside and a faint grid, as on a printed chart.
  const axis = {
    showline: true, mirror: "ticks", linecolor: ink, linewidth: 1, ticks: "inside", tickcolor: ink, ticklen: 4,
    gridcolor: soft, zerolinecolor: rule, automargin: true, title: { standoff: 8 },
  };
  return {
    margin: { l: 62, r: 18, t: 54, b: 46 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: ink, size: 13, family: css("--head") }, showlegend: true,
    legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0, font: { size: 12 } },
    xaxis: { ...axis, title: { ...axis.title, text: xTitle } }, yaxis: { ...axis, title: { ...axis.title, text: yTitle } },
  };
}

function traces(key) {
  const axes = result.axes, xi = axes.length === 2 ? state.xAxis : 0;
  const x = axes[xi].values.map((v) => v * axes[xi].scale);
  const other = axes.length === 2 ? axes[1 - xi] : null;
  const dashes = ["solid", "dash", "dot", "dashdot", "longdash"];
  const out = [];
  result.cases.forEach((c, ci) => {
    const o = c.outputs[key];
    if (!o) return;
    const scaled = (v) => (v == null ? null : v * o.scale);
    const colour = css(`--s${(ci % SERIES) + 1}`);
    if (!other) {
      out.push({ x, y: o.values.map(scaled), name: c.name, meta: { ci, k: null }, mode: "lines+markers", marker: { size: 5 }, line: { color: colour, width: 2 } });
      return;
    }
    other.values.forEach((ov, k) => {
      const y = xi === 0 ? o.values.map((row) => scaled(row[k])) : o.values[k].map(scaled);
      // Colour tells the bearings apart and line style the second sweep, or the other way round.
      const bySweep = state.colourBy === "sweep";
      const line = {
        width: 2,
        color: bySweep ? css(`--s${(k % SERIES) + 1}`) : colour,
        dash: dashes[(bySweep ? ci : k) % dashes.length],
      };
      out.push({
        x, y, meta: { ci, k }, mode: "lines+markers", marker: { size: 4 }, line,
        name: `${c.name}, ${show(ov * other.scale)} ${other.display}`,
      });
    });
  });
  return out;
}

function numbersTable(keys) {
  const head = el("tr", {}, el("th", {}, "Output"), result.cases.map((c) => el("th", {}, c.name)), el("th", {}, "Unit"));
  const rows = keys.map((k) => {
    const o = result.cases.find((c) => c.outputs[k]).outputs[k];
    return el("tr", {}, el("td", {}, o.label),
      result.cases.map((c) => el("td", {}, c.outputs[k]?.values == null ? "–" : show(c.outputs[k].values * c.outputs[k].scale))),
      el("td", {}, o.display));
  });
  return el("table", { class: "numbers" }, el("thead", {}, head), el("tbody", {}, rows));
}

function renderResult() {
  const box = $("#result"), chips = $("#outputs");
  if (!result) return;
  const keys = [...new Set(result.cases.flatMap((c) => Object.keys(c.outputs)))].sort(byGroup);
  const failed = result.cases.flatMap((c) => c.errors.map((e) => `${c.name}: ${e.message}`));
  message(failed.length ? `${failed.length} point(s) could not be evaluated and are left out. First: ${failed[0]}` : "", true);
  $("#export-json").disabled = false;
  $("#export-csv").disabled = result.axes.length === 0;

  if (result.axes.length === 0) { // single operating point: numbers, not curves
    chips.hidden = true;
    box.replaceChildren(keys.length ? numbersTable(keys) : el("p", { class: "empty" }, "No point could be evaluated."));
    return;
  }
  let chosen = (state.outputs || []).filter((k) => keys.includes(k));
  if (!chosen.length) chosen = defaultOutputs(keys);
  const label = (k) => result.cases.find((c) => c.outputs[k]).outputs[k].label;
  chips.hidden = false;
  chips.replaceChildren(
    ...keys.map((k) => el("button", { class: chosen.includes(k) ? "on" : "", "aria-pressed": chosen.includes(k), onclick: () => {
      state.outputs = chosen.includes(k) ? chosen.filter((x) => x !== k) : [...chosen, k];
      save(); renderResult();
    } }, label(k))),
    ...(result.axes.length === 2
      ? [
        el("button", { class: "swap", onclick: () => {
          state.colourBy = state.colourBy === "sweep" ? "bearing" : "sweep"; save(); renderResult();
        } }, state.colourBy === "sweep" ? "Colour by bearing" : "Colour by second sweep"),
        el("button", { class: "swap-next", onclick: () => { state.xAxis = 1 - state.xAxis; save(); renderResult(); } }, "Swap sweep axes"),
      ]
      : []));

  const xi = result.axes.length === 2 ? state.xAxis : 0, xa = result.axes[xi];
  box.replaceChildren(...chosen.map((k) => {
    const div = el("div", { class: "plot" });
    const o = result.cases.find((c) => c.outputs[k]).outputs[k];
    queueMicrotask(async () => {
      await window.Plotly.newPlot(div, traces(k),
        plotLayout(`${xa.label} [${xa.display}]`, `${o.label} [${o.display}]`), { displaylogo: false, responsive: true });
      // Clicking a point shows the pressure field it was solved with.
      div.on("plotly_click", (event) => {
        const point = event.points[0], { ci, k: other } = point.data.meta;
        const index = other == null ? [point.pointIndex]
          : (xi === 0 ? [point.pointIndex, other] : [other, point.pointIndex]);
        showFieldAt(ci, index);
      });
    });
    return div;
  }));
  if (!chosen.length) box.replaceChildren(el("p", { class: "empty" }, "Pick an output above to plot it."));
}

// ------------------------------------------------------------------ pressure field

let fieldDoc = null;
let fieldOf = null; // id of the listed bearing whose field is open (null: a result point, or none)
// Straight down on the face, as a map; drag to rotate into 3D.
const TOP_VIEW = { eye: { x: 0, y: 0, z: 2 }, up: { x: 0, y: 1, z: 0 }, projection: { type: "orthographic" } };

function showField(b) {
  fieldOf = b.id;
  return showFieldOf(b.name, caseDocument(b), { ...b.position });
}

// After a change to the bearings: redraw the open field for the bearing it
// belongs to, or close it if that bearing is gone.
function refreshField() {
  if ($("#field").hidden) return;
  if (meshOf != null) { // the panel shows a mesh
    const b = state.bearings.find((x) => x.id === meshOf);
    if (b) showMesh(b); else closeField();
    return;
  }
  if (fieldOf == null) return;
  const b = state.bearings.find((x) => x.id === fieldOf);
  if (b) showField(b);
  else closeField();
}

function closeField() {
  $("#field").hidden = true; fieldDoc = null; fieldOf = null; meshDoc = null; meshOf = null;
}

// ------------------------------------------------------------------ mesh

// The same panel can show the film mesh of a listed bearing instead of its
// pressure field. Nothing is solved, so it is redrawn as the form is edited.
let meshDoc = null;
let meshOf = null; // id of the bearing whose mesh is open
let meshTimer = null, meshAsked = 0;

async function showMesh(b) {
  const box = $("#field"), fresh = meshOf !== b.id || box.hidden;
  meshOf = b.id; fieldOf = null; fieldDoc = null;
  box.hidden = false;
  const asked = ++meshAsked;
  if (fresh) {
    $("#field-title").textContent = `${b.name}: mesh`;
    $("#field-facts").textContent = "";
    window.Plotly.purge($("#field-plot"));
    delete $("#field-plot").dataset.synced;
  }
  try {
    const doc = await api("/api/mesh", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ case: caseDocument(b) }),
    });
    if (asked !== meshAsked || meshOf !== b.id) return; // a later edit has asked again, or the panel moved on
    meshDoc = { ...doc, name: b.name };
    drawMesh();
    if (fresh) box.scrollIntoView({ block: "nearest" });
  } catch (err) {
    if (asked !== meshAsked || meshOf !== b.id) return;
    meshDoc = null;
    window.Plotly.purge($("#field-plot"));
    $("#field-title").textContent = `${b.name}: no mesh`;
    $("#field-facts").textContent = `This bearing cannot be meshed (${err.message}).`;
  }
}

function refreshMesh(b) {
  if (meshOf !== b.id || $("#field").hidden) return;
  clearTimeout(meshTimer);
  meshTimer = setTimeout(() => showMesh(b), 200);
}

function drawMesh() {
  const d = meshDoc;
  if (!d) return;
  const plot = $("#field-plot"), ink = css("--ink");
  plot.style.height = "";
  const scaled = (axis, values) => values.map((v) => (v == null ? null : v * axis.scale));
  const sameUnit = d.x.unit === d.y.unit; // a length against an angle has no true shape
  const brief = (v) => String(Number(v.toPrecision(3)));
  const sizes = d.edge ? ` Element edges are ${brief(d.edge.min * d.edge.scale)} to ${brief(d.edge.max * d.edge.scale)} ${d.edge.display} long.` : "";
  $("#field-title").textContent = `${d.name}: mesh`;
  const counts = `${d.elements} elements, ${d.nodes} nodes: the elements are quadratic, with a node on every edge.${sizes}`;
  if (!d.lines) { // counted and measured, but its edges would only show as a solid area
    window.Plotly.purge(plot);
    $("#field-facts").textContent = `${counts} That is too many elements to draw.`;
    return;
  }
  $("#field-facts").textContent = `${counts} Drag to zoom in; the view follows the form as it is edited.`;
  const layout = plotLayout(`${d.x.name} [${d.x.display}]`, `${d.y.name} [${d.y.display}]`);
  layout.showlegend = false;
  layout.margin = { l: 62, r: 18, t: 14, b: 46 };
  layout.xaxis.showgrid = false; layout.yaxis.showgrid = false;
  layout.xaxis.zeroline = false; layout.yaxis.zeroline = false;
  if (sameUnit) layout.yaxis.scaleanchor = "x"; // true shape
  layout.uirevision = d.kind; // keeps the zoom while the mesh changes under it
  window.Plotly.react(plot, [{
    type: "scattergl", mode: "lines", x: scaled(d.x, d.lines.x), y: scaled(d.y, d.lines.y),
    line: { color: ink, width: 1 }, hoverinfo: "skip", connectgaps: false,
  }], layout, { displaylogo: false, responsive: true });
}

// The field of any case document at any position: a listed bearing, or one point of a result.
async function showFieldOf(name, caseDoc, position) {
  meshOf = null; meshDoc = null; meshAsked += 1; // the panel leaves the mesh, and a mesh on its way is dropped
  const box = $("#field");
  box.hidden = false;
  $("#field-title").textContent = `${name}: computing the pressure field`;
  $("#field-facts").textContent = "";
  window.Plotly.purge($("#field-plot")); // also drops the camera link, set up again on draw
  delete $("#field-plot").dataset.synced;
  try {
    fieldDoc = await api("/api/field", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case: caseDoc, position }),
    });
    fieldDoc.name = name;
    drawField();
    box.scrollIntoView({ block: "nearest" });
  } catch (err) {
    fieldDoc = null;
    $("#field-title").textContent = `${name}: no pressure field`;
    $("#field-facts").textContent = `This position cannot be solved (${err.message}). Change the position or the geometry and try again.`;
  }
}

// A point of a result curve: rebuild the case and position it was solved at.
function showFieldAt(caseIndex, index) {
  const c = result.cases[caseIndex];
  const doc = structuredClone(c.case), position = { ...c.position }, swept = [];
  result.axes.forEach((axis, d) => {
    const value = axis.values[index[d]];
    if (axis.path.startsWith("position.")) { position[axis.path.slice(9)] = value; return; }
    swept.push(`${axis.label.toLowerCase()} ${show(value * axis.scale)} ${axis.display}`); // the position is listed below
    const parts = axis.path.split(".");
    let node = doc;
    for (const part of parts.slice(0, -1)) node = node[part];
    node[parts.at(-1)] = value;
  });
  fieldOf = null; // a point of this result, not a live bearing
  showFieldOf(swept.length ? `${c.name} at ${swept.join(", ")}` : c.name, doc, position);
}

function drawField() {
  const d = fieldDoc;
  if (!d) return;
  const ink = css("--ink"), rule = css("--rule"), plot = $("#field-plot");
  const x = d.x.values.map((v) => v * d.x.scale), y = d.y.values.map((v) => v * d.y.scale);
  const span = (a) => Math.max(...a) - Math.min(...a) || 1;
  const wide = Math.max(span(x), span(y));
  const sameUnit = d.x.unit === d.y.unit; // a length against an angle has no true shape
  const brief = (v) => String(Number(v.toPrecision(4)));
  const where = Object.entries(d.position).map(([k, v]) => {
    const p = KINDS[d.kind].position.find((item) => item.name === k);
    return `${p.label.toLowerCase()} ${show(v * p.scale)} ${p.display}`;
  }).join(", ");
  const facts = Object.entries(d.outputs)
    .filter(([k, o]) => o.values != null && (k.startsWith("force.") || k === "flow_normal" || k === "h_min"))
    .filter(([k, o]) => !k.startsWith("force.") || Math.abs(o.values) > 1e-9)
    .map(([, o]) => `${o.label} ${brief(o.values * o.scale)} ${o.display}`).join("; ");
  $("#field-title").textContent = `${d.name}: pressure and film thickness`;
  $("#field-facts").textContent = `At ${where}. ${facts}.`;

  // Pressure on the left, film thickness on the right; the two views turn together.
  const axis = (title) => ({ title: { text: title }, color: ink, gridcolor: rule, backgroundcolor: "rgba(0,0,0,0)", zerolinecolor: rule });
  // Side by side on a wide screen, one above the other on a narrow one.
  const narrow = plot.clientWidth < 640;
  plot.style.height = narrow ? "760px" : "";
  const place = narrow
    ? [{ x: [0, 0.84], y: [0.52, 0.95], bar: { x: 1, y: 0.735, len: 0.36 }, head: [0.42, 1] },
       { x: [0, 0.84], y: [0, 0.43], bar: { x: 1, y: 0.215, len: 0.36 }, head: [0.42, 0.47] }]
    : [{ x: [0, 0.42], y: [0, 0.94], bar: { x: 0.47, y: 0.5, len: 0.6 }, head: [0.21, 1] },
       { x: [0.53, 0.95], y: [0, 0.94], bar: { x: 1, y: 0.5, len: 0.6 }, head: [0.74, 1] }];
  const surface = (q, scene, colorscale, bar) => {
    const z = q.values.map((v) => v * q.scale);
    return {
      type: "mesh3d", scene, x, y, z, i: d.i, j: d.j, k: d.k, intensity: z, colorscale,
      // Unlit: colour carries the value, so the mesh pattern does not show as shading.
      lighting: { ambient: 1, diffuse: 0, specular: 0, fresnel: 0, roughness: 1 },
      colorbar: { title: { text: q.display }, thickness: 10, xanchor: "right", ...bar },
      hovertemplate: `${d.x.name} %{x:.3g} ${d.x.display}<br>${d.y.name} %{y:.3g} ${d.y.display}<br>%{z:.4g} ${q.display}<extra></extra>`,
    };
  };
  const scene = (label, where) => ({
    domain: { x: where.x, y: where.y },
    xaxis: axis(`${d.x.name} [${d.x.display}]`), yaxis: axis(`${d.y.name} [${d.y.display}]`), zaxis: axis(label),
    aspectmode: "manual", aspectratio: { x: sameUnit ? span(x) / wide : 1, y: sameUnit ? span(y) / wide : 1, z: 0.5 },
    camera: TOP_VIEW,
  });
  const heading = (text, [at, top]) => ({ text, x: at, y: top, xref: "paper", yref: "paper", xanchor: "center", yanchor: "top", showarrow: false, font: { size: 13 } });
  window.Plotly.react(plot, [surface(d.p, "scene", "Jet", place[0].bar), surface(d.h, "scene2", "Jet", place[1].bar)], {
    margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: "rgba(0,0,0,0)", font: { color: ink, size: 12, family: css("--head") },
    // The vertical axes carry only their unit: each view is named by the heading above it.
    scene: scene(d.p.display, place[0]), scene2: scene(d.h.display, place[1]),
    annotations: [
      heading(`Pressure, absolute [${d.p.display}]`, place[0].head),
      heading(`Film thickness [${d.h.display}]`, place[1].head),
    ],
  }, {
    displaylogo: false, responsive: true,
    // Plotly's own home button goes to its tilted default; ours returns both views to the top view.
    modeBarButtonsToRemove: ["resetCameraDefault3d", "resetCameraLastSave3d"],
    modeBarButtonsToAdd: [{
      name: "Top view", title: "Back to the top view", icon: window.Plotly.Icons.home,
      click: (gd) => window.Plotly.relayout(gd, { "scene.camera": TOP_VIEW, "scene2.camera": TOP_VIEW }),
    }],
  });

  // Turning or zooming one view applies the same camera to the other.
  if (!plot.dataset.synced) {
    plot.dataset.synced = "1";
    let echo = false;
    plot.on("plotly_relayout", (change) => {
      if (echo) return;
      const moved = ["scene", "scene2"].find((name) => change[`${name}.camera`]);
      if (!moved || (change["scene.camera"] && change["scene2.camera"])) return;
      const other = moved === "scene" ? "scene2" : "scene";
      echo = true;
      window.Plotly.relayout(plot, { [`${other}.camera`]: change[`${moved}.camera`] }).finally(() => { echo = false; });
    });
  }
}


// ------------------------------------------------------------------ files

// A bearing file holds one bearing; a study file holds the whole workbench.
const fileName = (text) => text.trim().replace(/[^\w\-]+/g, "_") || "bearing";

function saveBearing(b) {
  const doc = { openairbearing: "bearing", version: 1, name: b.name, case: caseDocument(b), position: { ...b.position } };
  if (b.measuredAt) doc.free_flow_measured_at = { ...b.measuredAt }; // restrictor -> Pa
  download(`${fileName(b.name)}.bearing.json`, JSON.stringify(doc, null, 1), "application/json");
}

function saveStudy() {
  const doc = { openairbearing: "study", version: 1, state };
  download("study.workbench.json", JSON.stringify(doc, null, 1), "application/json");
}

// Case document -> the flat {path: value} map the forms edit; unknown fields are dropped.
function valuesFrom(caseDoc) {
  const known = new Set(KINDS[caseDoc.kind].fields.map((f) => f.path)), out = {};
  const walk = (node, prefix) => {
    for (const [key, value] of Object.entries(node)) {
      if (key === "kind" && !prefix) continue;
      if (value && typeof value === "object") walk(value, `${prefix}${key}.`);
      // null: a field that follows another one and was not given
      else if (value !== null && known.has(prefix + key)) out[prefix + key] = value;
    }
  };
  walk(caseDoc, "");
  return out;
}

async function openFiles(files) {
  const problems = [];
  for (const file of files) {
    try {
      const doc = JSON.parse(await file.text());
      if (doc.openairbearing === "study" && doc.state?.bearings?.every((b) => KINDS[b.kind])) {
        state = { ...defaultState(), ...doc.state };
      } else if (doc.openairbearing === "bearing" && KINDS[doc.case?.kind]) {
        const b = newBearing(doc.case.kind, doc.name || file.name.replace(/\..*$/, ""));
        b.values = valuesFrom(doc.case);
        b.position = { ...(doc.position || {}) };
        if (doc.free_flow_measured_at) b.measuredAt = { ...doc.free_flow_measured_at };
        if (state.bearings.some((x) => x.name === b.name)) b.name = nextName();
        state.bearings.push(b); state.active = b.id;
      } else throw new Error("not a bearing or study file from this workbench");
    } catch (err) {
      problems.push(`${file.name}: ${err.message}`);
    }
  }
  save(); markStale(); renderAll();
  if (problems.length) message(`Could not open ${problems.join("; ")}.`);
}

// ------------------------------------------------------------------ export

function download(name, text, type) {
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click(); URL.revokeObjectURL(a.href);
}

function csv() {
  const axes = result.axes, keys = [...new Set(result.cases.flatMap((c) => Object.keys(c.outputs)))];
  const unitOf = (k) => result.cases.find((c) => c.outputs[k]).outputs[k].unit;
  const rows = [["case", ...axes.map((a) => `${a.path} [${a.unit}]`), ...keys.map((k) => `${k} [${unitOf(k)}]`)]];
  const at = (values, index) => index.reduce((v, i) => (v == null ? v : v[i]), values);
  const walk = (c, index) => {
    if (index.length === axes.length) {
      rows.push([c.name, ...index.map((i, d) => axes[d].values[i]), ...keys.map((k) => at(c.outputs[k]?.values, index) ?? "")]);
      return;
    }
    axes[index.length].values.forEach((_, i) => walk(c, [...index, i]));
  };
  result.cases.forEach((c) => walk(c, []));
  const quote = (v) => (typeof v === "string" && /[",\n]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v);
  return rows.map((r) => r.map(quote).join(",")).join("\n") + "\n";
}

// ------------------------------------------------------------------ start

function renderAll() { renderCards(); renderSweeps(); }

async function start() {
  const [kinds, version] = await Promise.all([api("/api/kinds"), api("/api/version")]);
  KINDS = Object.fromEntries(kinds.map((k) => [k.kind, k]));
  SERVER = version;
  $("#version").textContent = `version ${version.package}, model ${version.model}`;
  const linked = fromLink(), stored = linked ? null : load();
  state = linked || stored || defaultState();
  wireTips($("#cards"));
  renderAll();
  $("#add").addEventListener("click", () => duplicate(state.bearings.find((b) => b.id === state.active)));
  $("#open").addEventListener("click", () => $("#open-input").click());
  $("#open-input").addEventListener("change", (e) => { openFiles([...e.target.files]); e.target.value = ""; });
  $("#save-study").addEventListener("click", saveStudy);
  $("#stiffness").addEventListener("change", (e) => { state.stiffness = e.target.checked; save(); markStale(); });
  $("#run").addEventListener("click", run);
  $("#cancel").addEventListener("click", () => job && api(`/api/jobs/${job}/cancel`, { method: "POST" }).catch(() => {}));
  // Closing or leaving the page withdraws from the running study, so that it
  // does not run on for nobody. Such a last request cannot carry a header.
  addEventListener("pagehide", () => {
    if (job) navigator.sendBeacon(`/api/jobs/${job}/cancel?client=${encodeURIComponent(CLIENT)}`);
  });
  $("#export-json").addEventListener("click", () => download("study.json", JSON.stringify(result, null, 1), "application/json"));
  $("#export-csv").addEventListener("click", () => download("study.csv", csv(), "text/csv"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderResult(); drawField(); drawMesh(); });
  $("#field-close").addEventListener("click", closeField);
  const wanted = location.hash.match(/&field=(\d+)/); // a link can open a bearing's field
  if (wanted && state.bearings[wanted[1]]) showField(state.bearings[wanted[1]]);
  $("#link").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(studyLink()); message("Link to this study copied.", true); }
    catch { message(studyLink(), true); }
  });
  // A first visit shows a finished study instead of an empty page.
  if (!linked && !stored && !location.hash) run();
  if (/(^#run$|&run\b)/.test(location.hash)) { // a link can ask to run at once...
    await run();
    const at = location.hash.match(/&at=(\d+):(\d+)(?::(\d+))?/); // ...and to open one point's field
    if (at && result?.cases[at[1]]) showFieldAt(Number(at[1]), at.slice(2).filter((v) => v != null).map(Number));
  }
}

start().catch((err) => message(`Could not start: ${err.message}`));
