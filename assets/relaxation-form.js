// The form of relax.html: from a spin system, a list of interactions and two operators to a Python script
// for spyndynamica.relaxation, and from that script to a Jupyter notebook.
//
// The state of the form is plain JSON:
//
//     { spins: [{label: "H", spin: "1/2", zeeman: ""}, {label: "C", spin: "1/2", zeeman: ""}],
//       interactions: [{kind: "dipolar", spins: ["H", "C"], strength: "", eta: "", on: true}],
//       cross: true,
//       a: {kind: "product", parts: {C: "z"}},
//       b: null }                                    // null: the same operator as A
//
// generate(state) writes the script; the script is the interface, the form only a way to write it. What is
// typed into the form reaches the script in three shapes only: a label as a quoted string of letters and digits,
// an expression made of numbers, names and + - * / ( ) with every name declared as a SymPy symbol, and an
// operator expression made of a fixed list of names. validate(state) says what is wrong, and generate refuses
// a state that does not pass. No dependencies apart from playground-cells.js, so the same file runs in the page
// and under Node (tests/unit/test_relaxation_form.py).

import { splitCells } from "./playground-cells.js";

export const SPINS = ["1/2", "1", "3/2", "2", "5/2", "3", "7/2", "4", "9/2"];
export const COMPONENTS = ["x", "y", "z", "+", "-"];

/** The interactions the form offers. `args` builds the call from the quoted spins and the expressions that were
 *  filled in; `fallback` names the symbol used when the builder has no default of its own. */
export const KINDS = {
  dipolar: { title: "Dipolar coupling", spins: 2, strength: "b", hint: "coupling constant b, rad/s", name: (a, b) => `DD(${a},${b})` },
  csa: {
    title: "Shielding anisotropy",
    spins: 1,
    strength: "delta",
    hint: "anisotropy times the Larmor frequency, rad/s",
    eta: true,
    fallback: (a) => `delta_${a}`,
    name: (a) => `CSA(${a})`,
  },
  quadrupolar: {
    title: "Quadrupolar coupling",
    spins: 1,
    strength: "Cq",
    hint: "coupling constant Cq, rad/s",
    eta: true,
    minSpin: 1,
    name: (a) => `Q(${a})`,
  },
  random_field: {
    title: "Random field",
    spins: 1,
    strength: "strength",
    hint: "root mean square field, rad/s",
    fallback: (a) => `c_${a}`,
    name: (a) => `RF(${a})`,
  },
  scalar: { title: "Scalar coupling, fluctuating", spins: 2, strength: "a", hint: "root mean square of the fluctuation, rad/s", name: (a, b) => `SC(${a},${b})` },
  spin_rotation: { title: "Spin rotation", spins: 1, strength: "C", hint: "coupling constant C, rad/s", name: (a) => `SR(${a})` },
};

export const PRESETS = [
  {
    title: "H-C pair: R1 of the carbon (dipolar and shielding anisotropy)",
    state: {
      spins: [
        { label: "H", spin: "1/2", zeeman: "" },
        { label: "C", spin: "1/2", zeeman: "" },
      ],
      interactions: [
        { kind: "dipolar", spins: ["H", "C"], strength: "b", eta: "", on: true },
        { kind: "csa", spins: ["C"], strength: "delta", eta: "", on: true },
      ],
      cross: true,
      a: { kind: "product", parts: { C: "z" } },
      b: null,
    },
  },
  {
    title: "H-C pair: cross-relaxation (NOE)",
    state: {
      spins: [
        { label: "H", spin: "1/2", zeeman: "" },
        { label: "C", spin: "1/2", zeeman: "" },
      ],
      interactions: [{ kind: "dipolar", spins: ["H", "C"], strength: "b", eta: "", on: true }],
      cross: true,
      a: { kind: "product", parts: { C: "z" } },
      b: { kind: "product", parts: { H: "z" } },
    },
  },
  {
    title: "Like pair: singlet order under two random fields",
    state: {
      spins: [
        { label: "1", spin: "1/2", zeeman: "omega" },
        { label: "2", spin: "1/2", zeeman: "omega" },
      ],
      interactions: [
        { kind: "dipolar", spins: ["1", "2"], strength: "b", eta: "", on: true },
        { kind: "random_field", spins: ["1"], strength: "c", eta: "", on: true },
        { kind: "random_field", spins: ["2"], strength: "c", eta: "", on: true },
      ],
      cross: true,
      a: { kind: "singlet", spins: ["1", "2"] },
      b: null,
    },
  },
  {
    title: "Deuterium: R1 under the quadrupolar coupling",
    state: {
      spins: [{ label: "D", spin: "1", zeeman: "" }],
      interactions: [{ kind: "quadrupolar", spins: ["D"], strength: "", eta: "eta", on: true }],
      cross: true,
      a: { kind: "product", parts: { D: "z" } },
      b: null,
    },
  },
  {
    title: "Three spins: transverse relaxation of one of them",
    state: {
      spins: [
        { label: "A", spin: "1/2", zeeman: "" },
        { label: "M", spin: "1/2", zeeman: "" },
        { label: "X", spin: "1/2", zeeman: "" },
      ],
      interactions: [
        { kind: "dipolar", spins: ["A", "M"], strength: "", eta: "", on: true },
        { kind: "dipolar", spins: ["A", "X"], strength: "", eta: "", on: true },
        { kind: "dipolar", spins: ["M", "X"], strength: "", eta: "", on: false },
      ],
      cross: true,
      a: { kind: "product", parts: { A: "+" } },
      b: null,
    },
  },
];

// ---------------------------------------------------------------------------------------------- expressions
const LABEL = /^[A-Za-z0-9]{1,8}$/;
const TOKEN = /\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([A-Za-z][A-Za-z0-9_]*)|(\*\*|[-+*/()]))/y;
const FUNCTIONS = { pi: "sp.pi", sqrt: "sp.sqrt" };
// Names the script uses itself, and the words of Python: none of them can be a symbol of the form.
const RESERVED = new Set(
  (
    "s sp rx A B Relaxation SpinSystem " +
    Object.keys(KINDS).join(" ") +
    " False None True and as assert async await break class continue def del elif else except finally for from" +
    " global if import in is lambda nonlocal not or pass raise return try while with yield print exec eval open"
  ).split(" ")
);

/** The tokens of an expression of the form, or null when it has anything else in it. */
function tokens(text) {
  const out = [];
  TOKEN.lastIndex = 0;
  const source = text.trim();
  while (TOKEN.lastIndex < source.length) {
    const match = TOKEN.exec(source);
    if (!match) return null;
    out.push(match[1] !== undefined ? { number: match[1] } : match[2] !== undefined ? { name: match[2] } : { op: match[3] });
  }
  return out;
}

/** What is wrong with an expression ("" when nothing is); an empty expression is allowed. */
function expressionError(text) {
  if (typeof text !== "string") return "is not text";
  if (text.trim() === "") return "";
  if (text.length > 120) return "is too long";
  const list = tokens(text);
  if (!list) return "may only hold numbers, names and + - * / ( )";
  let depth = 0;
  for (const token of list) {
    if (token.op === "(") depth += 1;
    if (token.op === ")") depth -= 1;
    if (depth < 0) return "has unbalanced brackets";
    if (token.name && !(token.name in FUNCTIONS) && RESERVED.has(token.name)) return `uses the name "${token.name}", which the script needs`;
  }
  return depth === 0 ? "" : "has unbalanced brackets";
}

/** The symbol names of an expression, in order of appearance. */
function names(text) {
  return (tokens(text) || []).filter((t) => t.name && !(t.name in FUNCTIONS)).map((t) => t.name);
}

/** The Python text of an expression: names as they are, integer/integer as an exact fraction. */
function python(text) {
  const list = tokens(text);
  const parts = [];
  for (let i = 0; i < list.length; i += 1) {
    const [a, slash, b] = [list[i], list[i + 1], list[i + 2]];
    const integer = (t) => t && t.number !== undefined && /^\d+$/.test(t.number);
    if (integer(a) && slash && slash.op === "/" && integer(b)) {
      parts.push(`sp.Rational(${a.number}, ${b.number})`);
      i += 2;
    } else if (a.name) parts.push(FUNCTIONS[a.name] || a.name);
    else if (a.number !== undefined) parts.push(a.number);
    else parts.push(a.op);
  }
  // Binary + and - stand between spaces; everything else is written tight.
  let out = "";
  parts.forEach((part, i) => {
    const previous = parts[i - 1];
    const binary = (part === "+" || part === "-") && i > 0 && !/^(\(|\*\*|[-+*/])$/.test(previous);
    out += binary ? ` ${part} ` : part;
  });
  return out;
}

// An operator typed by hand: calls on the spin system and arithmetic, nothing else.
const OPERATOR_TOKEN = /\s*(?:("[A-Za-z0-9+\-]{0,8}")|(\d+(?:\.\d+)?)|([A-Za-z][A-Za-z0-9_]*)|(\*\*|[-+*/()@.,\[\]]))/y;
const OPERATOR_NAMES = new Set(["s", "I", "T", "dot", "unity", "sp", "Rational", "sqrt", "pi", "None"]);

function operatorError(text) {
  if (typeof text !== "string" || text.trim() === "") return "is empty";
  if (text.length > 200) return "is too long";
  OPERATOR_TOKEN.lastIndex = 0;
  const source = text.trim();
  while (OPERATOR_TOKEN.lastIndex < source.length) {
    const match = OPERATOR_TOKEN.exec(source);
    if (!match) return 'may only hold s.I(...), s.T(...), s.dot(...), s.unity(), numbers, sp.sqrt, sp.Rational, sp.pi and + - * / @ ( )';
    if (match[3] && !OPERATOR_NAMES.has(match[3])) return `uses the name "${match[3]}"; write the operator with s.I, s.T, s.dot and s.unity`;
  }
  return "";
}

// ---------------------------------------------------------------------------------------------- the state
const quote = (label) => `"${label}"`;
const spinValue = (spin) => {
  const [n, d] = spin.split("/").map(Number);
  return d ? n / d : n;
};
const sameSpins = (first, second) => first.length === second.length && [...first].sort().join("\0") === [...second].sort().join("\0");

/** The name the module gives an interaction, e.g. DD(H,C): what its switch is called. */
export function interactionName(item) {
  return KINDS[item.kind].name(...item.spins);
}

/** For every kind, the spins or pairs of spins of this system that can carry it. */
export function available(state) {
  const spins = state.spins.filter((spin) => LABEL.test(spin.label));
  const out = {};
  for (const [kind, spec] of Object.entries(KINDS)) {
    if (spec.spins === 2) {
      out[kind] = [];
      spins.forEach((first, i) => spins.slice(i + 1).forEach((second) => out[kind].push([first.label, second.label])));
    } else {
      out[kind] = spins.filter((spin) => spinValue(spin.spin) >= (spec.minSpin || 0.5)).map((spin) => [spin.label]);
    }
  }
  return out;
}

function operatorProblems(operator, labels, which) {
  if (!operator || typeof operator !== "object") return [`Operator ${which}: choose one.`];
  if (operator.kind === "product") {
    const parts = Object.entries(operator.parts || {}).filter(([, component]) => component);
    if (parts.length === 0) return [`Operator ${which}: choose a component for at least one spin.`];
    return parts.flatMap(([label, component]) => [
      ...(labels.includes(label) ? [] : [`Operator ${which}: there is no spin "${label}".`]),
      ...(COMPONENTS.includes(component) ? [] : [`Operator ${which}: the component of spin "${label}" is not one of x, y, z, +, -.`]),
    ]);
  }
  if (operator.kind === "total") return COMPONENTS.includes(operator.comp) ? [] : [`Operator ${which}: choose a component.`];
  if (operator.kind === "singlet") {
    const pair = operator.spins || [];
    const good = pair.length === 2 && pair[0] !== pair[1] && pair.every((label) => labels.includes(label));
    return good ? [] : [`Operator ${which}: the singlet order needs two different spins of the system.`];
  }
  if (operator.kind === "custom") {
    const error = operatorError(operator.text);
    return error ? [`Operator ${which}: the expression ${error}.`] : [];
  }
  return [`Operator ${which}: unknown kind.`];
}

/** What is wrong with a state, as sentences for the reader of the form; an empty list when it can be written. */
export function validate(state) {
  const problems = [];
  if (!state || !Array.isArray(state.spins) || !Array.isArray(state.interactions)) return ["The state of the form is not readable."];
  if (state.spins.length === 0) problems.push("Add at least one spin.");
  if (state.spins.length > 6) problems.push("The form takes at most six spins; write the script by hand for more.");
  const labels = [];
  state.spins.forEach((spin, i) => {
    if (typeof spin.label !== "string" || !LABEL.test(spin.label)) problems.push(`Spin ${i + 1}: the label must be one to eight letters or digits.`);
    else if (labels.includes(spin.label)) problems.push(`Spin ${i + 1}: the label "${spin.label}" is used twice.`);
    else labels.push(spin.label);
    if (!SPINS.includes(spin.spin)) problems.push(`Spin ${i + 1}: choose the spin quantum number from the list.`);
    const error = expressionError(spin.zeeman ?? "");
    if (error) problems.push(`Spin ${i + 1}: the Larmor frequency ${error}.`);
  });
  const allowed = available(state);
  const seen = [];
  state.interactions.forEach((item, i) => {
    const spec = KINDS[item.kind];
    const where = `Interaction ${i + 1}`;
    if (!spec || !Array.isArray(item.spins)) return void problems.push(`${where}: unknown kind.`);
    if (!allowed[item.kind].some((spins) => sameSpins(spins, item.spins))) {
      const need = spec.minSpin ? " with spin 1 or more" : "";
      return void problems.push(`${where} (${spec.title.toLowerCase()}): needs ${spec.spins === 2 ? "two different spins" : "a spin"} of the system${need}.`);
    }
    if (seen.some((other) => other.kind === item.kind && sameSpins(other.spins, item.spins))) problems.push(`${where}: ${interactionName(item)} is in the list twice.`);
    seen.push(item);
    for (const [field, what] of [["strength", "strength"], ["eta", "asymmetry"]]) {
      const error = expressionError(item[field] ?? "");
      if (error) problems.push(`${where}: the ${what} ${error}.`);
    }
  });
  if (!state.interactions.some((item) => item.on)) problems.push("Switch on at least one interaction.");
  problems.push(...operatorProblems(state.a, labels, "A"));
  if (state.b) problems.push(...operatorProblems(state.b, labels, "B"));
  return problems;
}

// ---------------------------------------------------------------------------------------------- the script
function operatorCode(operator) {
  if (operator.kind === "product") {
    const parts = Object.entries(operator.parts).filter(([, component]) => component);
    return parts.map(([label, component]) => `s.I(${quote(label)}, "${component}")`).join(" @ ");
  }
  if (operator.kind === "total") return `s.I(None, "${operator.comp}")`;
  if (operator.kind === "singlet") return `s.dot(${operator.spins.map(quote).join(", ")})`;
  return operator.text.trim();
}

function interactionCode(item, expression) {
  const spec = KINDS[item.kind];
  const strength = (item.strength || "").trim() || (spec.fallback ? spec.fallback(...item.spins) : "");
  const eta = spec.eta ? (item.eta || "").trim() : "";
  const args = item.spins.map(quote);
  if (item.kind === "csa") args.push(`delta=${expression(strength)}`);
  else if (strength) args.push(expression(strength));
  if (eta) args.push(`eta=${expression(eta)}`);
  return `${item.kind}(${args.join(", ")})`;
}

/** The Python script of a state, in cells. Throws with the first problem if the state does not pass validate. */
export function generate(state) {
  const problems = validate(state);
  if (problems.length) throw new Error(problems[0]);
  const symbols = [];
  const expression = (text) => {
    for (const name of names(text)) if (!symbols.includes(name)) symbols.push(name);
    return python(text);
  };
  const spins = state.spins.map((spin) => {
    const [n, d] = spin.spin.split("/");
    return `${quote(spin.label)}: ${d ? `sp.Rational(${n}, ${d})` : n}`;
  });
  const zeeman = state.spins.filter((spin) => (spin.zeeman || "").trim()).map((spin) => `${quote(spin.label)}: ${expression(spin.zeeman)}`);
  const active = state.interactions.filter((item) => item.on);
  const calls = active.map((item) => interactionCode(item, expression));
  const kinds = [...new Set(active.map((item) => item.kind))].sort();
  const a = operatorCode(state.a);
  const b = state.b ? operatorCode(state.b) : null;

  const lines = ["# %% The spin system", "import sympy as sp", `from spyndynamica import ${["Relaxation", "SpinSystem", ...kinds].join(", ")}`, ""];
  if (symbols.length) lines.push(`${symbols.join(", ")} = sp.symbols("${symbols.join(" ")}", real=True)`);
  lines.push(`s = SpinSystem({${spins.join(", ")}})`, "s", "");
  lines.push("# %% The interactions that fluctuate; a Larmor frequency that is not given is the symbol omega_<label>");
  lines.push(zeeman.length ? `rx = Relaxation(s, zeeman={${zeeman.join(", ")}})` : "rx = Relaxation(s)");
  const oneLine = `rx.add(${calls.join(", ")})`;
  if (oneLine.length <= 100) lines.push(oneLine);
  else lines.push("rx.add(", ...calls.map((call) => `    ${call},`), ")");
  if (state.cross === false) lines.push("rx.cross(False)  # no cross-correlation between different interactions");
  lines.push("rx.interactions", "");
  lines.push(b ? "# %% The two operators" : "# %% The operator", `A = ${a}`);
  if (b) lines.push(`B = ${b}`);
  lines.push(b ? "(A, B)" : "A", "");
  lines.push(b ? "# %% The rate from B to A; J is the spectral density" : "# %% The relaxation rate of A; J is the spectral density");
  lines.push(b ? "rx.rate(A, B)" : "rx.rate(A)");
  return lines.join("\n") + "\n";
}

/** One line that says what a state computes, for the head of a notebook. */
export function describe(state) {
  const spins = state.spins.map((spin) => `${spin.label} (spin ${spin.spin})`).join(", ");
  const active = state.interactions.filter((item) => item.on).map(interactionName).join(", ");
  return `Spins: ${spins}. Interactions: ${active}. ${state.b ? "Rate between two operators" : "Relaxation rate of one operator"}.`;
}

// ---------------------------------------------------------------------------------------------- the notebook
// SpynDynamica with the relaxation module is not on PyPI before its next release: until then the notebook takes
// the source from the repository. After the release this cell becomes: %pip install -q spyndynamica
export const INSTALL = [
  "# SpynDynamica: used as installed if it has the relaxation module, taken from the repository otherwise",
  "try:",
  "    from spyndynamica import Relaxation  # noqa: F401",
  "except ImportError:",
  "    import sys",
  "",
  "    !git clone -q --depth 1 https://github.com/ajerschow/spynach.git",
  '    sys.path.insert(0, "spynach/src")',
].join("\n");

const sourceLines = (text) => text.split("\n").map((line, i, all) => (i < all.length - 1 ? line + "\n" : line));
const codeCell = (text) => ({ cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: sourceLines(text) });
const markdownCell = (text) => ({ cell_type: "markdown", metadata: {}, source: sourceLines(text) });

/** A Jupyter notebook (nbformat 4, as text) of a script: a heading, the install cell, one cell per "# %%" cell.
 *  `link` is the address of the form with this setup, `description` one line about it. */
export function notebook(script, { title = "Redfield relaxation rate", description = "", link = "" } = {}) {
  const head = [`# ${title}`, "", "Written by the Redfield form of SpynDynamica (`spyndynamica.relaxation`)."];
  if (description) head.push("", description);
  if (link) head.push("", `[Open this setup in the form](${link})`);
  const cells = [markdownCell(head.join("\n")), codeCell(INSTALL)];
  for (const cell of splitCells(script)) {
    if (cell.title) cells.push(markdownCell(`## ${cell.title}`));
    if (cell.code) cells.push(codeCell(cell.code));
  }
  const book = {
    cells,
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python" },
    },
    nbformat: 4,
    nbformat_minor: 4,
  };
  return JSON.stringify(book, null, 1) + "\n";
}

/** A file name for the notebook of a state. */
export function notebookName(state) {
  return `redfield-${state.spins.map((spin) => spin.label).join("")}.ipynb`;
}

// ---------------------------------------------------------------------------------------------- the address
/** A state as the fragment of an address, and back; null when the fragment is not a state that passes. */
export function encodeState(state) {
  return "s=" + encodeURIComponent(JSON.stringify(state));
}

export function decodeState(fragment) {
  const text = fragment.replace(/^#/, "");
  if (!text.startsWith("s=")) return null;
  try {
    const state = JSON.parse(decodeURIComponent(text.slice(2)));
    return validate(state).length === 0 ? state : null;
  } catch {
    return null;
  }
}
