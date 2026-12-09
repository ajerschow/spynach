"""The Redfield form of the site (relax.html): assets/relaxation-form.js writes a Python script for
spyndynamica.relaxation from the state of the form, and a notebook from the script. The module is plain
JavaScript, so the tests run it under Node (skipped without it): the scripts of the presets and of some
hand-written states run and give the rate the API gives directly, what is typed into the form cannot leave the
shapes the module allows, and the notebook is a valid one whose cells give the same rate."""

import ast
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

sp = pytest.importorskip("sympy")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

ROOT = Path(__file__).resolve().parents[2]
HALF = "1/2"

SCRIPT = """
import { readFileSync } from "node:fs";
import * as form from %r;
const states = JSON.parse(readFileSync(0, "utf8"));
const out = { presets: form.PRESETS, install: form.INSTALL, results: {} };
const presets = Object.fromEntries(form.PRESETS.map((p, i) => ["preset" + i, p.state]));
for (const [key, state] of Object.entries({ ...presets, ...states })) {
  const entry = { problems: form.validate(state), script: null, notebook: null };
  if (entry.problems.length === 0) {
    entry.script = form.generate(state);
    const about = { description: form.describe(state), link: "relax.html#" + form.encodeState(state) };
    entry.notebook = form.notebook(entry.script, about);
    entry.name = form.notebookName(state);
    entry.roundTrip = JSON.stringify(form.decodeState("#" + form.encodeState(state))) === JSON.stringify(state);
  } else {
    try { form.generate(state); entry.generated = true; } catch (e) { entry.generated = false; }
    entry.decoded = form.decodeState("#" + form.encodeState(state)) !== null;
  }
  out.results[key] = entry;
}
console.log(JSON.stringify(out));
"""


def spin(label, quantum=HALF, zeeman=""):
    return {"label": label, "spin": quantum, "zeeman": zeeman}


def item(kind, *spins, strength="", eta="", on=True):
    return {"kind": kind, "spins": list(spins), "strength": strength, "eta": eta, "on": on}


def state(spins, interactions, a, b=None, cross=True):
    return {"spins": spins, "interactions": interactions, "cross": cross, "a": a, "b": b}


def product(**parts):
    return {"kind": "product", "parts": parts}


PAIR = [spin("H"), spin("C")]
BASE = state(PAIR, [item("dipolar", "H", "C", strength="b")], product(C="z"))


def changed(**changes):
    out = copy.deepcopy(BASE)
    out.update(changes)
    return out


GOOD = {
    "two_spin_order": state(PAIR, [item("dipolar", "H", "C"), item("csa", "C")], product(C="z"), product(H="z", C="z")),
    "no_cross": state(
        PAIR, [item("dipolar", "H", "C"), item("csa", "C")], product(C="z"), product(H="z", C="z"), cross=False
    ),
    "switched_off": state(PAIR, [item("dipolar", "H", "C"), item("csa", "C", on=False)], product(C="z")),
    "expressions": state(
        [spin("H", zeeman="2*pi*f"), spin("C", zeeman="2*pi*f/4")],
        [item("dipolar", "H", "C", strength="-sqrt(3)*b/2 + 1/3*(c - 2)**2")],
        product(C="z"),
    ),
    "total": state(
        [spin("1", zeeman="w"), spin("2", zeeman="w")], [item("dipolar", "1", "2")], {"kind": "total", "comp": "z"}
    ),
    "custom": state(PAIR, [item("dipolar", "H", "C")], {"kind": "custom", "text": '2 * s.I("H", "z") @ s.I("C", "z")'}),
    "quadrupolar_csa": state(
        [spin("N", "1")],
        [item("quadrupolar", "N", strength="Cq", eta="eta"), item("csa", "N", strength="d", eta="1/2")],
        product(N="+"),
    ),
    "other_mechanisms": state(
        PAIR, [item("scalar", "H", "C"), item("spin_rotation", "C"), item("random_field", "H")], product(C="z")
    ),
}

BAD = {
    "duplicate_label": changed(spins=[spin("H"), spin("H")]),
    "label_quote": changed(spins=[spin('H"'), spin("C")]),
    "label_code": changed(spins=[spin("H"), spin('C"}); import os; ({"')]),
    "label_newline": changed(spins=[spin("H\nimport os"), spin("C")]),
    "quadrupolar_on_half": changed(interactions=[item("quadrupolar", "C")]),
    "missing_spin": changed(interactions=[item("dipolar", "H", "X")]),
    "same_spin_twice": changed(interactions=[item("dipolar", "H", "H")]),
    "twice": changed(interactions=[item("dipolar", "H", "C"), item("dipolar", "C", "H")]),
    "all_off": changed(interactions=[item("dipolar", "H", "C", on=False)]),
    "unknown_kind": changed(interactions=[item("exec", "H")]),
    "strength_semicolon": changed(interactions=[item("dipolar", "H", "C", strength="b; import os")]),
    "strength_newline": changed(interactions=[item("dipolar", "H", "C", strength="b\nimport os")]),
    "strength_dunder": changed(interactions=[item("dipolar", "H", "C", strength="__import__('os')")]),
    "strength_attribute": changed(interactions=[item("dipolar", "H", "C", strength="b.real")]),
    "strength_call_of_script_name": changed(interactions=[item("dipolar", "H", "C", strength="exec(b)")]),
    "strength_reserved": changed(interactions=[item("dipolar", "H", "C", strength="rx")]),
    "strength_brackets": changed(interactions=[item("dipolar", "H", "C", strength="(b")]),
    "zeeman_string": changed(spins=[spin("H", zeeman='"x"'), spin("C")]),
    "no_operator": changed(a=product()),
    "operator_of_missing_spin": changed(a=product(X="z")),
    "operator_component": changed(a=product(C='z") or exec("1')),
    "custom_import": changed(a={"kind": "custom", "text": "__import__('os').system('true')"}),
    "custom_name": changed(a={"kind": "custom", "text": 's.I("C", "z").__class__'}),
    "custom_string": changed(a={"kind": "custom", "text": 's.I("C", "z; import os")'}),
    "singlet_one_spin": changed(a={"kind": "singlet", "spins": ["H", "H"]}),
    "b_missing_spin": changed(b=product(X="z")),
}


@pytest.fixture(scope="module")
def node():
    module = (ROOT / "assets" / "relaxation-form.js").as_uri()
    done = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT % module],
        input=json.dumps({**GOOD, **BAD}),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def run_cells(source: str):
    """Run a script as the playground runs a cell: the value of the last expression is the result."""
    tree = ast.parse(source)
    last = tree.body.pop()
    assert isinstance(last, ast.Expr)
    namespace: dict = {}
    exec(compile(tree, "<form>", "exec"), namespace)  # noqa: S102 - the script the test generated
    return eval(compile(ast.Expression(last.value), "<form>", "eval"), namespace), namespace  # noqa: S307


def same(first, second) -> bool:
    return sp.simplify(first - second) == 0


def hc(*interactions):
    from spyndynamica import Relaxation, SpinSystem

    s = SpinSystem({"H": sp.Rational(1, 2), "C": sp.Rational(1, 2)})
    return s, Relaxation(s).add(*interactions)


def test_every_preset_and_state_is_valid_and_runs(node):
    assert len(node["presets"]) >= 4
    for key, entry in node["results"].items():
        if key in BAD:
            continue
        assert entry["problems"] == [], key
        assert entry["roundTrip"], key
        value, _ = run_cells(entry["script"])
        assert isinstance(value, sp.Expr), key
        assert value != 0 or key == "no_cross", key


def test_presets_give_the_rates_of_the_api(node):
    from spyndynamica import Relaxation, SpinSystem, csa, dipolar, quadrupolar, random_field

    b, delta, c, omega, eta = sp.symbols("b delta c omega eta", real=True)
    results = node["results"]

    s, rx = hc(dipolar("H", "C", b), csa("C", delta=delta))
    assert same(run_cells(results["preset0"]["script"])[0], rx.R1("C"))

    s, rx = hc(dipolar("H", "C", b))
    assert same(run_cells(results["preset1"]["script"])[0], rx.cross_relaxation("C", "H"))

    pair = SpinSystem({"1": sp.Rational(1, 2), "2": sp.Rational(1, 2)})
    like = Relaxation(pair, zeeman={"1": omega, "2": omega})
    like.add(dipolar("1", "2", b), random_field("1", c), random_field("2", c))
    assert same(run_cells(results["preset2"]["script"])[0], like.rate(pair.dot("1", "2")))

    one = SpinSystem({"D": 1})
    assert same(run_cells(results["preset3"]["script"])[0], Relaxation(one).add(quadrupolar("D", eta=eta)).R1("D"))


def test_states_give_the_rates_of_the_api(node):
    from spyndynamica import csa, dipolar

    results = node["results"]
    delta = sp.Symbol("delta_C", real=True)
    s, rx = hc(dipolar("H", "C"), csa("C", delta=delta))
    order = s.I("H", "z") @ s.I("C", "z")
    cross = rx.rate(s.I("C", "z"), order)
    assert cross != 0
    assert same(run_cells(results["two_spin_order"]["script"])[0], cross)

    # Without cross-correlation the dipolar coupling and the shielding do not connect Cz with two-spin order
    assert "rx.cross(False)" in results["no_cross"]["script"]
    assert run_cells(results["no_cross"]["script"])[0] == 0

    # An interaction that is switched off is not in the script
    assert "csa" not in results["switched_off"]["script"]
    s, rx = hc(dipolar("H", "C"))
    assert same(run_cells(results["switched_off"]["script"])[0], rx.R1("C"))
    assert same(run_cells(results["custom"]["script"])[0], rx.rate(2 * s.I("H", "z") @ s.I("C", "z")))


def test_expressions_are_exact_and_declared(node):
    script = node["results"]["expressions"]["script"]
    assert 'f, b, c = sp.symbols("f b c", real=True)' in script
    assert 'zeeman={"H": 2*sp.pi*f, "C": 2*sp.pi*f/4}' in script
    assert "-sp.sqrt(3)*b/2 + sp.Rational(1, 3)*(c - 2)**2" in script
    value, namespace = run_cells(script)
    assert not value.atoms(sp.Float)
    assert {str(symbol) for symbol in value.free_symbols} <= {"f", "b", "c"}


def test_what_the_form_cannot_write_is_refused(node):
    for key in BAD:
        entry = node["results"][key]
        assert entry["problems"], key
        assert all(isinstance(text, str) and text for text in entry["problems"]), key
        assert entry["generated"] is False, key
        assert entry["decoded"] is False, key


def test_the_notebook_is_valid_and_gives_the_same_rate(node):
    nbformat = pytest.importorskip("nbformat")
    for key in ("preset0", "preset2", "quadrupolar_csa"):
        entry = node["results"][key]
        book = nbformat.reads(entry["notebook"], as_version=4)
        nbformat.validate(book)
        assert entry["name"].startswith("redfield-") and entry["name"].endswith(".ipynb")
        assert book.cells[0].cell_type == "markdown" and "relax.html#s=" in book.cells[0].source
        code = [cell.source for cell in book.cells if cell.cell_type == "code"]
        assert code[0] == node["install"]
        assert len(code) == 5
        value, _ = run_cells("\n".join(code[1:]))
        assert same(value, run_cells(entry["script"])[0]), key


def test_the_colab_template_is_a_valid_notebook_with_the_install_cell(node):
    nbformat = pytest.importorskip("nbformat")
    book = nbformat.read(ROOT / "docs" / "colab" / "redfield-form.ipynb", as_version=4)
    nbformat.validate(book)
    code = [cell.source for cell in book.cells if cell.cell_type == "code"]
    assert code[0] == node["install"]
    assert len(code) == 2 and "paste" in code[1].lower()
