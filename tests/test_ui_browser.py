"""The workbench in a real browser: the things a person does with a mouse.

Uses a browser already installed on the machine (Edge or Chrome) through
Playwright; skipped when neither is available.
"""

import json
import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
sync_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402

from openairbearing.ui.server import create_app  # noqa: E402

RUN = "#run"
DONE = "#result .js-plotly-plot .legend, #result table.numbers"


def _serve(app):
    """Serve app on a free port in a thread; yields its address."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def site():
    yield from _serve(create_app(workers=0))


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        for channel in ("msedge", "chrome"):
            try:
                instance = playwright.chromium.launch(
                    channel=channel, args=["--enable-unsafe-swiftshader"]
                )
                break
            except Exception:  # that browser is not installed here
                continue
        else:
            pytest.skip("no installed Edge or Chrome to drive")
        yield instance
        instance.close()


@pytest.fixture
def page(browser, site):
    context = browser.new_context(accept_downloads=True)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(site)
    page.wait_for_selector(DONE, timeout=60_000)  # a first visit runs the default study
    yield page
    context.close()
    assert not errors, errors


def _run(page, expect_result=True):
    page.click(RUN)
    page.wait_for_selector("#cancel", state="hidden", timeout=90_000)
    if expect_result:
        page.wait_for_selector(DONE, timeout=30_000)


def _traces(page):
    return page.evaluate(
        "[...document.querySelectorAll('#result .js-plotly-plot')][0].data"
        ".map((t) => ({name: t.name, colour: t.line.color, dash: t.line.dash, y: t.y}))"
    )


def test_first_visit_shows_a_finished_study(page):
    assert page.locator("#result .js-plotly-plot").count() >= 3
    assert page.locator(".card").count() == 1
    assert "Film thickness" in page.locator("#sweeps select").first.inner_text()


def test_editing_a_field_marks_the_result_stale_and_a_rerun_changes_it(page):
    before = _traces(page)[0]["y"]
    radius = page.locator(".field", has_text="Pad radius").locator("input")
    radius.fill("25")
    radius.press("Tab")
    assert "Inputs changed" in page.locator("#message").inner_text()
    _run(page)
    after = _traces(page)[0]["y"]
    assert after[0] > 1.5 * before[0]  # a larger pad carries more


def test_two_bearings_two_sweeps_and_the_colour_toggle(page):
    page.click("#add")
    assert page.locator(".card").count() == 2
    page.locator("#sweeps select").nth(1).select_option("ps")
    points = page.locator("#sweeps .sweep").nth(1).locator("input.n")
    points.fill("3")
    points.press("Tab")
    _run(page)
    traces = _traces(page)
    names = [t["name"] for t in traces]
    assert len(traces) == 6 and names[0].startswith("A,") and names[3].startswith("B,")
    # Colour by bearing: A's three lines share a colour and differ in dash.
    assert len({t["colour"] for t in traces[:3]}) == 1
    assert len({t["dash"] for t in traces[:3]}) == 3
    page.click("text=Colour by second sweep")
    traces = _traces(page)
    assert len({t["colour"] for t in traces[:3]}) == 3
    assert len({t["dash"] for t in traces[:3]}) == 1


def test_pressure_field_of_a_bearing_and_of_a_clicked_point(page):
    page.click("text=Pressure field")
    page.wait_for_selector("#field-plot .js-plotly-plot, #field-plot.js-plotly-plot")
    assert "pressure and film thickness" in page.locator("#field-title").inner_text()
    scenes = page.evaluate("Object.keys(document.querySelector('#field-plot').layout)")
    assert "scene" in scenes and "scene2" in scenes

    page.click("#field-close")
    assert page.locator("#field").is_hidden()
    # What a click on the third point of the first curve delivers to the page.
    page.evaluate(
        "(() => { const gd = document.querySelector('#result .js-plotly-plot');"
        " gd.emit('plotly_click', {points: [{data: gd.data[0], pointIndex: 2}]}); })()"
    )
    page.wait_for_function(
        "document.querySelector('#field-facts').textContent"
        ".includes('film thickness 4 µm')"
    )


def test_turning_one_field_view_turns_the_other(page):
    page.click("text=Pressure field")
    page.wait_for_function("document.querySelector('#field-plot').layout?.scene2")
    camera = {"eye": {"x": 1.2, "y": -1.1, "z": 0.8}}
    page.evaluate(
        "(camera) => Plotly.relayout(document.querySelector('#field-plot'),"
        " {'scene.camera': camera})",
        camera,
    )
    page.wait_for_function(
        "Math.abs(document.querySelector('#field-plot').layout.scene2.camera.eye.x"
        " - 1.2) < 1e-9"
    )
    page.click("#field-plot .modebar-btn[data-title='Back to the top view']")
    page.wait_for_function(
        "document.querySelector('#field-plot').layout.scene2.camera.eye.z === 2"
        " && document.querySelector('#field-plot').layout.scene.camera.eye.x === 0"
    )


def test_a_bearing_is_saved_to_a_file_and_opened_again(page, tmp_path):
    name = page.locator(".card .name").first
    name.fill("Pad one")
    name.press("Tab")
    radius = page.locator(".field", has_text="Pad radius").locator("input")
    radius.fill("22")
    radius.press("Tab")
    with page.expect_download() as download:
        page.click("text=Save >> nth=0")
    path = tmp_path / download.value.suggested_filename
    download.value.save_as(path)
    saved = json.loads(path.read_text())
    assert saved["openairbearing"] == "bearing" and saved["name"] == "Pad one"
    assert saved["case"]["radius"] == pytest.approx(22e-3)

    page.set_input_files("#open-input", str(path))
    page.wait_for_function("document.querySelectorAll('.card').length === 2")
    # The opened copy is the active card, renamed, with the saved radius.
    opened = page.locator(".card.active")
    assert opened.locator(".name").input_value() != "Pad one"
    radius = opened.locator(".field", has_text="Pad radius").locator("input")
    assert float(radius.input_value()) == 22.0

    with page.expect_download() as download:
        page.click("#save-study")
    study_file = tmp_path / download.value.suggested_filename
    download.value.save_as(study_file)
    assert len(json.loads(study_file.read_text())["state"]["bearings"]) == 2


def test_single_point_and_a_position_that_cannot_be_solved(page):
    page.locator("#sweeps select").first.select_option("")
    tilt = page.locator(".field", has_text="Tilt rx").locator("input")
    tilt.fill("0.05")
    tilt.press("Tab")
    _run(page)
    assert page.locator("table.numbers").count() == 1
    tilt.fill("5")  # far past contact
    tilt.press("Tab")
    _run(page, expect_result=False)
    assert "could not be evaluated" in page.locator("#message").inner_text()


def test_open_field_follows_its_bearing_and_closes_with_it(page):
    page.click("text=Pressure field")
    page.wait_for_function("document.querySelector('#field-plot').layout?.scene2")
    assert "x [mm]" in page.evaluate(
        "document.querySelector('#field-plot').layout.scene.xaxis.title.text"
    )
    # Changing the bearing type redraws the open field for the new type.
    page.locator(".card.active select.kind").select_option("journal")
    page.wait_for_function(
        "document.querySelector('#field-plot').layout?.scene?.xaxis.title.text"
        ".startsWith('s [')"
    )
    # A new run recomputes it with the current inputs.
    length = page.locator(".field", has_text="Length").locator("input")
    length.fill("20")
    length.press("Tab")
    before = page.locator("#field-facts").inner_text()
    page.locator("#sweeps select").first.select_option("position.x")
    _run(page)
    page.wait_for_function(
        "(before) => document.querySelector('#field-facts').textContent !== before"
        " && document.querySelector('#field-facts').textContent.length > 0",
        arg=before,
    )
    # Removing the bearing closes its field.
    page.click("#add")
    page.locator(".card", has_text="open to edit").first.locator(".card-open").click()
    page.click("text=Remove >> nth=0")
    page.wait_for_function("document.querySelector('#field').hidden")


def test_journal_form_errors_from_the_form(page):
    """A choice between numbers reaches the solver as a number."""
    page.locator(".card.active select.kind").select_option("journal")
    roundness = page.locator('.card.active [id$="-roundness"]')
    roundness.fill("3")
    roundness.press("Tab")
    page.locator(".field", has_text="Lobes").locator("select").select_option("3")
    page.locator("#sweeps select").first.select_option("position.x")
    _run(page)
    assert page.locator("#message").is_hidden() or "could not" not in (
        page.locator("#message").inner_text()
    )
    assert len(_traces(page)[0]["y"]) > 1


def _field_input(page, label):
    return page.locator(".card.active .field", has_text=label).locator("input").first


def test_permeability_is_set_by_a_free_flow_measured_at_its_own_pressure(page):
    flow = page.locator(".card.active input.free-flow")
    page.wait_for_function("document.querySelector('input.free-flow').value !== ''")
    first = float(flow.input_value())
    kappa = _field_input(page, "Permeability")
    assert float(kappa.input_value()) == pytest.approx(1e-15)

    flow.fill(str(2 * first))
    flow.press("Tab")
    page.wait_for_function(
        "Math.abs(document.querySelector('[id$=\"-porous.kappa\"]').value - 2e-15)"
        " < 1e-19"
    )
    assert "Inputs changed" in page.locator("#message").inner_text()
    page.wait_for_function(
        f"Number(document.querySelector('input.free-flow').value) > {1.9 * first}"
    )
    doubled = float(flow.input_value())

    # the pressure the bearing runs at changes neither the flow nor the material
    supply = _field_input(page, "Supply pressure")
    supply.fill("0.4")
    supply.press("Tab")
    page.wait_for_timeout(600)
    assert float(flow.input_value()) == pytest.approx(doubled)
    assert float(kappa.input_value()) == pytest.approx(2e-15)

    # the pressure of the measurement changes the flow shown, not the material
    measured = _field_input(page, "measured at")
    assert float(measured.input_value()) == pytest.approx(0.6)
    measured.fill("0.4")
    measured.press("Tab")
    page.wait_for_function(
        f"Number(document.querySelector('input.free-flow').value) < {doubled}"
    )
    assert float(kappa.input_value()) == pytest.approx(2e-15)


def test_restrictor_options_are_folded_and_explained(page):
    card = page.locator(".card.active")
    corrections = card.locator("details.fold", has_text="Corrections")
    slip = card.locator('[id$="-porous.slip_coefficient"]')
    assert not slip.is_visible()  # folded until asked for
    assert corrections.locator(".changed").is_hidden()

    corrections.locator("summary").click()
    slip.fill("0.1")
    slip.press("Tab")
    assert corrections.locator(".changed").is_visible()

    card.locator("label", has_text="Slip coefficient").hover()
    tip = page.locator("#tip")
    assert tip.is_visible() and "Beavers-Joseph" in tip.inner_text()
    page.mouse.move(700, 500)
    assert tip.is_hidden()
    _field_input(page, "Inertial resistance").focus()  # the keyboard gets it too
    assert "Forchheimer" in tip.inner_text()
    # the Knudsen skin is among the corrections, and says it has no unit
    skin = corrections.locator('[id$="-porous.knudsen_resistance"]')
    assert skin.is_visible()
    skin.focus()
    assert "Dimensionless" in tip.inner_text()

    # choosing a sweep redraws the card: the fold stays open
    page.locator("#sweeps select").nth(1).select_option("ps")
    assert card.locator('[id$="-porous.slip_coefficient"]').is_visible()


def test_mesh_view_follows_the_form(page):
    card = page.locator(".card.active")
    card.get_by_role("button", name="Mesh", exact=True).click()
    page.wait_for_selector("#field-plot.js-plotly-plot")
    assert page.locator("#field-title").inner_text().endswith("mesh")
    facts = page.locator("#field-facts").inner_text()
    assert "448 elements" in facts and "Element edges" in facts

    card.locator("details.fold", has_text="Mesh").locator("summary").click()
    refinements = _field_input(page, "Mesh refinements")
    refinements.fill("3")
    refinements.press("Tab")
    page.wait_for_function(
        "document.querySelector('#field-facts').textContent.includes('112 elements')"
    )
    # the pressure field takes the panel back
    card.get_by_role("button", name="Pressure field").click()
    page.wait_for_function(
        "document.querySelector('#field-title').textContent"
        ".includes('pressure and film thickness')"
    )


def test_fields_without_effect_are_greyed_and_say_why(page):
    card = page.locator(".card.active")
    card.locator("details.fold > summary", has_text="Surface layer").click()
    card.locator("details.fold > summary", has_text="Restrictor model").click()
    row = card.locator(
        ".field", has=page.locator('[id$="-porous.layer_flow_reduction"]')
    )
    assert "idle" in row.get_attribute("class")
    row.locator("label").hover()
    assert "No effect as the bearing stands" in page.locator("#tip").inner_text()
    option = page.locator("#sweeps select").first.locator(
        "option", has_text="Layer flow reduction"
    )
    assert "no effect" in option.inner_text()

    # the volume model uses the layer
    card.locator('[id$="-porous.model"]').select_option("volume")
    assert "idle" not in row.get_attribute("class")
    assert "no effect" not in option.inner_text()


def _stored_values(page):
    return page.evaluate(
        "(() => { const s = JSON.parse(localStorage.getItem('oab-workbench-v3'));"
        " return s.bearings.find((b) => b.id === s.active).values; })()"
    )


def test_bore_pressure_of_an_annular_pad_follows_ambient_until_it_is_given(page):
    page.locator(".card.active select.kind").select_option("annular_pad")
    ambient = page.locator('.card.active [id$="-pa"]')
    bore = page.locator('.card.active [id$="-p_inner"]')
    assert float(bore.input_value()) == pytest.approx(0.101325)

    # the bore shows the ambient pressure as it is edited, and nothing is stored
    ambient.fill("0.05")
    ambient.press("Tab")
    assert float(bore.input_value()) == pytest.approx(0.05)
    assert "p_inner" not in _stored_values(page)

    # given, it stays where it was put when the ambient pressure moves on
    bore.fill("0.2")
    bore.press("Tab")
    ambient.fill("0.08")
    ambient.press("Tab")
    assert float(bore.input_value()) == pytest.approx(0.2)
    assert _stored_values(page)["p_inner"] == pytest.approx(0.2e6)

    # emptied, it follows again
    bore.fill("")
    bore.press("Tab")
    assert float(bore.input_value()) == pytest.approx(0.08)
    assert "p_inner" not in _stored_values(page)

    # typing the standard atmosphere pins it there: that is a pressure given
    bore.fill("0.101325")
    bore.press("Tab")
    ambient.fill("0.05")
    ambient.press("Tab")
    assert float(bore.input_value()) == pytest.approx(0.101325)
    assert _stored_values(page)["p_inner"] == pytest.approx(101325.0)


def test_a_depth_typed_on_an_open_rim_is_kept_and_without_effect_once_unticked(page):
    card = page.locator(".card.active")
    card.locator("details.fold > summary", has_text="Mesh").click()
    refinements = _field_input(page, "Mesh refinements")
    refinements.fill("3")  # the volume model, kept quick
    refinements.press("Tab")
    page.locator("#sweeps select").first.select_option("")  # one point
    card.locator("details.fold > summary", has_text="Restrictor model").click()
    card.locator('[id$="-porous.model"]').select_option("volume")
    rim = card.locator('[id$="-porous.rim_open"]')
    depth = card.locator('[id$="-porous.rim_open_depth"]')
    rim.check()
    depth.fill("3")
    depth.press("Tab")
    _run(page)
    rim.uncheck()
    row = card.locator(".field", has=page.locator('[id$="-porous.rim_open_depth"]'))
    assert "idle" in row.get_attribute("class")
    _run(page)  # solved as if no depth had been typed
    assert page.locator("table.numbers").count() == 1
    # before the study left out the depth this was the volume model's
    # ValueError ("needs rim_open=True") in the message line
    assert "Error" not in page.locator("#message").inner_text()
    # the depth stays in the form, for when the rim is ticked again
    assert _stored_values(page)["porous.rim_open_depth"] == pytest.approx(3e-3)
    assert float(depth.input_value()) == pytest.approx(3.0)
