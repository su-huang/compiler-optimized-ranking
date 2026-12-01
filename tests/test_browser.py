"""UI-only network fixtures are test doubles, never portfolio predictions."""

import subprocess
import sys
import time
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright, expect


@pytest.fixture
def page():
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "http.server",
            "8766",
            "--bind",
            "127.0.0.1",
            "--directory",
            "web/public",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.3)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/health", lambda r: r.fulfill(json={"status": "ok"}))
        yield page
        browser.close()
    server.terminate()
    server.wait()


def example(page, label="Mixed feelings"):
    page.goto("http://127.0.0.1:8766")
    page.locator(".example-menu summary").click()
    page.get_by_role("button", name=label, exact=True).click()


def response(preferred="text_b"):
    return {
        "preferred": preferred,
        "confidence": 0.8123,
        "served_by": "canary",
        "route": "canary",
        "timing": {
            "batch_size": 3,
            "queue_ms": 12,
            "lock_wait_ms": 0.1,
            "tokenization_ms": 2,
            "transfer_ms": 0.2,
            "model_ms": 9,
            "server_ms": 24,
        },
    }


def test_loading_mapping_swap_mobile(page):
    pending = []
    page.route("**/predict", lambda r: pending.append(r))
    example(page)
    original = page.locator("#text-a").input_value()
    page.locator("[value=text_a]").check()
    page.get_by_role("button", name="Swap sides").click()
    assert page.locator("#text-b").input_value() == original
    expect(page.locator("[value=text_b]")).to_be_checked()
    page.get_by_role("button", name="Compare with the model").click()
    expect(page.locator("#compare")).to_be_disabled()
    expect(page.locator("#status")).to_contain_text("Waiting")
    page.wait_for_timeout(50)
    assert set(pending[0].request.post_data_json) == {"text_a", "text_b"}
    pending[0].fulfill(json=response())
    expect(page.locator("#result-title")).to_contain_text("Little Ember")
    expect(page.locator("#agreement")).to_contain_text("agree.")
    expect(page.locator("#score")).to_have_text("0.812")
    expect(page.locator("#variant")).to_have_text("canary")
    expect(page.locator("#badge-b")).to_have_text("YOUR PICK / MODEL PICK")
    page.get_by_text("Behind this comparison").click()
    expect(page.locator("#telemetry")).to_contain_text("Actual batch size3")
    expect(page.locator("#request-visual svg")).to_be_visible()
    page.locator("#text-a").fill("Changed")
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("[value=text_b]")).not_to_be_checked()
    for width in [390, 320]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_validation_and_disagreement(page):
    page.route("**/predict", lambda r: r.fulfill(json=response()))
    page.goto("http://127.0.0.1:8766")
    expect(page.locator("#text-a")).to_have_value("")
    page.locator("#compare").click()
    expect(page.locator("#status")).to_contain_text("name")
    page.locator("#name-a").fill("A")
    page.locator("#name-b").fill("B")
    page.locator("#text-a").fill("a" * 39 + " " * 40)
    page.locator("#text-b").fill("b" * 40)
    page.locator("#compare").click()
    expect(page.locator("#status")).to_contain_text("40 non-whitespace")
    page.locator("#text-a").fill("a" * 40)
    page.locator("#compare").click()
    expect(page.locator("#status")).to_contain_text("Choose")
    # Standard radio keyboard operation.
    page.locator("[value=text_a]").focus()
    page.keyboard.press("Space")
    page.locator("#compare").click()
    expect(page.locator("#agreement")).to_contain_text("differ")
    page.locator("#name-a").fill("<script>not html</script>")
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("#choice-a")).to_have_text("<script>not html</script>")


def test_visual_engine_and_missing_wasm_fallback(page):
    from pathlib import Path

    page.route("**/predict", lambda r: r.fulfill(json=response()))
    example(page)
    page.locator("[value=text_a]").check()
    page.locator("#compare").click()
    page.get_by_text("Behind this comparison").click()
    expected = (
        "Rust / WebAssembly"
        if Path("web/public/wasm/request_layout.wasm").is_file()
        else "JavaScript fallback"
    )
    expect(page.locator("[data-layout-engine]")).to_have_attribute(
        "data-layout-engine", expected
    )
    assert page.locator("#request-visual rect").count() == 4
    page.route("**/wasm/request_layout.wasm", lambda r: r.fulfill(status=404))
    example(page)
    page.locator("[value=text_a]").check()
    page.locator("#compare").click()
    page.get_by_text("Behind this comparison").click()
    expect(page.locator("[data-layout-engine]")).to_have_attribute(
        "data-layout-engine", "JavaScript fallback"
    )


def test_error_and_timeout(page):
    page.route("**/predict", lambda r: r.fulfill(status=503))
    example(page, "Clear contrast")
    page.locator("[value=text_a]").check()
    page.locator("#compare").click()
    expect(page.locator("#status")).to_contain_text("unavailable")
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("#compare")).to_be_enabled()
    page.unroute("**/predict")
    page.route("**/predict", lambda r: r.abort())
    page.locator("#compare").click()
    expect(page.locator("#status")).to_contain_text("Cannot reach")
    page.unroute("**/predict")
    page.route("**/predict", lambda r: None)
    page.clock.install()
    page.locator("#compare").click()
    page.clock.fast_forward(5000)
    expect(page.locator("#status")).to_contain_text("Still waiting")
    page.clock.fast_forward(21000)
    expect(page.locator("#status")).to_contain_text("timed out")
    expect(page.locator("#compare")).to_be_enabled()
