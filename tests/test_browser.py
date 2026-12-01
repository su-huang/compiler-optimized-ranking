"""Browser-only UI tests. Network fixtures below are TEST DOUBLES, not demo assets."""

import json
import subprocess
import sys
import time
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright, expect


@pytest.fixture(scope="module")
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
            "src/serving/web",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.4)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/health", lambda r: r.fulfill(json={"status": "ok"}))
        yield page
        browser.close()
    server.terminate()
    server.wait()


def test_loading_mapping_swap_mobile(page):
    pending = []
    page.route("**/predict", lambda route: pending.append(route))
    page.goto("http://127.0.0.1:8766")
    page.get_by_role("button", name="Mixed feelings").click()
    original = page.locator("#text-a").input_value()
    page.get_by_role("button", name="Swap reviews").click()
    assert page.locator("#text-b").input_value() == original
    page.get_by_role("button", name="Compare reviews").click()
    expect(page.locator("#compare")).to_be_disabled()
    expect(page.locator("#status")).to_contain_text("Waiting")
    page.wait_for_timeout(50)
    pending[0].fulfill(
        json={
            "preferred": "text_b",
            "confidence": 0.8123,
            "served_by": "canary",
            "route": "canary",
            "timing": {"batch_size": 3, "queue_ms": 12, "model_ms": 9, "server_ms": 24},
        }
    )
    expect(page.locator("#result-title")).to_contain_text("Review B")
    expect(page.locator("#score")).to_have_text("0.812")
    expect(page.locator("#variant")).to_have_text("canary")
    page.get_by_text("Behind this request").click()
    expect(page.locator("#telemetry")).to_contain_text("Actual batch size3")
    page.locator("#text-a").fill("Changed")
    expect(page.locator("#result")).to_be_hidden()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})


def test_error_and_timeout(page):
    page.unroute("**/predict")
    page.route("**/predict", lambda r: r.fulfill(status=503))
    page.goto("http://127.0.0.1:8766")
    page.get_by_role("button", name="Clear contrast").click()
    page.get_by_role("button", name="Compare reviews").click()
    expect(page.locator("#status")).to_contain_text("unavailable")
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("#compare")).to_be_enabled()
    page.unroute("**/predict")
    page.route("**/predict", lambda r: r.abort())
    page.get_by_role("button", name="Compare reviews").click()
    expect(page.locator("#status")).to_contain_text("Cannot reach")
    # Exercise browser timeout without a 25-second wall-clock wait.
    page.unroute("**/predict")
    page.route("**/predict", lambda r: None)
    page.clock.install()
    page.get_by_role("button", name="Compare reviews").click()
    page.clock.fast_forward(26000)
    expect(page.locator("#status")).to_contain_text("timed out")
    expect(page.locator("#compare")).to_be_enabled()
