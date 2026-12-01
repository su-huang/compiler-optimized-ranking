"""Capture real demo assets; refuses result captures unless the model is ready.

pip install playwright && playwright install chromium
python -m scripts.capture_demo --url http://127.0.0.1:8000
Use --structure-only to capture architecture/flow without model inference.
Output stays outside git by default. Never intercepts or replaces API responses.
"""

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("/tmp/ranking-lab-assets"))
    parser.add_argument("--structure-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1440, "height": 1000},
            reduced_motion="reduce",
            record_video_dir=str(args.output / "recordings"),
        )
        page = context.new_page()
        page.goto(args.url)
        if not args.structure_only:
            health = context.request.get(args.url.rstrip("/") + "/health").json()
            if health.get("status") != "ok":
                context.close()
                browser.close()
                raise SystemExit(
                    "Model not ready. No result asset captured. Use --structure-only for explanatory assets."
                )
            page.locator(".example-menu summary").click()
            page.get_by_role("button", name="Mixed feelings").click()
            page.locator("[value=text_a]").check()
            with page.expect_response(
                lambda r: r.url.endswith("/predict") and r.request.method == "POST",
                timeout=30000,
            ) as prediction:
                page.get_by_role("button", name="Compare with the model").click()
            response = prediction.value
            if not response.ok:
                raise SystemExit(
                    f"Actual prediction failed: HTTP {response.status}. No result screenshot captured."
                )
            page.locator("#result").wait_for(state="visible")
            (args.output / "actual-response.json").write_text(response.text())
            page.get_by_text("Behind this comparison").click()
            page.locator("#result").screenshot(
                path=str(args.output / "request-details.png")
            )
            page.screenshot(
                path=str(args.output / "completed-comparison.png"), full_page=True
            )
        page.locator(".flow").screenshot(path=str(args.output / "conceptual-flow.png"))
        page.locator("summary").filter(has_text="System architecture").click()
        page.locator(".architecture").screenshot(
            path=str(args.output / "architecture.png")
        )
        context.close()
        browser.close()
    (args.output / "capture-notes.txt").write_text(
        f"Source: {args.url}\nStructure only: {args.structure_only}\n"
        "Flow is conceptual, not live telemetry. Record checkpoint hash, build, and hardware alongside published inference assets.\n"
        "Recordings include browser navigation; trim only for presentation, not to misrepresent latency.\n"
    )
    print(f"Assets: {args.output}")


if __name__ == "__main__":
    main()
