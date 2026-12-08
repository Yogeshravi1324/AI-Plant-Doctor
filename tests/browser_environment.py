"""Browser QA for the local Plant Doctor dashboard. Run with Playwright and Edge."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(os.environ.get("PLANT_DOCTOR_SCREENSHOT_DIR", ROOT / "reports" / "interface"))
DEST.mkdir(parents=True, exist_ok=True)
IMAGE = next((ROOT / "data/raw/plantvillage/PlantVillage-Dataset-master/raw/color/Tomato___healthy").glob("*.JPG"))
with sync_playwright() as driver:
    browser = driver.chromium.launch(channel="msedge", args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
    ctx = browser.new_context(geolocation={"latitude":12.97, "longitude":77.59},
                              permissions=["geolocation","camera"], reduced_motion="reduce", color_scheme="light")
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.environ.get("PLANT_DOCTOR_TEST_URL", "http://127.0.0.1:8000"))
    for width in (360,390,768,1440):
        page.set_viewport_size({"width":width,"height":880})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=DEST / f"home-{width}.png")
    print("PASS four landing widths; LCP image transfer bytes:", page.evaluate("performance.getEntriesByType('resource').find(r=>r.name.endsWith('botanical.webp')).transferSize"))
    page.locator("#environmentSelect").select_option("outdoor")
    page.locator("#rootZone").select_option("wet")
    page.locator("#weatherLocate").click()
    expect(page.locator("#weatherMeta")).to_contain_text("Open-Meteo", timeout=25000)
    expect(page.locator("#forecastPlot svg")).to_be_visible()
    page.locator("#startCameraBtn").click()
    expect(page.locator("#captureBtn")).to_be_visible()
    page.locator("#captureBtn").click()
    page.locator("#retakeBtn").click()
    page.locator("#fileUploadInput").set_input_files(IMAGE)
    page.locator(".workspace").screenshot(style=".nav { position: static !important; }", path=DEST/"workspace.png")
    page.locator("#analyzeBtn").click()
    page.locator("#loadingOverlay").screenshot(style=".nav { position: static !important; }", path=DEST/"loading.png")
    expect(page.locator("#reportSection")).to_be_visible(timeout=65000)
    comparisons = page.evaluate("state.latestReportContext.report.environmental_suitability.comparisons")
    assert comparisons
    for comparison in comparisons:
        label = "Species range unavailable" if comparison["low"] is None else "Approximate guide"
        expect(page.locator("#conditions")).to_contain_text(label)
    expect(page.locator("#conditions")).to_contain_text("You reported wet soil")
    expect(page.locator("#conditions meter")).to_have_count(sum(c["low"] is not None and c["current"] is not None for c in comparisons))
    page.locator("#detailedReportGrid summary").first.click()
    page.locator("#reportSection").screenshot(style=".nav { position: static !important; }", path=DEST/"report.png")
    page.locator("#themeToggle").click()
    for width in (360,390,768,1440):
        page.set_viewport_size({"width":width,"height":880})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.locator("#weatherCard").screenshot(style=".nav { position: static !important; }", path=DEST/f"weather-dark-{width}.png")
    page.locator("#chatInput").fill("What outdoor temperature does my tomato report give? Use its value and Celsius unit.")
    with page.expect_response(lambda r:r.url.endswith("/chat"), timeout=60000) as result:
        page.locator("#chatSendBtn").click()
    request=result.value.request.post_data_json
    temperature=request["plant_context"]["report"]["current_environmental_conditions"]["temperature_c"]
    assert str(round(temperature, 1)).rstrip("0").rstrip(".") in result.value.json()["reply"]
    page.locator(".chat-card").screenshot(style=".nav { position: static !important; }", path=DEST/"assistant-dark.png")
    page.route("**/chat", lambda route:route.fulfill(status=503,json={"detail":"Busy. Please try again."}))
    page.locator("#chatInput").fill("Check my watering plan")
    page.locator("#chatSendBtn").click()
    expect(page.locator("#chatError")).to_be_visible()
    expect(page.locator("#chatInput")).to_have_value("Check my watering plan")
    page.locator(".chat-card").screenshot(style=".nav { position: static !important; }", path=DEST/"retry-dark.png")
    assert not errors, errors
    print("PASS camera, GPS, live weather, upload, report, charts, theme, contextual weather chat and retry")
    browser.close()
