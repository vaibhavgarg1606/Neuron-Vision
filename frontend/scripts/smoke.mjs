import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chromium } from "playwright";

const baseURL = process.env.E2E_BASE_URL || "http://localhost:3000";
const channel = process.env.E2E_CHANNEL;
const sizes = [[320, 568], [390, 844], [844, 390], [768, 1024], [1024, 768], [1440, 900], [1920, 1080]];

async function checkLayout(page) {
  for (const [width, height] of sizes) {
    await page.setViewportSize({ width, height });
    const overflow = await page.evaluate(() => {
      const elements = [document.documentElement, ...document.querySelectorAll("button, h1, h4, [data-testid=channel-preview], .group.flex-none")];
      return elements.filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 1)
        .map(el => `${el.tagName}: ${el.innerText.slice(0, 35)}`);
    });
    assert.deepEqual(overflow, [], `${page.url()} at ${width}: ${overflow.join(", ")}`);
  }
  await page.setViewportSize({ width: 320, height: 640 });
}

async function checkPrediction(page) {
  await page.getByRole("button", { name: "Predict", exact: true }).click();
  await page.getByTestId("prediction").waitFor({ timeout: 90000 });
  const image = page.getByAltText("Feature map 0", { exact: true });
  await image.evaluate(img => img.decode());
  await image.click();
  await page.getByTestId("channel-preview").waitFor();
  await checkLayout(page);
  await page.getByRole("tab", { name: "Insights" }).click();
  await page.getByTestId("progression").waitFor();
  await page.getByTestId("channel-ranking").waitFor();
  await checkLayout(page);
  assert.deepEqual(await page.locator("main").getByRole("alert").allTextContents(), []);
}

const errors = [];
const browser = await chromium.launch({ channel });
try {
  const page = await browser.newPage({ baseURL, hasTouch: true });
  page.on("pageerror", error => errors.push(error.message));
  page.on("response", response => {
    if (response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
  });
  await page.goto("/");
  await page.getByRole("link", { name: "View Models" }).waitFor();
  for (const [width, height] of sizes) {
    await page.setViewportSize({ width, height });
    const gap = await page.getByTestId("hero-panel").evaluate(panel =>
      panel.getBoundingClientRect().top - document.querySelector("nav > div").getBoundingClientRect().bottom);
    assert.ok(gap >= 0 && gap <= 24, `Unexpected hero gap at ${width}: ${gap}px`);
  }
  await checkLayout(page);
  await page.setViewportSize({ width: 280, height: 600 });
  await page.getByText(/Please widen/).waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("link", { name: "View Models" }).click();
  const search = page.getByPlaceholder("Search models");
  await search.waitFor();
  await checkLayout(page);
  await search.fill("MNIST");
  await page.getByRole("button", { name: "Launch", exact: true }).click();
  await page.getByTestId("architecture-2d").waitFor();
  await checkLayout(page);
  await page.setViewportSize({ width: 768, height: 1024 });
  const canvas = page.getByLabel("Draw a digit");
  await canvas.scrollIntoViewIfNeeded();
  const box = await canvas.boundingBox();
  await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
  assert.equal(await canvas.evaluate(el => el.getContext("2d").getImageData(140, 140, 1, 1).data[0]), 255);
  await page.getByLabel("Clear drawing").click();
  assert.ok(await page.getByRole("button", { name: "Predict" }).isDisabled());
  await canvas.scrollIntoViewIfNeeded();
  const { x, y, width, height } = await canvas.boundingBox();
  await page.mouse.move(x + width / 2, y + height * 0.2);
  await page.mouse.down();
  await page.mouse.move(x + width / 2, y + height * 0.8, { steps: 12 });
  await page.mouse.up();
  await checkPrediction(page);
  await page.getByRole("tab", { name: "3D" }).click();
  await page.locator('[data-testid="architecture-3d"] canvas').waitFor();
  await page.getByRole("tab", { name: "2D" }).click();
  await page.getByTestId("architecture-2d").waitFor();
  console.log("Navigation, drawing, MNIST, maps, insights and view switching passed.");

  const lite = process.env.NEXT_PUBLIC_DEPLOYMENT_MODE === "lite";
  if (lite) {
    await page.route("**/backend/**", route => {
      errors.push("Static VGG16 unexpectedly contacted Django");
      return route.abort();
    });
  }
  await page.goto("/models/voxelstack");
  await page.getByTestId("architecture-2d").waitFor();
  await checkLayout(page);
  const upload = page.locator('input[type="file"]');
  if (lite) {
    assert.equal(await upload.count(), 0);
    const samples = JSON.parse(readFileSync(new URL("../src/data/vgg-samples.json", import.meta.url), "utf8"));
    assert.ok(Object.keys(samples).length >= 10);
    for (const [id, sample] of Object.entries(samples)) {
      const summary = JSON.parse(readFileSync(new URL(`../public/vgg-demo/${id}/summary.json`, import.meta.url), "utf8"));
      const label = summary.prediction.top_class;
      const button = page.getByRole("button", { name: sample.label, exact: true });
      await button.locator("img").evaluate(img => img.decode());
      await button.click();
      await page.getByTestId("prediction").getByText(label, { exact: true }).waitFor();
      await page.getByAltText("Feature map 0", { exact: true }).evaluate(img => img.decode());
      await page.getByRole("tab", { name: "Insights" }).click();
      await page.getByLabel(`Grad-CAM for ${label}`).waitFor();
      await page.getByTestId("progression").waitFor();
      await checkLayout(page);
      if (id === "panda") {
        const other = summary.prediction.probabilities[1];
        await page.getByLabel("Explain class").selectOption(String(other.class_idx));
        await page.getByLabel(`Grad-CAM for ${other.label}`).waitFor();
      }
      await page.getByTestId("channel-ranking").getByRole("button").first().click();
      await page.getByTestId("channel-preview").locator("img").evaluate(img => img.decode());
    }
    console.log(`${Object.keys(samples).length} VGG16 photos, maps, rankings and Grad-CAM passed without Django.`);
  } else {
    await upload.setInputFiles({ name: "invalid.txt", mimeType: "text/plain", buffer: Buffer.from("test") });
    await page.getByText("Please select an image file").waitFor();
    await upload.setInputFiles({ name: "sample.png", mimeType: "image/png", buffer: await page.screenshot() });
    await page.getByAltText("Preview").evaluate(img => img.decode());
    await checkPrediction(page);
    console.log("Upload validation, VGG16, maps and insights passed.");
  }
} finally {
  await browser.close();
}

const noGraphics = await chromium.launch({ channel, args: ["--disable-webgl"] });
try {
  const page = await noGraphics.newPage({ baseURL });
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/demo");
  await page.getByRole("link", { name: "Open Playground" }).click();
  await page.getByTestId("architecture-2d").waitFor();
  await page.getByRole("tab", { name: "3D" }).click();
  await page.getByText(/3D is unavailable/).waitFor();
  await page.getByRole("tab", { name: "2D" }).click();
  await page.getByTestId("architecture-2d").waitFor();
  assert.deepEqual(errors, []);
  console.log("WebGL fallback and recovery passed.");
} finally {
  await noGraphics.close();
}
