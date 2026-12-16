// With MkDocs serving locally and Playwright on NODE_PATH, run
// node tests/manual_search.cjs http://127.0.0.1:8000/brainlayer/
// Connect only to an already started agent browser. The caller owns its lease.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function check(page, base, width) {
  await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
  const start = new URL("quickstart/", base);
  await page.goto(start.href, { waitUntil: "domcontentloaded" });
  const input = page.locator(".md-search__input");
  if (width === 390) await page.locator('label.md-header__button[for="__search"]:visible').click();
  await input.click();

  const panel = page.locator(".md-search__scrollwrap");
  const first = panel.locator(".md-search-result__link").first();
  const message = panel.locator(".md-search-result__meta");
  for (const term of ["configuration", "zzzzunlikely", "configuration"]) {
    await input.fill("");
    await input.pressSequentially(term, { delay: 60 });
    const empty = term !== "configuration";
    const target = empty ? message.filter({ hasText: "No matching documents" }) : first;
    await target.waitFor({ state: "visible" });
    // A child can have a bounding box while a zero-height scrollport clips it.
    assert.ok(await panel.evaluate((el) => el.clientHeight > 0), term);
    assert.ok(await target.evaluate((el) => {
      const parent = el.closest(".md-search__scrollwrap").getBoundingClientRect();
      const rect = el.getBoundingClientRect();
      return rect.bottom > parent.top && rect.top < parent.bottom;
    }), term);
  }
  await first.click({ noWaitAfter: true });
  await page.waitForURL((url) => url.pathname === new URL("configuration/", base).pathname, { waitUntil: "commit" });
  await page.goBack({ waitUntil: "commit" });
  assert.equal(page.url(), start.href);
}

async function main() {
  const base = new URL(process.argv[2]);
  assert.equal(base.protocol, "http:");
  assert.equal(base.hostname, "127.0.0.1");
  assert.ok(base.pathname.endsWith("/"));
  const browser = await chromium.connectOverCDP("http://127.0.0.1:9333");
  const page = await browser.contexts()[0].newPage();
  try {
    page.setDefaultTimeout(8000);
    await page.route("**/*", (route) => route.continue());
    for (const width of [390, 1440]) await check(page, base, width);
  } finally {
    await page.close();
  }
}

main().then(() => process.exit(0), (error) => {
  console.error(error.message.split("\n")[0]);
  process.exit(1);
});
