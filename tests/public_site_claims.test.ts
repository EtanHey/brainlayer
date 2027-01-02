import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";

const read = (path: string) =>
  readFileSync(new URL(`../${path}`, import.meta.url), "utf8");
const site = ["site/components", "site/lib", "site/app"].flatMap((folder) =>
  readdirSync(new URL(`../${folder}`, import.meta.url))
    .filter((name) => /\.tsx?$/.test(name))
    .map((name) => read(`${folder}/${name}`)),
).join("\n");

test("the install and setup commands on the page are the README's Quick Start, in order", () => {
  const quickStart = read("README.md").split("## Quick Start")[1].match(/```bash\n([\s\S]*?)```/)![1];
  const shown = [...site.matchAll(/"((?:brew|pip|brainlayer) [^"\n]+)"/g)].map((match) => match[1]);
  expect(shown).toEqual(quickStart.trim().split("\n"));
});

test("example search answers have the shape the formatter writes", () => {
  expect(site).not.toMatch(/┌─ brain_search/);
  const legend = read("brain-bar/Sources/BrainBar/Formatting/TextFormatter.swift")
    .match(/static let compactSearchLegend = "([^"]+)"/)![1];
  expect(site).toContain(legend);
  const rows = [...site.matchAll(/"- ID: ([^"]+\|[^"]+)"/g)].map((match) => match[1].split("|"));
  expect(rows.length).toBeGreaterThan(0);
  for (const row of rows) {
    expect(row).toHaveLength(legend.split(";")[0].split("|").length);
    expect(row[0]).toMatch(/^brainbar-[0-9a-f]{8}-[0-9a-f]{3}$/);
    expect(row[1]).toMatch(/^\d\.\d{4}$/);
  }
});

test("the page does not offer parts of BrainBar that were removed", () => {
  expect(site).not.toMatch(/quick capture|capture flow|keyboard-first capture|graph viewer|zero configuration/i);
});
