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

// The demo runs on a default connection, so every call must be one that connection allows, with what it has.
const demo = read("site/components/pipeline-demo.tsx");
const demoCalls = [...demo.matchAll(/\bcall\(\s*"(\w+)"([\s\S]*?)\);/g)].map((match) => ({ tool: match[1], args: match[2] }));

test("the demo opens the full tool list before it calls a tool outside the default one", () => {
  const core = [...read("brain-bar/Sources/BrainBar/MCPRouter.swift")
    .match(/let coreToolNames: Set<String> = \[([\s\S]*?)\]/)![1].matchAll(/"(\w+)"/g)].map((match) => match[1]);
  expect(core).toContain("brain_search");
  const calls = demoCalls.map((call) => call.tool);
  expect(calls).toContain("brain_store");
  const expanded = calls.indexOf("expand_palette");
  const tooEarly = calls.filter((tool, i) =>
    tool !== "expand_palette" && !core.includes(tool) && (expanded < 0 || i < expanded));
  expect(tooEarly).toEqual([]);
});

test("the demo's store call sends the tags and project that later answers print", () => {
  const store = demoCalls.find((call) => call.tool === "brain_store")!;
  for (const field of ["content", "tags", "project"]) expect(store.args).toContain(`key("${field}")`);
});

test("the demo never uses a session ID, because no answer on the page gives one", () => {
  expect(demo.match(/session_id|sess-\w+/g) ?? []).toEqual([]);
});
