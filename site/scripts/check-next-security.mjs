import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// 16.5.2 is the first release that fixes the eight Next.js advisories of 15 Dec 2026
// (GHSA-7v27-pfr2-q832, GHSA-8887-pcm3-cj28, GHSA-88fg-wmqf-r2vf, GHSA-rq6j-fh97-5944,
// GHSA-4f2j-f7g9-g3gf, GHSA-ccxq-p9j9-rxm5, GHSA-v3w4-h9c5-whmh, GHSA-v7pf-f7p7-pj9g),
// which affect 16.0.0 to 16.5.1. The 16.4 line has no fix.
const minimum = [16, 5, 2];
const floor = minimum.join(".");
const manifest = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
const lock = readFileSync(new URL("../bun.lock", import.meta.url), "utf8");
// Bun records each resolved package as a one-line array, including nested copies.
// @next/safe-image-optimization and its platform builds (dependencies since 16.5) have their own
// version line, so they are not checked here. Exact names, from Next 16.5.3's lock entries.
const ownVersionLine = new Set([
  "@next/safe-image-optimization",
  ...[
    "darwin-arm64",
    "darwin-x64",
    "freebsd-wasm",
    "linux-arm64-gnu",
    "linux-arm64-musl",
    "linux-riscv64-gnu",
    "linux-x64-gnu",
    "linux-x64-musl",
    "webcontainers-wasm",
    "win32-arm64-msvc",
    "win32-x64-msvc",
  ].map((platform) => `@next/safe-image-optimization-${platform}`),
]);
const resolved = [...lock.matchAll(/^\s*"[^"]+":\s*\["((?:next|eslint-config-next|@next\/[^@"]+)@([^"]+))"/gm)].filter(
  ([, spec]) => !ownVersionLine.has(spec.slice(0, spec.lastIndexOf("@"))),
);
assert(resolved.some(([, spec]) => spec.startsWith("next@")), "No resolved next package in bun.lock");
assert(resolved.some(([, spec]) => spec.startsWith("eslint-config-next@")), "No resolved eslint-config-next package in bun.lock");

for (const [, spec, version] of resolved) {
  assert(/^\d+\.\d+\.\d+$/.test(version), `Expected a stable version: ${spec}`);
  const parts = version.split(".").map(Number);
  const comparison = parts.map((part, index) => part - minimum[index]).find((part) => part !== 0) ?? 0;
  assert(comparison >= 0, `${spec} is below the security floor ${floor}`);
  assert.equal(version, manifest.dependencies.next, `${spec} must match the declared next version`);
}
assert.equal(manifest.devDependencies["eslint-config-next"], manifest.dependencies.next);
console.log(`Next security guard passed: ${resolved.length} resolved Next packages at ${manifest.dependencies.next} (minimum ${floor}).`);
