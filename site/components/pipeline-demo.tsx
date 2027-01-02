"use client";

import { useRef, useEffect, useCallback } from "react";
import { useInView } from "framer-motion";
import { PUBLIC_SITE_STATS } from "@/lib/public-stats";
import { PIPELINE_ANSWER, PIPELINE_NOTE } from "@/lib/search-answers";

/* ── Graph data ─────────────────────────────────────────────── */

interface Node {
  id: string;
  x: number;
  y: number;
  r: number;
  label: string;
  color: string;
}

const nodes: Node[] = [
  { id: "auth", x: 160, y: 60, r: 8, label: "auth", color: "#8B5CF6" },
  {
    id: "extract",
    x: 90,
    y: 130,
    r: 10,
    label: "extraction",
    color: "#8B5CF6",
  },
  { id: "6pm", x: 240, y: 110, r: 7, label: "6pm-mini", color: "#d4956a" },
  { id: "twin", x: 140, y: 200, r: 9, label: "twin-primary", color: "#8B5CF6" },
  { id: "decision", x: 60, y: 60, r: 6, label: "decision", color: "#d4956a" },
  { id: "convex", x: 250, y: 200, r: 7, label: "convex", color: "#5eead4" },
  { id: "session", x: 50, y: 190, r: 5, label: "session", color: "#5eead4" },
  { id: "broker", x: 200, y: 250, r: 6, label: "broker", color: "#8B5CF6" },
  { id: "slot", x: 100, y: 260, r: 5, label: "slot-confirm", color: "#d4956a" },
];

const edges: [string, string][] = [
  ["extract", "twin"],
  ["extract", "auth"],
  ["twin", "6pm"],
  ["decision", "extract"],
  ["6pm", "convex"],
  ["auth", "6pm"],
  ["twin", "broker"],
  ["session", "extract"],
  ["broker", "slot"],
  ["convex", "twin"],
  ["decision", "auth"],
];

/* ── Helpers ────────────────────────────────────────────────── */

interface Run {
  cancelled: boolean;
  timers: Set<ReturnType<typeof setTimeout>>;
}

const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

// Color span builders
const tool = (s: string) => `<span class="dt-tool">${s}</span>`;
const str = (s: string) => `<span class="dt-str">${s}</span>`;
const num = (s: string) => `<span class="dt-num">${s}</span>`;
const dim = (s: string) => `<span class="dt-dim">${s}</span>`;
const key = (s: string) => `<span class="dt-key">${s}</span>`;
const bdr = (s: string) => `<span class="dt-border">${s}</span>`;
const body = (s: string) => `<span class="dt-body">${s}</span>`;
const tag = (s: string) => `<span class="dt-tag">${s}</span>`;

/* ── Component ──────────────────────────────────────────────── */

export function PipelineDemo() {
  const sectionRef = useRef<HTMLDivElement>(null);
  const terminalRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const layoutRef = useRef<HTMLDivElement>(null);
  const sessionLabelRef = useRef<HTMLSpanElement>(null);
  const sessionProjectRef = useRef<HTMLSpanElement>(null);
  const entityCountRef = useRef<HTMLSpanElement>(null);
  const dsChunksRef = useRef<HTMLSpanElement>(null);
  const dsToolRef = useRef<HTMLSpanElement>(null);
  const dsStatusRef = useRef<HTMLSpanElement>(null);

  const isInView = useInView(sectionRef, { once: true, margin: "-80px" });

  /* ── Imperative animation engine ───────────────────────── */

  const runAnimation = useCallback(async (run: Run) => {
    const t = terminalRef.current;
    const s = svgRef.current;
    const l = layoutRef.current;
    if (!t || !s || !l) return;
    // Non-null bindings for use in nested closures
    const terminal: HTMLDivElement = t;
    const svg: SVGSVGElement = s;
    const layout: HTMLDivElement = l;

    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;

    // Every timer is kept on the run, so leaving the demo can clear it.
    function later(fn: () => void, ms: number) {
      const timer = setTimeout(() => {
        run.timers.delete(timer);
        fn();
      }, ms);
      run.timers.add(timer);
    }

    async function pause(ms: number) {
      await (reducedMotion ? null : new Promise<void>((done) => later(done, ms)));
      if (run.cancelled) await new Promise(() => {}); // the demo was left: go no further
    }

    function append(html: string, kind = "") {
      const span = document.createElement("span");
      span.className = "dt-line " + kind;
      span.innerHTML = html;
      terminal.appendChild(span);
    }

    function gap() {
      append("", "dt-gap");
    }

    // With reduced motion nothing is cleared: all stages stay as one transcript.
    function nextStage(label: string, project: string, toolName: string, status: string) {
      if (!reducedMotion) terminal.innerHTML = "";
      else if (terminal.childElementCount > 0) append("", "dt-stage");
      if (sessionLabelRef.current)
        sessionLabelRef.current.textContent = reducedMotion ? "Session 1, then session 2" : label;
      if (sessionProjectRef.current)
        sessionProjectRef.current.textContent = reducedMotion ? "" : project;
      updateStats(null, toolName, status);
    }

    function call(name: string, ...args: string[]) {
      append(dim("⏺") + " " + tool(name) + dim(" (MCP)") + "(" + args.join(", ") + ")", "dt-call");
    }

    function answer(...lines: string[]) {
      lines.forEach((line, i) => append((i === 0 ? '  <span class="answer-hook">⎿</span>  ' : "     ") + line, "dt-answer"));
    }

    async function typeIn(text: string, speed = 30) {
      append("", "dt-user");
      const span = terminal.lastElementChild!;
      if (!reducedMotion) {
        for (let i = 0; i <= text.length; i++) {
          span.innerHTML = esc(text.slice(0, i)) + '<span class="dt-cursor"></span>';
          await pause(speed + Math.random() * speed * 0.5);
        }
        await pause(200);
      }
      span.textContent = text;
    }

    function resetGraph() {
      svg.innerHTML = "";
      edges.forEach(([from, to], i) => {
        const a = nodes.find((n) => n.id === from)!;
        const b = nodes.find((n) => n.id === to)!;
        const line = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "line",
        );
        line.setAttribute("x1", String(a.x));
        line.setAttribute("y1", String(a.y));
        line.setAttribute("x2", String(b.x));
        line.setAttribute("y2", String(b.y));
        line.setAttribute("stroke", "#8B5CF6");
        line.setAttribute("stroke-width", "1");
        line.setAttribute("stroke-opacity", "0.12");
        line.classList.add("kg-edge");
        line.id = "edge-" + i;
        svg.appendChild(line);
      });
      nodes.forEach((n) => {
        const c = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "circle",
        );
        c.setAttribute("cx", String(n.x));
        c.setAttribute("cy", String(n.y));
        c.setAttribute("r", String(n.r));
        c.setAttribute("fill", n.color);
        c.setAttribute("opacity", "0");
        c.classList.add("kg-node");
        c.id = "node-" + n.id;
        svg.appendChild(c);

        const t = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "text",
        );
        t.setAttribute("x", String(n.x));
        t.setAttribute("y", String(n.y + n.r + 12));
        t.classList.add("kg-label");
        t.id = "label-" + n.id;
        t.textContent = n.label;
        svg.appendChild(t);
      });
    }

    function showNode(id: string) {
      const node = document.getElementById("node-" + id);
      if (!node) return;
      node.style.opacity = "1";
      node.classList.add("visible");
      const label = document.getElementById("label-" + id);
      if (label) label.classList.add("visible");
    }

    function highlightNode(id: string) {
      if (reducedMotion) return;
      const node = document.getElementById("node-" + id);
      if (!node) return;
      const orig = node.getAttribute("fill")!;
      node.setAttribute("fill", "#e8b090");
      node.setAttribute("r", String(parseFloat(node.getAttribute("r")!) + 3));
      later(() => {
        node.setAttribute("fill", orig);
        node.setAttribute("r", String(parseFloat(node.getAttribute("r")!) - 3));
      }, 2000);
    }

    function drawEdge(idx: number) {
      const e = document.getElementById("edge-" + idx);
      if (e) {
        e.setAttribute("stroke-opacity", "0.4");
        e.classList.add("drawn");
      }
    }

    let baseChunks = PUBLIC_SITE_STATS.knowledgeChunks;

    function updateStats(
      chunks: number | null,
      toolName: string | null,
      status: string | null,
    ) {
      if (chunks !== null && dsChunksRef.current)
        dsChunksRef.current.textContent = chunks.toLocaleString("en-US");
      if (toolName !== null && dsToolRef.current)
        dsToolRef.current.textContent = toolName;
      if (status !== null && dsStatusRef.current)
        dsStatusRef.current.textContent = status;
    }

    function setEntityCount(n: string | number) {
      if (entityCountRef.current)
        entityCountRef.current.textContent = n + " entities";
    }

    /* ── Run one full cycle ────────────────────────────── */

    async function runCycle() {
      terminal.innerHTML = "";
      resetGraph();
      baseChunks++;

      // The graph is there before the session starts. Search and digest light up what they use.
      nodes.forEach((n) => showNode(n.id));
      edges.forEach((_, i) => drawEdge(i));
      setEntityCount(nodes.length);

      // Stage 1: store a decision
      nextStage("Session 1, storing", "6pm-mini", "brain_store", "storing");
      append(dim("$") + " " + body("Claude Code, 6pm-mini project"));
      gap();
      await pause(500);

      await typeIn("Store this architecture decision.", 30);
      gap();
      await pause(300);

      // The answer prints these tags, and the later search prints this project.
      call(
        "brain_store",
        key("content") + ": " + str(`"${PIPELINE_NOTE}"`),
        key("tags") + ": [" + str('"decision"') + ", " + str('"6pm"') + "]",
        key("importance") + ": " + num("8"),
        key("project") + ": " + str('"6pm-mini"'),
      );
      gap();
      await pause(700);

      answer(
        body("✔ STORED → ") + str("brainbar-a4f82c19-3d7") + body(" ─ new memory written [tags: ") +
          tag("decision") + body(", ") + tag("6pm") + body("]. Nothing further to do."),
      );
      updateStats(baseChunks, null, "stored");
      await pause(3500);

      // Stage 2: a new session finds it
      nextStage("Session 2, searching", "another project", "brain_search", "searching");
      append(dim("$") + " " + body("New session, another project"));
      gap();
      await pause(500);

      await typeIn("What approach did we use for extraction?", 28);
      gap();
      await pause(300);

      call("brain_search", key("query") + ": " + str('"extraction architecture"'));
      gap();
      await pause(500);

      highlightNode("extract");
      highlightNode("twin");
      answer(...PIPELINE_ANSWER.map((line) => (line.startsWith("P: ") ? str : body)(esc(line))));
      updateStats(null, null, "found");
      await pause(3500);

      // Stage 3: open the note by the ID the search returned
      nextStage("Session 2, opening the note", "another project", "brain_expand", "opening");
      await typeIn("Open that note.", 28);
      gap();
      await pause(300);

      call("brain_expand", key("chunk_id") + ": " + str('"brainbar-a4f82c19-3d7"'));
      gap();
      await pause(400);

      answer(
        bdr("┌─") + body(" brain_expand: brainbar-a4f82c19-3d7"),
        bdr("├─") + body(" Target"),
        bdr("│") + " " + str(PIPELINE_NOTE),
        bdr("└─"),
      );
      updateStats(null, null, "opened");
      highlightNode("decision");
      await pause(3000);

      // Stage 4: brain_digest is outside the default tools, so the session asks for all of them first
      nextStage("Session 2, digesting", "another project", "expand_palette", "opening tools");
      await typeIn("Digest this architecture doc.", 28);
      gap();
      await pause(300);

      call("expand_palette");
      gap();
      await pause(400);
      answer(body("Expanded BrainLayer tool palette."));
      gap();
      await pause(900);

      updateStats(null, "brain_digest", "digesting");
      call("brain_digest", key("content") + ": " + str('"<2400 words>"'));
      gap();
      await pause(700);

      answer(
        bdr("┌─") + body(" brain_digest (digest)"),
        bdr("│") + body(" Chunks: ") + num("1") + body("  Entities: ") + num("3") + body("  Relations: ") + num("0"),
        bdr("└─"),
      );
      highlightNode("auth");
      highlightNode("convex");
      highlightNode("broker");
      baseChunks++;
      updateStats(baseChunks, null, "digested");
      await pause(3000);

      updateStats(null, null, "idle");
      await pause(1500);
    }

    /* ── Animation loop ───────────────────────────────── */

    do {
      layout.style.opacity = "1";
      await runCycle();
      if (reducedMotion) return;
      layout.style.opacity = "0.15";
      await pause(1200);
    } while (true);
  }, []);

  useEffect(() => {
    if (!isInView) return;
    const run: Run = { cancelled: false, timers: new Set() };
    runAnimation(run);
    return () => {
      run.cancelled = true;
      run.timers.forEach(clearTimeout);
    };
  }, [isInView, runAnimation]);

  return (
    <section id="demo" className="py-24" ref={sectionRef}>
      <div className="mx-auto max-w-[1120px] px-6">
        <div className="mb-3 text-center text-[11px] font-medium uppercase tracking-[0.12em] text-accent">
          See it work
        </div>
        <h2 className="mx-auto mb-4 max-w-[680px] text-center font-display text-[clamp(26px,3.8vw,40px)] font-semibold leading-tight tracking-tight text-balance">
          The memory pipeline in action
        </h2>
        <p className="mx-auto mb-14 max-w-[720px] text-center text-[15px] leading-relaxed font-light text-text-secondary">
          An example run: store a decision, find it from another session, open
          the note in full, and digest a document.
        </p>

        <div
          data-in-view={isInView}
          className="demo-frame relative mx-auto max-w-[920px] overflow-hidden rounded-2xl border border-white/[0.06] bg-[#0c0c0e] shadow-[0_0_80px_rgba(212,149,106,0.04)]"
        >
          {/* Title bar */}
          <div className="flex items-center gap-[7px] border-b border-white/[0.05] bg-white/[0.03] px-[18px] py-3.5">
            <div className="h-[11px] w-[11px] rounded-full bg-[#ff5f57]" />
            <div className="h-[11px] w-[11px] rounded-full bg-[#febc2e]" />
            <div className="h-[11px] w-[11px] rounded-full bg-[#28c840]" />
            <span className="ml-2.5 font-mono text-xs text-text-dim">
              brainlayer &mdash; memory pipeline
            </span>
          </div>

          {/* Split pane layout */}
          <div
            ref={layoutRef}
            className="flex min-h-[360px] flex-col transition-opacity duration-600 md:flex-row"
          >
            {/* Left: Terminal pane */}
            <div className="flex min-w-0 flex-[0_0_58%] flex-col border-b border-white/[0.05] md:border-r md:border-b-0">
              <div className="flex items-center justify-between border-b border-white/[0.04] px-4 py-2 font-mono text-[11px] text-text-dim">
                <span
                  ref={sessionLabelRef}
                  className="font-medium text-text-secondary"
                >
                  Session 1, storing
                </span>
                <span ref={sessionProjectRef} className="text-text-dim">
                  6pm-mini
                </span>
              </div>
              <div
                ref={terminalRef}
                role="region"
                aria-label="Pipeline demo output"
                className="demo-terminal min-h-[384px] min-w-0 flex-1 overflow-hidden md:min-h-0 px-[18px] py-4 font-mono text-[12.5px] leading-[1.8]"
              />
            </div>

            {/* Right: Knowledge graph pane */}
            <div className="flex min-h-[240px] flex-1 flex-col items-center justify-center">
              <div className="flex w-full items-center justify-between border-b border-white/[0.04] px-4 py-2 font-mono text-[11px] text-text-dim">
                <span className="font-medium text-text-secondary">
                  Knowledge Graph
                </span>
                <span ref={entityCountRef}>0 entities</span>
              </div>
              <div className="relative flex-1 w-full p-5">
                <svg
                  ref={svgRef}
                  viewBox="0 0 320 280"
                  className="h-full w-full"
                />
              </div>
            </div>
          </div>

          {/* Stats bar */}
          <div className="flex flex-wrap gap-x-6 gap-y-1 border-t border-white/[0.05] bg-white/[0.02] px-[18px] py-2.5 font-mono text-[11px] text-text-dim">
            <span>
              <span className="mr-1">chunks</span>
              <span ref={dsChunksRef} className="font-medium text-teal">
                {PUBLIC_SITE_STATS.knowledgeChunks.toLocaleString("en-US")}
              </span>
            </span>
            <span>
              <span className="mr-1">entities</span>
              <span className="font-medium text-teal">
                {PUBLIC_SITE_STATS.knowledgeGraphEntities.toLocaleString(
                  "en-US",
                )}
              </span>
            </span>
            <span>
              <span className="mr-1">tool</span>
              <span ref={dsToolRef} className="font-medium text-teal">
                brain_store
              </span>
            </span>
            <span>
              <span className="mr-1">pipeline</span>
              <span ref={dsStatusRef} className="font-medium text-teal">
                idle
              </span>
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
