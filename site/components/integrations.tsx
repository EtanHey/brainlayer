"use client";

import { motion } from "framer-motion";
import Image from "next/image";
import { SETUP_STEPS } from "@/lib/public-setup";
import { CopyBlock } from "./copy-block";

const logos = [
  { name: "Claude Code", src: "/logos/claude.svg" },
  { name: "Cursor", src: "/logos/cursor.svg" },
  { name: "Zed", src: "/logos/zed.svg" },
  { name: "VS Code", src: "/logos/vscode.svg" },
  { name: "Codex", src: "/logos/openai.svg" },
  { name: "Kiro", src: "/logos/kiro.svg" },
  { name: "Gemini CLI", src: "/logos/gemini.svg" },
];

export function Integrations() {
  return (
    <section className="py-20 text-center">
      <div className="mx-auto max-w-[960px] px-6">
        <div className="mb-3 text-[11px] font-medium uppercase tracking-[0.12em] text-accent">
          Works with
        </div>
        <h2 className="mb-12 font-display text-[clamp(26px,3.5vw,36px)] font-semibold leading-tight tracking-tight text-balance">
          Any MCP client on your Mac
        </h2>

        <motion.div
          className="mb-16 flex flex-wrap justify-center gap-10"
          initial={{ opacity: 1, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
        >
          {logos.map((logo) => (
            <div
              key={logo.name}
              className="group flex flex-col items-center gap-2.5 transition-transform hover:-translate-y-[3px]"
            >
              <div className="flex h-[52px] w-[52px] items-center justify-center rounded-xl border border-border bg-bg-card p-[11px] transition-colors group-hover:border-border-hover">
                <Image
                  src={logo.src}
                  alt={logo.name}
                  width={30}
                  height={30}
                  className="h-full w-full object-contain"
                />
              </div>
              <span className="text-xs text-text-dim transition-colors group-hover:text-text-secondary">
                {logo.name}
              </span>
            </div>
          ))}
        </motion.div>

        <div id="setup" className="mb-3 scroll-mt-24 text-[11px] font-medium uppercase tracking-[0.12em] text-accent">
          Getting started
        </div>
        <h2 className="mb-12 font-display text-[clamp(26px,3.5vw,36px)] font-semibold leading-tight tracking-tight text-balance">
          Three steps
        </h2>

        <motion.div
          className="mx-auto grid max-w-[780px] grid-cols-1 gap-6 md:grid-cols-3 md:gap-y-2.5"
          initial={{ opacity: 1, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
        >
          {SETUP_STEPS.map((step) => (
            // The three steps share their rows, so the command boxes line up.
            <div
              key={step.num}
              className="flex flex-col gap-2.5 text-left md:row-span-4 md:grid md:grid-rows-subgrid"
            >
              <div className="font-mono text-[13px] font-medium text-accent">
                {step.num}
              </div>
              <p className="text-sm font-light text-text-secondary">
                {step.text}
              </p>
              <div className="flex flex-col gap-2.5 md:row-span-2 md:grid md:grid-rows-subgrid">
                {step.cmds.map((cmd) => (
                  <CopyBlock key={cmd} text={cmd} fullWidth />
                ))}
              </div>
            </div>
          ))}
        </motion.div>

        <p className="mx-auto mt-8 max-w-[680px] text-sm leading-relaxed font-light text-text-secondary">
          For a Mac with Homebrew. Without Claude Code sessions, leave out{" "}
          <code className="text-xs text-accent">brainlayer index</code>. Then{" "}
          <a
            href="https://etanhey.github.io/brainlayer/quickstart/#connect-to-your-editor"
            className="text-accent underline underline-offset-4 transition-colors hover:text-accent-bright"
          >
            add BrainLayer to your MCP client
          </a>
          . To index new sessions as they happen, also set up the{" "}
          <a
            href="https://etanhey.github.io/brainlayer/quickstart/#background-jobs"
            className="text-accent underline underline-offset-4 transition-colors hover:text-accent-bright"
          >
            background jobs
          </a>
          .
        </p>
      </div>
    </section>
  );
}
