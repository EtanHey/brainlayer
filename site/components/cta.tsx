"use client";

import { motion } from "framer-motion";
import { INSTALL_COMMAND } from "@/lib/public-setup";
import { CopyBlock } from "./copy-block";
import { PUBLIC_SITE_STATS } from "@/lib/public-stats";

export function Cta() {
  return (
    <section className="relative overflow-hidden py-24 text-center">
      <div
        className="pointer-events-none absolute bottom-[30%] left-1/2 h-[300px] w-[600px] -translate-x-1/2"
        style={{
          background:
            "radial-gradient(ellipse, rgba(212,149,106,0.06), transparent 70%)",
        }}
      />
      <div className="mx-auto max-w-[960px] px-6">
        <motion.h2
          className="mb-3 font-display text-[clamp(26px,4vw,42px)] font-semibold tracking-tight text-balance"
          initial={{ opacity: 1, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
        >
          Keep the context. Ship faster.
        </motion.h2>
        <motion.p
          className="mb-9 text-[15px] font-light text-text-secondary"
          initial={{ opacity: 1, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, delay: 0.1 }}
        >
          {PUBLIC_SITE_STATS.brainBarMcpTools} MCP tools, one local database,
          and notes the next session can find.
        </motion.p>
        <motion.div
          initial={{ opacity: 1, y: 12 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6, delay: 0.2 }}
        >
          <CopyBlock text={INSTALL_COMMAND} showDollar />
        </motion.div>
      </div>
    </section>
  );
}
