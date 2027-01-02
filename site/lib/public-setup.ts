// The README's Quick Start, in its order. tests/public_site_claims.test.ts compares the two.
export const INSTALL_COMMAND = "brew install etanhey/layers/brainlayer";

export const SETUP_STEPS = [
  {
    num: "01",
    text: "Install BrainLayer and write its settings file",
    cmds: [INSTALL_COMMAND, "brainlayer setup"],
  },
  {
    num: "02",
    text: "Create the memory store and index your Claude Code sessions",
    cmds: ["brainlayer bootstrap-db", "brainlayer index"],
  },
  {
    num: "03",
    text: "Install BrainBar, the app that serves agents, and start it",
    cmds: [
      "brew install --cask etanhey/layers/brainbar",
      "brainlayer brainbar activate",
    ],
  },
] as const;
