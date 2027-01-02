// Invented notes in the format brain_search returns (TextFormatter.swift, compact detail).
// tests/public_site_claims.test.ts compares the shape with the formatter.
export const SEARCH_LEGEND =
  "ID|score|project|date|source; S=summary P=preview";

export const PASSKEY_ANSWER = [
  '## "passkey login decision" 2/2',
  SEARCH_LEGEND,
  "- ID: brainbar-5e2b71c4-9fd|0.0358|myproject|2026-11-18|brainbar-store",
  "P: Passkeys replace passwords for login. Password resets caused most support tickets.",
  "- ID: brainbar-c82d9107-3be|0.0297|myproject|2026-11-16|brainbar-store",
  "P: Keep email links as the fallback for devices without passkeys.",
];

export const DATE_ANSWER = [
  '## "date format decision" 1/1',
  SEARCH_LEGEND,
  "- ID: brainbar-e12c44a0-71d|0.0341|another-project|2026-11-20|brainbar-store",
  "P: Store dates as ISO 8601 in UTC. Convert to local time only in the interface.",
];

// The note the pipeline demo stores, finds and opens. It is shorter than a preview's 200 characters.
export const PIPELINE_NOTE =
  "Chose twin-primary extraction over broker-primary. Twins extract during the conversation.";

export const PIPELINE_ANSWER = [
  '## "extraction architecture" 1/1',
  SEARCH_LEGEND,
  "- ID: brainbar-a4f82c19-3d7|0.0312|6pm-mini|2026-11-14|brainbar-store",
  `P: ${PIPELINE_NOTE}`,
];
