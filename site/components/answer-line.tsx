/** One line of a brain_search answer, coloured by its part of the format. */
export function AnswerLine({ text, first }: { text: string; first: boolean }) {
  return (
    <span className={`block pl-[5ch] -indent-[5ch] text-text-dim ${first ? "mt-3" : ""}`}>
      {first ? <>{"  "}<span className="answer-hook">⎿</span>{"  "}</> : "     "}
      <AnswerText text={text} />
    </span>
  );
}

function AnswerText({ text }: { text: string }) {
  if (text.startsWith("## ")) return <span className="text-[#d8c1af]">{text}</span>;
  if (text.startsWith("P: ")) return <span className="text-accent-bright">{text}</span>;

  const row = text.match(/^(- ID: )([^|]+)\|([^|]+)(\|.*)$/);
  if (!row) return text;
  const [, label, id, score, rest] = row;
  return (
    <>
      {label}
      <span className="text-accent">{id}</span>|
      <span className="font-medium text-[#ad91ff]">{score}</span>
      <span className="text-text-secondary">{rest}</span>
    </>
  );
}
