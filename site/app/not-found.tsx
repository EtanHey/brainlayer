import Link from "next/link";

export default function NotFound() {
  return (
    <main className="mx-auto max-w-[960px] px-6 pt-32 text-center">
      <h1 className="mb-6 font-display text-4xl font-bold">Page not found</h1>
      <Link
        href="/"
        className="rounded text-accent underline underline-offset-4 hover:text-accent-bright focus-visible:ring-2 focus-visible:ring-accent"
      >
        Return to BrainLayer
      </Link>
    </main>
  );
}
