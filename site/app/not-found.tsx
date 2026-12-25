import Link from "next/link";

export default function NotFound() {
  return (
    <main className="flex min-h-dvh flex-col items-center justify-center px-6 text-center">
      <h1 className="mb-6 font-display text-4xl font-bold">Page not found</h1>
      <Link
        href="/"
        className="rounded text-accent underline underline-offset-4 hover:text-accent-bright"
      >
        Return to BrainLayer
      </Link>
    </main>
  );
}
