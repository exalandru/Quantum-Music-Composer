/** Decimal gigabytes, as the file manager and Hugging Face both report them. */
export function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 GB";
  const gb = bytes / 1e9;
  return gb >= 10 ? `${gb.toFixed(1)} GB` : gb >= 0.1 ? `${gb.toFixed(2)} GB` : `${(bytes / 1e6).toFixed(0)} MB`;
}

/** A fraction in [0, 1] for a download, or null when nothing honest can be said. */
export function fraction(bytes: number | undefined, expected: number | undefined): number | null {
  if (!bytes || !expected) return null;
  return Math.min(1, bytes / expected);
}
