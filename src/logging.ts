/**
 * Minimal structural logger so the adapter logs through `ctx.logger` in production
 * and through a capturing stub in tests. Low-frequency, redacted, structured lines only.
 */
export interface AgyLogger {
  info(...args: unknown[]): void;
  warn(...args: unknown[]): void;
  error(...args: unknown[]): void;
}

export const noopLogger: AgyLogger = {
  info() {},
  warn() {},
  error() {},
};

const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
const SECRET_RE = /\b(?:ya29\.[A-Za-z0-9._-]+|AIza[A-Za-z0-9._-]+|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]+|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b/g;

/** Redact e-mail addresses and credential-shaped tokens before any text reaches logs or DSH errors. */
export function redactSensitive(text: string): string {
  return text.replace(EMAIL_RE, '<email>').replace(SECRET_RE, '<redacted>');
}

/** Message of a thrown value, for log lines that would otherwise repeat this ternary at every catch. */
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Short, redacted stderr tail for fatal-close diagnostics. */
export function summarizeStderr(tail: string, maxChars = 400): string {
  return redactSensitive(tail.trim().slice(-maxChars));
}
