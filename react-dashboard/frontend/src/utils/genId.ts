/**
 * UUID generation with a fallback for insecure contexts.
 *
 * `crypto.randomUUID()` is only exposed in secure contexts (HTTPS, or
 * `http://localhost`/`127.0.0.1`) per the Web Crypto API spec. Any other
 * plain-HTTP origin — a LAN IP, an internal reverse proxy without TLS, a
 * Docker bridge address — throws `TypeError: crypto.randomUUID is not a
 * function`. `crypto.getRandomValues()` has no such restriction, so the
 * fallback below builds an RFC 4122 v4 UUID from it instead of falling back
 * to a non-cryptographic generator like `Math.random()`.
 */
export function genId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}
