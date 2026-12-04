// Node 26 exposes an experimental, non-functional global `localStorage` /
// `sessionStorage` that shadows jsdom's. If the global is unusable, install a
// real in-memory Storage so tests behave the same on every Node version.
class MemoryStorage implements Storage {
  private store = new Map<string, string>();
  get length(): number {
    return this.store.size;
  }
  clear(): void {
    this.store.clear();
  }
  getItem(key: string): string | null {
    return this.store.has(String(key)) ? (this.store.get(String(key)) as string) : null;
  }
  key(index: number): string | null {
    return Array.from(this.store.keys())[index] ?? null;
  }
  removeItem(key: string): void {
    this.store.delete(String(key));
  }
  setItem(key: string, value: string): void {
    this.store.set(String(key), String(value));
  }
  [name: string]: unknown;
}

function isFunctional(name: 'localStorage' | 'sessionStorage'): boolean {
  try {
    const s = (globalThis as Record<string, unknown>)[name] as Storage | undefined;
    if (!s || typeof s.setItem !== 'function') return false;
    s.setItem('__probe__', '1');
    const ok = s.getItem('__probe__') === '1';
    s.removeItem('__probe__');
    return ok;
  } catch {
    return false;
  }
}

for (const name of ['localStorage', 'sessionStorage'] as const) {
  if (isFunctional(name)) continue;
  const impl = new MemoryStorage();
  for (const target of [globalThis, typeof window !== 'undefined' ? window : undefined]) {
    if (!target) continue;
    Object.defineProperty(target, name, { value: impl, configurable: true, writable: true });
  }
}
