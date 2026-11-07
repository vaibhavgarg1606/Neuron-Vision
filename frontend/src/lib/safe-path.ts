import path from 'path';

/**
 * Resolves `relativePath` inside `baseDir`, or returns null when the result would escape it.
 * Compares path segments (via `path.relative`), so a sibling such as `<base>-secret` does not pass a plain prefix check.
 */
export function resolveInside(baseDir: string, relativePath: string): string | null {
    const base = path.resolve(baseDir);
    const full = path.resolve(base, relativePath);
    const rel = path.relative(base, full);
    if (rel === '' || rel.startsWith('..') || path.isAbsolute(rel)) {
        return null;
    }
    return full;
}
