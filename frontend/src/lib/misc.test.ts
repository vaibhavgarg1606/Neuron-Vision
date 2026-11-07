import { describe, expect, it } from 'vitest';
import path from 'path';
import { resolveInside } from './safe-path';
import { MAX_UPLOAD_BYTES, validateImageFile } from './upload-limits';

describe('validateImageFile', () => {
    it('accepts images within the size limit', () => {
        expect(validateImageFile({ type: 'image/png', size: 1024 })).toBeNull();
        expect(validateImageFile({ type: 'image/jpeg', size: MAX_UPLOAD_BYTES })).toBeNull();
    });

    it('rejects non-image types with the original message', () => {
        expect(validateImageFile({ type: 'application/pdf', size: 10 })).toBe('Please select an image file');
        expect(validateImageFile({ type: '', size: 10 })).toBe('Please select an image file');
    });

    it('rejects files over the limit', () => {
        expect(validateImageFile({ type: 'image/png', size: MAX_UPLOAD_BYTES + 1 })).toMatch(/too large/i);
    });
});

describe('resolveInside', () => {
    const base = path.resolve('/srv/app/backend/output');

    it('resolves files inside the base directory', () => {
        expect(resolveInside(base, 'rgb_R.png')).toBe(path.join(base, 'rgb_R.png'));
        expect(resolveInside(base, 'sub/dir/x.png')).toBe(path.join(base, 'sub', 'dir', 'x.png'));
    });

    it('rejects traversal out of the base directory', () => {
        expect(resolveInside(base, '../secret.txt')).toBeNull();
        expect(resolveInside(base, '../../etc/passwd')).toBeNull();
        expect(resolveInside(base, 'a/../../x')).toBeNull();
    });

    it('rejects a sibling directory that merely shares the prefix (the old startsWith bug)', () => {
        expect(resolveInside(base, '../output-private/key.pem')).toBeNull();
        expect(path.join(base, '../output-private/key.pem').startsWith(base)).toBe(true); // what the old check accepted
    });

    it('rejects absolute paths and the base directory itself', () => {
        expect(resolveInside(base, path.resolve('/etc/passwd'))).toBeNull();
        expect(resolveInside(base, '.')).toBeNull();
        expect(resolveInside(base, '')).toBeNull();
    });
});
