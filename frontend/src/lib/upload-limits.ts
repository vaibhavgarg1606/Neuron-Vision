/** Client-side upload limits. The backend enforces the same limits authoritatively (NV_UPLOAD_MAX_BYTES). */
export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

export const MAX_UPLOAD_LABEL = '10MB';

/** Returns a user-facing message when the file must not be uploaded, otherwise null. */
export function validateImageFile(file: Pick<File, 'type' | 'size'>): string | null {
    if (!file.type.startsWith('image/')) {
        return 'Please select an image file';
    }
    if (file.size > MAX_UPLOAD_BYTES) {
        return `Image is too large (maximum ${MAX_UPLOAD_LABEL})`;
    }
    return null;
}
