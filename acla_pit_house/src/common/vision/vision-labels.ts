const TRACK_LABELS = ['track', 'road', 'asphalt', 'tarmac'];

export function normalizeVisionLabel(label: string | undefined) {
    return label?.trim().toLowerCase().replace(/\s+/g, ' ') ?? '';
}

export function isTrackLabel(label: string | undefined) {
    return TRACK_LABELS.includes(normalizeVisionLabel(label));
}

export function isCarInteriorLabel(label: string | undefined) {
    return normalizeVisionLabel(label) === 'car interior';
}
