import options from 'data/recorded-training-labels.json';

export type RecordedLabelDimension = keyof typeof options;
export type RecordedClipLabels = Partial<Record<RecordedLabelDimension, string>>;
export const RECORDED_LABEL_OPTIONS = options;
export const RECORDED_LABEL_DIMENSIONS = Object.keys(options) as RecordedLabelDimension[];
export const RECORDED_LABEL_TITLES: Record<RecordedLabelDimension, string> = {
    cornerType: 'Corner type', cornerAngle: 'Corner angle', action: 'Action',
};

export function isRecordedClipLabels(value: unknown): value is RecordedClipLabels {
    return !!value && typeof value === 'object' && !Array.isArray(value)
        && Object.entries(value).every(([key, label]) => RECORDED_LABEL_DIMENSIONS.some(dimension =>
            key === dimension && options[dimension].includes(label)));
}

/** A legacy label belongs to exactly one dimension. Structured fields take precedence. */
export function recordedClipLabels(labels?: RecordedClipLabels, legacy?: string | null): RecordedClipLabels {
    const result: RecordedClipLabels = {};
    for (const dimension of RECORDED_LABEL_DIMENSIONS) {
        const name = (labels === undefined ? legacy : labels[dimension])?.trim().toLowerCase();
        const label = name && options[dimension].find(option => option.toLowerCase() === name);
        if (label) result[dimension] = label;
    }
    return result;
}

export const recordedClipLabelValues = (labels?: RecordedClipLabels, legacy?: string | null): string[] =>
    Object.values(recordedClipLabels(labels, legacy));

export const recordedClipLabelText = (labels?: RecordedClipLabels, legacy?: string | null): string =>
    recordedClipLabelValues(labels, legacy).join(' · ') || 'Unlabeled';
