import { RECORDED_SAMPLING_CATEGORIES, UNLABELED_RECORDED_SAMPLING_CATEGORY,
    type RecordedSamplingCategory } from './driving-model-config';

const normalize = (label: string | undefined) => label?.trim().toLowerCase() ?? '';
const categoriesByLabel = new Map(RECORDED_SAMPLING_CATEGORIES.map((category) => [normalize(category), category] as const));
export const recordedSamplingCategory = (label?: string): RecordedSamplingCategory =>
    categoriesByLabel.get(normalize(label)) ?? UNLABELED_RECORDED_SAMPLING_CATEGORY;
