import { recordedSamplingCategory } from './recorded-driving-balance';

it.each([
    [' Hairpin ', 'Hairpin'],
    ['TRAFFIC', 'Traffic'],
    ['Warmup', 'Warmup'],
    [undefined, 'Unlabeled'],
    ['Shift up', 'Unlabeled'],
    ['Shifting', 'Unlabeled'],
    ['Cornering', 'Unlabeled'],
])('uses annotation %s as sampling category %s', (label, category) => {
    expect(recordedSamplingCategory(label)).toBe(category);
});
