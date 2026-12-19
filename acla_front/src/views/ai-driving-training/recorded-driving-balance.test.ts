import { emptyRecordedSamplingWeights, RECORDED_SAMPLING_CATEGORIES } from './driving-model-config';
import { recordedTrainingRandom } from './driving-recorded-random';
import { eligibleRecordedSamples, interleaveRecordedSamples, recordedLabelBalance, recordedSamplingCategory } from './recorded-driving-balance';
import type { RecordedClipOutcome } from './recorded-driving-session';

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

const weights = { ...emptyRecordedSamplingWeights(), Warmup: 75, Traffic: 25 };
function plans(clipId: string, count: number, clipOutcome?: RecordedClipOutcome, category = 'Warmup') {
    return Array.from({ length: count }, (_, index) => ({ index, category, clipId, clipOutcome }));
}
const mixed = [
    ...plans('long', 11, 'success'), ...plans('short', 3, 'success'), ...plans('failed', 2, 'failed'),
    ...plans('excluded', 5, 'failed', 'Pit entry'), ...plans('unknown', 4),
];

it('counts distinct clips and available plans separately from eligible plans before any sampling', () => {
    const balance = recordedLabelBalance(mixed, eligibleRecordedSamples(mixed, weights, 100), weights);
    expect(balance.map(row => row.category)).toEqual(RECORDED_SAMPLING_CATEGORIES);
    expect(balance).toEqual(expect.arrayContaining([
        { category: 'Warmup', clips: 4, samples: 20, eligible: 14, status: 'ok' },
        { category: 'Traffic', clips: 0, samples: 0, eligible: 0, status: 'missing' },
        { category: 'Pit entry', clips: 1, samples: 5, eligible: 0, status: 'excluded' },
    ]));
});

it.each([[0, 'missing'], [1, 'low'], [2, 'ok'], [4, 'ok']] as const)(
    'compares %i eligible plans to half the largest eligible count', (count, status) => {
        const candidates = [...plans('a', 4), ...plans('b', count, undefined, 'Traffic'), ...plans('c', 100, undefined, 'Pit entry')];
        const balance = recordedLabelBalance(candidates, eligibleRecordedSamples(candidates, weights, 50), weights);
        expect(balance.find(row => row.category === 'Traffic')?.status).toBe(status);
        expect(balance.find(row => row.category === 'Warmup')?.status).toBe('ok');
    },
);

it('samples the requested outcome mix reproducibly across batches, even for clips of very different lengths', () => {
    const draw = (seed: number) => Array.from(interleaveRecordedSamples(mixed, weights, recordedTrainingRandom(seed, 'batches'), 25));
    const ordered = draw(42);
    expect(ordered).toEqual(draw(42));
    expect(ordered).not.toEqual(draw(43));
    expect(eligibleRecordedSamples(mixed, weights, 25)).toHaveLength(16);
    expect(ordered).toHaveLength(16);
    for (let offset = 0; offset < ordered.length; offset += 4) {
        const batch = ordered.slice(offset, offset + 4);
        expect(batch.filter(sample => sample.clipOutcome === 'success')).toHaveLength(1);
        expect(batch.filter(sample => sample.clipId === 'failed')).toHaveLength(3);
    }
    expect(ordered.filter(sample => sample.clipId === 'short')).toHaveLength(2);
    expect(ordered.filter(sample => sample.clipId === 'long')).toHaveLength(2);
    expect(ordered.filter(sample => sample.clipId === 'failed' && sample.index === 0)).toHaveLength(6);
});

it('interleaves label weights independently within each outcome', () => {
    const samples = (['success', 'failed'] as const).flatMap(outcome =>
        [...plans('a', 10, outcome), ...plans('b', 10, outcome, 'Traffic')]);
    const batch = Array.from(interleaveRecordedSamples(samples, weights, () => 0, 50)).slice(0, 8);
    for (const outcome of ['success', 'failed']) {
        const selected = batch.filter(sample => sample.clipOutcome === outcome);
        expect(selected.filter(sample => sample.category === 'Warmup')).toHaveLength(3);
        expect(selected.filter(sample => sample.category === 'Traffic')).toHaveLength(1);
    }
});

it('carries fractional draws from one small epoch into the next', () => {
    const pair = [...plans('success', 1, 'success'), ...plans('failed', 1, 'failed')];
    const run = Array.from({ length: 10 }, (_, epoch) =>
        Array.from(interleaveRecordedSamples(pair, weights, () => 0, 95, epoch))).flat();
    expect(run.filter(sample => sample.clipOutcome === 'success')).toHaveLength(19);
    expect(run.filter(sample => sample.clipOutcome === 'failed')).toHaveLength(1);
});

it.each([0, 100])('excludes clips of the other outcome at %i percent success', percent => {
    const selected = mixed.filter(sample => sample.category === 'Warmup' && sample.clipOutcome === (percent ? 'success' : 'failed'));
    const draw = (samples: typeof mixed) => Array.from(interleaveRecordedSamples(samples, weights, () => 0, percent));
    expect(eligibleRecordedSamples(mixed, weights, percent)).toEqual(selected);
    expect(draw(mixed)).toEqual(draw(selected));
    expect(new Set(draw(mixed))).toEqual(new Set(selected));
});

it('keeps legacy footage neutral only at the default mix and reports a missing requested outcome', () => {
    const legacy = plans('old', 5);
    expect(new Set(Array.from(interleaveRecordedSamples(legacy, weights, () => 0, 50)))).toEqual(new Set(legacy));
    expect(() => eligibleRecordedSamples(legacy, weights, 60)).toThrow(/Label the clips/);
    const success = plans('good', 5, 'success');
    expect(() => eligibleRecordedSamples([...success, ...legacy], weights, 50)).toThrow(/No eligible failed clips/);
    expect(() => eligibleRecordedSamples([...success, ...plans('excluded', 3, 'failed', 'Pit entry')], weights, 30))
        .toThrow(/adjust the label weights/);
    expect(() => eligibleRecordedSamples(plans('bad', 2, 'failed'), weights, 100)).toThrow(/No eligible success clips/);
});

it.each([NaN, -1, 35.5, 101])('rejects an invalid success percentage of %s', value => {
    expect(() => eligibleRecordedSamples(mixed, weights, value)).toThrow(/whole number/);
});
