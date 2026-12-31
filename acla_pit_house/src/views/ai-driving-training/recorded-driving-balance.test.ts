import { DEFAULT_DRIVING_CONFIG, emptyRecordedSamplingWeights, RECORDED_SAMPLING_CATEGORIES } from './driving-model-config';
import { recordedTrainingRandom } from './driving-recorded-random';
import { eligibleRecordedSamples, interleaveRecordedSamples, recordedLabelBalance, recordedSamplingCategories, recordedSampleWeight } from './recorded-driving-balance';
import type { RecordedClipOutcome } from './recorded-driving-session';

const blankType = 'Unspecified corner type', blankAngle = 'Unspecified corner angle', blankAction = 'Unspecified action';
const blanks = [blankType, blankAngle, blankAction];
it.each([
    [' Hairpin ', ['Hairpin', blankAngle, blankAction]],
    ['TRAFFIC', [blankType, blankAngle, 'Traffic']],
    ['Warmup', [blankType, blankAngle, 'Warmup']],
    [undefined, blanks],
    ['Shift up', blanks],
    ['Shifting', blanks],
    ['Cornering', blanks],
] as const)('assigns one label in each category for legacy annotation %s', (label, categories) => {
    expect(recordedSamplingCategories(undefined, label)).toEqual(categories);
});

const weights = { ...emptyRecordedSamplingWeights(), [blankType]: 1, [blankAngle]: 1, Warmup: 75, Traffic: 25 };
function plans(clipId: string, count: number, clipOutcome?: RecordedClipOutcome, category = 'Warmup') {
    const categories = recordedSamplingCategories(undefined, category);
    return Array.from({ length: count }, (_, index) => ({ index, categories, clipId, clipOutcome }));
}
const mixed = [
    ...plans('long', 11, 'success'), ...plans('short', 3, 'success'), ...plans('failed', 2, 'failed'),
    ...plans('excluded', 5, 'failed', 'Pit entry'), ...plans('unknown', 4),
];

it('counts distinct clips and available plans separately from eligible plans before any sampling', () => {
    const balance = recordedLabelBalance(mixed, eligibleRecordedSamples(mixed, weights, 100), weights, 100);
    expect(balance).toMatchObject({ clips: 5, samples: 25, eligible: 14 });
    const labels = balance.groups.filter(group => group.title !== 'Clip outcome').flatMap(group => group.rows);
    expect(labels.map(row => row.category).sort()).toEqual([...RECORDED_SAMPLING_CATEGORIES].sort());
    expect(labels).toEqual(expect.arrayContaining([
        { category: 'Warmup', clips: 4, samples: 20, eligible: 14, status: 'ok' },
        { category: 'Traffic', clips: 0, samples: 0, eligible: 0, status: 'missing' },
        { category: 'Pit entry', clips: 1, samples: 5, eligible: 0, status: 'excluded' },
    ]));
    expect(balance.groups.find(group => group.title === 'Clip outcome')?.rows).toEqual([
        { category: 'Success', clips: 2, samples: 14, eligible: 14, status: 'ok' },
        { category: 'Failed', clips: 2, samples: 7, eligible: 0, status: 'excluded' },
        { category: 'Unspecified', clips: 1, samples: 4, eligible: 0, status: 'excluded' },
    ]);
});

it.each([[0, 'missing'], [1, 'low'], [2, 'ok'], [4, 'ok']] as const)(
    'compares %i eligible plans to half the largest eligible count', (count, status) => {
        const candidates = [...plans('a', 4), ...plans('b', count, undefined, 'Traffic'), ...plans('c', 100, undefined, 'Pit entry')];
        const balance = recordedLabelBalance(candidates, eligibleRecordedSamples(candidates, weights, 50), weights, 50);
        const action = balance.groups.find(group => group.title === 'Action')!;
        expect(action.rows.find(row => row.category === 'Traffic')?.status).toBe(status);
        expect(action.rows.find(row => row.category === 'Warmup')?.status).toBe('ok');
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
        expect(selected.filter(sample => sample.categories.includes('Warmup'))).toHaveLength(3);
        expect(selected.filter(sample => sample.categories.includes('Traffic'))).toHaveLength(1);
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
    const selected = mixed.filter(sample => sample.categories.includes('Warmup') && sample.clipOutcome === (percent ? 'success' : 'failed'));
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

const labels = { action: 'Overtake', cornerAngle: 'Decreasing radius corner', cornerType: 'Hairpin' };
const neutral = DEFAULT_DRIVING_CONFIG.recordedSamplingWeights;

it('counts every label in its own dimension and excludes the whole clip if any label has zero weight', () => {
    const categories = recordedSamplingCategories(labels, 'Warmup');
    expect(categories).toEqual(['Hairpin', 'Decreasing radius corner', 'Overtake']);
    const corner = plans('pass', 2).map(plan => ({ ...plan, categories }));
    const action = plans('other', 8, undefined, 'Overtake');
    const samples = [...corner, ...action];
    const balance = recordedLabelBalance(samples, samples, neutral, 50);
    expect(balance).toMatchObject({ clips: 2, samples: 10, eligible: 10 });
    expect(balance.groups.flatMap(group => group.rows)).toEqual(expect.arrayContaining([
        { category: 'Overtake', clips: 2, samples: 10, eligible: 10, status: 'ok' },
        { category: 'Hairpin', clips: 1, samples: 2, eligible: 2, status: 'low' },
        { category: 'Decreasing radius corner', clips: 1, samples: 2, eligible: 2, status: 'low' },
        { category: blankType, clips: 1, samples: 8, eligible: 8, status: 'ok' },
        { category: blankAngle, clips: 1, samples: 8, eligible: 8, status: 'ok' },
        { category: blankAction, clips: 0, samples: 0, eligible: 0, status: 'missing' },
        { category: 'Unspecified', clips: 2, samples: 10, eligible: 10, status: 'ok' },
    ]));
    for (const label of categories) {
        expect(eligibleRecordedSamples(samples, { ...neutral, [label]: 0 }, 50)).toEqual(label === 'Overtake' ? [] : action);
    }
    expect(eligibleRecordedSamples(samples, { ...neutral, [blankAction]: 0 }, 50)).toEqual(samples);
    expect(new Set(Array.from(interleaveRecordedSamples(samples, neutral, () => 0)))).toEqual(new Set(samples));
});

it('weights blank fields independently and counts each partially or fully blank plan just once per category', () => {
    const corner = recordedSamplingCategories({ cornerType: 'Hairpin' }, 'Traffic');
    expect(corner).toEqual(['Hairpin', blankAngle, blankAction]);
    const blank = recordedSamplingCategories({}, 'Warmup');
    expect(blank).toEqual(blanks);
    const mix = { ...neutral, Hairpin: 2, [blankType]: 0.5, [blankAngle]: 3, [blankAction]: 4 };
    expect(recordedSampleWeight({ categories: corner }, mix)).toBe(24);
    expect(recordedSampleWeight({ categories: blank }, mix)).toBe(6);

    const samples = [...plans('turn', 6, undefined, 'Hairpin'), { categories: blank, clipId: 'blank' }];
    const balance = recordedLabelBalance(samples, samples, mix, 50);
    expect(balance).toMatchObject({ clips: 2, samples: 7, eligible: 7 });
    for (const { rows } of balance.groups) {
        expect(rows.reduce((sum, row) => sum + row.clips, 0)).toBe(2);
        expect(rows.reduce((sum, row) => sum + row.samples, 0)).toBe(7);
        expect(rows.reduce((sum, row) => sum + row.eligible!, 0)).toBe(7);
    }
    const rows = balance.groups.flatMap(group => group.rows);
    expect(rows.find(row => row.category === blankType)).toMatchObject({ status: 'low', eligible: 1 });
    expect(rows.find(row => row.category === blankAngle)).toMatchObject({ status: 'ok', eligible: 7 });
    expect(rows.find(row => row.category === blankAction)).toMatchObject({ status: 'ok', eligible: 7 });
    const disabled = { ...mix, [blankType]: 0 };
    const selected = eligibleRecordedSamples(samples, disabled, 50);
    expect(selected).toEqual(samples.slice(0, 6));
    const filtered = recordedLabelBalance(samples, selected, disabled, 50).groups.flatMap(group => group.rows);
    expect(filtered.find(row => row.category === blankType)).toMatchObject({ status: 'excluded', eligible: 0 });
    expect(filtered.find(row => row.category === blankAction)).toMatchObject({ status: 'ok', eligible: 6 });
});

it('distinguishes filtered co-labels from disabled and absent labels, including an impossible outcome mix', () => {
    const success = plans('pass', 3, 'success').map(plan => ({ ...plan, categories: recordedSamplingCategories(labels) }));
    const samples = [...success, ...plans('straight', 7, 'failed', 'Straight')];
    const disabled = { ...neutral, Overtake: 0 };
    const selected = eligibleRecordedSamples(samples, disabled, 0);
    const balance = recordedLabelBalance(samples, selected, disabled, 0);
    expect(balance.groups.flatMap(group => group.rows)).toEqual(expect.arrayContaining([
        expect.objectContaining({ category: 'Overtake', status: 'excluded' }),
        expect.objectContaining({ category: 'Hairpin', status: 'filtered' }),
        expect.objectContaining({ category: 'Decreasing radius corner', status: 'filtered' }),
        expect.objectContaining({ category: 'Kink', status: 'missing' }),
        expect.objectContaining({ category: 'Success', status: 'excluded' }),
    ]));
    const unavailable = recordedLabelBalance(samples, undefined, disabled, 50);
    expect(unavailable.eligible).toBeNull();
    expect(unavailable.groups.find(group => group.title === 'Clip outcome')?.rows).toEqual(expect.arrayContaining([
        { category: 'Success', clips: 1, samples: 3, eligible: null, status: 'filtered' },
        { category: 'Failed', clips: 1, samples: 7, eligible: null, status: 'unavailable' },
    ]));
});

it('checks low counts within each category using eligible plans before the requested outcome mix repeats them', () => {
    const samples = [...plans('a', 10, 'success', 'Hairpin'), ...plans('b', 4, 'success', 'Straight'),
        ...plans('c', 2, 'failed', 'Defend'), ...plans('d', 40, undefined, 'Traffic')];
    const selected = eligibleRecordedSamples(samples, neutral, 25);
    const balance = recordedLabelBalance(samples, selected, neutral, 25);
    expect(balance).toMatchObject({ clips: 4, samples: 56, eligible: 16 });
    const rows = balance.groups.flatMap(group => group.rows);
    expect(rows.filter(row => row.status === 'low').map(row => row.category)).toEqual(['Straight', blankType, 'Defend', 'Failed']);
    expect(rows.find(row => row.category === 'Defend')).toMatchObject({ status: 'low', eligible: 2 });
    expect(rows.find(row => row.category === 'Failed')).toMatchObject({ samples: 2, eligible: 2 });
    expect(rows.find(row => row.category === 'Unspecified')).toMatchObject({ status: 'excluded', samples: 40, eligible: 0 });
});

it('multiplies the three weights within each outcome and resamples plans without increasing epoch length', () => {
    const samples = (['success', 'failed'] as const).flatMap(outcome => [
        ...plans('pass', 8, outcome).map(plan => ({ ...plan, categories: recordedSamplingCategories(labels) })),
        ...plans('straight', 8, outcome, 'Straight'),
    ]);
    const mix = { ...neutral, Hairpin: 2, 'Decreasing radius corner': 0.5, Overtake: 3 };
    const draw = () => Array.from(interleaveRecordedSamples(samples, mix, recordedTrainingRandom(5, 'batches'), 25));
    const ordered = draw();
    expect(ordered).toHaveLength(32);
    expect(ordered).toEqual(draw());
    const passes = ordered.filter(sample => sample.clipId === 'pass');
    expect(passes.filter(sample => sample.clipOutcome === 'success')).toHaveLength(6);
    expect(passes.filter(sample => sample.clipOutcome === 'failed')).toHaveLength(18);
});
