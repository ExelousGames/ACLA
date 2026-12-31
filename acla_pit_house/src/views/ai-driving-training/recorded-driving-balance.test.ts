import { DEFAULT_DRIVING_CONFIG, emptyRecordedSamplingWeights, RECORDED_SAMPLING_CATEGORIES } from './driving-model-config';
import { recordedTrainingRandom } from './driving-recorded-random';
import { eligibleRecordedSamples, interleaveRecordedSamples, rankRecordedSamples, recordedLabelBalance, recordedSamplingCategories, recordedSampleWeight } from './recorded-driving-balance';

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

const neutral = DEFAULT_DRIVING_CONFIG;
const weights = { ...neutral, recordedSamplingWeights: { ...emptyRecordedSamplingWeights(), [blankType]: 1,
    [blankAngle]: 1, Warmup: 75, Traffic: 25 } };
const labels = { action: 'Overtake', cornerAngle: 'Decreasing radius corner', cornerType: 'Hairpin' };

function plans(clipId: string, count: number, rank = 5, category = 'Warmup') {
    const categories = recordedSamplingCategories(undefined, category);
    return Array.from({ length: count }, (_, index) => ({ index, categories, clipId, rank }));
}

it('assigns all ten ranks in score order, independent of input order, and gives ties their shared midpoint', () => {
    const samples = plans('turn', 20).map((sample, i) => ({ ...sample, score: Math.floor(i / 2) })).reverse();
    const ranked = rankRecordedSamples(samples);
    expect(ranked.map(sample => sample.rank)).toEqual(samples.map(sample => sample.score + 1));
    expect(rankRecordedSamples(samples.slice(0, 1))[0].rank).toBe(5);
    expect(rankRecordedSamples(samples.slice(0, 2)).map(sample => sample.rank)).toEqual([5, 5]);
    expect(rankRecordedSamples([])).toEqual([]);
});

it('ranks each label independently and averages only the populated categories, with a separate unlabeled pool', () => {
    const plan = (score: number, values = {}) => ({ score, categories: recordedSamplingCategories(values) });
    const samples = [
        plan(5, labels), plan(9, { cornerType: 'Hairpin' }), plan(3, { action: 'Overtake' }),
        plan(1, { cornerAngle: 'Decreasing radius corner' }), plan(99, { cornerType: 'Straight' }),
        plan(-10), plan(-20),
    ];
    // The first plan ranks 1 for Hairpin, 10 for Overtake, and 10 for its corner angle.
    expect(rankRecordedSamples(samples).map(sample => sample.rank)).toEqual([7, 10, 1, 1, 5, 10, 1]);
});

const mixed = [
    ...plans('long', 11, 10), ...plans('short', 3, 10), ...plans('short', 2, 1),
    ...plans('excluded', 5, 1, 'Pit entry'),
];

it('counts clips once overall and reports each of their plans under its own rank before repeated draws', () => {
    const config = { ...weights, recordedRankWeights: [0, 1, 1, 1, 1, 1, 1, 1, 1, 3] };
    const balance = recordedLabelBalance(mixed, eligibleRecordedSamples(mixed, config), config);
    expect(balance).toMatchObject({ clips: 3, samples: 21, eligible: 14 });
    const labels = balance.groups.filter(group => group.title !== 'Sample rank').flatMap(group => group.rows);
    expect(labels.map(row => row.category).sort()).toEqual([...RECORDED_SAMPLING_CATEGORIES].sort());
    expect(labels).toEqual(expect.arrayContaining([
        { category: 'Warmup', clips: 2, samples: 16, eligible: 14, status: 'ok' },
        { category: 'Traffic', clips: 0, samples: 0, eligible: 0, status: 'missing' },
        { category: 'Pit entry', clips: 1, samples: 5, eligible: 0, status: 'excluded' },
    ]));
    const ranks = balance.groups.find(group => group.title === 'Sample rank')!.rows;
    expect(ranks).toHaveLength(10);
    expect(ranks[0]).toEqual({ category: 'Rank 1', clips: 2, samples: 7, eligible: 0, status: 'excluded' });
    expect(ranks[1]).toMatchObject({ category: 'Rank 2', samples: 0, status: 'unused' });
    expect(ranks[9]).toEqual({ category: 'Rank 10', clips: 2, samples: 14, eligible: 14, status: 'ok' });
});

it.each([[0, 'missing'], [1, 'low'], [2, 'ok'], [4, 'ok']] as const)(
    'compares %i eligible plans to half the largest eligible count', (count, status) => {
        const candidates = [...plans('a', 4), ...plans('b', count, 5, 'Traffic'), ...plans('c', 100, 5, 'Pit entry')];
        const balance = recordedLabelBalance(candidates, eligibleRecordedSamples(candidates, weights), weights);
        const action = balance.groups.find(group => group.title === 'Action')!;
        expect(action.rows.find(row => row.category === 'Traffic')?.status).toBe(status);
        expect(action.rows.find(row => row.category === 'Warmup')?.status).toBe('ok');
    },
);

it('keeps every eligible plan exactly once at neutral weights, across ranks and clips', () => {
    const draw = (seed: number) => Array.from(interleaveRecordedSamples(mixed, neutral, recordedTrainingRandom(seed, 'batches')));
    const ordered = draw(42);
    expect(ordered).toEqual(draw(42));
    expect(ordered).not.toEqual(draw(43));
    expect(ordered).toHaveLength(mixed.length);
    expect(new Set(ordered)).toEqual(new Set(mixed));
});

it('interleaves weighted ranks reproducibly within a single label and clip, without changing epoch length', () => {
    const samples = [...plans('same', 8, 10), ...plans('same', 8, 1), ...plans('same', 10, 2)];
    const config = { ...weights, recordedRankWeights: [1, 0, 1, 1, 1, 1, 1, 1, 1, 3] };
    const draw = () => Array.from(interleaveRecordedSamples(samples, config, recordedTrainingRandom(42, 'batches')));
    const ordered = draw();
    expect(ordered).toEqual(draw());
    expect(ordered).toHaveLength(16);
    for (let offset = 0; offset < ordered.length; offset += 4) {
        const batch = ordered.slice(offset, offset + 4);
        expect(batch.filter(sample => sample.rank === 1)).toHaveLength(1);
        expect(batch.filter(sample => sample.rank === 10)).toHaveLength(3);
    }
});

it('interleaves label weights when the rank is constant', () => {
    const samples = [...plans('a', 10), ...plans('b', 10, 5, 'Traffic')];
    const batch = Array.from(interleaveRecordedSamples(samples, weights, () => 0)).slice(0, 8);
    expect(batch.filter(sample => sample.categories.includes('Warmup'))).toHaveLength(6);
    expect(batch.filter(sample => sample.categories.includes('Traffic'))).toHaveLength(2);
});

it('multiplies the three label weights and rank weight once, and excludes zero-weight co-labels', () => {
    const categories = recordedSamplingCategories(labels, 'Warmup');
    const config = { ...neutral, recordedSamplingWeights: { ...neutral.recordedSamplingWeights, Hairpin: 2,
        'Decreasing radius corner': 0.5, Overtake: 3 }, recordedRankWeights: [1, 1, 1, 1, 1, 1, 1, 1, 1, 4] };
    expect(recordedSampleWeight({ categories, rank: 10 }, config)).toBe(12);
    const corner = plans('pass', 2, 10).map(plan => ({ ...plan, categories }));
    const action = plans('other', 8, 1, 'Overtake');
    const samples = [...corner, ...action];
    const draw = Array.from(interleaveRecordedSamples(samples, config, () => 0.1));
    expect(draw.filter(sample => sample.clipId === 'pass')).toHaveLength(5);
    for (const label of categories) {
        const disabled = { ...config, recordedSamplingWeights: { ...config.recordedSamplingWeights, [label]: 0 } };
        expect(eligibleRecordedSamples(samples, disabled)).toEqual(label === 'Overtake' ? [] : action);
    }
});

it('weights blank fields independently and counts each plan once per category', () => {
    const corner = recordedSamplingCategories({ cornerType: 'Hairpin' }, 'Traffic');
    expect(corner).toEqual(['Hairpin', blankAngle, blankAction]);
    const blank = recordedSamplingCategories({}, 'Warmup');
    expect(blank).toEqual(blanks);
    const config = { ...neutral, recordedSamplingWeights: { ...neutral.recordedSamplingWeights, Hairpin: 2, [blankType]: 0.5,
        [blankAngle]: 3, [blankAction]: 4 } };
    expect(recordedSampleWeight({ categories: corner, rank: 5 }, config)).toBe(24);
    expect(recordedSampleWeight({ categories: blank, rank: 5 }, config)).toBe(6);
    const samples = [...plans('turn', 6, 5, 'Hairpin'), { categories: blank, clipId: 'blank', rank: 5 }];
    const balance = recordedLabelBalance(samples, samples, config);
    expect(balance).toMatchObject({ clips: 2, samples: 7, eligible: 7 });
    for (const { rows } of balance.groups) {
        expect(rows.reduce((sum, row) => sum + row.clips, 0)).toBe(2);
        expect(rows.reduce((sum, row) => sum + row.samples, 0)).toBe(7);
        expect(rows.reduce((sum, row) => sum + row.eligible, 0)).toBe(7);
    }
    const disabled = { ...config, recordedSamplingWeights: { ...config.recordedSamplingWeights, [blankType]: 0 } };
    const selected = eligibleRecordedSamples(samples, disabled);
    expect(selected).toEqual(samples.slice(0, 6));
    const filtered = recordedLabelBalance(samples, selected, disabled).groups.flatMap(group => group.rows);
    expect(filtered.find(row => row.category === blankType)).toMatchObject({ status: 'excluded', eligible: 0 });
    expect(filtered.find(row => row.category === blankAction)).toMatchObject({ status: 'ok', eligible: 6 });
});
