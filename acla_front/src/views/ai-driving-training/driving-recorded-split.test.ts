import { DEFAULT_DRIVING_CONFIG } from './driving-model-config';
import { recordedTrainingRandom } from './driving-recorded-random';
import { splitRecordedClips, type RecordedSplitClip } from './driving-recorded-split';

function clip(id: string, label: string | null, ticks: number, outcome?: RecordedSplitClip['outcome']): RecordedSplitClip {
    return {
        label, sourceId: id, telemetrySourceId: id, outcome, startSeconds: 0, endSeconds: ticks / 10,
        rows: Array.from({ length: ticks + 1 }, (_, index) => ({ timeSeconds: index / 10, index, segment: 0, vision: true })),
    };
}

const split = (clips: RecordedSplitClip[]) => splitRecordedClips(clips, recordedTrainingRandom(42, 'split'), DEFAULT_DRIVING_CONFIG);

it('finds the usable cut inside a recording with missing Track Vision at both ends', () => {
    const only = clip('one', 'Pit entry', 120);
    for (const row of only.rows) row.vision = row.index >= 42 && row.index <= 51;
    const [{ cut }] = split([only]);
    // Exactly five paired frames on each side for history, origin and a measured target.
    expect(cut).toBeGreaterThan(4.6);
    expect(cut).toBeLessThanOrEqual(4.7);
    only.rows[51].vision = false;
    expect(split([only])).toEqual([{ prefix: 'train' }]);
});

it.each([['Kink', ' KINK '], [null, null]])('splits two short independent examples of %s across both partitions', (first, second) => {
    const clips = [clip('a', first, 4), clip('b', second, 4)];
    const splits = split(clips);
    expect(splits).toEqual(split(clips));
    expect(splits).toEqual(expect.arrayContaining([{ prefix: 'train' }, { prefix: 'validation' }]));
});

it('covers each unspecified dimension independently while retaining an example of each in training', () => {
    const partial = [
        { cornerAngle: 'Constant radius corner', action: 'Defend' },
        { cornerType: 'Kink', action: 'Defend' },
        { cornerType: 'Kink', cornerAngle: 'Constant radius corner' },
    ];
    const clips = partial.flatMap((clipLabels, index) => ['a', 'b'].map(id => ({
        ...clip(id + index, null, 4), clipLabels,
    })));
    const splits = split(clips);
    for (let i = 0; i < clips.length; i += 2) {
        expect(splits.slice(i, i + 2)).toEqual(expect.arrayContaining([{ prefix: 'train' }, { prefix: 'validation' }]));
    }
});

it('covers all three labels with one held-out clip and keeps a training example for each', () => {
    const clipLabels = { cornerType: 'Hairpin', cornerAngle: 'Decreasing radius corner', action: 'Overtake' };
    const clips = [
        { ...clip('combined', null, 6), clipLabels },
        clip('a', 'Hairpin', 8), clip('b', 'Decreasing radius corner', 8), clip('c', 'Overtake', 8),
    ];
    expect(split(clips)).toEqual([{ prefix: 'validation' }, { prefix: 'train' }, { prefix: 'train' }, { prefix: 'train' }]);
});

it('keeps the only example of an action and its overlapping range together in training', () => {
    const clips = [
        { ...clip('a', null, 4), clipLabels: { cornerType: 'Hairpin', action: 'Defend' } },
        clip('a', 'Straight', 4), clip('b', 'Hairpin', 4), clip('c', 'Straight', 4),
    ];
    const splits = split(clips);
    expect(splits.slice(0, 2)).toEqual([{ prefix: 'train' }, { prefix: 'train' }]);
    expect(splits.slice(2)).toContainEqual({ prefix: 'validation' });
});

it('uses a separate complete demonstration when a held-out source covers only part of a label', () => {
    const clips = [
        clip('a', 'Straight', 60), clip('a', 'Hairpin', 12),
        clip('b', 'Straight', 180), clip('c', 'Hairpin', 60), clip('d', 'Hairpin', 7),
    ];
    const splits = split(clips);
    expect(splits.slice(0, 2)).toEqual([{ prefix: 'validation' }, { prefix: 'validation' }]);
    expect(splits[2]).toEqual({ prefix: 'train' });
    expect(splits[3]).toEqual({ prefix: 'validation' });
    expect(splits[4]).toEqual({ prefix: 'train' });
});

it('keeps both success and failure comparisons when independent examples of each are available', () => {
    const clips = ['a', 'b', 'c', 'd'].map((id, index) => clip(id, 'Chicane', 60, index < 2 ? 'success' : 'failed'));
    const splits = split(clips);
    for (const partition of ['train', 'validation']) {
        const outcomes = clips.filter((_, index) => splits[index].prefix === partition).map(entry => entry.outcome);
        expect(new Set(outcomes)).toEqual(new Set(['success', 'failed']));
    }
});
