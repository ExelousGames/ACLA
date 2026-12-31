import { splitRecordedPlanEpochs, type MeasuredRecordedEpochFrame } from './driving-recorded-epochs';

function clip(sourceId: string, start: number, count: number, telemetrySourceId = `${sourceId}-telemetry`): MeasuredRecordedEpochFrame[] {
    return Array.from({ length: count }, (_, index) => ({ sourceId, telemetrySourceId,
        videoSeconds: start + index, telemetrySampleTime: (start + index) * 1000 }));
}

const example = (first: number, last: number, trainable = true) => ({ first, last, trainable, clipLabel: null });
const alignedExamples = (start: number, count: number) => Array.from({ length: count - 1 },
    (_, index) => example(start + index, start + index + 1));

it('holds out a whole source and keeps annotations sharing its video or telemetry together', () => {
    const train = clip('main-video', 0, 18);
    const original = clip('held-out-video', 0, 3, 'shared-telemetry');
    const overlapping = clip('held-out-video', 1, 2, 'another-telemetry');
    const alternateAngle = clip('other-video', 0, 2, 'shared-telemetry');

    const frames = [...train, ...original, ...overlapping, ...alternateAngle];
    const plans = [...alignedExamples(0, 18), ...alignedExamples(18, 3), ...alignedExamples(21, 2), ...alignedExamples(23, 2)];
    const partitions = splitRecordedPlanEpochs(frames, plans);
    expect(partitions.slice(0, train.length)).toEqual(train.map(() => 'train'));
    expect(partitions.slice(train.length)).toEqual([...original, ...overlapping, ...alternateAngle].map(() => 'validation'));
});

it('uses the random order to choose between equally suitable source holdouts', () => {
    const first = clip('first-video', 0, 3);
    const second = clip('second-video', 0, 3);
    const main = clip('main-video', 0, 10);
    const frames = [...first, ...second, ...main];
    const plans = [...alignedExamples(0, 3), ...alignedExamples(3, 3), ...alignedExamples(6, 10)];

    expect(splitRecordedPlanEpochs(frames, plans, () => 0.99)).toEqual([
        ...first.map(() => 'validation'), ...second.map(() => 'train'), ...main.map(() => 'train'),
    ]);
    expect(splitRecordedPlanEpochs(frames, plans, () => 0)).toEqual([
        ...first.map(() => 'train'), ...second.map(() => 'validation'), ...main.map(() => 'train'),
    ]);
});

it('reserves a chronological tail for validation when one source is available', () => {
    const frames = clip('only-source', 0, 11);
    expect(splitRecordedPlanEpochs(frames, alignedExamples(0, 11))).toEqual([
        'train', 'train', 'train', 'train', 'train', 'train', 'train', 'train',
        'validation', 'validation', 'validation',
    ]);
});

it('uses the random preference when either chronological side fits equally well', () => {
    const frames = clip('only-source', 0, 11);
    const plans = alignedExamples(0, 11);
    expect(splitRecordedPlanEpochs(frames, plans, () => 0.99)).toEqual(splitRecordedPlanEpochs(frames, plans));
    expect(splitRecordedPlanEpochs(frames, plans, () => 0)).toEqual([
        'validation', 'validation', 'validation',
        'train', 'train', 'train', 'train', 'train', 'train', 'train', 'train',
    ]);
});

it('discards rows reused across the chronological cut and keeps duplicate frames on the same side', () => {
    const frames = clip('only-source', 0, 11);
    frames[10] = { ...frames[10], telemetrySampleTime: 0 };
    const overlap = clip('only-source', 7, 2);
    const partitions = splitRecordedPlanEpochs([...frames, ...overlap], [...alignedExamples(0, 10), example(11, 12)]);
    expect(partitions[0]).toBeUndefined();
    expect(partitions[10]).toBeUndefined();
    expect(partitions).toContain('train');
    expect(partitions).toContain('validation');
    expect(partitions.slice(11)).toEqual(partitions.slice(7, 9));
});

it('can use an earlier block when the only trainable examples are near the end', () => {
    const frames = clip('only-source', 0, 4);
    expect(splitRecordedPlanEpochs(frames, [example(0, 1, false), example(1, 2, false), example(2, 3)]))
        .toEqual(['validation', 'validation', 'train', 'train']);
});

it('requires disjoint pairs of aligned frames', () => {
    expect(() => splitRecordedPlanEpochs(clip('only-source', 0, 3), alignedExamples(0, 3))).toThrow(/separate consecutive samples/);
    const frames = clip('only-source', 0, 6);
    expect(() => splitRecordedPlanEpochs(frames, [example(0, 1, false), example(4, 5, false)])).toThrow(/positive sampling weight/);
});

it('keeps the history and later targets of scheduled examples together when possible', () => {
    const frames = clip('only-source', 0, 30);
    const partitions = splitRecordedPlanEpochs(frames, [
        { ...example(0, 3), preferredLast: 7 },
        { ...example(8, 11), preferredLast: 15 },
    ]);

    expect(partitions.slice(0, 8)).toEqual(Array(8).fill('train'));
    expect(partitions.slice(8)).toEqual(Array(22).fill('validation'));
});

it('keeps each example\'s history and first target when later targets overlap the cut', () => {
    const frames = clip('only-source', 0, 30);
    const partitions = splitRecordedPlanEpochs(frames, [
        { ...example(0, 3), preferredLast: 9 },
        { ...example(4, 7), preferredLast: 12 },
    ]);

    expect(partitions.slice(0, 4)).toEqual(Array(4).fill('train'));
    expect(partitions.slice(4)).toEqual(Array(26).fill('validation'));
});

it('requires disjoint scheduled spans even when additional frames could supply unrelated pairs', () => {
    const frames = clip('only-source', 0, 30);
    expect(() => splitRecordedPlanEpochs(frames, [])).toThrow(/separate consecutive samples/);
    expect(() => splitRecordedPlanEpochs(frames, [example(0, 4), example(4, 8)])).toThrow(/separate consecutive samples/);

    // A duplicate of an interior history frame creates a dependency on a later frame.
    frames[1].telemetrySampleTime = frames[9].telemetrySampleTime;
    expect(() => splitRecordedPlanEpochs(frames, [example(0, 3), example(4, 7)])).toThrow(/separate consecutive samples/);
});

it('holds out evaluation plans for labels throughout a shared recording', () => {
    const frames = clip('shared-video', 0, 35);
    const examples = [
        { first: 0, last: 4, trainable: true, clipLabel: 'Warmup' },
        { first: 5, last: 9, trainable: true, clipLabel: 'Warmup' },
        { first: 10, last: 14, trainable: true, clipLabel: 'Hairpin' },
        { first: 15, last: 19, trainable: true, clipLabel: 'Hairpin' },
        { first: 20, last: 24, trainable: false, clipLabel: 'Chicane' },
        { first: 25, last: 29, trainable: false, clipLabel: null },
        { first: 30, last: 34, trainable: true, clipLabel: 'Straight' },
    ];
    const partitions = splitRecordedPlanEpochs(frames, examples);
    const labelsIn = (partition: 'train' | 'validation') => new Set(examples
        .filter(({ first, last }) => partitions.slice(first, last + 1).every(member => member === partition))
        .map(({ clipLabel }) => clipLabel));

    expect(labelsIn('validation')).toEqual(new Set(['Warmup', 'Hairpin', 'Chicane', null, 'Straight']));
    expect(labelsIn('train')).toEqual(new Set(['Warmup', 'Hairpin']));
});

it('keeps reused video frames and telemetry rows together when expanding evaluation', () => {
    const original = clip('main-video', 0, 10, 'main-telemetry').map(frame => ({ ...frame, videoSampleTime: frame.videoSeconds }));
    const sameVideo = original.map(frame => ({ ...frame, videoSeconds: frame.videoSeconds + 0.1, telemetrySourceId: 'other-telemetry' }));
    const sameTelemetry = original.map(frame => ({ ...frame, sourceId: 'other-video', videoSeconds: frame.videoSeconds + 50 }));
    const separate = clip('validation-video', 0, 5);
    const partitions = splitRecordedPlanEpochs([...original, ...sameVideo, ...sameTelemetry, ...separate], [
        { first: 0, last: 4, trainable: true, clipLabel: 'Warmup' },
        { first: 5, last: 9, trainable: true, clipLabel: 'Warmup' },
        { first: 30, last: 34, trainable: true, clipLabel: 'Hairpin' },
    ]);

    const originalPartitions = partitions.slice(0, 10);
    expect([originalPartitions.slice(0, 5), originalPartitions.slice(5)].map(group => new Set(group)))
        .toEqual(expect.arrayContaining([new Set(['train']), new Set(['validation'])]));
    expect(partitions.slice(10, 20)).toEqual(originalPartitions);
    expect(partitions.slice(20, 30)).toEqual(originalPartitions);
    expect(partitions.slice(30)).toEqual(Array(5).fill('validation'));
});

it('keeps a label in training when all of its plans overlap', () => {
    const frames = clip('shared-video', 0, 17);
    const partitions = splitRecordedPlanEpochs(frames, [
        { first: 0, last: 4, trainable: true, clipLabel: 'Hairpin' },
        { first: 2, last: 6, trainable: true, clipLabel: 'Hairpin' },
        { first: 7, last: 11, trainable: true, clipLabel: 'Warmup' },
        { first: 12, last: 16, trainable: false, clipLabel: 'Straight' },
    ]);

    expect(partitions.slice(0, 12)).toEqual(Array(12).fill('train'));
    expect(partitions.slice(12)).toEqual(Array(5).fill('validation'));
});

it('requires a SAC transition in training when plans have aligned validation controls', () => {
    const frames = [...clip('evaluation-video', 0, 7), ...clip('training-video', 7, 3)];
    const examples = [
        { first: 0, last: 6, trainable: false, clipLabel: 'Hairpin' },
        { first: 7, last: 9, trainable: false, clipLabel: 'Warmup' },
    ];
    expect(() => splitRecordedPlanEpochs(frames, examples)).toThrow(/valid drive direction/);
});

it('holds out the source with the most aligned forecast steps', () => {
    const short = clip('short-video', 0, 3);
    const long = clip('long-video', 0, 6);
    const partitions = splitRecordedPlanEpochs([...short, ...long], [
        { first: 0, last: 2, trainable: true, clipLabel: 'Hairpin', targetFrames: [2] },
        { first: 3, last: 4, preferredLast: 8, trainable: true, clipLabel: 'Hairpin', targetFrames: [4, 5, 6, 7, 8] },
        { first: 4, last: 5, preferredLast: 8, trainable: true, clipLabel: 'Hairpin', targetFrames: [5, 6, 7, 8] },
    ], () => 0.99);

    expect(partitions).toEqual([...short.map(() => 'train'), ...long.map(() => 'validation')]);
});

it('counts just the forecast steps retained by each candidate chronological cut', () => {
    const frames = clip('shared-video', 0, 9);
    const partitions = splitRecordedPlanEpochs(frames, [
        { first: 0, last: 2, preferredLast: 6, trainable: true, clipLabel: 'Hairpin', targetFrames: [2, 3, 4, 6] },
        { first: 5, last: 7, preferredLast: 8, trainable: true, clipLabel: 'Hairpin', targetFrames: [7, 8] },
    ], () => 0.99);

    expect(partitions).toEqual([...Array(5).fill('validation'), ...Array(4).fill('train')]);
});

it('uses a chronological cut when a whole-source holdout would retain fewer forecast steps', () => {
    const main = clip('main-video', 0, 8);
    const separate = clip('other-video', 10, 2);
    const partitions = splitRecordedPlanEpochs([...main, ...separate], [
        { first: 0, last: 1, trainable: true, clipLabel: 'Hairpin', targetFrames: [1] },
        { first: 4, last: 5, preferredLast: 7, trainable: true, clipLabel: 'Hairpin', targetFrames: [5, 6, 7] },
        { first: 8, last: 9, trainable: false, clipLabel: 'Hairpin', targetFrames: [9] },
    ]);

    expect(partitions.slice(0, 2)).toEqual(Array(2).fill('train'));
    expect(partitions.slice(4, 8)).toEqual(Array(4).fill('validation'));
});

it('uses the longest feasible forecast when adding an uncovered label to evaluation', () => {
    const initial = clip('evaluation-video', 0, 6);
    const remaining = clip('training-video', 0, 9);
    const partitions = splitRecordedPlanEpochs([...initial, ...remaining], [
        { first: 0, last: 1, preferredLast: 5, trainable: false, clipLabel: 'Hairpin', targetFrames: [1, 2, 3, 4, 5] },
        { first: 6, last: 7, trainable: true, clipLabel: 'Warmup', targetFrames: [7] },
        { first: 8, last: 9, preferredLast: 14, trainable: true, clipLabel: 'Warmup', targetFrames: [9, 9, 11, 14] },
        { first: 12, last: 14, trainable: true, clipLabel: 'Warmup', targetFrames: [14] },
    ]);

    expect(partitions.slice(0, 6)).toEqual(Array(6).fill('validation'));
    expect(partitions.slice(6, 8)).toEqual(Array(2).fill('train'));
    expect(partitions.slice(8)).toEqual(Array(7).fill('validation'));
});
