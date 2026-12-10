import { splitRecordedEpochs, type MeasuredRecordedEpochFrame } from './driving-recorded-epochs';

function clip(sourceId: string, start: number, count: number, telemetrySourceId = `${sourceId}-telemetry`): MeasuredRecordedEpochFrame[] {
    return Array.from({ length: count }, (_, index) => ({ sourceId, telemetrySourceId,
        videoSeconds: start + index, telemetrySampleTime: (start + index) * 1000,
        consecutive: index > 0, trainable: index > 0 }));
}

it('holds out a whole source and keeps annotations sharing its video or telemetry together', () => {
    const train = clip('main-video', 0, 18);
    const original = clip('held-out-video', 0, 3, 'shared-telemetry');
    const overlapping = clip('held-out-video', 1, 2, 'another-telemetry');
    const alternateAngle = clip('other-video', 0, 2, 'shared-telemetry');

    const frames = [...train, ...original, ...overlapping, ...alternateAngle];
    const partitions = splitRecordedEpochs(frames);
    expect(partitions.slice(0, train.length)).toEqual(train.map(() => 'train'));
    expect(partitions.slice(train.length)).toEqual([...original, ...overlapping, ...alternateAngle].map(() => 'validation'));
});

it('uses the random order to choose between equally suitable source holdouts', () => {
    const first = clip('first-video', 0, 3);
    const second = clip('second-video', 0, 3);
    const main = clip('main-video', 0, 10);
    const frames = [...first, ...second, ...main];

    expect(splitRecordedEpochs(frames, undefined, () => 0.99)).toEqual([
        ...first.map(() => 'validation'), ...second.map(() => 'train'), ...main.map(() => 'train'),
    ]);
    expect(splitRecordedEpochs(frames, undefined, () => 0)).toEqual([
        ...first.map(() => 'train'), ...second.map(() => 'validation'), ...main.map(() => 'train'),
    ]);
});

it('reserves a chronological tail for validation when one source is available', () => {
    const frames = clip('only-source', 0, 11);
    expect(splitRecordedEpochs(frames)).toEqual([
        'train', 'train', 'train', 'train', 'train', 'train', 'train', 'train',
        'validation', 'validation', 'validation',
    ]);
});

it('uses the random preference when either chronological side fits equally well', () => {
    const frames = clip('only-source', 0, 11);
    expect(splitRecordedEpochs(frames, undefined, () => 0.99)).toEqual(splitRecordedEpochs(frames));
    expect(splitRecordedEpochs(frames, undefined, () => 0)).toEqual([
        'validation', 'validation', 'validation',
        'train', 'train', 'train', 'train', 'train', 'train', 'train', 'train',
    ]);
});

it('discards rows reused across the chronological cut and keeps duplicate frames on the same side', () => {
    const frames = clip('only-source', 0, 11);
    frames[10] = { ...frames[10], telemetrySampleTime: 0, consecutive: false, trainable: false };
    const overlap = clip('only-source', 7, 2);
    const partitions = splitRecordedEpochs([...frames, ...overlap]);
    expect(partitions[0]).toBeUndefined();
    expect(partitions[10]).toBeUndefined();
    expect(partitions).toContain('train');
    expect(partitions).toContain('validation');
    expect(partitions.slice(11)).toEqual(partitions.slice(7, 9));
});

it('can use an earlier block when the only trainable examples are near the end', () => {
    const frames = clip('only-source', 0, 4).map((frame, index) => ({ ...frame, trainable: index === 3 }));
    expect(splitRecordedEpochs(frames)).toEqual(['validation', 'validation', 'train', 'train']);
});

it('requires disjoint pairs of aligned frames', () => {
    expect(() => splitRecordedEpochs(clip('only-source', 0, 3))).toThrow(/separate consecutive samples/);
    const frames = clip('only-source', 0, 6).map(frame => ({ ...frame, trainable: false }));
    expect(() => splitRecordedEpochs(frames)).toThrow(/positive sampling weight/);
});

it('keeps the history and later targets of scheduled examples together when possible', () => {
    const frames = clip('only-source', 0, 30);
    const partitions = splitRecordedEpochs(frames, [
        { first: 0, last: 3, preferredLast: 7, trainable: true },
        { first: 8, last: 11, preferredLast: 15, trainable: true },
    ]);

    expect(partitions.slice(0, 8)).toEqual(Array(8).fill('train'));
    expect(partitions.slice(8)).toEqual(Array(22).fill('validation'));
});

it('keeps each example\'s history and first target when later targets overlap the cut', () => {
    const frames = clip('only-source', 0, 30);
    const partitions = splitRecordedEpochs(frames, [
        { first: 0, last: 3, preferredLast: 9, trainable: true },
        { first: 4, last: 7, preferredLast: 12, trainable: true },
    ]);

    expect(partitions.slice(0, 4)).toEqual(Array(4).fill('train'));
    expect(partitions.slice(4)).toEqual(Array(26).fill('validation'));
});

it('requires disjoint scheduled spans even when additional frames could supply unrelated pairs', () => {
    const frames = clip('only-source', 0, 30);
    expect(() => splitRecordedEpochs(frames, [])).toThrow(/separate consecutive samples/);
    expect(() => splitRecordedEpochs(frames, [
        { first: 0, last: 4, trainable: true },
        { first: 4, last: 8, trainable: true },
    ])).toThrow(/separate consecutive samples/);

    // A duplicate of an interior history frame creates a dependency on a later frame.
    frames[1].telemetrySampleTime = frames[9].telemetrySampleTime;
    expect(() => splitRecordedEpochs(frames, [
        { first: 0, last: 3, trainable: true },
        { first: 4, last: 7, trainable: true },
    ])).toThrow(/separate consecutive samples/);
});
