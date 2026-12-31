import { createPreparedClipWriter, forEachPreparedRecordedClip, inspectPreparedRecordedClips, prepareRecordedClips as prepareArchive,
    type OpenPreparedClipWriter, type PreparedClipConsumer, type PreparedRecordedClip } from './driving-prepared-clips';
import { DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES } from './driving-model-config';
import { archiveRecordedVisionFrame, restoreRecordedVisionFrame } from './driving-recorded-input-archive';
import { recordedTrainingRandom } from './driving-recorded-random';
import { replayPreparedClip } from './driving-replay-prepared-clips';
import { trainingFixture } from './training-fixtures';

const folder = 'C:/recordings';
const active = () => true;
const seed = () => recordedTrainingRandom(42, 'split');
const selection = (...sessions: string[]) => ({ sessions, excluded: [] });
const unspecified = ['Unspecified corner type', 'Unspecified corner angle', 'Unspecified action'];

function prepareRecordedClips(path: string, write: (consumer: PreparedClipConsumer) => Promise<void>, random: () => number,
    running: () => boolean, key = 'a') {
    return prepareArchive(path, selection(key), async open => {
        const output = await open(0);
        const writer = createPreparedClipWriter(output.append, running);
        await write(writer);
        await output.finishRecording(await writer.finish());
    }, random, running);
}

function mockArchive() {
    const files = new Map<string | undefined, { metadata: unknown; batches: unknown[][] }>();
    const staged = new Map<string, { key?: string; batches: unknown[][] }>();
    let next = 0;
    const api = {
        selectWorkingFolder: jest.fn(),
        listSessions: jest.fn(async () => Array.from(files.keys()).filter((key): key is string =>
            key !== undefined && key !== 'dataset').sort()),
        begin: jest.fn(async (_folder: string, key?: string) => {
            const token = String(++next);
            staged.set(token, { key, batches: [] });
            return token;
        }),
        append: jest.fn(async (token: string, batch: unknown[]) => { staged.get(token)!.batches.push(batch); }),
        commit: jest.fn(async (token: string, metadata: unknown) => {
            const { key, batches } = staged.get(token)!;
            files.set(key, { metadata, batches });
            staged.delete(token);
        }),
        cancel: jest.fn(async (token: string) => { staged.delete(token); }),
        open: jest.fn(async (_folder: string, key?: string) => {
            const file = files.get(key);
            return file ? { token: key ?? 'legacy', metadata: file.metadata, batchCount: file.batches.length } : null;
        }),
        read: jest.fn(async (token: string, index: number) => files.get(token === 'legacy' ? undefined : token)!.batches[index]),
        close: jest.fn(),
    };
    window.preparedDrivingSamples = api;
    const reads = () => api.read.mock.calls.filter(([token]) => token !== 'dataset').map(([, index]) => index);
    return { api, staged, files, reads, batches: () => files.get('a')!.batches };
}

function clip(id: string, startSeconds: number, endSeconds: number, sourceId = 'video', telemetrySourceId = 'telemetry'): PreparedRecordedClip {
    const playerCoordinates = Array.from({ length: 60 }, () => ({ x: 1, y: 2, z: 3 }));
    const rows = [startSeconds, endSeconds].map((timeSeconds, offset) => ({ index: Math.round(startSeconds * 30) + offset,
        timeSeconds, segment: 0, sample: { Graphics_analyst_session_time: timeSeconds, Graphics_car_coordinates: playerCoordinates } }));
    return { clipId: id, recordingId: id, recordingName: 'Practice', sourceId, telemetrySourceId, startSeconds, endSeconds,
        session: { id, game: 'acc', durationSeconds: 30, rows } };
}

const image = () => new Blob([Uint8Array.of(1, 2, 3)], { type: 'image/png' });

async function writeTrainingFootage(consumer: PreparedClipConsumer, input: PreparedRecordedClip, withVision = true) {
    const { startSeconds, endSeconds } = input;
    const { live, observation } = trainingFixture();
    const frameIntervals = Math.max(4, Math.round((endSeconds - startSeconds) * 10));
    const rows = Array.from({ length: frameIntervals + 1 }, (_, offset) => {
        const timeSeconds = offset === frameIntervals ? endSeconds : startSeconds + (endSeconds - startSeconds) * offset / frameIntervals;
        return { index: Math.round(startSeconds * 10) + offset, timeSeconds, segment: 0,
            sample: { ...live.currentTelemetry, Graphics_analyst_session_time: timeSeconds } };
    });
    await consumer.beginClip({ ...input, session: { ...input.session, rows } });
    const vision = withVision ? archiveRecordedVisionFrame(observation.vision) : undefined;
    for (const { timeSeconds } of rows) await consumer.frame({ videoSampleTime: timeSeconds, image: image(), vision });
}

async function preparedLabelCoverage(inputs: PreparedRecordedClip[]) {
    mockArchive();
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
    }, seed(), active);
    const labels = { train: new Set<string>(), validation: new Set<string>(), fullValidation: new Set<string>() };
    const horizon = DEFAULT_DRIVING_CONFIG.actions.planTimesSeconds.length;
    const assignments = new Map<string, string>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        let previous: string | undefined;
        let consecutive = 0;
        for await (const { videoSampleTime } of frames) {
            const current = partition(videoSampleTime);
            const tick = Math.round(videoSampleTime * 10);
            for (const source of [saved.sourceId, saved.telemetrySourceId]) {
                const key = `${source}:${tick}`;
                if (assignments.has(key)) expect(current).toBe(assignments.get(key));
                assignments.set(key, current);
            }
            // At 10 Hz each frame after the history and origin supplies one forecast target.
            consecutive = previous === current ? consecutive + 1 : 1;
            const targets = consecutive - DRIVING_HISTORY_FRAMES - 1;
            if (targets > 0 && saved.clipLabel) {
                labels[current].add(saved.clipLabel);
                if (current === 'validation' && targets >= horizon) labels.fullValidation.add(saved.clipLabel);
            }
            previous = current;
        }
    }, active);
    return labels;
}

afterEach(() => { delete window.preparedDrivingSamples; });

it('breaks the training range at a pause between requested frames', async () => {
    const input = clip('pause', 0, 0.4);
    const times = [0, 0.1, 0.31, 0.32, 0.33, 0.34, 0.4];
    input.session.rows = times.map((timeSeconds, index) => ({ index: 50 + index, timeSeconds, segment: 0,
        sample: { Graphics_analyst_session_time: timeSeconds, Graphics_status: timeSeconds === 0.31 ? 1 : 2 } }));
    async function* frames() {
        for (const videoSampleTime of times) yield { videoSampleTime };
    }
    const starts: number[] = [];
    await replayPreparedClip(input, frames(), () => 'train', 'train', async frame => {
        if (frame.startsRange) starts.push(frame.videoSeconds);
    }, active);
    // The paused row is earlier than all three predecessors of the 0.4 s capture.
    expect(starts).toEqual([0, 0.32]);
});

it('saves full telemetry and every frame, and replays segmentation and depth without loading the original images', async () => {
    const { api, batches, reads } = mockArchive();
    const input = clip('first', 1, 4);
    const { observation } = trainingFixture();
    const vision = archiveRecordedVisionFrame(observation.vision);
    await expect(prepareRecordedClips(folder, async ({ beginClip, frame }) => {
        await beginClip(input);
        await frame({ videoSampleTime: 1, image: image(), vision });
        await frame({ videoSampleTime: 1.025, image: image(), vision });
        await frame({ videoSampleTime: 1.04, image: image(), visionError: 'No depth' });
        await frame({ videoSampleTime: 4, image: image(), vision });
    }, seed(), active)).resolves.toEqual({ clipCount: 1, frameCount: 4, visionFrameCount: 3, clipLabels: unspecified, labels: [...vision.classNames] });
    expect(batches()[3]).toHaveLength(4);
    expect(batches()[3][0]).toEqual({ type: 'image/png', bytes: Uint8Array.of(1, 2, 3).buffer });
    expect(api.read).not.toHaveBeenCalled();
    const { summary } = await inspectPreparedRecordedClips(folder);
    expect(summary?.frameCount).toBe(4);
    expect(api.read).not.toHaveBeenCalled();

    const restored: number[] = [];
    await expect(forEachPreparedRecordedClip(folder, async (saved, frames) => {
        expect(saved).toEqual(input);
        for await (const frame of frames) {
            restored.push(frame.videoSampleTime);
            const decoded = frame.vision && await restoreRecordedVisionFrame(frame.vision);
            expect(decoded).toEqual(frame.videoSampleTime === 1.04 ? undefined : observation.vision);
            expect(frame.visionError).toEqual(frame.videoSampleTime === 1.04 ? 'No depth' : undefined);
        }
    }, active)).resolves.toEqual(summary);
    expect(restored).toEqual([1, 1.025, 1.04, 4]);
    expect(reads()).toEqual([0, 1, 2]);
    expect(api.close).toHaveBeenCalledWith('a');
});

it('tracks archive batches across skipped clips and images and stops reporting on cancellation', async () => {
    const { api, reads } = mockArchive();
    await prepareRecordedClips(folder, async ({ beginClip, frame }) => {
        for (const input of [clip('skip', 0, 2), clip('keep', 3, 5)]) {
            await beginClip(input);
            await frame({ videoSampleTime: input.startSeconds, image: image() });
        }
    }, seed(), active);
    const progress = jest.fn();
    await forEachPreparedRecordedClip(folder, async (saved, frames) => {
        if (saved.clipId === 'skip') return;
        for await (const frame of frames) expect(frame.videoSampleTime).toBe(3);
    }, active, progress);
    expect(reads()).toEqual([0, 1, 4, 5, 6]);
    expect(progress.mock.calls).toEqual([[0, 8], [1, 8], [4, 8], [5, 8], [6, 8], [8, 8]]);

    progress.mockClear();
    api.read.mockClear();
    let running = true;
    await expect(forEachPreparedRecordedClip(folder, async () => { running = false; }, () => running, progress))
        .resolves.toBeNull();
    expect(progress.mock.calls).toEqual([[0, 8], [1, 8]]);
    expect(reads()).toEqual([0, 1]);
    expect(api.close.mock.calls.filter(([token]) => token === 'a')).toHaveLength(2);
});

it('holds out an independent source and keeps transitively shared video and telemetry together', async () => {
    mockArchive();
    const inputs = [clip('first', 0, 12), clip('same-video', 8, 15, 'video', 'telemetry-2'),
        clip('same-telemetry', 9, 18, 'video-2', 'telemetry-2'), clip('held-out', 0, 7, 'video-3', 'telemetry-3'),
        clip('other-demonstration', 1, 1.4, 'video-4', 'telemetry-4')];
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
    }, seed(), active);
    const partitions = new Set<string>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        for await (const { videoSampleTime } of frames) partitions.add(`${saved.clipId} ${partition(videoSampleTime)}`);
    }, active);
    expect(partitions).toEqual(new Set(['first train', 'same-video train', 'same-telemetry train',
        'held-out validation', 'other-demonstration train']));
});

it('includes labels from multiple independent recordings in both training and evaluation', async () => {
    const labels = await preparedLabelCoverage([
        { ...clip('straight-a', 0, 12), clipLabel: 'Straight' },
        { ...clip('straight-b', 0, 6, 'video-b', 'telemetry-b'), clipLabel: 'Straight' },
        { ...clip('hairpin-a', 0, 8, 'video-c', 'telemetry-c'), clipLabel: 'Hairpin' },
        { ...clip('hairpin-b', 0, 8, 'video-d', 'telemetry-d'), clipLabel: 'Hairpin' },
        { ...clip('only pit entry', 0, 12, 'video-e', 'telemetry-e'), clipLabel: 'Pit entry' },
    ]);
    expect(labels.train).toEqual(new Set(['Straight', 'Hairpin', 'Pit entry']));
    expect(labels.validation).toEqual(labels.train);
    expect(labels.fullValidation).toContain('Pit entry');
});

it('separates repeated clips of each label on one recording when each clip just fits a single example', async () => {
    const labels = await preparedLabelCoverage([
        { ...clip('straight-a', 0, 0.4), clipLabel: 'Straight' },
        { ...clip('straight-b', 1, 1.4), clipLabel: 'Straight' },
        { ...clip('hairpin-a', 2, 2.4), clipLabel: 'Hairpin' },
        { ...clip('hairpin-b', 3, 3.4), clipLabel: 'Hairpin' },
    ]);
    expect(labels.train).toEqual(new Set(['Straight', 'Hairpin']));
    expect(labels.validation).toEqual(labels.train);
});

it('covers consecutive maneuvers without reusing the frames where annotations meet', async () => {
    const labels = await preparedLabelCoverage([
        { ...clip('first', 0, 12), clipLabel: 'Straight' },
        { ...clip('second', 12, 24), clipLabel: 'Hairpin' },
        { ...clip('third', 23, 35), clipLabel: 'Chicane' },
    ]);
    expect(labels.train).toEqual(new Set(['Straight', 'Hairpin', 'Chicane']));
    expect(labels.fullValidation).toEqual(labels.train);
});

it.each([1, 2])('holds out separate footage for each long label across %i source(s) and keeps the only short failure for training',
    async sources => {
        const hairpin = sources === 1 ? clip('hairpin', 14, 26) : clip('hairpin', 0, 12, 'video-b', 'telemetry-b');
        const labels = await preparedLabelCoverage([
            { ...clip('only failure', 0, 0.4), clipLabel: 'Pit entry', clipOutcome: 'failed' },
            { ...clip('straight', 1, 13), clipLabel: 'Straight', clipOutcome: 'success' },
            { ...clip('overlap', 2, 12, 'video', 'telemetry-c'), clipLabel: 'Straight', clipOutcome: 'success' },
            { ...hairpin, clipLabel: 'Hairpin', clipOutcome: 'success' },
        ]);
        expect(labels.train).toEqual(new Set(['Pit entry', 'Straight', 'Hairpin']));
        expect(labels.validation).toEqual(new Set(['Straight', 'Hairpin']));
    });

it('round-trips outcomes to replay, keeping the only failed source available for training', async () => {
    const { batches } = mockArchive();
    const inputs: PreparedRecordedClip[] = [
        { ...clip('first', 0, 4), clipLabel: 'Traffic', clipOutcome: 'success' },
        { ...clip('second', 0, 4, 'video-b', 'telemetry-b'), clipOutcome: 'success' },
        { ...clip('only failure', 0, 2, 'video-c', 'telemetry-c'), clipLabel: 'Traffic', clipOutcome: 'failed' },
    ];
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
    }, seed(), active);
    const training = new Set<string>();
    const heldOut = new Set<string>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        const source = inputs.find(input => input.clipId === saved.clipId)!;
        expect(saved.clipOutcome).toBe(source.clipOutcome);
        if (partition(0) === 'validation') heldOut.add(saved.clipId);
        await replayPreparedClip(saved, frames, partition, 'train', async frame => {
            expect(frame.clipOutcome).toBe(source.clipOutcome);
            expect(frame.clipLabel).toBe(source.clipLabel);
            training.add(frame.clipOutcome!);
        }, active);
    }, active);
    expect(training).toEqual(new Set(['success', 'failed']));
    expect(heldOut.size).toBe(1);
    expect(heldOut).not.toContain('only failure');
    const first = batches()[0][0] as PreparedRecordedClip;
    first.clipOutcome = 'failed';
    await expect(forEachPreparedRecordedClip(folder, jest.fn(), active)).rejects.toThrow(/incomplete or unsupported/);
});

it('keeps label dimensions together through preparation and replay and lists each label once for evaluation', async () => {
    const { batches, files } = mockArchive();
    const clipLabels = { action: 'Traffic', cornerAngle: 'Decreasing radius corner', cornerType: 'Hairpin' };
    const summary = await prepareRecordedClips(folder, async consumer => {
        await writeTrainingFootage(consumer, { ...clip('turn', 0, 3), clipLabels, clipOutcome: 'success' });
        await writeTrainingFootage(consumer, { ...clip('legacy', 4, 6), clipLabel: 'Traffic' });
        await writeTrainingFootage(consumer, clip('empty', 7, 9));
    }, seed(), active);
    expect(summary?.clipLabels).toEqual(['Hairpin', 'Decreasing radius corner', 'Traffic', ...unspecified]);
    expect((await inspectPreparedRecordedClips(folder)).summary).toEqual(summary);
    const replayed = jest.fn();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        if (saved.clipId !== 'turn') return;
        expect(saved.clipLabels).toEqual(clipLabels);
        expect(saved.clipLabel).toBeUndefined();
        await replayPreparedClip(saved, frames, partition, 'train', replayed, active);
    }, active);
    expect(replayed).toHaveBeenCalledWith(expect.objectContaining({ clipLabels, clipOutcome: 'success' }));

    const first = batches()[0][0] as PreparedRecordedClip;
    first.clipLabels = { ...clipLabels, action: 'Defend' };
    await expect(forEachPreparedRecordedClip(folder, jest.fn(), active)).rejects.toThrow(/incomplete or unsupported/);
    const dataset = files.get('dataset')!.metadata as { clips: PreparedRecordedClip[] };
    dataset.clips[0].clipLabels = { cornerType: 'Defend' };
    await expect(inspectPreparedRecordedClips(folder)).rejects.toThrow(/incomplete or unsupported/);
});

it('keeps a short failure at the end of a recording in training even when the preferred holdout is the suffix', async () => {
    mockArchive();
    await prepareRecordedClips(folder, async consumer => {
        await writeTrainingFootage(consumer, { ...clip('first', 0, 4), clipOutcome: 'success' });
        await writeTrainingFootage(consumer, { ...clip('last', 5, 5.4), clipOutcome: 'failed' });
    }, () => 0.1, active);
    const assignments = new Set<string>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        for await (const frame of frames) assignments.add(`${saved.clipOutcome} ${partition(frame.videoSampleTime)}`);
    }, active);
    expect(assignments).toEqual(new Set(['success validation', 'success train', 'failed train']));
});

it('rejects unknown outcomes before writing prepared clips', async () => {
    const { api } = mockArchive();
    const input = { ...clip('invalid', 0, 2), clipOutcome: 'invalid' } as unknown as PreparedRecordedClip;
    await expect(prepareRecordedClips(folder, consumer => consumer.beginClip(input), seed(), active))
        .rejects.toThrow(/incomplete or unsupported/);
    expect(api.commit).not.toHaveBeenCalled();
    expect(api.cancel).toHaveBeenCalled();
});

it('rejects labels from the wrong dimension before writing prepared clips', async () => {
    const { api } = mockArchive();
    const input = { ...clip('invalid', 0, 2), clipLabels: { action: 'Hairpin' } };
    await expect(prepareRecordedClips(folder, consumer => consumer.beginClip(input), seed(), active))
        .rejects.toThrow(/incomplete or unsupported/);
    expect(api.commit).not.toHaveBeenCalled();
});

it('applies one chronological cut to overlapping clips from a single source and reuses it on later reads', async () => {
    mockArchive();
    const inputs = [clip('first', 0, 10), clip('overlap', 2, 9)];
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
    }, seed(), active);
    const readSplit = async () => {
        const partitions = new Map<number, string>();
        await forEachPreparedRecordedClip(folder, async (_saved, frames, partition) => {
            for await (const { videoSampleTime } of frames) {
                const current = partition(videoSampleTime);
                expect(current).toBe(partitions.get(videoSampleTime) ?? current);
                partitions.set(videoSampleTime, current);
            }
        }, active);
        return Array.from(partitions.values());
    };
    const partitions = await readSplit();
    expect(partitions.filter((partition) => partition === 'train').length).toBeGreaterThan(7);
    expect(partitions).toContain('validation');
    expect(await readSplit()).toEqual(partitions);
});

it('keeps the only usable examples of specified and unspecified actions when a third source lacks vision', async () => {
    mockArchive();
    const inputs = [{ ...clip('driver-a', 1, 1.4), clipLabel: 'Defend' }, clip('driver-b', 0, 0.6, 'video-b', 'telemetry-b')];
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
        await writeTrainingFootage(consumer, clip('no-vision', 0, 6, 'video-c', 'telemetry-c'), false);
    }, seed(), active);
    const partitions = new Set<string>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        for await (const { videoSampleTime } of frames) partitions.add(`${saved.clipId} ${partition(videoSampleTime)}`);
    }, active);
    expect(partitions).toEqual(new Set(['driver-a train', 'driver-b train', 'no-vision train']));
    const trainingOrigins = new Map<string, number>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        await replayPreparedClip(saved, frames, partition, 'train', async ({ vision, replayRole }) => {
            if (vision && replayRole === 'origin') {
                trainingOrigins.set(saved.clipId, (trainingOrigins.get(saved.clipId) ?? 0) + 1);
            }
        }, active);
    }, active);
    expect(trainingOrigins).toEqual(new Map([['driver-a', 5], ['driver-b', 7]]));
});

it('can hold out part of a single recording with less than five seconds of footage', async () => {
    mockArchive();
    const input = clip('short', 0, 2);
    await prepareRecordedClips(folder, consumer => writeTrainingFootage(consumer, input), seed(), active);
    const partitions = new Set<string>();
    await forEachPreparedRecordedClip(folder, async (_saved, frames, partition) => {
        for await (const { videoSampleTime } of frames) partitions.add(partition(videoSampleTime));
    }, active);
    expect(partitions).toEqual(new Set(['train', 'validation']));
});

it('cancels a partial writer, preserves the prior archive and rejects an incomplete metadata batch', async () => {
    const { api, batches } = mockArchive();
    const saved = await prepareRecordedClips(folder, async ({ beginClip, frame }) => {
        await beginClip(clip('saved', 0, 2));
        await frame({ videoSampleTime: 0, image: image() });
    }, seed(), active);
    let preparing = true;
    await expect(prepareRecordedClips(folder, async ({ beginClip }) => {
        await beginClip(clip('cancelled', 0, 2));
        preparing = false;
    }, seed(), () => preparing, 'b')).resolves.toBeNull();
    expect(api.cancel).toHaveBeenCalledTimes(1);
    await expect(inspectPreparedRecordedClips(folder)).resolves.toEqual({ available: true, summary: saved });
    batches()[2].length = 0;
    await expect(forEachPreparedRecordedClip(folder, async (_clip, frames) => {
        for await (const frame of frames) expect(frame.videoSampleTime).toBe(0);
    }, active)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenLastCalledWith('a');
});

it('leaves legacy prepared samples for the legacy reader', async () => {
    const { api, files } = mockArchive();
    files.set(undefined, { metadata: { version: 6, sampleCount: 2 }, batches: [] });
    const consume = jest.fn();
    await expect(inspectPreparedRecordedClips(folder)).resolves.toEqual({ available: true, summary: null });
    await expect(forEachPreparedRecordedClip(folder, consume, active)).resolves.toBeNull();
    expect(consume).not.toHaveBeenCalled();
    expect(api.close).toHaveBeenCalledTimes(2);
});

it('replays the saved split from a version 1 combined clip archive without any session files', async () => {
    const { files, reads } = mockArchive();
    const input = clip('legacy-clip', 0, 2);
    const { session: { rows, ...session }, ...header } = input;
    files.set(undefined, {
        metadata: { format: 'recorded-driving-clips', version: 1, labels: [], clips: [
            { id: input.clipId, label: null, rowCount: 2, rowBatches: 1, frameCount: 1, visionFrameCount: 0,
                frameBatches: 1, split: { prefix: 'validation', cut: 1 } },
        ] },
        batches: [[{ ...header, session }], rows, [{ videoSampleTime: 0 }], [image()]],
    });
    const extract = jest.fn();
    await expect(prepareArchive(folder, selection(), extract, seed(), active)).resolves.toBeNull();
    expect(extract).not.toHaveBeenCalled();
    const { summary } = await inspectPreparedRecordedClips(folder);
    expect(summary).toMatchObject({ clipCount: 1, frameCount: 1 });
    await expect(forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        expect(saved).toEqual(input);
        expect(partition(0)).toBe('validation');
        expect(partition(1)).toBe('train');
        for await (const frame of frames) expect(frame.videoSampleTime).toBe(0);
    }, active)).resolves.toEqual(summary);
    expect(reads()).toEqual([0, 1, 2]);
});

async function writeSession(open: OpenPreparedClipWriter, index: number, input: PreparedRecordedClip) {
    const output = await open(index);
    const writer = createPreparedClipWriter(output.append, active);
    await writeTrainingFootage(writer, input);
    await output.finishRecording(await writer.finish());
}

async function readPartitions() {
    const clips = new Map<string, Map<number, string>>();
    await forEachPreparedRecordedClip(folder, async (saved, frames, partition) => {
        const assignments = new Map<number, string>();
        clips.set(saved.clipId, assignments);
        for await (const { videoSampleTime } of frames) assignments.set(videoSampleTime, partition(videoSampleTime));
    }, active);
    return clips;
}

it('extracts only new sessions and splits cached and overlapping new footage together in stable order', async () => {
    const { api, files } = mockArchive();
    const inputs = [clip('c', 0, 4), clip('b', 0, 3, 'other-video', 'other-telemetry'), clip('a', 1, 3)];
    await prepareArchive(folder, selection('c'), open => writeSession(open, 0, inputs[0]), seed(), active);
    const original = files.get('c');
    const onPrepare = jest.fn();
    // Only the newly added recordings are still present in the source folder. The second worker completes first.
    await prepareArchive(folder, selection('b', 'a'), async (open, missing) => {
        expect(Array.from(missing)).toEqual(['b', 'a']);
        await writeSession(open, 1, inputs[2]);
        await writeSession(open, 0, inputs[1]);
    }, seed(), active, DEFAULT_DRIVING_CONFIG, { onPrepare });
    expect(onPrepare).toHaveBeenCalledWith(2, 1, true);
    expect(files.get('c')).toBe(original);
    const combined = await readPartitions();
    expect(Array.from(combined.keys())).toEqual(['c', 'b', 'a']);
    combined.get('a')!.forEach((partition, time) => expect(combined.get('c')!.get(time)).toBe(partition));

    const extract = jest.fn();
    const random = jest.fn();
    api.begin.mockClear();
    await prepareArchive(folder, selection('a', 'b', 'c'), extract, random, active, DEFAULT_DRIVING_CONFIG, { onPrepare });
    expect(onPrepare).toHaveBeenLastCalledWith(0, 3, false);
    expect(extract).not.toHaveBeenCalled();
    expect(api.begin).not.toHaveBeenCalled();
    expect(random).not.toHaveBeenCalled();
    expect(await readPartitions()).toEqual(combined);

    // Compare against a fresh, one-pass split of the same clips.
    mockArchive();
    await prepareRecordedClips(folder, async consumer => {
        for (const input of inputs) await writeTrainingFootage(consumer, input);
    }, seed(), active);
    expect(await readPartitions()).toEqual(combined);
});

it('omits explicitly excluded sessions without deleting their cached footage', async () => {
    const { files } = mockArchive();
    await prepareArchive(folder, selection('a', 'b'), async open => {
        await writeSession(open, 0, clip('a', 0, 1));
        await writeSession(open, 1, clip('b', 1, 2));
    }, seed(), active);
    const extract = jest.fn();
    const saved = files.get('b');
    await prepareArchive(folder, { ...selection('a'), excluded: ['b'] }, extract, seed(), active);
    expect(Array.from((await readPartitions()).keys())).toEqual(['a']);
    expect(files.get('b')).toBe(saved);
    await expect(prepareArchive(folder, { sessions: [], excluded: ['a', 'b'] }, extract, seed(), active))
        .rejects.toThrow(/Select at least one/);
    await prepareArchive(folder, selection('a', 'b'), extract, seed(), active);
    expect(Array.from((await readPartitions()).keys())).toEqual(['a', 'b']);
    expect(extract).not.toHaveBeenCalled();
});

it.each([{ start: 0, end: 1 }, { start: 1, end: 2 }])('replaces wider cached footage with the selected $start–$end range even when labels match', async ({ start, end }) => {
    mockArchive();
    const labels = { cornerType: 'Hairpin' };
    await prepareArchive(folder, selection('a'), open => writeSession(open, 0, { ...clip('a', 0, 2), clipLabels: labels }), seed(), active);
    const narrowed = { ...selection('a'), annotations: new Map([['a', [{ start, end, labels }]]]) };
    const extract = jest.fn((open: OpenPreparedClipWriter) => writeSession(open, 0, { ...clip('a', start, end), clipLabels: labels }));
    await prepareArchive(folder, narrowed, extract, seed(), active);
    await prepareArchive(folder, narrowed, extract, seed(), active);
    expect(extract).toHaveBeenCalledTimes(1);
    const times = Array.from((await readPartitions()).get('a')!.keys());
    expect([times[0], times[times.length - 1]]).toEqual([start, end]);
});

it('reuses a range trimmed to the available media without extending the saved footage', async () => {
    mockArchive();
    const selected = { ...selection('a'), annotations: new Map([['a', [{ start: 1, end: 3 }]]]) };
    const extract = jest.fn((open: OpenPreparedClipWriter) => writeSession(open, 0, clip('a', 1, 2)));
    await prepareArchive(folder, selected, extract, seed(), active);
    await prepareArchive(folder, selected, extract, seed(), active);
    expect(extract).toHaveBeenCalledTimes(1);
    const times = Array.from((await readPartitions()).get('a')!.keys());
    expect([times[0], times[times.length - 1]]).toEqual([1, 2]);
});

it('refreshes changed labels and outcomes, reusing equivalent legacy labels and unavailable sources', async () => {
    const { files } = mockArchive();
    const turn = clip('turn', 0, 2);
    await prepareArchive(folder, selection('a', 'b'), async open => {
        await writeSession(open, 0, { ...turn, clipLabel: 'Hairpin' });
        await writeSession(open, 1, clip('other', 2, 4));
    }, seed(), active);
    const other = files.get('b');
    const labels = { cornerType: 'Hairpin' };
    const range = { start: turn.startSeconds, end: turn.endSeconds };
    const same = { ...selection('a'), annotations: new Map([['a', [{ ...range, labels }]]]) };
    const extract = jest.fn();
    await prepareArchive(folder, same, extract, seed(), active);
    expect(extract).not.toHaveBeenCalled();

    const clipLabels = { ...labels, action: 'Defend' };
    for (const outcome of [undefined, 'failed'] as const) {
        const changed = { ...selection('a'), annotations: new Map([['a', [{ ...range, labels: clipLabels, outcome }]]]) };
        const summary = await prepareArchive(folder, changed, async (open, missing) => {
            expect(Array.from(missing)).toEqual(['a']);
            await writeSession(open, 0, { ...turn, clipLabels, clipOutcome: outcome });
        }, seed(), active);
        expect(summary).toMatchObject({ clipCount: 2,
            clipLabels: ['Hairpin', 'Unspecified corner angle', 'Defend', 'Unspecified corner type', 'Unspecified action'] });
        expect(files.get('b')).toBe(other);
        await prepareArchive(folder, changed, extract, seed(), active);
        expect(extract).not.toHaveBeenCalled();
        const restored: PreparedRecordedClip[] = [];
        await forEachPreparedRecordedClip(folder, async saved => { restored.push(saved); }, active);
        expect(restored.map(({ clipId }) => clipId)).toEqual(['turn', 'other']);
        expect(restored[0].clipLabels).toEqual(clipLabels);
        expect(restored[0].clipOutcome).toBe(outcome);
    }
});

it.each(['missing', 'invalid', 'incomplete'])('replaces only the %s session and keeps the other recording', async cause => {
    const { files } = mockArchive();
    const selected = selection('a', 'b');
    await prepareArchive(folder, selected, async open => {
        await writeSession(open, 0, clip('a', 0, 1));
        await writeSession(open, 1, clip('b', 1, 2));
    }, seed(), active);
    const first = files.get('a');
    if (cause === 'missing') files.delete('b');
    if (cause === 'invalid') files.get('b')!.metadata = {};
    if (cause === 'incomplete') files.get('b')!.batches.pop();
    await prepareArchive(folder, selected, async (open, missing) => {
        expect(Array.from(missing)).toEqual(['b']);
        await writeSession(open, 0, clip('replacement', 1, 2));
    }, seed(), active);
    expect(files.get('a')).toBe(first);
    expect(Array.from((await readPartitions()).keys())).toEqual(['a', 'replacement']);
});

it('rebuilds a missing dataset index from session files without requiring the original recordings', async () => {
    const { api, files } = mockArchive();
    await prepareArchive(folder, selection('a'), open => writeSession(open, 0, clip('a', 0, 3)), seed(), active);
    const original = await readPartitions();
    files.delete('dataset');
    const extract = jest.fn();
    api.begin.mockClear();
    await prepareArchive(folder, selection(), extract, seed(), active);
    expect(extract).not.toHaveBeenCalled();
    expect(api.begin.mock.calls).toEqual([[folder, 'dataset']]);
    expect(await readPartitions()).toEqual(original);
});

it('updates a split made before unspecified labels once without re-extracting sessions', async () => {
    const { api, files } = mockArchive();
    await prepareArchive(folder, selection('a', 'b'), async open => {
        await writeSession(open, 0, clip('a', 0, 0.4));
        await writeSession(open, 1, clip('b', 0, 0.4, 'other-video', 'other-telemetry'));
    }, seed(), active);
    const original = await readPartitions();
    const legacy = files.get('dataset')!.metadata as { splitVersion?: number; clips: { split: { prefix: string } }[] };
    delete legacy.splitVersion;
    for (const entry of legacy.clips) entry.split = { prefix: 'train' };
    expect(await readPartitions()).not.toEqual(original);

    const extract = jest.fn();
    const onPrepare = jest.fn();
    api.begin.mockClear();
    for (const splitting of [true, false]) {
        const summary = await prepareArchive(folder, selection(), extract, seed(), active, DEFAULT_DRIVING_CONFIG, { onPrepare });
        expect(summary?.clipLabels).toEqual(unspecified);
        expect(onPrepare).toHaveBeenLastCalledWith(0, 2, splitting);
        expect(await readPartitions()).toEqual(original);
    }
    expect(extract).not.toHaveBeenCalled();
    expect(api.begin.mock.calls).toEqual([[folder, 'dataset']]);
});

it('keeps finished sessions after cancellation and retries only the unfinished recording', async () => {
    const { files, staged } = mockArchive();
    let running = true;
    const selected = selection('a', 'b');
    await expect(prepareArchive(folder, selected, async open => {
        await writeSession(open, 0, clip('a', 0, 1));
        const partial = await open(1);
        await partial.append(['unfinished']);
        running = false;
    }, seed(), () => running)).resolves.toBeNull();
    expect(Array.from(files.keys())).toEqual(['a']);
    expect(staged.size).toBe(0);
    await expect(inspectPreparedRecordedClips(folder)).resolves.toEqual({ available: true, summary: null });
    await prepareArchive(folder, selected, async (open, missing) => {
        expect(Array.from(missing)).toEqual(['b']);
        await writeSession(open, 0, clip('b', 1, 2));
    }, seed(), active);
    expect(Array.from((await readPartitions()).keys())).toEqual(['a', 'b']);
});

it.each(['stop', 'write error', 'duplicate', 'label mismatch'])('preserves the prior dataset on %s', async failure => {
    const { api, staged } = mockArchive();
    const prior = await prepareRecordedClips(folder, writer => writeTrainingFootage(writer, clip('prior', 0, 1)), seed(), active);
    let running = true;
    if (failure === 'write error') api.append.mockRejectedValueOnce(new Error('disk full'));
    const run = prepareArchive(folder, selection('b'), async open => {
        const output = await open(0);
        const writer = createPreparedClipWriter(output.append, active);
        await writeTrainingFootage(writer, clip(failure === 'duplicate' ? 'prior' : 'next', 1, 2));
        const recording = await writer.finish();
        if (failure === 'label mismatch') recording.labels = ['other'];
        await output.finishRecording(recording);
    }, seed(), () => running, DEFAULT_DRIVING_CONFIG, {
        onPrepare() { if (failure === 'stop') running = false; },
    });
    const result = await run.catch(error => error);
    expect(result).toEqual(failure === 'stop' ? null : expect.objectContaining({
        message: expect.stringMatching(/disk full|incomplete or unsupported|labels changed/),
    }));
    expect(staged.size).toBe(0);
    expect((await inspectPreparedRecordedClips(folder)).summary).toEqual(prior);
    expect(Array.from((await readPartitions()).keys())).toEqual(['prior']);
});
