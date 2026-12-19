import { createPreparedClipWriter, forEachPreparedRecordedClip, prepareRecordedClips as prepareArchive, readPreparedRecordedClipsSummary,
    type PreparedClipConsumer, type PreparedRecordedClip } from './driving-prepared-clips';
import { DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES } from './driving-model-config';
import { archiveRecordedVisionFrame, restoreRecordedVisionFrame } from './driving-recorded-input-archive';
import { recordedTrainingRandom } from './driving-recorded-random';
import { replayPreparedClip } from './driving-replay-prepared-clips';
import { trainingFixture } from './training-fixtures';

const folder = 'C:/recordings';
const active = () => true;
const seed = () => recordedTrainingRandom(42, 'split');

function prepareRecordedClips(path: string, write: (consumer: PreparedClipConsumer) => Promise<void>, random: () => number,
    running: () => boolean) {
    return prepareArchive(path, async open => {
        const output = await open();
        const writer = createPreparedClipWriter(output.append, running);
        await write(writer);
        output.finishRecording(0, await writer.finish());
    }, random, running);
}

function mockArchive() {
    let metadata: unknown;
    const staged = new Map<string, unknown[][]>();
    let next = 0;
    let batches: unknown[][] = [];
    const api = {
        selectWorkingFolder: jest.fn(),
        begin: jest.fn(async () => {
            const token = String(++next);
            staged.set(token, []);
            return token;
        }),
        append: jest.fn(async (token: string, batch: unknown[]) => { staged.get(token)!.push(batch); }),
        merge: jest.fn(async (target: string, source: string, start: number, count: number) => {
            staged.get(target)!.push(...staged.get(source)!.slice(start, start + count));
        }),
        commit: jest.fn(async (token: string, manifest: unknown) => {
            metadata = manifest;
            batches = staged.get(token) ?? [];
            staged.delete(token);
        }),
        cancel: jest.fn(async (token: string) => { staged.delete(token); }),
        open: jest.fn(async () => metadata === undefined ? null : { token: 'read', metadata, batchCount: batches.length }),
        read: jest.fn(async (_token: string, index: number) => batches[index]),
        close: jest.fn(),
    };
    window.preparedDrivingSamples = api;
    return { api, staged, batches: () => batches };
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

it('saves full telemetry and every frame, and replays segmentation and depth without loading the original images', async () => {
    const { api, batches } = mockArchive();
    const input = clip('first', 1, 4);
    const { observation } = trainingFixture();
    const vision = archiveRecordedVisionFrame(observation.vision);
    await expect(prepareRecordedClips(folder, async ({ beginClip, frame }) => {
        await beginClip(input);
        await frame({ videoSampleTime: 1, image: image(), vision });
        await frame({ videoSampleTime: 1.025, image: image(), vision });
        await frame({ videoSampleTime: 1.04, image: image(), visionError: 'No depth' });
        await frame({ videoSampleTime: 4, image: image(), vision });
    }, seed(), active)).resolves.toEqual({ clipCount: 1, frameCount: 4, visionFrameCount: 3, clipLabels: [null], labels: [...vision.classNames] });
    expect(batches()).toHaveLength(4);
    expect(batches()[3]).toHaveLength(4);
    expect(batches()[3][0]).toEqual({ type: 'image/png', bytes: Uint8Array.of(1, 2, 3).buffer });
    expect(api.read).not.toHaveBeenCalled();
    const summary = await readPreparedRecordedClipsSummary(folder);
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
    expect(api.read.mock.calls.map(([, index]) => index)).toEqual([0, 1, 2]);
    expect(api.close).toHaveBeenCalledTimes(2);
});

it('tracks archive batches across skipped clips and images and stops reporting on cancellation', async () => {
    const { api } = mockArchive();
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
    expect(api.read.mock.calls.map(([, index]) => index)).toEqual([0, 1, 4, 5, 6]);
    expect(progress.mock.calls).toEqual([[0, 8], [1, 8], [4, 8], [5, 8], [6, 8], [8, 8]]);

    progress.mockClear();
    api.read.mockClear();
    let running = true;
    await expect(forEachPreparedRecordedClip(folder, async () => { running = false; }, () => running, progress))
        .resolves.toBeNull();
    expect(progress.mock.calls).toEqual([[0, 8], [1, 8]]);
    expect(api.read).toHaveBeenCalledTimes(2);
    expect(api.close).toHaveBeenCalledTimes(2);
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

it('keeps both short demonstrations when a third source lacks segmentation and depth', async () => {
    mockArchive();
    const inputs = [clip('driver-a', 1, 1.4), clip('driver-b', 0, 0.6, 'video-b', 'telemetry-b')];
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
    }, seed(), () => preparing)).resolves.toBeNull();
    expect(api.cancel).toHaveBeenCalledTimes(1);
    await expect(readPreparedRecordedClipsSummary(folder)).resolves.toEqual(saved);
    batches()[2].length = 0;
    await expect(forEachPreparedRecordedClip(folder, async (_clip, frames) => {
        for await (const frame of frames) expect(frame.videoSampleTime).toBe(0);
    }, active)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenCalledTimes(2);
});

it('leaves legacy prepared samples for the legacy reader', async () => {
    const { api } = mockArchive();
    await api.commit('legacy', { version: 6, sampleCount: 2 });
    const consume = jest.fn();
    await expect(readPreparedRecordedClipsSummary(folder)).resolves.toBeNull();
    await expect(forEachPreparedRecordedClip(folder, consume, active)).resolves.toBeNull();
    expect(consume).not.toHaveBeenCalled();
    expect(api.close).toHaveBeenCalledTimes(2);
});

it('merges worker ranges in selection order and splits the combined footage once, independent of completion order', async () => {
    const { api, staged, batches } = mockArchive();
    const inputs = [clip('a', 0, 1), clip('b', 0, 1, 'other-video', 'other-telemetry'), clip('c', 0, 1)];
    await prepareRecordedClips(folder, async writer => {
        for (const input of inputs) await writeTrainingFootage(writer, input);
    }, seed(), active);
    const serialManifest = api.commit.mock.calls[0][1];
    expect(api.merge).not.toHaveBeenCalled();
    const order: string[] = [];
    const random = seed();
    await prepareArchive(folder, async open => {
        const slow = await open();
        const fast = await open();
        for (const index of [1, 2, 0]) {
            const output = index ? fast : slow;
            const writer = createPreparedClipWriter(output.append, active);
            await writeTrainingFootage(writer, inputs[index]);
            output.finishRecording(index, await writer.finish());
        }
        order.push('extracted');
    }, () => {
        expect(order[order.length - 1]).toBe('preparing');
        return random();
    }, active, DEFAULT_DRIVING_CONFIG, {
        onMerge(completed, total, workerCount) { order.push(`${workerCount}: ${completed}/${total}`); },
        onPrepare() { order.push('preparing'); },
    });
    expect(order).toEqual(['extracted', '2: 0/12', '2: 4/12', '2: 8/12', '2: 12/12', 'preparing']);
    expect(api.merge.mock.calls).toEqual([['4', '2', 0, 4], ['4', '3', 0, 4], ['4', '3', 4, 4]]);
    expect(api.commit).toHaveBeenLastCalledWith('4', serialManifest);
    expect(batches().filter((_, index) => index % 4 === 0).map(([header]) => header))
        .toEqual(inputs.map(({ clipId }) => expect.objectContaining({ clipId })));
    const restored: string[] = [];
    await forEachPreparedRecordedClip(folder, async (saved, frames) => {
        restored.push(saved.clipId);
        for await (const frame of frames) expect(frame.vision).toBeDefined();
    }, active);
    expect(restored).toEqual(['a', 'b', 'c']);
    expect(staged.size).toBe(0);
});

it.each(['stop', 'write error', 'duplicate', 'label mismatch'])('discards unpublished files on %s', async failure => {
    const { api, staged } = mockArchive();
    const prior = await prepareRecordedClips(folder, writer => writer.beginClip(clip('prior', 0, 1)), seed(), active);
    let running = true;
    const onPrepare = jest.fn();
    if (failure === 'write error') api.merge.mockRejectedValueOnce(new Error('disk full'));
    const run = prepareArchive(folder, async open => {
        for (const index of [0, 1]) {
            const output = await open();
            const writer = createPreparedClipWriter(output.append, active);
            await writeTrainingFootage(writer, clip(failure === 'duplicate' ? 'same' : String(index), 0, 1));
            const recording = await writer.finish();
            if (index === 1 && failure === 'label mismatch') recording.labels = ['other'];
            output.finishRecording(index, recording);
        }
    }, seed(), () => running, DEFAULT_DRIVING_CONFIG, {
        onMerge(completed) { if (failure === 'stop' && completed) running = false; }, onPrepare,
    });
    const result = await run.catch(error => error);
    expect(result).toEqual(failure === 'stop' ? null : expect.objectContaining({
        message: expect.stringMatching(/disk full|incomplete or unsupported|labels changed/),
    }));
    expect(onPrepare).not.toHaveBeenCalled();
    expect(api.commit).toHaveBeenCalledTimes(1);
    expect(staged.size).toBe(0);
    await expect(readPreparedRecordedClipsSummary(folder)).resolves.toEqual(prior);
});
