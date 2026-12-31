import { cloneConfig } from './driving-model-config';
import { drivingReward } from './driving-observation';
import { loadPreparedRecordedSamples, readPreparedRecordedInput,
    readPreparedRecordedSamplesSummary, recordedPreparationKey,
    savePreparedRecordedSamples, type PreparedRecordedFrame, type PreparedRecordedSamples } from './driving-prepared-samples';
import { archiveRecordedVisionFrame, restoreRecordedVisionFrame } from './driving-recorded-input-archive';
import { isConsecutiveRecordedObservation } from './recorded-driving-replay';
import { trainingFixture } from './training-fixtures';

afterEach(() => { delete window.preparedDrivingSamples; });

function mockBinaryStorage() {
    let metadata: unknown;
    const batches: unknown[][] = [];
    const { serialize, deserialize } = jest.requireActual('v8');
    window.preparedDrivingSamples = {
        selectWorkingFolder: jest.fn(),
        begin: jest.fn(async () => 'write'),
        append: async (_token, batch) => { batches.push(deserialize(serialize(batch))); },
        listSessions: jest.fn(),
        commit: async (_token, value) => { metadata = deserialize(serialize(value)); },
        cancel: jest.fn(),
        open: async () => ({ token: 'read', metadata, batchCount: batches.length }),
        read: async (_token, index) => batches[index],
        close: jest.fn(),
    };
    return batches;
}

it('restores scored observations and centerline keys across storage batches without a lap archive', async () => {
    const folder = 'C:/recordings';
    const config = cloneConfig();
    config.aggression = 20;
    config.actions.planTimesSeconds = [0];
    const key = recordedPreparationKey(config);
    const { vision, ...observation } = trainingFixture(1000, config.aggression).observation;
    const archived = archiveRecordedVisionFrame(vision);
    const frames: PreparedRecordedFrame[] = Array.from({ length: 18 }, (_, index) => ({
        recordingId: 'lap', sourceId: 'lap', videoSeconds: 1 + index / 10,
        startsRange: index === 0 || index === 17, historyOnly: false, vision: archived,
        observation: { ...observation, capturedAt: 1000 + index * 100, measuredAt: 1000 + index * 100,
            normalizedPosition: 0.1 + index / 100, centerlineKey: index < 17 ? observation.centerlineKey : 'updated-map' },
    }));
    const batches = mockBinaryStorage();
    const partitions = frames.map((_, index) => index < 17 ? 'train' as const : null);
    const input = { frame: 15, history: [12, 13, 14] };
    const action = { gear: 1, pedal: 0.25, steering: -0.1 };
    const samples: PreparedRecordedSamples['samples'] = [{
        partition: 'train', input, startSeconds: 2.5, endSeconds: 2.6, targets: [{ step: 0, frame: 16 }],
        sac: { reward: -0.25, plan: [
            { step: 0, action, speedKmh: 30, localVelocity: [0, 8, 0] },
        ] },
    }];
    const labels = [...vision.classNames];
    await savePreparedRecordedSamples(folder, key, { labels, frames, partitions, samples });
    expect(batches).toHaveLength(3);
    const file = (await window.preparedDrivingSamples!.open(folder))!;
    expect(file.metadata).not.toHaveProperty('references');
    await window.preparedDrivingSamples!.close(file.token);
    await expect(readPreparedRecordedSamplesSummary(folder, key)).resolves.toEqual({ labels, sampleCount: 1 });
    const loaded = await loadPreparedRecordedSamples(folder, key);
    if (!loaded) throw new Error('Expected saved samples');
    expect(loaded.clipLabels).toBeUndefined();
    expect(loaded.partitions).toEqual(partitions);
    expect(loaded.samples).toEqual(samples);
    const before = loaded.frames[15].observation!;
    const after = loaded.frames[16].observation!;
    expect(before.centerlineKey).toBe(observation.centerlineKey);
    expect(before).not.toHaveProperty('referenceSpeed');
    expect(before).not.toHaveProperty('reference');
    expect(after.centerlineKey).not.toBe(loaded.frames[17].observation!.centerlineKey);
    expect(isConsecutiveRecordedObservation(before, after, config)).toBe(true);
    expect(drivingReward(before, after, config)).toEqual(drivingReward(frames[15].observation!, frames[16].observation!, config));

    const legacyKey = JSON.parse(key);
    legacyKey.splice(5, 0, { timingWeight: 1, speedTolerance: 20 });
    mockBinaryStorage();
    const legacyFrames = frames.map(frame => ({ ...frame, clipLabel: 'Hairpin' }));
    await savePreparedRecordedSamples(folder, JSON.stringify(legacyKey), {
        labels, frames: legacyFrames, partitions, samples, clipLabels: ['Hairpin', 'Straight'],
    });
    await expect(readPreparedRecordedSamplesSummary(folder, key)).resolves.toEqual({ labels, sampleCount: 1 });
    await expect(loadPreparedRecordedSamples(folder, key)).resolves.toMatchObject({
        samples, clipLabels: ['Hairpin', 'Straight', 'Unspecified corner angle', 'Unspecified action'],
    });
    const otherKey = recordedPreparationKey({ ...config, aggression: config.aggression + 1 });
    await expect(loadPreparedRecordedSamples(folder, otherKey)).rejects.toThrow(/different settings/);
});

it('restores current frames and their three preceding captures in order with shared binary vision', async () => {
    const batches = mockBinaryStorage();
    const folder = 'C:/recordings';
    const key = recordedPreparationKey(cloneConfig());
    const { vision, ...observation } = trainingFixture().observation;
    const { capturedAt, measuredAt, session, context, centerlineKey } = observation;
    const features = observation.features.map(value => value * 0.5);
    const labels = [...vision.classNames];
    const dimensions = { cornerType: 'Kink', cornerAngle: 'Constant radius corner', action: 'Traffic' };
    const base = { recordingId: 'lap', sourceId: 'lap', clipLabels: dimensions,
        vision: archiveRecordedVisionFrame(vision) };
    const frames: PreparedRecordedFrame[] = [
        { ...base, videoSeconds: 1, telemetryIndex: 10, startsRange: true, historyOnly: true,
            history: { capturedAt, measuredAt, session, context, centerlineKey, features } },
        { ...base, videoSeconds: 1.02, telemetryIndex: 11, startsRange: false, historyOnly: true,
            observation: { ...observation, capturedAt: 1020, measuredAt: 1020 } },
        { ...base, videoSeconds: 1.04, telemetryIndex: 12, startsRange: false, historyOnly: true,
            observation: { ...observation, capturedAt: 1040, measuredAt: 1040 } },
        { ...base, videoSeconds: 1.06, videoSampleTime: 1.065, telemetryIndex: 13, startsRange: false, historyOnly: false,
            observation: { ...observation, capturedAt: 1060, measuredAt: 1060 } },
        { ...base, recordingName: 'Test lap', videoSeconds: 1.16, telemetryIndex: 18, startsRange: false, historyOnly: false,
            trajectoryLocalVelocity: [0.1, 25, -0.01],
            observation: { ...observation, capturedAt: 1160, measuredAt: 1160 } },
    ];
    const clipLabels = ['Kink', 'Constant radius corner', 'Traffic', null];
    const partitions: PreparedRecordedSamples['partitions'] = frames.map(() => 'validation');
    const samples: PreparedRecordedSamples['samples'] = [{ partition: 'validation', input: { frame: 3, history: [0, 1, 2] },
        startSeconds: 1.06, endSeconds: 1.16, targets: [{ step: 0, frame: 4 }] }];
    await savePreparedRecordedSamples(folder, key, { frames, labels, clipLabels, partitions, samples });
    expect(batches[0][1]).toMatchObject({ vision: 0 });
    expect(batches[0][4]).toMatchObject({ vision: 0 });
    expect(batches[0][3]).not.toHaveProperty('clipOutcome');
    batches[0][3] = { ...batches[0][3] as object, clipOutcome: 'failed' };
    await expect(readPreparedRecordedSamplesSummary(folder, key)).resolves.toEqual({ labels, sampleCount: 1 });
    const loaded = await loadPreparedRecordedSamples(folder, key);
    if (!loaded) throw new Error('Expected saved samples');
    expect(loaded.clipLabels).toEqual(clipLabels);
    expect(loaded.partitions).toEqual(partitions);
    expect(loaded.frames[3].videoSampleTime).toBe(1.065);
    expect(loaded.frames[3]).not.toHaveProperty('clipOutcome');
    expect(loaded.frames[3].clipLabels).toEqual(dimensions);
    expect(loaded.frames[3].trajectoryLocalVelocity).toBeUndefined();
    expect(loaded.frames[4]).toMatchObject({ recordingName: 'Test lap', trajectoryLocalVelocity: [0.1, 25, -0.01] });
    expect(loaded.frames[4].observation).not.toHaveProperty('trajectoryLocalVelocity');
    expect(loaded.frames.map(({ telemetryIndex, startsRange, historyOnly }) => [telemetryIndex, startsRange, historyOnly]))
        .toEqual([[10, true, true], [11, false, true], [12, false, true], [13, false, false], [18, false, false]]);
    expect(loaded.frames[0].history?.centerlineKey).toBe(centerlineKey);
    expect(loaded.frames[0].vision).toBe(loaded.frames[3].vision);
    expect(await restoreRecordedVisionFrame(loaded.frames[3].vision!)).toEqual(vision);
    const input = await readPreparedRecordedInput(loaded.frames, loaded.samples[0].input);
    expect(input.features).toEqual(observation.features);
    expect(input.recurrent?.episode).toBe(session);
    expect(input).not.toHaveProperty('clipOutcome');
    expect(input).not.toHaveProperty('clipLabels');
    expect(input.history.map(frame => frame.capturedAt)).toEqual([capturedAt, 1020, 1040]);
    expect(input.history.map(frame => frame.features)).toEqual([features, observation.features, observation.features]);
    expect(input.history[0].features).not.toBe(loaded.frames[0].history!.features);
    expect(input.history.every(frame => frame.vision === input.vision)).toBe(true);
    const stored = batches[0][0] as { history: { features?: number[]; centerlineKey?: string } };
    for (const invalid of [undefined, '', 'different-map']) {
        stored.history.centerlineKey = invalid;
        await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
    }
    stored.history.centerlineKey = centerlineKey;
    const target = (batches[0][4] as PreparedRecordedFrame).observation!;
    target.centerlineKey = 'different-map';
    await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
    target.centerlineKey = centerlineKey;
    for (const invalid of [undefined, [], [...features, 0], features.map(() => NaN)]) {
        stored.history.features = invalid;
        await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
    }
    stored.history.features = features;
    await expect(savePreparedRecordedSamples(folder, key, { frames, labels, samples,
        partitions: ['validation', 'validation', 'validation', 'validation', 'train'] })).rejects.toThrow(/incomplete or unsupported/);
    const savedFrame = batches[0][1] as object;
    batches[0][1] = { ...savedFrame, clipLabels: { cornerAngle: 'Traffic' } };
    await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
    batches[0][1] = { ...savedFrame, vision: 2 };
    await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
});

it('round-trips windows and reports progress across validated frame and sample batches', async () => {
    const batches = mockBinaryStorage();
    const { vision, ...observation } = trainingFixture().observation;
    const archived = archiveRecordedVisionFrame(vision);
    const labels = [...vision.classNames];
    const folder = 'C:/recordings';
    const key = recordedPreparationKey(cloneConfig());
    const frames: PreparedRecordedFrame[] = Array.from({ length: 134 }, (_, index) => ({
        recordingId: 'lap', sourceId: 'lap', startsRange: index === 0, historyOnly: false, vision: archived,
        videoSeconds: index / 2,
        observation: { ...observation, capturedAt: index * 500, measuredAt: index * 500 },
    }));
    const partitions: PreparedRecordedSamples['partitions'] = frames.map(() => 'validation');
    const samples: PreparedRecordedSamples['samples'] = Array.from({ length: 130 }, (_, index) => ({
        partition: 'validation', startSeconds: (index + 3) / 2, endSeconds: (index + 4) / 2,
        input: { frame: index + 3, history: [index, index + 1, index + 2] }, targets: [{ step: 0, frame: index + 4 }],
    }));
    await expect(savePreparedRecordedSamples(folder, key, { frames, labels, partitions, samples })).resolves.toEqual({
        labels, sampleCount: 130,
    });
    expect(batches.slice(-2).map(batch => batch.length)).toEqual([128, 2]);
    const progress = jest.fn();
    await expect(loadPreparedRecordedSamples(folder, key, undefined, progress)).resolves.toMatchObject({ samples, sampleCount: 130 });
    expect(progress.mock.calls).toEqual(Array.from({ length: batches.length + 1 }, (_, index) => [index, batches.length]));
    progress.mockClear();
    let running = true;
    await expect(loadPreparedRecordedSamples(folder, key, () => running, (completed, total) => {
        progress(completed, total);
        if (completed === 1) running = false;
    })).resolves.toBeNull();
    expect(progress.mock.calls).toEqual([[0, batches.length], [1, batches.length]]);
    progress.mockClear();
    batches[batches.length - 1].pop();
    await expect(loadPreparedRecordedSamples(folder, key, undefined, progress)).rejects.toThrow(/incomplete or unsupported/);
    expect(progress).toHaveBeenLastCalledWith(batches.length - 1, batches.length);
});

it('restores the scored prefix of a short training clip from a prepared archive', async () => {
    mockBinaryStorage();
    const key = recordedPreparationKey(cloneConfig());
    const { vision, ...observation } = trainingFixture().observation;
    const archived = archiveRecordedVisionFrame(vision);
    const frames: PreparedRecordedFrame[] = Array.from({ length: 7 }, (_, index) => ({
        recordingId: 'lap', sourceId: 'video', clipId: 'warmup', startsRange: index === 0, historyOnly: index < 3,
        videoSeconds: 1 + index / 10, vision: archived,
        observation: { ...observation, capturedAt: 1000 + index * 100, measuredAt: 1000 + index * 100 },
    }));
    const partitions = frames.map(() => 'train' as const);
    const samples: PreparedRecordedSamples['samples'] = [{
        partition: 'train', input: { frame: 3, history: [0, 1, 2] }, startSeconds: 1.3, endSeconds: 1.6,
        targets: [{ step: 0, frame: 4 }, { step: 1, frame: 5 }, { step: 2, frame: 6 }],
        sac: { reward: 0.25, plan: [0, 1].map(step => ({
            step, action: { gear: 1, pedal: 0.25, steering: -0.1 }, speedKmh: 30, localVelocity: [0, 8, 0],
        })) },
    }];
    const folder = 'C:/recordings';
    const archive = { frames, partitions, samples, labels: [...vision.classNames] };
    await savePreparedRecordedSamples(folder, key, archive);
    await expect(loadPreparedRecordedSamples(folder, key)).resolves.toMatchObject({ samples });

    const sample = samples[0];
    const missingStep = { ...sample, targets: [{ step: 0, frame: 4 }, { step: 2, frame: 6 }] };
    await expect(savePreparedRecordedSamples(folder, key, { ...archive, samples: [missingStep] }))
        .rejects.toThrow(/incomplete or unsupported/);
});

it.each([
    { partitions: undefined, description: 'a missing split' },
    { partitions: [], description: 'a wrong frame count' },
    { partitions: ['evaluation'], description: 'an unknown partition' },
    { partitions: Array(1), description: 'a missing frame assignment' },
])('rejects a saved split with $description', async ({ partitions }) => {
    mockBinaryStorage();
    const api = window.preparedDrivingSamples!;
    const key = recordedPreparationKey(cloneConfig());
    api.open = async () => ({
        token: 'read', batchCount: 2,
        metadata: { version: 8, key, sampleCount: 1, frameCount: 1, labels: [], partitions },
    });
    await expect(loadPreparedRecordedSamples('C:/recordings', key)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenCalledWith('read');
});

it.each([4, 5, 6, 7])('rejects version %i prepared data and closes the file', async (version) => {
    mockBinaryStorage();
    const api = window.preparedDrivingSamples!;
    const key = recordedPreparationKey(cloneConfig());
    api.open = async () => ({ token: 'read',
        metadata: { version, key, sampleCount: 1, frameCount: 1, labels: [], references: [], partitions: ['train'] },
        batchCount: 2 });
    await expect(readPreparedRecordedSamplesSummary('C:/recordings', key)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenCalledWith('read');
});

it('keeps shared prepared samples compatible when training settings change', () => {
    const config = cloneConfig();
    const initial = recordedPreparationKey(config);
    config.recordedBatchSize++;
    config.recordedGpuBatchSize++;
    config.recordedEpochCount++;
    config.segmentationLabels = ['a', 'b'];
    config.recordedSamplingWeights.Warmup++;
    expect(recordedPreparationKey(config)).toBe(initial);
});

it('requires preparation again when the forecast or frame alignment settings change', () => {
    const config = cloneConfig();
    const initial = recordedPreparationKey(config);
    expect(recordedPreparationKey({ ...config, aggression: config.aggression + 1 })).not.toBe(initial);
    expect(recordedPreparationKey({ ...config, actions: { ...config.actions, planTimesSeconds: config.actions.planTimesSeconds.slice(0, -1) } }))
        .not.toBe(initial);
    for (const changes of [{ controlIntervalMs: 200 }, { maxTransitionSeconds: 0.4 }, { maxPositionJump: 0.2 }]) {
        expect(recordedPreparationKey({ ...config, runtime: { ...config.runtime, ...changes } })).not.toBe(initial);
    }
    expect(initial).not.toContain('timingWeight');
    expect(recordedPreparationKey({ ...config, learning: { ...config.learning, discount: config.learning.discount / 2 } })).not.toBe(initial);
});
