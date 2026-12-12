import { cloneConfig } from './driving-model-config';
import { drivingReward } from './driving-observation';
import { loadPreparedRecordedSamples, readPreparedRecordedInput, readPreparedRecordedSamplesSummary, recordedPreparationKey,
    savePreparedRecordedSamples, type PreparedRecordedFrame, type PreparedRecordedSamples } from './driving-prepared-samples';
import { archiveRecordedVisionFrame, restoreRecordedVisionFrame } from './driving-recorded-input-archive';
import { isConsecutiveRecordedObservation } from './recorded-driving-replay';
import { brakingReferenceFixture, trainingFixture } from './training-fixtures';

afterEach(() => { delete window.preparedDrivingSamples; });

function mockBinaryStorage() {
    let metadata: unknown;
    const batches: unknown[][] = [];
    const { serialize, deserialize } = jest.requireActual('v8');
    window.preparedDrivingSamples = {
        selectWorkingFolder: jest.fn(),
        begin: jest.fn(async () => 'write'),
        append: async (_token, batch) => { batches.push(deserialize(serialize(batch))); },
        commit: async (_token, value) => { metadata = deserialize(serialize(value)); },
        cancel: jest.fn(),
        open: async () => ({ token: 'read', metadata, batchCount: batches.length }),
        read: async (_token, index) => batches[index],
        close: jest.fn(),
    };
    return batches;
}

it('restores scored observations across storage batches with the original reference identities and speed profiles', async () => {
    const folder = 'C:/recordings';
    const { lap } = brakingReferenceFixture();
    const config = cloneConfig();
    config.aggression = 20;
    const key = recordedPreparationKey(config);
    const { vision, ...observation } = trainingFixture(1000, config.aggression, lap).observation;
    const archived = archiveRecordedVisionFrame(vision);
    const otherReference = { ...observation.reference };
    const frames: PreparedRecordedFrame[] = Array.from({ length: 18 }, (_, index) => ({
        recordingId: 'lap', sourceId: 'lap', videoSeconds: 1 + index / 10,
        startsRange: index === 0 || index === 17, historyOnly: false, vision: archived,
        observation: { ...observation, capturedAt: 1000 + index * 100, measuredAt: 1000 + index * 100,
            normalizedPosition: 0.1 + index / 100, reference: index < 17 ? observation.reference : otherReference },
    }));
    const batches = mockBinaryStorage();
    const partitions = frames.map((_, index) => index < 17 ? 'train' as const : null);
    const input = { frame: 15, history: [12, 13, 14] };
    const action = { gear: 1, pedal: 0.25, steering: -0.1 };
    const samples: PreparedRecordedSamples['samples'] = [{
        partition: 'train', input, startSeconds: 2.5, endSeconds: 2.6, targets: [{ step: 0, frame: 16 }],
        sac: { action, reward: -0.25, elapsedSeconds: 0.1, plan: [
            { step: 0, input, action, speedKmh: 30, localVelocity: [0, 8, 0] },
        ] },
    }];
    const labels = [...vision.classNames];
    await savePreparedRecordedSamples(folder, key, { labels, frames, partitions, samples });
    expect(batches).toHaveLength(3);
    await expect(readPreparedRecordedSamplesSummary(folder, key)).resolves.toEqual({ labels, sampleCount: 1 });
    const loaded = await loadPreparedRecordedSamples(folder, key);
    if (!loaded) throw new Error('Expected saved samples');
    expect(loaded.clipLabels).toBeUndefined();
    expect(loaded.partitions).toEqual(partitions);
    expect(loaded.samples).toEqual(samples);
    const before = loaded.frames[15].observation!;
    const after = loaded.frames[16].observation!;
    expect(before.reference).toBe(after.reference);
    expect(after.reference).not.toBe(loaded.frames[17].observation!.reference);
    expect(isConsecutiveRecordedObservation(before, after, config)).toBe(true);
    expect(drivingReward(before, after, config)).toEqual(drivingReward(frames[15].observation!, frames[16].observation!, config));
});

it('restores current frames and their three preceding captures in order with shared binary vision', async () => {
    const batches = mockBinaryStorage();
    const folder = 'C:/recordings';
    const key = recordedPreparationKey(cloneConfig());
    const { vision, ...observation } = trainingFixture().observation;
    const { capturedAt, measuredAt, session, context, reference } = observation;
    const labels = [...vision.classNames];
    const base = { recordingId: 'lap', sourceId: 'lap', vision: archiveRecordedVisionFrame(vision) };
    const frames: PreparedRecordedFrame[] = [
        { ...base, videoSeconds: 1, telemetryIndex: 10, startsRange: true, historyOnly: true,
            history: { capturedAt, measuredAt, session, context, reference } },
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
    const clipLabels = ['Traffic', null];
    const partitions: PreparedRecordedSamples['partitions'] = frames.map(() => 'validation');
    const samples: PreparedRecordedSamples['samples'] = [{ partition: 'validation', input: { frame: 3, history: [0, 1, 2] },
        startSeconds: 1.06, endSeconds: 1.16, targets: [{ step: 0, frame: 4 }] }];
    await savePreparedRecordedSamples(folder, key, { frames, labels, clipLabels, partitions, samples });
    expect(batches[0][1]).toMatchObject({ vision: 0 });
    expect(batches[0][4]).toMatchObject({ vision: 0 });
    await expect(readPreparedRecordedSamplesSummary(folder, key)).resolves.toEqual({ labels, sampleCount: 1 });
    const loaded = await loadPreparedRecordedSamples(folder, key);
    if (!loaded) throw new Error('Expected saved samples');
    expect(loaded.clipLabels).toEqual(clipLabels);
    expect(loaded.partitions).toEqual(partitions);
    expect(loaded.frames[3].videoSampleTime).toBe(1.065);
    expect(loaded.frames[3].trajectoryLocalVelocity).toBeUndefined();
    expect(loaded.frames[4]).toMatchObject({ recordingName: 'Test lap', trajectoryLocalVelocity: [0.1, 25, -0.01] });
    expect(loaded.frames[4].observation).not.toHaveProperty('trajectoryLocalVelocity');
    expect(loaded.frames.map(({ telemetryIndex, startsRange, historyOnly }) => [telemetryIndex, startsRange, historyOnly]))
        .toEqual([[10, true, true], [11, false, true], [12, false, true], [13, false, false], [18, false, false]]);
    expect(loaded.frames[0].history?.reference).toBe(loaded.frames[3].observation?.reference);
    expect(loaded.frames[0].vision).toBe(loaded.frames[3].vision);
    expect(await restoreRecordedVisionFrame(loaded.frames[3].vision!)).toEqual(vision);
    const input = await readPreparedRecordedInput(loaded.frames, loaded.samples[0].input);
    expect(input.features).toEqual(observation.features);
    expect(input.history.map(frame => frame.capturedAt)).toEqual([capturedAt, 1020, 1040]);
    expect(input.history.every(frame => frame.vision === input.vision)).toBe(true);
    await expect(savePreparedRecordedSamples(folder, key, { frames, labels, samples,
        partitions: ['validation', 'validation', 'validation', 'validation', 'train'] })).rejects.toThrow(/incomplete or unsupported/);
    const savedFrame = batches[0][1] as object;
    batches[0][1] = { ...savedFrame, vision: 2 };
    await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
});

it('round-trips windows across sample batches', async () => {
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
    await expect(loadPreparedRecordedSamples(folder, key)).resolves.toMatchObject({ samples, sampleCount: 130 });
    batches[batches.length - 1].pop();
    await expect(loadPreparedRecordedSamples(folder, key)).rejects.toThrow(/incomplete or unsupported/);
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
        metadata: { version: 5, key, sampleCount: 1, frameCount: 1, labels: [], references: [], partitions },
    });
    await expect(loadPreparedRecordedSamples('C:/recordings', key)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenCalledWith('read');
});

it('rejects frame-only prepared data and closes the file', async () => {
    mockBinaryStorage();
    const api = window.preparedDrivingSamples!;
    const key = recordedPreparationKey(cloneConfig());
    api.open = async () => ({ token: 'read',
        metadata: { version: 4, key, sampleCount: 1, frameCount: 1, labels: [], references: [], partitions: ['train'] },
        batchCount: 1 });
    await expect(readPreparedRecordedSamplesSummary('C:/recordings', key)).rejects.toThrow(/incomplete or unsupported/);
    expect(api.close).toHaveBeenCalledWith('read');
});

it('keeps shared prepared samples compatible when training settings change', () => {
    const config = cloneConfig();
    const initial = recordedPreparationKey(config);
    config.recordedBatchSize++;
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
    expect(recordedPreparationKey({ ...config, reward: { ...config.reward, timingWeight: config.reward.timingWeight + 1 } })).not.toBe(initial);
    expect(recordedPreparationKey({ ...config, learning: { ...config.learning, discount: config.learning.discount / 2 } })).not.toBe(initial);
});
