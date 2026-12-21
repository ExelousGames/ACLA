import { cloneConfig, emptyRecordedSamplingWeights } from './driving-model-config';
import { mockDrivingGpu } from './driving-gpu-test-model';
import { DrivingPolicy, type RecordedImitationTransition, type RecordedRewardedTransition } from './driving-policy';
import type { PreparedRecordedSamples } from './driving-prepared-samples';
import { RecordedPlanTraining, eligibleRecordedManeuvers } from './driving-recorded-training';
import { archiveRecordedVisionFrame } from './driving-recorded-input-archive';
import { trainingFixture } from './training-fixtures';

function fixture() {
    const configuration = cloneConfig();
    configuration.recordedBatchSize = 9;
    configuration.recordedSamplingWeights = { ...emptyRecordedSamplingWeights(), Warmup: 100 };
    const { vision, ...observation } = trainingFixture().observation;
    const archive = archiveRecordedVisionFrame(vision);
    const frames: PreparedRecordedSamples['frames'] = Array.from({ length: 15 }, (_, frame) => ({
        sourceId: 'source', recordingId: 'recording', videoSeconds: frame / 10, clipLabel: frame === 14 ? 'Pit entry' : 'Warmup',
        historyOnly: frame < 3, startsRange: frame === 0, vision: archive,
        observation: { ...observation, capturedAt: frame * 100, measuredAt: frame * 100 },
    }));
    const plan = configuration.actions.planTimesSeconds.map((_, step) => ({
        step, action: { pedal: -0.6, steering: 0.2, gear: 1 as const }, speedKmh: 100, localVelocity: [0, 0, 100 / 3.6] as [number, number, number],
    }));
    const varied = plan.map((step) => ({ ...step, action: { ...step.action, pedal: 0.4 } }));
    const maneuvers = frames.slice(3).map((_, index) => {
        const measured = index === 11 ? varied : index === 9 ? varied.slice(0, 17) : plan;
        const terminal = measured.length < plan.length || index === 11;
        const stepRewards = measured.map(({ step }) => step === measured.length - 1 ? index : 0);
        const stepDiscounts = measured.map(({ step }) => terminal && step === measured.length - 1 ? 0 : 0.99);
        return {
            input: { frame: index + 3, history: [index, index + 1, index + 2] }, plan: measured, stepRewards, stepDiscounts,
            reward: index * 0.99 ** (measured.length - 1), discount: terminal ? 0 : 0.99 ** measured.length,
            next: terminal ? undefined : { frame: index + 4, history: [index + 1, index + 2, index + 3] },
        };
    });
    return { configuration, frames, maneuvers, plan };
}

it('calibrates on measured steps of eligible plans before streaming the first batch', async () => {
    const { configuration, frames, maneuvers, plan } = fixture();
    const chunks: (readonly RecordedRewardedTransition[])[] = [];
    const trainRecordedQrSacAsync = jest.fn(async (initial: readonly RecordedRewardedTransition[], active: () => boolean,
        remaining?: () => AsyncIterable<readonly RecordedRewardedTransition[]>, _calibration?: readonly number[]) => {
        chunks.push(initial);
        if (remaining) for await (const chunk of remaining()) chunks.push(chunk);
        return active();
    });
    const policy = { configuration, trainBatchAsync: jest.fn(async (run: () => Promise<void>) => run()), trainRecordedQrSacAsync };
    const trainer = new RecordedPlanTraining(policy as unknown as DrivingPolicy, frames, maneuvers, () => 0.999, 'qr-sac');
    expect(trainer.trainingSamples).toBe(11);
    expect(trainer.fullPlans).toBe(10);
    let active = true;
    await trainer.trainEpoch(() => active, () => { active = false; });
    expect(trainRecordedQrSacAsync).toHaveBeenCalledTimes(1);
    expect(trainRecordedQrSacAsync.mock.calls[0][3]?.[0]).toBeCloseTo(Math.sqrt(510 * 17) / 527);
    expect(chunks.map(chunk => chunk.length)).toEqual([8, 1]);
    for (const { input, plan: target } of chunks.flat()) {
        expect(input.history).toHaveLength(3);
        expect([plan, maneuvers[9].plan]).toContain(target);
    }
});

it.each(['qr-sac', 'cql'] as const)('streams %s plan and step returns across decode chunks using the saved outcome mix', async method => {
    const { configuration, frames, maneuvers } = fixture();
    configuration.recordedSuccessPercent = 0;
    frames.forEach((frame, index) => { frame.clipOutcome = index === 13 ? 'success' : 'failed'; });
    const chunks: (readonly RecordedRewardedTransition[])[] = [];
    const train = jest.fn(async (initial: readonly RecordedRewardedTransition[], active: () => boolean,
        remaining?: () => AsyncIterable<readonly RecordedRewardedTransition[]>) => {
        chunks.push(initial);
        if (remaining) for await (const chunk of remaining()) chunks.push(chunk);
        return active();
    });
    const policy = { configuration, trainBatchAsync: async (run: () => Promise<void>) => run(),
        [method === 'qr-sac' ? 'trainRecordedQrSacAsync' : 'trainRecordedCqlAsync']: train };
    const trainer = new RecordedPlanTraining(policy as unknown as DrivingPolicy, frames, maneuvers, () => 0.999, method);
    expect(trainer.trainingSamples).toBe(10);
    expect(trainer.fullPlans).toBe(9);
    await trainer.trainEpoch(() => true, jest.fn());
    expect(train).toHaveBeenCalledTimes(2);
    expect(chunks.map(chunk => chunk.length)).toEqual([8, 1, 1]);
    const ordered = chunks.flat().sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    ordered.forEach(({ input, next, ...returns }, i) => {
        const expected = maneuvers[i];
        expect(input.recurrent!.capturedAt).toBe(expected.input.frame * 100);
        expect(next?.recurrent!.capturedAt).toBe(expected.next && expected.next.frame * 100);
        expect(returns).toEqual({ plan: expected.plan, reward: expected.reward, discount: expected.discount,
            stepRewards: expected.stepRewards, stepDiscounts: expected.stepDiscounts });
    });
});

it('rolls back a canceled CQL batch between decode chunks and can retry the epoch', async () => {
    const { configuration, frames, maneuvers } = fixture();
    configuration.network.hiddenUnits = 3;
    const observation = frames[3].observation!;
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, configuration);
    const create = mockDrivingGpu();
    try {
        await policy.initializeGpu();
        const gpu = await create.mock.results[0].value;
        const trainer = new RecordedPlanTraining(policy, frames, maneuvers, () => 0.999, 'cql');
        const onBatch = jest.fn();
        await trainer.trainEpoch(() => jest.mocked(gpu.learnRecordedCql).mock.calls.length < 8, onBatch);
        expect(gpu.endSequence).toHaveBeenCalledWith(false);
        expect(policy.steps).toBe(0);
        expect(onBatch).not.toHaveBeenCalled();
        await trainer.trainEpoch(() => true, onBatch);
        expect(onBatch.mock.calls).toEqual([[1], [2]]);
        expect(policy.steps).toBe(trainer.trainingSamples);
    } finally {
        policy.dispose();
        create.mockRestore();
    }
});

it('trains CQL on measured prefixes without imitation and rejects nonconsecutive steps', async () => {
    const { configuration, frames, maneuvers } = fixture();
    configuration.network.hiddenUnits = 3;
    configuration.learning.demonstrationRate = 0;
    const observation = frames[3].observation!;
    const policy = new DrivingPolicy(observation.context, observation.features.length, () => 0.5, configuration);
    const create = mockDrivingGpu();
    try {
        await policy.initializeGpu();
        const gpu = await create.mock.results[0].value;
        const prefix = maneuvers[9];
        const train = (plan: typeof prefix.plan) => new RecordedPlanTraining(policy, frames, [{ ...prefix, plan }], () => 0.999, 'cql')
            .trainEpoch(() => true, jest.fn());
        const invalid = prefix.plan.map((step, i) => i === prefix.plan.length - 1 ? { ...step, step: 0 } : step);
        await expect(train(invalid)).rejects.toThrow(/consecutive/);
        expect(policy.steps).toBe(0);
        await train(prefix.plan);
        expect(gpu.learnRecordedCql).toHaveBeenCalledTimes(1);
        expect(gpu.learnRecordedCql).toHaveBeenCalledWith(expect.objectContaining({
            plan: prefix.plan, stepRewards: prefix.stepRewards, stepDiscounts: prefix.stepDiscounts,
        }));
        expect(gpu.beginRecordedImitationSequence).not.toHaveBeenCalled();
        expect(gpu.learnRecordedImitation).not.toHaveBeenCalled();
        expect(policy.steps).toBe(1);
    } finally {
        policy.dispose();
        create.mockRestore();
    }
});

it.each([true, false])('streams only demonstrations to imitation learning, with labeled clips = %s', async labeled => {
    const { configuration, frames, maneuvers } = fixture();
    configuration.recordedSuccessPercent = 0;
    if (labeled) {
        frames.forEach(frame => { frame.clipOutcome = 'success'; });
        frames[12].clipOutcome = 'failed';
        frames[13].clipOutcome = undefined;
    }
    const demonstrations = maneuvers.map(({ input, plan }) => ({ input, plan }));
    const chunks: (readonly RecordedImitationTransition[])[] = [];
    const trainRecordedImitationAsync = jest.fn(async (initial: readonly RecordedImitationTransition[], active: () => boolean,
        remaining?: () => AsyncIterable<readonly RecordedImitationTransition[]>) => {
        chunks.push(initial);
        if (remaining) for await (const chunk of remaining()) chunks.push(chunk);
        return active();
    });
    const policy = { configuration, trainBatchAsync: jest.fn(async (run: () => Promise<void>) => run()),
        trainRecordedImitationAsync, trainRecordedQrSacAsync: jest.fn() };
    const trainer = new RecordedPlanTraining(policy as unknown as DrivingPolicy, frames, demonstrations, () => 0.999, 'direct-imitation');
    expect(trainer.trainingSamples).toBe(labeled ? 9 : 11);
    expect(trainer.fullPlans).toBe(labeled ? 9 : 10);
    const onBatch = jest.fn();
    await trainer.trainEpoch(() => true, onBatch);
    expect(onBatch).toHaveBeenCalledTimes(labeled ? 1 : 2);
    expect(trainRecordedImitationAsync).toHaveBeenCalledTimes(labeled ? 1 : 2);
    expect(policy.trainRecordedQrSacAsync).not.toHaveBeenCalled();
    expect(chunks.map(chunk => chunk.length)).toEqual(labeled ? [8, 1] : [8, 1, 2]);
    const ordered = chunks.flat().sort((a, b) => a.input.recurrent!.capturedAt - b.input.recurrent!.capturedAt);
    const expected = demonstrations.slice(0, labeled ? 9 : 11);
    expect(ordered.map(sample => sample.input.recurrent!.capturedAt)).toEqual(expected.map(sample => sample.input.frame * 100));
    ordered.forEach((sample, i) => {
        expect(Object.keys(sample).sort()).toEqual(['input', 'plan']);
        expect(sample.input.history).toHaveLength(3);
        expect(sample.plan).toBe(expected[i].plan);
    });
});

it('rejects failed or zero-weight demonstrations before opening the GPU', () => {
    const { frames, maneuvers, configuration } = fixture();
    frames.forEach(frame => { frame.clipOutcome = 'failed'; });
    frames[14].clipOutcome = 'success';
    expect(() => eligibleRecordedManeuvers(frames, maneuvers, configuration, 'direct-imitation')).toThrow(/successful clip/);
});
