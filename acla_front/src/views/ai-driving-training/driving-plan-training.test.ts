import { DrivingPlanTraining } from './driving-plan-training';
import type { DrivingPolicy, PlannedActionTarget } from './driving-policy';
import type { DrivingPolicyInput } from './driving-memory';
import { emptyRecordedSamplingWeights } from './driving-model-config';

const policy = {
    planTimes: Array.from({ length: 31 }, (_, index) => index / 10),
    configuration: { learning: { planTargetToleranceMs: 50 } },
} as unknown as DrivingPolicy;
const steadyTarget = { action: { pedal: 0, steering: 0, gear: 3 } };

function frame(marker = 0): DrivingPolicyInput {
    return { features: [marker], cameras: [{ width: 1, height: 1, rgb: Uint8Array.of(10, 20, 30) }] };
}

async function collect<T>(source: AsyncIterable<T>) {
    const batches: T[] = [];
    for await (const batch of source) batches.push(batch);
    return batches;
}

const readValidation = (training: DrivingPlanTraining, batchSize = 8) => collect(training.batches(batchSize));

it('archives the original observation with the immediate and delayed action targets', async () => {
    const training = new DrivingPlanTraining();
    const input = frame(1);
    training.record(policy, input, steadyTarget, 1000);
    input.features[0] = 99;
    const targets: PlannedActionTarget[] = [{ step: 0, ...steadyTarget }];
    for (let step = 1; step <= 30; step++) {
        const action = { pedal: step / 30, steering: -step / 30, gear: step >= 3 ? 4 : 3 };
        training.record(policy, undefined, { action }, 1000 + step * 100);
        targets.push({ step, action });
    }
    expect(await readValidation(training)).toEqual([{ categories: ['Unlabeled'], plans: [{ input: frame(1), targets }] }]);
});

it('waits for a time slot, tolerates small sampling offsets and skips missing targets', async () => {
    const training = new DrivingPlanTraining();
    const input = frame();
    training.record(policy, input, steadyTarget, 1000);
    training.record(policy, undefined, steadyTarget, 1099);
    const action = { pedal: -0.1, steering: -0.5, gear: 2 };
    training.record(policy, undefined, { action }, 1110);
    training.record(policy, undefined, steadyTarget, 1361);
    training.record(policy, undefined, steadyTarget, 1400);
    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([{ input, targets: [{ step: 0, ...steadyTarget }, { step: 1, action },
        { step: 4, ...steadyTarget }] }]);
});

it.each([
    { edge: 'the scheduled time', origin: 481.1, frameAt: 481.2, boundaryMs: 0, direction: -1 },
    { edge: 'the late limit', origin: 481.2, frameAt: 481.35, boundaryMs: 50, direction: 1 },
])('keeps action targets when frame time rounds outside $edge', async ({ origin, frameAt, boundaryMs, direction }) => {
    const training = new DrivingPlanTraining();
    const input = frame();
    const recordedAt = (seconds: number) => (0.236614 + seconds) * 1000;
    const originMs = recordedAt(origin), frameMs = recordedAt(frameAt);
    expect(Math.sign(frameMs - (originMs + 100) - boundaryMs)).toBe(direction);

    training.record(policy, input, steadyTarget, originMs);
    const action = { pedal: -0.55, steering: 0.4, gear: 2 };
    training.record(policy, undefined, { action }, frameMs);
    training.record(policy, undefined, steadyTarget, frameMs + 1);
    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([{ input, targets: [{ step: 0, ...steadyTarget }, { step: 1, action }] }]);
});

it('flushes partial plans and keeps targets inside their original ranges', async () => {
    const training = new DrivingPlanTraining();
    const first = frame(1), last = frame(2);
    const brake = { action: { pedal: -0.5, steering: 0.4, gear: 2 } };
    training.record(policy, first, steadyTarget, 1000);
    training.completeRange();
    training.record(policy, last, brake, 1100);
    training.record(policy, undefined, steadyTarget, 1200);

    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([
        { input: first, targets: [{ step: 0, ...steadyTarget }] },
        { input: last, targets: [{ step: 0, ...brake }, { step: 1, ...steadyTarget }] },
    ]);
    expect(training.size).toBe(2);
});

it('preserves archived camera and feature bytes when plans are read in later epochs', async () => {
    const training = new DrivingPlanTraining();
    const current = frame(42).cameras[0]!;
    const previous = frame().cameras[0]!;
    const recurrent = { episode: {}, capturedAt: 1000, historyTimes: [900] };
    const original: DrivingPolicyInput = { features: [42], cameras: [previous, current],
        recordedHistory: [{ capturedAt: 900, features: [17], camera: previous }], recurrent };
    training.record(policy, original, steadyTarget, 1000);
    training.completeRange();
    original.features[0] = 0;
    current.rgb[0] = 0;
    previous.rgb[0] = 0;

    const [first] = await readValidation(training);
    const input = first.plans[0].input;
    expect(input.features).toEqual([42]);
    expect(input.cameras).toEqual([null, frame().cameras[0]]);
    expect(input.recordedHistory).toEqual([{ capturedAt: 900, features: [17], camera: frame().cameras[0] }]);
    expect(input.recurrent).toBe(recurrent);
    input.features[0] = 99;
    input.cameras[1]!.rgb[0] = 99;
    input.recordedHistory![0].camera.rgb[0] = 99;

    const [second] = await readValidation(training);
    expect(second.plans[0].input).toEqual({ features: [42], cameras: [null, frame().cameras[0]],
        recordedHistory: [{ capturedAt: 900, features: [17], camera: frame().cameras[0] }], recurrent });
});

it('uses the same ordered validation examples once each with a short final batch', async () => {
    const training = new DrivingPlanTraining();
    const markers = [0, 1, 2, 3, 4, 5, 6];
    for (const marker of markers) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);

    const first = await readValidation(training, 3);
    expect(first.map(({ plans }) => plans.length)).toEqual([3, 3, 1]);
    expect(first.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]))).toEqual(markers);
    expect(await readValidation(training, 3)).toEqual(first);
    expect(training.size).toBe(markers.length);
});

it('fills every training minibatch with the fixed mix and revisits rare examples when needed', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 50, Hairpin: 25, Overtake: 25 };
    const training = new DrivingPlanTraining(weights, () => 0.37);
    const traffic = [0, 1, 2, 3, 4, 5];
    for (const marker of traffic) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100, 'Traffic');
    training.record(policy, frame(6), steadyTarget, 1600, 'Hairpin');
    training.record(policy, frame(7), steadyTarget, 1700, 'Overtake');

    const sampler = training.trainingSampler(8);
    const batches = await collect(sampler.batches(3));
    expect(batches).toHaveLength(3);
    for (const { plans, categories } of batches) {
        expect(plans).toHaveLength(8);
        expect(categories.slice().sort()).toEqual(['Hairpin', 'Hairpin', 'Overtake', 'Overtake', 'Traffic', 'Traffic', 'Traffic', 'Traffic']);
        expect(plans.filter((_, index) => categories[index] === 'Hairpin').map(({ input }) => input.features[0])).toEqual([6, 6]);
        expect(plans.filter((_, index) => categories[index] === 'Overtake').map(({ input }) => input.features[0])).toEqual([7, 7]);
    }
    const trafficDraws = batches.flatMap(({ plans, categories }) => plans.filter((_, index) => categories[index] === 'Traffic')
        .map(({ input }) => input.features[0]));
    expect(trafficDraws.slice(0, traffic.length).sort((a, b) => a - b)).toEqual(traffic);
});

it('renormalizes over populated positive-weight categories and keeps delayed labels from excluded frames', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 40, Hairpin: 20, Defend: 40 };
    const training = new DrivingPlanTraining(weights, () => 0.5);
    const brake = { action: { pedal: -0.5, steering: 0.4, gear: 2 } };
    training.record(policy, frame(1), steadyTarget, 1000, 'Traffic');
    training.record(policy, frame(2), brake, 1100, 'Overtake');
    training.record(policy, frame(3), steadyTarget, 1200, 'Traffic');
    training.record(policy, frame(4), steadyTarget, 1300, 'Hairpin');
    training.record(policy, frame(5), steadyTarget, 1400, 'Hairpin');

    const ordered = await readValidation(training, 1);
    expect(ordered.flatMap(({ categories }) => categories)).toEqual(['Traffic', 'Traffic', 'Hairpin', 'Hairpin']);
    expect(ordered[0].plans[0].targets[1]).toEqual({ step: 1, ...brake });

    const batches = await collect(training.trainingSampler(3).batches(2));
    expect(batches.map(({ categories }) => categories.slice().sort())).toEqual([
        ['Hairpin', 'Traffic', 'Traffic'], ['Hairpin', 'Traffic', 'Traffic'],
    ]);
    expect(batches.every(({ plans }) => plans.every(({ input }) => input.features[0] !== 2))).toBe(true);
});

it('carries fractional weight allocations across epoch budgets when the batch is smaller than the label count', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 50, Hairpin: 25, Overtake: 25 };
    const training = new DrivingPlanTraining(weights, () => 0.5);
    training.record(policy, frame(1), steadyTarget, 1000, 'Traffic');
    training.record(policy, frame(2), steadyTarget, 1100, 'Hairpin');
    training.record(policy, frame(3), steadyTarget, 1200, 'Overtake');

    const sampler = training.trainingSampler(1);
    const drawnLabels = [];
    for (let epoch = 0; epoch < 4; epoch++) {
        const batches = await collect(sampler.batches(1));
        expect(batches).toHaveLength(1);
        expect(batches[0].plans).toHaveLength(1);
        drawnLabels.push(...batches[0].categories);
    }
    expect(drawnLabels.sort()).toEqual(['Hairpin', 'Overtake', 'Traffic', 'Traffic']);
});

it('gives a tiny positive-weight label one slot per minibatch when all labels fit', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 99.9, Hairpin: 0.1 };
    const training = new DrivingPlanTraining(weights, () => 0.5);
    training.record(policy, frame(1), steadyTarget, 1000, 'Traffic');
    training.record(policy, frame(2), steadyTarget, 1100, 'Hairpin');

    const batches = await collect(training.trainingSampler(2).batches(3));
    expect(batches.map(({ categories }) => categories.slice().sort())).toEqual([
        ['Hairpin', 'Traffic'], ['Hairpin', 'Traffic'], ['Hairpin', 'Traffic'],
    ]);
});

it('rotates clips and exhausts a category before reusing origins across epochs', async () => {
    const training = new DrivingPlanTraining(undefined, () => 0.37);
    const clips = ['a', 'a', 'a', 'a', 'b', 'b', 'c'];
    clips.forEach((clip, marker) => {
        if (clip !== clips[marker - 1]) training.completeRange();
        training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100, 'Unlabeled', clip);
    });
    const sampler = training.trainingSampler(1);
    const first = await collect(sampler.batches(3));
    const second = await collect(sampler.batches(4));
    const markers = (batches: typeof first) => batches.map(({ plans }) => plans[0].input.features[0]);
    expect(new Set(markers(first).map(marker => clips[marker]))).toEqual(new Set(['a', 'b', 'c']));
    expect([...markers(first), ...markers(second)].sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6]);
});

it('retries a training minibatch if cancellation interrupts its archived reads', async () => {
    const training = new DrivingPlanTraining(undefined, () => 0.37);
    for (let marker = 0; marker < 4; marker++) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);
    const expected = await collect(training.trainingSampler(2).batches(2));
    const sampler = training.trainingSampler(2);
    let active = true;
    const read = FileReader.prototype.readAsArrayBuffer;
    const cancelOnRead = jest.spyOn(FileReader.prototype, 'readAsArrayBuffer').mockImplementationOnce(function (this: FileReader, blob) {
        active = false;
        read.call(this, blob);
    });
    try {
        expect(await collect(sampler.batches(2, () => active))).toEqual([]);
    } finally { cancelOnRead.mockRestore(); }

    expect(await collect(sampler.batches(2))).toEqual(expected);
});

it('counts a re-observed timestamp once per clip without merging separate clips', async () => {
    const training = new DrivingPlanTraining();
    const record = (clip: string, marker: number) => {
        training.record(policy, frame(marker), steadyTarget, 1000, 'Unlabeled', clip);
        training.completeRange();
    };
    record('first', 1);
    record('first', 99);
    record('second', 2);

    const [batch] = await readValidation(training);
    expect(batch.plans.map(({ input }) => input.features[0])).toEqual([1, 2]);
    expect(training.size).toBe(2);
});

it('retains all origins with and without clip identities beyond the old sampling window', async () => {
    const training = new DrivingPlanTraining(undefined, () => 0.25);
    const markers = Array.from({ length: 600 }, (_, index) => index);
    const { cameras } = frame();
    for (const marker of markers) {
        const clip = marker < 300 ? undefined : `clip-${marker}`;
        training.record(policy, { features: [marker], cameras }, steadyTarget, 1000 + marker * 100, 'Unlabeled', clip);
        if (clip) training.completeRange();
    }

    const batches = await readValidation(training, 17);
    const found = batches.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]));
    expect(training.size).toBe(markers.length);
    expect(found).toEqual(markers);

    const sampled = await collect(training.trainingSampler(17).batches(Math.ceil(markers.length / 17)));
    const drawn = sampled.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]));
    expect(drawn.slice(0, markers.length).sort((a, b) => a - b)).toEqual(markers);
});

it('stops yielding batches on cancellation and keeps all origins for another epoch', async () => {
    const training = new DrivingPlanTraining();
    for (let marker = 0; marker < 5; marker++) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);

    let active = true;
    const observed = [];
    for await (const { plans } of training.batches(2, () => active)) {
        observed.push(...plans.map(({ input }) => input.features[0]));
        active = false;
    }
    expect(observed).toEqual([0, 1]);
    expect((await readValidation(training, 2)).map(({ plans }) => plans.length)).toEqual([2, 2, 1]);
});
