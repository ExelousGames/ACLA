import { DrivingPlanTraining } from './driving-plan-training';
import type { PlannedActionTarget } from './driving-policy';
import type { DrivingPolicyInput } from './driving-memory';
import { emptyRecordedSamplingWeights } from './driving-model-config';

const policy = { recordedForecastTimes: Array.from({ length: 31 }, (_, index) => (index + 1) / 10) };
const steadyMotion = { speedKmh: 30, localVelocity: [1, 8, 0] as PlannedActionTarget['localVelocity'] };
const steadyTarget = { action: { pedal: 0, steering: 0, gear: 1 }, ...steadyMotion };

function frame(marker = 0): DrivingPolicyInput {
    return { features: [marker], vision: { classNames: ['track'], features: Float32Array.of(0.1, 0.2, 0.3) }, history: [] };
}

async function collect<T>(source: AsyncIterable<T>) {
    const batches: T[] = [];
    for await (const batch of source) batches.push(batch);
    return batches;
}

const readValidation = (training: DrivingPlanTraining, batchSize = 8) => collect(training.batches(batchSize));

it('archives the original observation with controls and motion from every future plan step', async () => {
    const training = new DrivingPlanTraining();
    const input = frame(1);
    training.record(policy, input, steadyTarget, 1000);
    input.features[0] = 99;
    training.record(policy, undefined, { ...steadyMotion, action: { pedal: -1, steering: 1, gear: -1 } }, 1000);
    const targets: PlannedActionTarget[] = [];
    for (let step = 0; step < policy.recordedForecastTimes.length; step++) {
        const elapsed = step + 1;
        const action = { pedal: elapsed / 31, steering: -elapsed / 31, gear: elapsed >= 3 ? 1 : -1 };
        const target = { action, speedKmh: 12 + elapsed,
            localVelocity: [-elapsed / 8, 2 + elapsed / 5, elapsed / 10] as PlannedActionTarget['localVelocity'] };
        training.record(policy, undefined, target, 1000 + elapsed * 100);
        targets.push({ step, ...target });
    }
    expect(await readValidation(training)).toEqual([{ categories: ['Unlabeled'], plans: [{ input: frame(1), targets }] }]);
});

it('waits for a time slot, tolerates small sampling offsets and skips missing targets', async () => {
    const training = new DrivingPlanTraining();
    const input = frame();
    training.record(policy, input, steadyTarget, 1000);
    training.record(policy, undefined, steadyTarget, 1099);
    const action = { pedal: -0.1, steering: -0.5, gear: -1 };
    training.record(policy, undefined, { action, ...steadyMotion }, 1110);
    training.record(policy, undefined, steadyTarget, 1401);
    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([{ input, targets: [{ step: 0, action, ...steadyMotion }, { step: 3, ...steadyTarget }] }]);
});

it.each([
    { edge: 'the scheduled time', origin: 481.1, frameAt: 481.2, boundaryMs: 0, direction: -1 },
    { edge: 'the late limit', origin: 480.02, frameAt: 480.22, boundaryMs: 100, direction: 1 },
])('keeps action targets when frame time rounds outside $edge', async ({ origin, frameAt, boundaryMs, direction }) => {
    const training = new DrivingPlanTraining();
    const sparsePolicy = { recordedForecastTimes: [0.1, 0.3] };
    const input = frame();
    const recordedAt = (seconds: number) => (0.236614 + seconds) * 1000;
    const originMs = recordedAt(origin), frameMs = recordedAt(frameAt);
    expect(Math.sign(frameMs - (originMs + 100) - boundaryMs)).toBe(direction);

    training.record(sparsePolicy, input, steadyTarget, originMs);
    const action = { pedal: -0.55, steering: 0.4, gear: -1 };
    training.record(sparsePolicy, undefined, { action, ...steadyMotion }, frameMs);
    training.record(sparsePolicy, undefined, steadyTarget, frameMs + 1);
    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([{ input, targets: [{ step: 0, action, ...steadyMotion }] }]);
});

it('keeps partial plans within their original ranges and drops origins without future targets', async () => {
    const training = new DrivingPlanTraining();
    const first = frame(1), last = frame(2);
    const brake = { ...steadyMotion, action: { pedal: -0.5, steering: 0.4, gear: -1 } };
    training.record(policy, first, steadyTarget, 1000);
    training.completeRange();
    training.record(policy, last, steadyTarget, 1100);
    training.record(policy, undefined, brake, 1200);
    training.record(policy, undefined, steadyTarget, 1300);

    const [batch] = await readValidation(training);
    expect(batch.plans).toEqual([
        { input: last, targets: [{ step: 0, ...brake }, { step: 1, ...steadyTarget }] },
    ]);
    expect(training.size).toBe(1);
});

it('preserves archived vision and feature bytes when plans are read in later epochs', async () => {
    const training = new DrivingPlanTraining();
    const current = frame(42).vision;
    const previous = frame().vision;
    const recurrent = { episode: {}, capturedAt: 1000 };
    const original: DrivingPolicyInput = { features: [42], vision: current,
        history: [{ capturedAt: 900, vision: previous }], recurrent };
    training.record(policy, original, steadyTarget, 1000);
    training.record(policy, undefined, steadyTarget, 1100);
    training.completeRange();
    original.features[0] = 0;
    current.features[0] = 0;
    previous.features[0] = 0;

    const [first] = await readValidation(training);
    const input = first.plans[0].input;
    expect(input.features).toEqual([42]);
    expect(input.vision).toEqual(frame().vision);
    expect(input.history).toEqual([{ capturedAt: 900, vision: frame().vision }]);
    expect(input.recurrent).toBe(recurrent);
    input.features[0] = 99;
    input.vision.features[0] = 99;
    input.history[0].vision.features[0] = 99;

    const [second] = await readValidation(training);
    expect(second.plans[0].input).toEqual({ features: [42], vision: frame().vision,
        history: [{ capturedAt: 900, vision: frame().vision }], recurrent });
});

it('uses the same ordered validation examples once each with a short final batch', async () => {
    const training = new DrivingPlanTraining();
    const markers = [0, 1, 2, 3, 4, 5, 6];
    for (const marker of markers) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);
    training.record(policy, undefined, steadyTarget, 1700);

    const first = await readValidation(training, 3);
    expect(first.map(({ plans }) => plans.length)).toEqual([3, 3, 1]);
    expect(first.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]))).toEqual(markers);
    expect(await readValidation(training, 3)).toEqual(first);
    expect(training.size).toBe(markers.length);
});

it('visits rare categories once and sends a short training batch when examples remain', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 50, Hairpin: 25, Overtake: 25 };
    const training = new DrivingPlanTraining(weights, () => 0.37);
    const traffic = [0, 1, 2, 3, 4, 5];
    for (const marker of traffic) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100, 'Traffic');
    training.record(policy, frame(6), steadyTarget, 1600, 'Hairpin');
    training.record(policy, frame(7), steadyTarget, 1700, 'Overtake');
    training.record(policy, undefined, steadyTarget, 1800);

    const batches = await collect(training.trainingBatches(3));
    expect(batches.map(({ plans }) => plans.length)).toEqual([3, 3, 2]);
    expect(batches[0].categories.slice().sort()).toEqual(['Hairpin', 'Overtake', 'Traffic']);
    expect(batches.flatMap(({ plans }) => plans.map(({ input }) => input.features[0])).sort((a, b) => a - b)).toEqual([...traffic, 6, 7]);
});

it('renormalizes over populated positive-weight categories and keeps delayed labels from excluded frames', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 40, Hairpin: 20, Defend: 40 };
    const training = new DrivingPlanTraining(weights, () => 0.5);
    const brake = { ...steadyMotion, action: { pedal: -0.5, steering: 0.4, gear: -1 } };
    training.record(policy, frame(1), steadyTarget, 1000, 'Traffic');
    training.record(policy, frame(2), brake, 1100, 'Overtake');
    training.record(policy, frame(3), steadyTarget, 1200, 'Traffic');
    training.record(policy, frame(4), steadyTarget, 1300, 'Hairpin');
    training.record(policy, frame(5), steadyTarget, 1400, 'Hairpin');
    training.record(policy, undefined, steadyTarget, 1500);

    const ordered = await readValidation(training, 1);
    expect(ordered.flatMap(({ categories }) => categories)).toEqual(['Traffic', 'Traffic', 'Hairpin', 'Hairpin']);
    expect(ordered[0].plans[0].targets[0]).toEqual({ step: 0, ...brake });

    const batches = await collect(training.trainingBatches(3));
    expect(batches.map(({ categories }) => categories.slice().sort())).toEqual([
        ['Hairpin', 'Traffic', 'Traffic'], ['Hairpin'],
    ]);
    expect(batches.every(({ plans }) => plans.every(({ input }) => input.features[0] !== 2))).toBe(true);
});

it('uses positive category weights to order plans within each training pass', async () => {
    const weights = { ...emptyRecordedSamplingWeights(), Traffic: 90, Hairpin: 10 };
    const training = new DrivingPlanTraining(weights, () => 0.5);
    for (let marker = 0; marker < 10; marker++) {
        training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100, marker % 2 ? 'Traffic' : 'Hairpin');
    }
    training.record(policy, undefined, steadyTarget, 2000);
    const batches = await collect(training.trainingBatches(3));
    expect(batches[0].categories).toEqual(['Traffic', 'Traffic', 'Traffic']);
    const categories = batches.flatMap((batch) => batch.categories);
    expect(categories.filter((category) => category === 'Traffic')).toHaveLength(5);
    expect(categories.filter((category) => category === 'Hairpin')).toHaveLength(5);
});

it('rotates clips and reshuffles the full pass each epoch', async () => {
    let random = 0.37;
    const training = new DrivingPlanTraining(undefined, () => random);
    const clips = ['a', 'a', 'a', 'a', 'b', 'b', 'c'];
    clips.forEach((clip, marker) => {
        const capturedAt = 1000 + marker * 100;
        training.record(policy, frame(marker), steadyTarget, capturedAt, 'Unlabeled', clip);
        if (clip !== clips[marker + 1]) {
            training.record(policy, undefined, steadyTarget, capturedAt + 100);
            training.completeRange();
        }
    });
    const first = await collect(training.trainingBatches(1));
    random = 0.999;
    const second = await collect(training.trainingBatches(1));
    const markers = (batches: typeof first) => batches.map(({ plans }) => plans[0].input.features[0]);
    expect(new Set(markers(first).slice(0, 3).map(marker => clips[marker]))).toEqual(new Set(['a', 'b', 'c']));
    expect(markers(second)).not.toEqual(markers(first));
    expect(markers(first).sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6]);
    expect(markers(second).sort((a, b) => a - b)).toEqual([0, 1, 2, 3, 4, 5, 6]);
});

it('can read the full training set after cancellation interrupts archive reads', async () => {
    const training = new DrivingPlanTraining(undefined, () => 0.37);
    for (let marker = 0; marker < 4; marker++) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);
    training.record(policy, undefined, steadyTarget, 1400);
    const expected = await collect(training.trainingBatches(2));
    let active = true;
    const read = FileReader.prototype.readAsArrayBuffer;
    const cancelOnRead = jest.spyOn(FileReader.prototype, 'readAsArrayBuffer').mockImplementationOnce(function (this: FileReader, blob) {
        active = false;
        read.call(this, blob);
    });
    try {
        expect(await collect(training.trainingBatches(2, () => active))).toEqual([]);
    } finally { cancelOnRead.mockRestore(); }

    expect(await collect(training.trainingBatches(2))).toEqual(expected);
});

it('counts a re-observed timestamp once per clip without merging separate clips', async () => {
    const training = new DrivingPlanTraining();
    const record = (clip: string, marker: number) => {
        training.record(policy, frame(marker), steadyTarget, 1000, 'Unlabeled', clip);
        training.record(policy, undefined, steadyTarget, 1100);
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
    const { vision } = frame();
    for (const marker of markers) {
        const clip = marker < 300 ? undefined : `clip-${marker}`;
        const capturedAt = 1000 + marker * 100;
        training.record(policy, { features: [marker], vision, history: [] }, steadyTarget, capturedAt, 'Unlabeled', clip);
        if (clip) {
            training.record(policy, undefined, steadyTarget, capturedAt + 100);
            training.completeRange();
        }
    }

    const batches = await readValidation(training, 17);
    const found = batches.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]));
    expect(training.size).toBe(markers.length);
    expect(found).toEqual(markers);

    const sampled = await collect(training.trainingBatches(17));
    const drawn = sampled.flatMap(({ plans }) => plans.map(({ input }) => input.features[0]));
    expect(drawn.sort((a, b) => a - b)).toEqual(markers);
});

it('stops yielding batches on cancellation and keeps all origins for another epoch', async () => {
    const training = new DrivingPlanTraining();
    for (let marker = 0; marker < 5; marker++) training.record(policy, frame(marker), steadyTarget, 1000 + marker * 100);
    training.record(policy, undefined, steadyTarget, 1500);

    let active = true;
    const observed = [];
    for await (const { plans } of training.batches(2, () => active)) {
        observed.push(...plans.map(({ input }) => input.features[0]));
        active = false;
    }
    expect(observed).toEqual([0, 1]);
    expect((await readValidation(training, 2)).map(({ plans }) => plans.length)).toEqual([2, 2, 1]);
});
