import { DrivingMemory } from './driving-memory';
import { trainingFixture } from './training-fixtures';
import { drivingVisionInputs } from './driving-vision-frame';

it('starts immediately with absent history and preserves all current inputs', () => {
    const { observation } = trainingFixture();
    const { features, history } = new DrivingMemory().encode(observation);
    expect(history).toEqual([]);
    expect(features).toEqual(observation.features);
});

it.each([[1000, 1040, 1065, 1080, 1110], [1000, 1400, 1800, 2200, 2600]])(
    'retains the latest three captures at timestamps %i, %i, %i, %i, %i', (...times) => {
        const { observation } = trainingFixture();
        const memory = new DrivingMemory();
        const samples = times.map((capturedAt, i) => ({ ...observation, capturedAt,
            vision: { ...observation.vision, features: observation.vision.features.map(() => i / 5) } }));
        samples.slice(0, -1).forEach((sample) => memory.encode(sample));
        const { history, features } = memory.encode(samples[4]);
        expect(history).toEqual(samples.slice(1, -1).map(({ capturedAt, vision }) => ({ capturedAt, vision })));
        expect(features).toEqual(samples[4].features);
    });

it('keeps the same three preceding captures when encoding a repeated capture', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    for (const capturedAt of [1000, 1100, 1200, 1300]) memory.encode({ ...observation, capturedAt });
    const current = { ...observation, capturedAt: 1400 };
    for (const input of [memory.encode(current), memory.encode(current)]) {
        expect(input.history.map(step => step.capturedAt)).toEqual([1100, 1200, 1300]);
    }
});

it('ignores repeated capture timestamps when recording later history', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    const initial = memory.encode(observation);
    const repeated = memory.encode(observation);
    expect(repeated.features).toEqual(initial.features);
    expect(repeated.recurrent!.episode).toBe(initial.recurrent!.episode);
    const recent = { ...observation, capturedAt: 1050 };
    memory.encode(recent);
    const { history, recurrent } = memory.encode({ ...observation, capturedAt: 1300 });
    expect(recurrent!.episode).toBe(initial.recurrent!.episode);
    expect(recurrent!.capturedAt).toBe(1300);
    expect(history.map(({ capturedAt }) => capturedAt)).toEqual([1000, 1050]);
});

it('uses the supplied live captures and stops at a missing or disconnected frame', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    const { session, reference, context, vision } = observation;
    const frame = (capturedAt: number) => ({ session, reference, context, vision, capturedAt, measuredAt: capturedAt });
    memory.encode({ ...observation, ...frame(1000) });
    const current = { ...observation, ...frame(1140) };
    const preceding = [frame(1010), frame(1040), frame(1100)];
    expect(memory.encode(current, preceding).history.map(step => step.capturedAt)).toEqual([1010, 1040, 1100]);
    expect(memory.encode(current, [preceding[0], null, preceding[2]]).history.map(step => step.capturedAt)).toEqual([1100]);
    expect(memory.encode(current, [preceding[0], { ...preceding[1], session: 'different' }, preceding[2]])
        .history.map(step => step.capturedAt)).toEqual([1100]);
    expect(memory.encode(current, [preceding[0], current]).history).toEqual([]);
});

it('copies current scalar features and stores only vision in history', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    const initial = memory.encode(observation);
    const original = observation.features.slice();
    observation.features.fill(0);
    expect(initial.features).toEqual(original);
    const { history } = memory.encode({ ...observation, capturedAt: 1200 });
    expect(history).toEqual([{ capturedAt: observation.capturedAt, vision: initial.vision }]);
    memory.encode({ ...observation, capturedAt: 1400 });
    memory.reset();
    expect(history).toEqual([{ capturedAt: observation.capturedAt, vision: initial.vision }]);
    expect(memory.encode({ ...observation, capturedAt: 1600 }).history).toEqual([]);
});

it('retains segmentation and depth history and owns the feature vectors', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    observation.vision.features.fill(1);
    const first = memory.encode(observation);
    observation.vision.features.fill(0);
    const second = memory.encode({ ...observation, capturedAt: 1200,
        vision: { ...observation.vision, features: observation.vision.features.slice() } });
    expect(first.vision.features).toHaveLength(drivingVisionInputs(observation.vision.classNames.length));
    expect(first.vision.features.every((value) => value === 1)).toBe(true);
    expect(second.history).toHaveLength(1);
    expect(second.history[0].vision).toBe(first.vision);
    expect(second.vision.features.every((value) => value === 0)).toBe(true);
    memory.reset();
    expect(memory.encode({ ...observation, capturedAt: 1400 }).history).toEqual([]);
});

it.each(['session', 'reference', 'context', 'gap', 'clock', 'telemetry gap', 'telemetry clock', 'explicit reset'] as const)(
    'clears history and starts a new recurrent episode at a %s boundary', (boundary) => {
        const { observation } = trainingFixture();
        const memory = new DrivingMemory();
        memory.encode(observation);
        const previous = memory.encode({ ...observation, capturedAt: 1200, measuredAt: 1100 });
        const next = { ...observation, capturedAt: 1400, measuredAt: 1400 };
        if (boundary === 'session') next.session = 'new-session';
        if (boundary === 'reference') next.reference = { ...observation.reference };
        if (boundary === 'context') next.context = { ...observation.context, car: 'different' };
        if (boundary === 'gap') next.capturedAt = 2701;
        if (boundary === 'clock') next.capturedAt = 1100;
        if (boundary === 'telemetry gap') { next.capturedAt = 2700; next.measuredAt = 2601; }
        if (boundary === 'telemetry clock') next.measuredAt = 1000;
        if (boundary === 'explicit reset') memory.reset();
        const encoded = memory.encode(next);
        expect(encoded.history).toEqual([]);
        expect(encoded.recurrent!.episode).not.toBe(previous.recurrent!.episode);
    });
