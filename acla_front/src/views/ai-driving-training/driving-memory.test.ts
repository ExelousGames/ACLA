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
        const samples = times.map((capturedAt, i) => ({ ...observation, capturedAt, features: observation.features.map(() => i / 5),
            vision: { ...observation.vision, features: observation.vision.features.map(() => i / 5) } }));
        samples.slice(0, -1).forEach((sample) => memory.encode(sample));
        const { history, features } = memory.encode(samples[4]);
        expect(history).toEqual(samples.slice(1, -1).map(({ capturedAt, features, vision }) => ({ capturedAt, features, vision })));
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
    const frame = (capturedAt: number) => ({ session, reference, context, vision, capturedAt, measuredAt: capturedAt,
        features: observation.features.map(() => capturedAt / 2000) });
    memory.encode({ ...observation, ...frame(1000) });
    const current = { ...observation, ...frame(1140) };
    const preceding = [frame(1010), frame(1040), frame(1100)];
    const { history } = memory.encode(current, preceding);
    expect(history.map(step => step.capturedAt)).toEqual([1010, 1040, 1100]);
    preceding[0].features.fill(0);
    expect(history.map(step => step.features[0])).toEqual([0.505, 0.52, 0.55]);
    expect(memory.encode(current, [preceding[0], null, preceding[2]]).history.map(step => step.capturedAt)).toEqual([1100]);
    expect(memory.encode(current, [preceding[0], { ...preceding[1], session: 'different' }, preceding[2]])
        .history.map(step => step.capturedAt)).toEqual([1100]);
    expect(memory.encode(current, [preceding[0], current]).history).toEqual([]);
});

it('keeps one live episode across slow consecutive captures and still breaks on missing history', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    const frames = [1000, 3000, 5000, 7000].map(at => ({ ...observation, capturedAt: at, measuredAt: at }));
    const byFrame = { historyByFrame: true };
    const first = memory.encode(frames[0], undefined, byFrame);
    for (const frame of frames.slice(1, 3)) memory.encode(frame, undefined, byFrame);
    const last = memory.encode(frames[3], undefined, byFrame);
    expect(last.recurrent!.episode).toBe(first.recurrent!.episode);
    expect(last.history.map(frame => frame.capturedAt)).toEqual([1000, 3000, 5000]);
    const interrupted = memory.encode(frames[3], [frames[0], null, frames[2]], byFrame);
    expect(interrupted.history.map(frame => frame.capturedAt)).toEqual([5000]);
});

it('keeps independent telemetry snapshots when the source and current input change', () => {
    const { observation } = trainingFixture();
    const memory = new DrivingMemory();
    const initial = memory.encode(observation);
    const original = observation.features.slice();
    observation.features.fill(0);
    expect(initial.features).toEqual(original);
    initial.features.fill(1);
    const { history } = memory.encode({ ...observation, capturedAt: 1200 });
    expect(history).toEqual([{ capturedAt: observation.capturedAt, features: original, vision: initial.vision }]);
    memory.encode({ ...observation, capturedAt: 1400 });
    memory.reset();
    expect(history).toEqual([{ capturedAt: observation.capturedAt, features: original, vision: initial.vision }]);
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
