import { RecordedPlanAlignment } from './driving-plan-training';
import type { PlannedActionTarget } from './driving-policy';

const policy = { recordedForecastTimes: Array.from({ length: 31 }, (_, index) => (index + 1) / 10) };
const steadyMotion = { speedKmh: 30, localVelocity: [1, 8, 0] as PlannedActionTarget['localVelocity'] };
const steadyTarget = { action: { pedal: 0, steering: 0, gear: 1 }, ...steadyMotion };

it('matches the original observation with controls and motion from every future plan step', () => {
    const alignment = new RecordedPlanAlignment<number>();
    const targets: PlannedActionTarget[] = [];
    const completed = alignment.record(policy, 42, steadyTarget, 1000);
    completed.push(...alignment.record(policy, undefined, { ...steadyMotion, action: { pedal: -1, steering: 1, gear: -1 } }, 1000));
    for (let step = 0; step < policy.recordedForecastTimes.length; step++) {
        const elapsed = step + 1;
        const action = { pedal: elapsed / 31, steering: -elapsed / 31, gear: elapsed >= 3 ? 1 : -1 };
        const target = { action, speedKmh: 12 + elapsed,
            localVelocity: [-elapsed / 8, 2 + elapsed / 5, elapsed / 10] as PlannedActionTarget['localVelocity'] };
        completed.push(...alignment.record(policy, undefined, target, 1000 + elapsed * 100));
        targets.push({ step, ...target });
    }
    expect(completed).toEqual([expect.objectContaining({ origin: 42, capturedAt: 1000, targets })]);
    expect(alignment.completeRange()).toEqual([]);
});

it('waits for a time slot, tolerates small sampling offsets and leaves gaps for missing targets', () => {
    const alignment = new RecordedPlanAlignment<number>();
    alignment.record(policy, 42, steadyTarget, 1000);
    expect(alignment.record(policy, undefined, steadyTarget, 1099)).toEqual([]);
    const action = { pedal: -0.1, steering: -0.5, gear: -1 };
    expect(alignment.record(policy, undefined, { action, ...steadyMotion }, 1110)).toEqual([]);
    alignment.record(policy, undefined, steadyTarget, 1401);
    expect(alignment.completeRange()).toEqual([expect.objectContaining({ origin: 42,
        targets: [{ step: 0, action, ...steadyMotion }, { step: 3, ...steadyTarget }] })]);
});

it.each([
    { edge: 'the scheduled time', origin: 481.1, frameAt: 481.2, boundaryMs: 0, direction: -1 },
    { edge: 'the late limit', origin: 480.02, frameAt: 480.22, boundaryMs: 100, direction: 1 },
])('keeps action targets when frame time rounds outside $edge', ({ origin, frameAt, boundaryMs, direction }) => {
    const alignment = new RecordedPlanAlignment<number>();
    const sparsePolicy = { recordedForecastTimes: [0.1, 0.3] };
    const recordedAt = (seconds: number) => (0.236614 + seconds) * 1000;
    const originMs = recordedAt(origin), frameMs = recordedAt(frameAt);
    expect(Math.sign(frameMs - (originMs + 100) - boundaryMs)).toBe(direction);

    alignment.record(sparsePolicy, 42, steadyTarget, originMs);
    const action = { pedal: -0.55, steering: 0.4, gear: -1 };
    alignment.record(sparsePolicy, undefined, { action, ...steadyMotion }, frameMs);
    alignment.record(sparsePolicy, undefined, steadyTarget, frameMs + 1);
    expect(alignment.completeRange()).toEqual([expect.objectContaining({ origin: 42,
        targets: [{ step: 0, action, ...steadyMotion }] })]);
});

it('uses the first eligible frame at the 100 ms late limit and retains all its matching slots', () => {
    const alignment = new RecordedPlanAlignment<number>();
    alignment.record(policy, 42, steadyTarget, 1000);
    const first = { ...steadyMotion, action: { pedal: -0.5, steering: 0.4, gear: -1 } };
    alignment.record(policy, undefined, first, 1200);
    alignment.record(policy, undefined, steadyTarget, 1201);
    expect(alignment.completeRange()).toEqual([expect.objectContaining({ origin: 42,
        targets: [{ step: 0, ...first }, { step: 1, ...first }] })]);
});

it('keeps partial plans in their original ranges and drops origins without future targets', () => {
    const alignment = new RecordedPlanAlignment<number>();
    const brake = { ...steadyMotion, action: { pedal: -0.5, steering: 0.4, gear: -1 } };
    alignment.record(policy, 1, steadyTarget, 1000);
    expect(alignment.completeRange()).toEqual([]);
    alignment.record(policy, 2, steadyTarget, 1100);
    alignment.record(policy, undefined, brake, 1200);
    alignment.record(policy, undefined, steadyTarget, 1300);

    expect(alignment.completeRange()).toEqual([expect.objectContaining({ origin: 2,
        targets: [{ step: 0, ...brake }, { step: 1, ...steadyTarget }] })]);
    expect(alignment.completeRange()).toEqual([]);
});
