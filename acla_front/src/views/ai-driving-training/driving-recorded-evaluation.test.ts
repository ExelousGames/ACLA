import { RecordedDrivingEvaluation } from './driving-recorded-evaluation';
import type { DrivingPolicyInput } from './driving-memory';

const input: DrivingPolicyInput = { features: [], vision: [], recordedHistory: [] };
const plan = [
    { timeSeconds: 0, action: { pedal: -1, steering: 0.5, gear: -1 } },
    { timeSeconds: 0.1, action: { pedal: 0, steering: -0.5, gear: 2 } },
    { timeSeconds: 0.2, action: { pedal: 0.5, steering: 0, gear: 3 } },
];
const firstTarget = { step: 0, action: { pedal: 1, steering: 0, gear: -1 } };

it('scores aligned action slots and counts only available gear labels', async () => {
    const predictRecordedPlanAsync = jest.fn(async () => plan);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync });
    expect(evaluation.metrics.score).toBeNull();
    expect(evaluation.diagnostics).toBeUndefined();

    await evaluation.consume(input, [
        firstTarget,
        { step: 2, action: { pedal: 0, steering: 0, gear: 1 }, gearWeight: 0 },
    ]);
    await evaluation.consume(input, [{ step: 1, action: { pedal: 0, steering: 0, gear: 4 } }]);

    expect(predictRecordedPlanAsync.mock.calls).toEqual([[input], [input]]);
    expect(evaluation.metrics).toEqual({
        samples: 2, actionTargets: 3,
        pedalError: 2.5 / 3, steeringError: 1 / 3, gearAccuracy: 0.5,
        score: 2.75 / 8,
    });
});

it('shows the direction of control error and distinguishes throttle on brake from throttle on coast', async () => {
    const predictRecordedPlanAsync = jest.fn(async () => [
        { timeSeconds: 0, action: { pedal: 0.4, steering: -0.25, gear: 2 } },
        { timeSeconds: 0.1, action: { pedal: 0.4, steering: 0.125, gear: 1 } },
        { timeSeconds: 0.3, action: { pedal: 0.6, steering: 0.25, gear: 0 } },
    ]);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync }, 0.05);
    await evaluation.consume(input, [
        { step: 0, action: { pedal: -0.8, steering: -0.125, gear: 1 } },
        { step: 1, action: { pedal: -0.05, steering: 0, gear: 1 }, gearWeight: 0 },
        { step: 2, action: { pedal: 1, steering: 0.25, gear: 0 } },
    ]);

    const { byStep, totals } = evaluation.diagnostics!;
    expect(byStep.map(({ timeSeconds }) => timeSeconds)).toEqual([0, 0.1, 0.3]);
    expect(byStep[0].pedalBias).toBeCloseTo(1.2);
    expect(byStep[0].steeringBias).toBe(-0.125);
    expect(byStep[0].throttleOnBrake).toBe(1);
    expect(byStep[1].steeringBias).toBe(0.125);
    expect(byStep[1].throttleOnCoast).toBe(1);
    expect(byStep[1].gearTargets).toBe(0);
    expect(byStep[2].pedalBias).toBeCloseTo(-0.4);
    expect(byStep[2].fullThrottlePredictionMean).toBe(0.6);
    expect(totals).toMatchObject({ actionTargets: 3, steeringBias: 0, gearTargets: 2, gearMatches: 1, matchedActions: 0,
        brakeTargets: 1, throttleOnBrake: 1, coastTargets: 1, throttleOnCoast: 1,
        fullThrottleTargets: 1, fullThrottlePredictionMean: 0.6 });
    expect(totals.pedalBias).toBeCloseTo(1.25 / 3);
    expect(totals.pedalError).toBeCloseTo(2.05 / 3);
    expect(totals.steeringError).toBeCloseTo(0.25 / 3);
});

it('requires tolerance and exact gear at every labeled action to pass the whole plan', () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan }, 0.05);
    const targets = plan.map(({ action }, step) => ({ action, step }));
    const atTolerance = { step: 1, action: { ...targets[1].action, pedal: 0.05 } };
    const wrongGear = { step: 1, action: { ...targets[1].action, gear: 1 } };

    evaluation.scorePlan(plan, targets.slice(0, 1));
    expect(evaluation.diagnostics?.byStep[2]).toMatchObject({ actionTargets: 0, fullThrottlePredictionMean: null });
    evaluation.scorePlan(plan, [targets[0], { ...targets[1], gearWeight: 0 }, targets[2]]);
    evaluation.scorePlan(plan, [targets[0], atTolerance, targets[2]]);
    evaluation.scorePlan(plan, [targets[0], wrongGear, targets[2]]);

    expect(evaluation.diagnostics).toMatchObject({ totalPlans: 4, completePlans: 2, matchingPlans: 1,
        totals: { actionTargets: 10, gearTargets: 9, gearMatches: 8, matchedActions: 8 } });
});

it('ignores empty and cancelled samples and omits unavailable gear accuracy', async () => {
    let active = true;
    const predictRecordedPlanAsync = jest.fn(async () => plan);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync });
    await evaluation.consume(input, []);
    await evaluation.consume(input, [firstTarget], () => false);
    expect(predictRecordedPlanAsync).not.toHaveBeenCalled();

    predictRecordedPlanAsync.mockImplementationOnce(async () => { active = false; return plan; });
    await evaluation.consume(input, [firstTarget], () => active);
    expect(evaluation.metrics.samples).toBe(0);
    expect(evaluation.metrics.score).toBeNull();

    await evaluation.consume(input, [{ ...firstTarget, gearWeight: 0 }]);
    expect(evaluation.metrics.gearAccuracy).toBeNull();
    expect(evaluation.metrics.score).toBe(1.25 / 2);
});
