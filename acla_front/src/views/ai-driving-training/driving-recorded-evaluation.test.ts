import { RecordedDrivingEvaluation } from './driving-recorded-evaluation';
import type { DrivingPolicyInput } from './driving-memory';

const input: DrivingPolicyInput = { features: [], vision: { classNames: [], features: new Float32Array(0) }, history: [] };
const plan = [
    { timeSeconds: 0, action: { pedal: -1, steering: 0.5, gear: -1 } },
    { timeSeconds: 0.1, action: { pedal: 0, steering: -0.5, gear: 1 } },
    { timeSeconds: 0.2, action: { pedal: 0.5, steering: 0, gear: 1 } },
];
const firstTarget = { step: 0, action: { pedal: 1, steering: -0.25, gear: -1 } };

it('scores aligned action slots by control direction and counts only available gear labels', async () => {
    const predictRecordedPlanAsync = jest.fn(async () => plan);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync });
    expect(evaluation.metrics.score).toBeNull();
    expect(evaluation.diagnostics).toBeUndefined();

    await evaluation.consume(input, [
        firstTarget,
        { step: 2, action: { pedal: 0, steering: 0, gear: 1 }, gearWeight: 0 },
    ]);
    await evaluation.consume(input, [{ step: 1, action: { pedal: 0, steering: 0, gear: -1 } }]);

    expect(predictRecordedPlanAsync.mock.calls).toEqual([[input], [input]]);
    expect(evaluation.metrics).toEqual({
        samples: 2, actionTargets: 3,
        pedalError: 2.5 / 3, steeringError: 1.25 / 3,
        throttleError: 1.5 / 3, brakeError: 1 / 3, leftError: 0.75 / 3, rightError: 0.5 / 3,
        gearAccuracy: 0.5, score: 2.875 / 8,
    });
});

it('reports signed control errors and counts available gear labels', async () => {
    const predictRecordedPlanAsync = jest.fn(async () => [
        { timeSeconds: 0, action: { pedal: 0.4, steering: -0.25, gear: -1 } },
        { timeSeconds: 0.1, action: { pedal: 0.4, steering: 0.125, gear: 1 } },
        { timeSeconds: 0.3, action: { pedal: 0.6, steering: 0.25, gear: 1 } },
    ]);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync }, 0.05);
    await evaluation.consume(input, [
        { step: 0, action: { pedal: -0.8, steering: -0.125, gear: 1 } },
        { step: 1, action: { pedal: -0.05, steering: 0, gear: 1 }, gearWeight: 0 },
        { step: 2, action: { pedal: 1, steering: 0.25, gear: 1 } },
    ]);

    const [{ clipLabel, byStep, totals }] = evaluation.diagnostics!.byClipLabel;
    expect(clipLabel).toBeNull();
    expect(byStep.map(({ timeSeconds }) => timeSeconds)).toEqual([0, 0.1, 0.3]);
    expect(byStep[0].pedalBias).toBeCloseTo(1.2);
    expect(byStep[0].steeringBias).toBe(-0.125);
    expect(byStep[1].steeringBias).toBe(0.125);
    expect(byStep[1].gearTargets).toBe(0);
    expect(byStep[2].pedalBias).toBeCloseTo(-0.4);
    expect(totals).toMatchObject({ actionTargets: 3, steeringBias: 0, gearTargets: 2, gearMatches: 1, matchedActions: 0 });
    expect(totals.pedalBias).toBeCloseTo(1.25 / 3);
    expect(totals.pedalError).toBeCloseTo(2.05 / 3);
    expect(totals.steeringError).toBeCloseTo(0.25 / 3);
});

it('requires tolerance and exact drive direction at every labeled action to pass the whole plan', () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan }, 0.05);
    const targets = plan.map(({ action }, step) => ({ action, step }));
    const atTolerance = { step: 1, action: { ...targets[1].action, pedal: 0.05 } };
    const wrongGear = { step: 1, action: { ...targets[1].action, gear: -1 } };

    evaluation.scorePlan(plan, targets.slice(0, 1));
    expect(evaluation.diagnostics?.byClipLabel[0].byStep[2].actionTargets).toBe(0);
    evaluation.scorePlan(plan, [targets[0], { ...targets[1], gearWeight: 0 }, targets[2]]);
    evaluation.scorePlan(plan, [targets[0], atTolerance, targets[2]]);
    evaluation.scorePlan(plan, [targets[0], wrongGear, targets[2]]);

    expect(evaluation.diagnostics?.byClipLabel).toMatchObject([{ clipLabel: null, totalPlans: 4, completePlans: 2, matchingPlans: 1,
        totals: { actionTargets: 10, gearTargets: 9, gearMatches: 8, matchedActions: 8 } }]);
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
    expect(evaluation.metrics.score).toBe(1.375 / 2);
});
