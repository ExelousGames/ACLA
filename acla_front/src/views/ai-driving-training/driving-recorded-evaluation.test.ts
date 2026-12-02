import { RecordedDrivingEvaluation } from './driving-recorded-evaluation';
import type { DrivingPolicyInput } from './driving-memory';

const input: DrivingPolicyInput = { features: [], cameras: [], recordedHistory: [] };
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
