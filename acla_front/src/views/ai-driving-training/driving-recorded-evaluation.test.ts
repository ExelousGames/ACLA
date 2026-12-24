import type { DrivingPolicyInput } from './driving-memory';
import type { PlannedAction } from './driving-policy';
import { RecordedDrivingEvaluation, recordedEvaluationSummary, recordedTrajectoryVelocity, type RecordedClipEvaluationTarget } from './driving-recorded-evaluation';
import type { RecordedDrivingRow } from './recorded-driving-session';

const input: DrivingPolicyInput = { features: [], vision: { classNames: [], features: new Float32Array(0) }, history: [] };
const origin = { id: 'clip-1', title: 'Overtake', issuedAtSeconds: 30, game: 'acc' } as const;
const plan: PlannedAction[] = [
    { timeSeconds: 0.1, action: { pedal: -1, steering: 0.5, gear: -1 }, speedKmh: 80, localVelocity: [-2, 20, 1] },
    { timeSeconds: 0.2, action: { pedal: 0, steering: -0.5, gear: 1 }, speedKmh: 90, localVelocity: [2, 25, -1] },
    { timeSeconds: 0.3, action: { pedal: 0.5, steering: 0, gear: 1 }, speedKmh: 100, localVelocity: [-3, 26, 2] },
];
const targets: RecordedClipEvaluationTarget[] = [
    { step: 0, pedal: 1, steering: -0.25, speedKmh: 100 },
    { step: 2, pedal: 0, steering: 0.25, speedKmh: 105, trajectoryLocalVelocity: [4, 20, -2] },
];

it('retains the full predicted plan and pairs only aligned recorded steps', async () => {
    const predictRecordedPlanAsync = jest.fn(async () => plan);
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync });

    await evaluation.consume(input, targets, origin);

    expect(predictRecordedPlanAsync.mock.calls).toEqual([[input]]);
    expect(evaluation.result).toEqual({ clips: [{
        id: 'clip-1', title: 'Overtake', plans: [{ issuedAtSeconds: 30, steps: [
            { timeSeconds: 0.1,
                predicted: { ...plan[0].action, speedKmh: 80, localVelocityMps: [2, 20, 1] },
                recorded: { pedal: 1, steering: -0.25, speedKmh: 100, localVelocityMps: null } },
            { timeSeconds: 0.2,
                predicted: { ...plan[1].action, speedKmh: 90, localVelocityMps: [-2, 25, -1] },
                recorded: null },
            { timeSeconds: 0.3,
                predicted: { ...plan[2].action, speedKmh: 100, localVelocityMps: [3, 26, 2] },
                recorded: { pedal: 0, steering: 0.25, speedKmh: 105, localVelocityMps: [4, 20, -2] } },
        ] }],
    }] });
});

it('keeps different clips with the same label distinct and puts each clip’s forecast origins in time order', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    await evaluation.consume(input, targets, origin);
    await evaluation.consume(input, targets, { ...origin, id: 'clip-2', game: 'iracing' });
    await evaluation.consume(input, targets, { ...origin, issuedAtSeconds: 28 });
    const [first, second] = evaluation.result.clips;
    expect(first.plans.map(({ issuedAtSeconds }) => issuedAtSeconds)).toEqual([28, 30]);
    expect(second).toMatchObject({ id: 'clip-2', title: 'Overtake' });
    expect(second.plans[0].steps[2].predicted.localVelocityMps).toEqual([-3, 2, 26]);
});

it('separates full-horizon errors on successful driving from differences on failed driving', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    const full = plan.map(({ action, speedKmh }, step) => ({ step, ...action, speedKmh }));
    await evaluation.consume(input, full, { ...origin, outcome: 'success' });
    await evaluation.consume(input, full.map(target => target.step < 2 ? target : { ...target, steering: -0.5 }),
        { ...origin, id: 'failed', outcome: 'failed' });
    await evaluation.consume(input, targets, { ...origin, id: 'partial', outcome: 'failed' });
    const summary = recordedEvaluationSummary(evaluation.result, 3);
    expect(summary).toContain('3 plans across 3 clips');
    expect(summary).toContain('Mean absolute error across those plans is 0.0 percentage points for pedal, 0.0 percentage points for steering');
    expect(summary).toContain('Mean absolute difference from failed driving is 0.0 percentage points for pedal, 16.7 percentage points for steering');
    expect(summary).not.toContain('prepared maneuver');
});

it('reports distinct evaluated labels and identifies missing and partial coverage across outcomes', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    const full = plan.map(({ action, speedKmh }, step) => ({ step, ...action, speedKmh }));
    await evaluation.consume(input, targets, { ...origin, label: 'Straight', outcome: 'success' });
    await evaluation.consume(input, targets, { ...origin, id: 'partial', label: ' pit EXIT ', outcome: 'success' });
    await evaluation.consume(input, full, { ...origin, id: 'complete', label: 'straight', outcome: 'failed' });
    await evaluation.consume(input, [], { ...origin, id: 'skipped', label: 'Hairpin' });

    const summary = recordedEvaluationSummary(evaluation.result, plan.length, ['Straight', ' straight ', 'Pit exit', 'Hairpin']);
    expect(summary).toContain('Evaluated 2 of 3 prepared maneuver labels. No evaluation plans for Hairpin. Only partial plans for Pit exit.');
    expect(summary).toContain('Successful clips. The held-out clips cover only part of the forecast horizon.');
    expect(summary).toContain('Failed clips. 1 plan covers the full forecast horizon.');
});

it('expands blank and unknown legacy labels into the three unspecified categories once', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    await evaluation.consume(input, targets, origin);
    const summary = recordedEvaluationSummary(evaluation.result, plan.length, [null, 'Unknown', 'Unlabeled']);
    expect(summary).toContain('Evaluated 3 of 3 prepared maneuver labels. Only partial plans for Unspecified corner type, Unspecified corner angle, Unspecified action.');
    expect(summary).not.toContain('No evaluation plans');
});

it('distinguishes complete, partial and missing coverage for each unspecified category', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    const full = plan.map(({ action, speedKmh }, step) => ({ step, ...action, speedKmh }));
    await evaluation.consume(input, full, { ...origin, clipLabels: { cornerType: 'Hairpin', action: 'Overtake' } });
    await evaluation.consume(input, targets, { ...origin, id: 'partial',
        clipLabels: { cornerAngle: 'Constant radius corner', action: 'Overtake' } });
    const prepared = ['Hairpin', 'Unspecified corner angle', 'Overtake', 'Unspecified corner type',
        'Constant radius corner', 'Unspecified action'];
    const summary = recordedEvaluationSummary(evaluation.result, plan.length, prepared);
    expect(summary).toContain('Evaluated 5 of 6 prepared maneuver labels. No evaluation plans for Unspecified action.');
    expect(summary).toContain('Only partial plans for Unspecified corner type, Constant radius corner.');
    expect(summary).toContain('1 plan covers the full forecast horizon.');
});

it('counts each label for coverage and each full forecast once for driving error', async () => {
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync: async () => plan });
    const full = plan.map(({ action, speedKmh }, step) => ({ step, ...action, speedKmh }));
    const clipLabels = { cornerType: 'Hairpin', cornerAngle: 'Decreasing radius corner', action: 'Overtake' };
    await evaluation.consume(input, full.map(target => target.step === 2 ? { ...target, steering: 0.6 } : target),
        { ...origin, clipLabels, outcome: 'success' });
    await evaluation.consume(input, full, { ...origin, id: 'legacy', label: 'Kink', outcome: 'success' });
    await evaluation.consume(input, targets, { ...origin, id: 'partial', outcome: 'failed',
        clipLabels: { cornerType: 'Hairpin', cornerAngle: 'Constant radius corner', action: 'Defend' } });

    expect(evaluation.result.clips[0].clipLabels).toEqual(clipLabels);
    const prepared = [...Object.values(clipLabels), 'Kink', 'Constant radius corner', 'Defend', 'Warmup'];
    const summary = recordedEvaluationSummary(evaluation.result, plan.length, prepared);
    expect(summary).toContain('3 plans across 3 clips');
    expect(summary).toContain('Evaluated 6 of 7 prepared maneuver labels. No evaluation plans for Warmup.');
    expect(summary).toContain('Only partial plans for Constant radius corner, Defend.');
    expect(summary).toContain('Successful clips. 2 plans cover the full forecast horizon.');
    expect(summary).toContain('10.0 percentage points for steering');
});

it('skips inputs without targets and discards a forecast interrupted by cancellation', async () => {
    let active = true;
    const predictRecordedPlanAsync = jest.fn(async () => {
        active = false;
        return plan;
    });
    const evaluation = new RecordedDrivingEvaluation({ predictRecordedPlanAsync });
    await evaluation.consume(input, [], origin);
    await evaluation.consume(input, targets, origin, () => false);
    expect(predictRecordedPlanAsync).not.toHaveBeenCalled();

    await evaluation.consume(input, targets, origin, () => active);

    expect(predictRecordedPlanAsync).toHaveBeenCalledTimes(1);
    expect(evaluation.result.clips).toEqual([]);
});

function trajectoryRow(index: number, timeSeconds: number, [x, y, z]: [number, number, number],
    sample: RecordedDrivingRow['sample'] = {}): RecordedDrivingRow {
    return { index, timeSeconds, segment: 0, sample: {
        Graphics_status: 2, Graphics_player_car_id: 17, Graphics_car_id: [18, 17],
        Graphics_car_coordinates: [{ x: 600, y: 800, z: 1000 }, { x, y, z }],
        Physics_heading: 0, Physics_pitch: 0, Physics_roll: 0, ...sample,
    } };
}

it('differentiates the player trajectory in metres per second and applies the inverse ACC body rotation', () => {
    const before = trajectoryRow(1, 10, [100, 200, 300]);
    // Rz(pi/2) Rx(pi/2) Ry(pi/2) sends the adapter body vector (-2, 30, 4) to (2, 4, 30).
    const current = trajectoryRow(2, 10.125, [100.25, 200.5, 303.75], {
        Graphics_car_id: [17, 18], Graphics_car_coordinates: [{ x: 100.25, y: 200.5, z: 303.75 }, { x: -500, y: -300, z: -750 }],
        Physics_heading: Math.PI / 2, Physics_pitch: Math.PI / 2, Physics_roll: Math.PI / 2,
        Physics_local_velocity_x: 9, Physics_local_velocity_y: 9, Physics_local_velocity_z: 9,
    });
    const velocity = recordedTrajectoryVelocity('acc', before, current);
    expect(velocity).not.toBeNull();
    [2, 30, 4].forEach((value, axis) => expect(velocity![axis]).toBeCloseTo(value, 10));
});

it('leaves trajectory velocity missing across discontinuities or without a common coordinate and pose frame', () => {
    const before = trajectoryRow(1, 10, [100, 200, 300]);
    const current = trajectoryRow(2, 10.125, [98, 210, 302]);
    expect(recordedTrajectoryVelocity('acc', undefined, current)).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, { ...current, segment: 1 })).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, { ...current, timeSeconds: 11.6 })).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, current, 0.1)).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, { ...current, sample: { ...current.sample, Physics_pitch: undefined } })).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, { ...current, sample: { ...current.sample, Graphics_car_id: [18] } })).toBeNull();
    expect(recordedTrajectoryVelocity('acc', before, { ...current, sample: { ...current.sample, Graphics_player_car_id: 18 } })).toBeNull();
    expect(recordedTrajectoryVelocity('iracing', before, current)).toBeNull();
});
