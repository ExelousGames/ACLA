import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import type { DrivingPolicyInput } from './driving-memory';
import { drivingIqlWeightCount, drivingQrCriticWeightCount, DRIVING_PLAN_STATE_OUTPUTS, drivingPlanStepOutputCount, recordedPlanOrigin, type RecordedPlanCalibration } from './driving-plan-state';
import type { PolicyWeights } from './driving-policy';

/** GPU boundary stub for UI/coordination tests in jsdom. Returns preset output
 * biases and a persistence sentinel without running any model math.
 * Actual numerical behavior is tested in scripts/check-driving-gpu.cjs. */
export function mockDrivingGpu() {
    return jest.spyOn(DrivingGpuModel, 'create').mockImplementation(async (config, state) => {
        const weights: PolicyWeights = {
            cameraConvolutionWeights: state.cameraConvolutionWeights,
            cameraProjectionWeights: state.cameraProjectionWeights,
            ...(state.cameraNormWeights && { cameraNormWeights: state.cameraNormWeights }),
            ...(state.gruNormWeights && { gruNormWeights: state.gruNormWeights }),
            gruWeights: state.gruWeights,
            outputWeights: state.outputWeights,
            ...(state.recordedMotionWeights && { recordedMotionWeights: state.recordedMotionWeights }),
            ...(state.recordedPlanCalibration && { recordedPlanCalibration: state.recordedPlanCalibration }),
            ...(state.motionControlWeights && { motionControlWeights: state.motionControlWeights }),
            sac: state.sac,
            ...(state.iql && { iql: state.iql }),
        };
        const bias = config.network.hiddenUnits;
        const stride = drivingPlanStepOutputCount(config);
        const controls = config.actions.outputs.length;
        let pendingChanges: number | undefined;
        const pendingControlSteps = new Set<number>();
        let pendingRecorded: number | undefined;
        let pendingQr = false;
        let pendingIql = false;
        let pendingCalibration: RecordedPlanCalibration;
        const decode = (input: DrivingPolicyInput, recordedPlan: boolean) => {
            const output = weights.outputWeights.map((row) => row[bias]);
            const motion = recordedPlan ? weights.recordedMotionWeights : undefined;
            if (!motion) return output;
            const origin = recordedPlanOrigin(config, input.features);
            const calibration = weights.recordedPlanCalibration!;
            motion.forEach((row, index) => {
                const step = Math.floor(index / DRIVING_PLAN_STATE_OUTPUTS);
                const axis = index % DRIVING_PLAN_STATE_OUTPUTS;
                output[step * stride + controls + axis] = row[bias] * calibration[2 + axis] + origin[axis];
            });
            return output;
        };
        const changeLiveControl = (step: number) => {
            weights.outputWeights[step * stride][bias] += 0.00001;
        };
        return {
            forward: jest.fn(async (input: DrivingPolicyInput, recordedPlan = false) => ({ pass: { released: false } as GpuPolicyPass,
                outputs: decode(input, recordedPlan), logStds: weights.sac.logStds.slice() })),
            predictRecorded: jest.fn(async (input: DrivingPolicyInput, recordedPlan = false) => Float32Array.from(decode(input, recordedPlan))),
            planConsequence: jest.fn(async () => 0),
            learnTransition: jest.fn((_: GpuPolicyPass, _next: DrivingPolicyInput,
                transition: Parameters<DrivingGpuModel['learnTransition']>[2]) => {
                if (config.learning.actorRate || config.learning.criticRate) {
                    if (pendingChanges !== undefined) pendingChanges++;
                    else weights.gruWeights[0][0] += 0.00001;
                }
                if (config.learning.actorRate) {
                    for (const { step, weight } of transition.actions) {
                        if (weight <= 0) continue;
                        if (pendingChanges !== undefined) pendingControlSteps.add(step);
                        else changeLiveControl(step);
                    }
                }
            }),
            replay: jest.fn(() => ({ released: false } as GpuPolicyPass)),
            beginSequence: jest.fn(() => { pendingChanges = 0; }),
            beginRecordedQrSacSequence: jest.fn((calibration: RecordedPlanCalibration) => {
                pendingQr = true;
                pendingRecorded = 0;
                pendingCalibration = calibration;
            }),
            learnRecordedQrSac: jest.fn(() => { if (pendingRecorded !== undefined) pendingRecorded++; }),
            beginRecordedIqlSequence: jest.fn((calibration: RecordedPlanCalibration) => {
                pendingIql = true;
                pendingRecorded = 0;
                pendingCalibration = calibration;
            }),
            learnRecordedIql: jest.fn(() => { if (pendingRecorded !== undefined) pendingRecorded++; }),
            beginRecordedImitationSequence: jest.fn((calibration: RecordedPlanCalibration) => {
                pendingRecorded = 0;
                pendingCalibration = calibration;
            }),
            learnRecordedImitation: jest.fn(() => { if (pendingRecorded !== undefined) pendingRecorded++; }),
            endSequence: jest.fn((commit: boolean) => {
                if (commit && pendingChanges) {
                    weights.gruWeights[0][0] += pendingChanges * 0.00001;
                    pendingControlSteps.forEach(changeLiveControl);
                }
                if (commit && pendingRecorded) {
                    if (pendingIql) {
                        const row = () => new Array<number>(drivingIqlWeightCount(config)).fill(0);
                        weights.iql ??= { qWeights: [row(), row()], targetQWeights: [row(), row()], valueWeights: [row()] };
                        weights.iql.qWeights[0][0] += pendingRecorded * 0.00001;
                    }
                    if (pendingQr) {
                        const size = drivingQrCriticWeightCount(config);
                        if (weights.sac.criticWeights[0].length !== size) {
                            weights.sac.criticWeights = Array.from({ length: 2 }, () => new Array<number>(size).fill(0));
                            weights.sac.targetCriticWeights = weights.sac.criticWeights.map(row => row.slice());
                        }
                        weights.sac.criticWeights[0][0] += pendingRecorded * 0.00001;
                    }
                    weights.recordedPlanCalibration = pendingCalibration;
                    weights.recordedMotionWeights ??= Array.from({ length: config.actions.planTimesSeconds.length * DRIVING_PLAN_STATE_OUTPUTS },
                        () => new Array<number>(bias + 1).fill(0));
                    weights.outputWeights[0][0] += pendingRecorded * 0.00001;
                    weights.recordedMotionWeights[0][0] += pendingRecorded * 0.00001;
                }
                pendingChanges = undefined;
                pendingControlSteps.clear();
                pendingRecorded = undefined;
                pendingQr = false;
                pendingIql = false;
            }),
            release: jest.fn((pass: GpuPolicyPass) => { pass.released = true; }),
            finishTraining: jest.fn(async () => undefined),
            trainingDiagnostics: jest.fn(async () => undefined),
            weights: jest.fn(async (): Promise<PolicyWeights> =>
                JSON.parse(JSON.stringify(weights))),
            dispose: jest.fn(),
        } as unknown as DrivingGpuModel;
    });
}
