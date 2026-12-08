import { DrivingGpuModel, GpuPolicyPass } from './driving-gpu-model';
import type { PolicyWeights } from './driving-policy';

/** GPU boundary stub for UI/coordination tests in jsdom. Returns preset output
 * biases and a persistence sentinel without running any model math.
 * Actual numerical behavior is tested in scripts/check-driving-gpu.cjs. */
export function mockDrivingGpu() {
    return jest.spyOn(DrivingGpuModel, 'create').mockImplementation(async (config, state) => {
        const weights = {
            cameraConvolutionWeights: state.cameraConvolutionWeights,
            cameraProjectionWeights: state.cameraProjectionWeights,
            ...(state.cameraNormWeights && { cameraNormWeights: state.cameraNormWeights }),
            ...(state.gruNormWeights && { gruNormWeights: state.gruNormWeights }),
            gruWeights: state.gruWeights,
            outputWeights: state.outputWeights,
            sac: state.sac,
        };
        let pendingChanges: number | undefined;
        let pendingCritics: number | undefined;
        let pendingSac: number | undefined;
        const changed = () => {
            if (pendingChanges !== undefined) pendingChanges++;
            else weights.gruWeights[0][0] += 0.00001;
        };
        return {
            forward: jest.fn(async () => ({ pass: { released: false } as GpuPolicyPass,
                outputs: weights.outputWeights.map((row) => row[config.network.hiddenUnits]), logStds: weights.sac.logStds.slice() })),
            predictRecorded: jest.fn(async () => Float32Array.from(weights.outputWeights, (row) => row[config.network.hiddenUnits])),
            learnTransition: jest.fn(() => { if (config.learning.actorRate || config.learning.criticRate) changed(); }),
            learnTargets: jest.fn(() => { if (config.learning.demonstrationRate) changed(); }),
            replay: jest.fn(() => ({ released: false } as GpuPolicyPass)),
            beginSequence: jest.fn(() => { pendingChanges = 0; }),
            beginRecordedSequence: jest.fn(() => { pendingChanges = 0; }),
            beginRecordedCriticSequence: jest.fn(() => { pendingCritics = 0; }),
            learnRecordedCriticTransition: jest.fn(() => {
                if (config.learning.criticRate && pendingCritics !== undefined) pendingCritics++;
            }),
            beginRecordedSacSequence: jest.fn(() => { pendingSac = 0; }),
            learnRecordedSacTransition: jest.fn(() => { if (pendingSac !== undefined) pendingSac++; }),
            endSequence: jest.fn((commit: boolean) => {
                if (commit && pendingChanges) weights.gruWeights[0][0] += pendingChanges * 0.00001;
                if (commit && pendingSac) {
                    const delta = pendingSac * 0.00001;
                    weights.gruWeights[0][0] += delta;
                    weights.outputWeights[0][0] += delta;
                    weights.sac.logStds[0] += delta;
                }
                const criticChanges = pendingCritics ?? pendingSac;
                if (commit && criticChanges) {
                    const delta = criticChanges * 0.00001;
                    weights.sac.criticWeights.forEach((row, i) => {
                        row[0] += delta;
                        weights.sac.targetCriticWeights[i][0] += delta * config.learning.targetTau;
                    });
                }
                pendingChanges = undefined;
                pendingCritics = undefined;
                pendingSac = undefined;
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
