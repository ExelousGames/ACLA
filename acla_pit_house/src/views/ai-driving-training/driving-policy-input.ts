import type { DrivingPolicyInput } from './driving-memory';
import { DRIVING_HISTORY_FRAMES, DrivingModelConfig, drivingCameraInputs, drivingFeatureSizes, drivingObservationInputs } from './driving-model-config';
import { isDrivingVisionFrame, sameDrivingVisionLabels, type DrivingVisionFrame } from './driving-vision-frame';

/** Assemble each capture's telemetry and vision in the same GRU layout, oldest first. */
export function assembleDrivingInput(input: DrivingPolicyInput, config: DrivingModelConfig) {
    if (!Array.isArray(input?.history) || input.history.length > DRIVING_HISTORY_FRAMES) {
        throw new Error('Invalid policy observation history.');
    }
    const observationInputs = drivingObservationInputs(config);
    const sizes = drivingFeatureSizes(config), features: number[] = [];
    const cameraInputs = drivingCameraInputs(config);
    const visionFrames: { offset: number; frame: DrivingVisionFrame }[] = [];
    const append = (vision: DrivingVisionFrame, values: readonly number[]) => {
        if (!Array.isArray(values) || values.length !== observationInputs || !values.every(Number.isFinite)) {
            throw new Error('Invalid policy observation.');
        }
        if (!isDrivingVisionFrame(vision)) throw new Error('Invalid policy vision observation.');
        if (!sameDrivingVisionLabels(config.segmentationLabels, vision.classNames)) {
            throw new Error('Policy vision labels or their order differ from this Kestrel checkpoint.');
        }
        features.push(1, 0);
        let cursor = 0;
        for (const name of config.observation.features) {
            if (name === 'vision') {
                visionFrames.push({ offset: features.length, frame: vision });
                features.push(...new Array(cameraInputs).fill(0));
            } else {
                const size = sizes[name];
                features.push(...values.slice(cursor, cursor + size));
                cursor += size;
            }
        }
    };
    let previous = -Infinity;
    const current = input.recurrent?.capturedAt ?? Infinity;
    for (const frame of input.history) {
        if (!frame || !Number.isFinite(frame.capturedAt) || frame.capturedAt <= previous || frame.capturedAt >= current) {
            throw new Error('Invalid policy observation history.');
        }
        append(frame.vision, frame.features);
        previous = frame.capturedAt;
    }
    append(input.vision, input.features);
    return { features, visionFrames, steps: input.history.length + 1 };
}
