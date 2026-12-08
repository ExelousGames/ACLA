import type { DrivingPolicyInput } from './driving-memory';
import { DRIVING_HISTORY_FRAMES, DrivingModelConfig, drivingCameraInputs, drivingFeatureSizes, drivingObservationInputs,
    isReservedPositionFeature } from './driving-model-config';
import { isDrivingVisionFrame, sameDrivingVisionLabels, type DrivingVisionFrame } from './driving-vision-frame';

/** Assemble earlier vision frames oldest first, followed by the full current observation. */
export function assembleDrivingInput(input: DrivingPolicyInput, config: DrivingModelConfig) {
    if (!Array.isArray(input?.history) || input.history.length > DRIVING_HISTORY_FRAMES) {
        throw new Error('Invalid policy observation history.');
    }
    const values = input.features;
    if (!Array.isArray(values) || values.length !== drivingObservationInputs(config) || !values.every(Number.isFinite)) {
        throw new Error('Invalid policy observation.');
    }
    const sizes = drivingFeatureSizes(config), features: number[] = [];
    const cameraInputs = drivingCameraInputs(config);
    const visionFrames: { offset: number; frame: DrivingVisionFrame }[] = [];
    const append = (vision: DrivingVisionFrame, currentValues?: readonly number[]) => {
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
                // Every recurrent step has the same width. Earlier steps only supply the vision projection.
                features.push(...(currentValues && !isReservedPositionFeature(name)
                    ? currentValues.slice(cursor, cursor + size) : new Array(size).fill(0)));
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
        append(frame.vision);
        previous = frame.capturedAt;
    }
    append(input.vision, values);
    return { features, visionFrames, steps: input.history.length + 1 };
}
