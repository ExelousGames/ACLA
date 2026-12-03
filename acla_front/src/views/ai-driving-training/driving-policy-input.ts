import { drivingMemoryInputs, drivingMemorySlotInputs, DrivingPolicyInput, RECORDED_BPTT_STEPS } from './driving-memory';
import { DrivingModelConfig, drivingCameraInputs, drivingFeatureSizes, drivingMemorySlots, drivingObservationInputs, drivingPolicyInputs,
    isReservedPositionFeature } from './driving-model-config';
import { isDrivingVisionFrame, type DrivingVisionFrame } from './driving-vision-frame';

/** Assemble present observations oldest first, in one shared feature layout.
 * Missing history bins are skipped. Omitted and reserved position features are zeroed. */
export function assembleDrivingInput(input: DrivingPolicyInput, config: DrivingModelConfig, after = -Infinity,
    recordedHistory?: DrivingPolicyInput['recordedHistory']) {
    const bins = drivingMemorySlots(config);
    const observationInputs = drivingObservationInputs(config);
    if (!input?.features || input.features.length !== observationInputs + drivingMemoryInputs(config)
        || !input.features.every(Number.isFinite) || input.vision?.length !== bins + 1
        || !input.vision[bins]) throw new Error('Invalid policy observation.');
    const sizes = drivingFeatureSizes(config), inputs = drivingPolicyInputs(config), features: number[] = [];
    const visionFrames: { offset: number; frame: DrivingVisionFrame }[] = [];
    const append = (names: string[], values: readonly number[], cursor: number, vision: DrivingVisionFrame | null, age: number) => {
        const groups: Record<string, number[]> = {};
        for (const name of names) {
            if (!isReservedPositionFeature(name)) groups[name] = values.slice(cursor, cursor + sizes[name]);
            cursor += sizes[name];
        }
        features.push(1, age);
        for (const name of config.observation.features) {
            if (name === 'vision') {
                if (vision) {
                    if (!isDrivingVisionFrame(vision)) throw new Error('Invalid policy vision observation.');
                    visionFrames.push({ offset: features.length, frame: vision });
                }
                features.push(...new Array(drivingCameraInputs(config)).fill(0));
            } else features.push(...(groups[name] ?? new Array(sizes[name]).fill(0)));
        }
    };
    if (recordedHistory) {
        if (recordedHistory.length >= RECORDED_BPTT_STEPS) throw new Error('Invalid recorded observation history.');
        let previous = -Infinity;
        const current = input.recurrent?.capturedAt ?? Infinity;
        for (const { capturedAt, features: values, vision } of recordedHistory) {
            if (!Number.isFinite(capturedAt) || capturedAt <= previous || capturedAt >= current
                || values.length !== observationInputs || !values.every(Number.isFinite) || !vision) {
                throw new Error('Invalid recorded observation history.');
            }
            if (capturedAt > after) append(config.observation.features, values, 0, vision, 0);
            previous = capturedAt;
        }
    } else {
        for (let bin = bins - 1; bin >= 0; bin--) {
            const offset = bin * drivingMemorySlotInputs(config), present = input.features[offset], age = input.features[offset + 1];
            if ((present !== 0 && present !== 1) || age < 0 || age > 1
                || Boolean(input.vision[bin]) !== Boolean(present && config.memory.features.includes('vision'))) {
                throw new Error('Invalid policy vision history.');
            }
            if (present && (input.recurrent?.historyTimes[bin] ?? Infinity) > after) {
                append(config.memory.features, input.features, offset + 2, input.vision[bin], age);
            }
        }
    }
    if ((input.recurrent?.capturedAt ?? Infinity) > after) {
        append(config.observation.features, input.features, drivingMemoryInputs(config), input.vision[bins], 0);
    }
    return { features, visionFrames, steps: features.length / inputs };
}
