import { drivingTargetGear, type DrivingTargetGear } from './driving-model-config';
import type { PreparedRecordedFrame, PreparedRecordedSamples } from './driving-prepared-samples';

/** Carry the engaged direction through neutral once another gear confirms the shift. */
export function resolveRecordedDriveDirections(frames: readonly PreparedRecordedFrame[], consecutive: ReadonlySet<number>,
    partitions: PreparedRecordedSamples['partitions']): ReadonlyMap<number, DrivingTargetGear> {
    const directions = new Map<number, DrivingTargetGear>();
    const neutralFrames: number[] = [];
    let engaged: DrivingTargetGear | undefined;
    frames.forEach(({ observation, historyOnly }, frame) => {
        if (historyOnly) return;
        const previous = consecutive.has(frame) ? engaged : undefined;
        if (!previous) neutralFrames.length = 0;
        const gear = partitions[frame] === 'train' && observation?.gearAvailable !== false
            ? observation?.gear : undefined;
        if (gear === 0 && previous) {
            neutralFrames.push(frame);
            return;
        }
        const direction = gear === undefined ? undefined : drivingTargetGear(gear);
        if (direction !== undefined) {
            directions.set(frame, direction);
            if (previous) for (const neutralFrame of neutralFrames) directions.set(neutralFrame, previous);
        }
        engaged = direction;
        neutralFrames.length = 0;
    });
    return directions;
}
