export const DRIVING_VISION_WIDTH = 12;
export const DRIVING_VISION_HEIGHT = 6;
export const DRIVING_VISION_LABELS = ['Track', 'Curb', 'Runoff', 'Traffic', 'Barrier', 'Interior', 'Other', 'Relative depth'] as const;
export const DRIVING_VISION_CHANNELS = DRIVING_VISION_LABELS.length;
export const DRIVING_VISION_INPUTS = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT * DRIVING_VISION_CHANNELS;

export interface DrivingVisionFrame {
    /** Channel-major, row-major grids of mask coverage and relative depth in capture coordinates. */
    features: Float32Array;
}

export function isDrivingVisionFrame(frame: DrivingVisionFrame | null | undefined): frame is DrivingVisionFrame {
    return frame?.features instanceof Float32Array && frame.features.length === DRIVING_VISION_INPUTS
        && frame.features.every((value) => Number.isFinite(value) && value >= 0 && value <= 1);
}
