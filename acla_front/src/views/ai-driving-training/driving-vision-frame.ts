export const DRIVING_VISION_WIDTH = 64;
export const DRIVING_VISION_HEIGHT = 36;
export const DRIVING_CAMERA_KERNEL_SIZE = 4;
export const DRIVING_CAMERA_FILTERS = 8;
export const DRIVING_CAMERA_CONV_WIDTH = DRIVING_VISION_WIDTH / DRIVING_CAMERA_KERNEL_SIZE;
export const DRIVING_CAMERA_CONV_HEIGHT = DRIVING_VISION_HEIGHT / DRIVING_CAMERA_KERNEL_SIZE;
export const DRIVING_CAMERA_CONV_OUTPUTS = DRIVING_CAMERA_FILTERS * DRIVING_CAMERA_CONV_WIDTH * DRIVING_CAMERA_CONV_HEIGHT;

export function drivingVisionInputs(classCount: number) {
    return DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT * (classCount + 1);
}

export function drivingCameraConvInputs(classCount: number) {
    return (classCount + 1) * DRIVING_CAMERA_KERNEL_SIZE ** 2;
}

export function validDrivingVisionLabels(value: unknown): value is string[] {
    if (!Array.isArray(value)) return false;
    const seen = new Set<string>();
    for (const label of value) {
        if (typeof label !== 'string' || !label.trim() || seen.has(label)) return false;
        seen.add(label);
    }
    return true;
}

export function sameDrivingVisionLabels(a: readonly string[], b: readonly string[]) {
    return a === b || (a.length === b.length && a.every((label, index) => label === b[index]));
}

export interface DrivingVisionFrame {
    /** Segmentation classes in layer order, then class ID order within each layer. The final channel is relative depth. */
    readonly classNames: readonly string[];
    /** Channel-major, row-major grids of mask coverage and relative depth in capture coordinates. */
    features: Float32Array;
}

export function isDrivingVisionFrame(frame: DrivingVisionFrame | null | undefined): frame is DrivingVisionFrame {
    return frame?.features instanceof Float32Array && validDrivingVisionLabels(frame.classNames) && frame.classNames.length > 0
        && frame.features.length === drivingVisionInputs(frame.classNames.length)
        && frame.features.every((value) => Number.isFinite(value) && value >= 0 && value <= 1);
}
