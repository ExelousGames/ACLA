export const DETECTION_TASKS = [
    { id: 'segment', label: 'Segmentation' },
    { id: 'depth', label: 'Depth', file: 'depth-anything-v2-small.onnx' },
] as const;

export type DetectionTask = typeof DETECTION_TASKS[number]['id'];
export type VisionImageRect = readonly [number, number, number, number];

export interface SegmentationLayer {
    readonly name: string;
    readonly classNames: readonly string[];
}

export interface DepthResult {
    task: 'depth';
    width: number;
    height: number;
    /** Relative depth is unitless. Omitted scale denotes legacy optical-axis meters. */
    scale?: 'metric' | 'relative';
    /** CPU cache, populated only by readDepthValues. Excluded pixels are zero. */
    values?: Float32Array;
    /** Elapsed readback time, including queue waits and CPU conversion. */
    readbackMs?: number;
    readbackTiming?: import('./vision-timing').DepthReadbackTiming;
    /** Owned by the captured frame; release when that frame is replaced or discarded. */
    gpu?: import('./vision-gpu-depth').GpuDepth;
}

export interface SegmentResult {
    task: 'segment';
    width: number;
    height: number;
    /** Published layer order; class IDs index the concatenated label lists. */
    segmentationLayers?: readonly SegmentationLayer[];
    /** Owned by the captured frame; CPU instances are populated by readSegmentInstances. */
    gpu?: import('./vision-gpu-segments').GpuSegmentReadback;
    readbackMs?: number;
    readbackTiming?: import('./vision-timing').SegmentReadbackTiming;
    instances: Array<{
        classId: number;
        confidence: number;
        /** Box coordinates in the square model input, normalized to 0–1. */
        box: [number, number, number, number];
        mask: Uint8Array;
    }>;
}

export type VisionResult = (SegmentResult | DepthResult) & {
    inferenceMs: number;
    inferenceTiming?: import('./vision-timing').VisionModelTiming;
    classNames: string[];
    /** Non-padding area of the model output in normalized letterbox coordinates. */
    imageRect?: VisionImageRect;
};
export interface CameraParameters {
    heightM: number;
    /** Positive pitch looks down; positive yaw looks right. Roll is assumed zero. */
    pitchDeg: number;
    yawDeg: number;
    horizontalFovDeg: number;
    /** Camera position relative to the vehicle origin, in meters. */
    lateralOffsetM: number;
    forwardOffsetM: number;
}

export interface CameraCalibration extends CameraParameters {
    imageWidth: number;
    imageHeight: number;
}

/** Vehicle coordinates in meters: X right, Y forward, Z up. */
export interface GroundPoint { x: number; y: number; z: number }
export interface TrackBoundaryPoint extends GroundPoint {
    /** Inferred behind traffic from visible edge points; not a depth observation. */
    estimated?: boolean;
}
export interface ReconstructedCar {
    classId: number;
    confidence: number;
    pack: boolean;
    points: GroundPoint[];
    center: GroundPoint;
    min: GroundPoint;
    max: GroundPoint;
    /** Road support just below this instance in the captured image. */
    roadSupported: boolean;
}
export interface LocalTrackScene {
    /** Visible edges plus marked occlusion estimates; lengths and rows can differ. */
    leftBoundary: TrackBoundaryPoint[];
    rightBoundary: TrackBoundaryPoint[];
    cars: ReconstructedCar[];
    geometry: TrackGeometry | null;
}
export interface RoadPolynomial {
    /** X(Y) = c0 + c1 Y + c2 Y², in meters. */
    coefficients: [number, number, number];
    minY: number;
    maxY: number;
    rmseM: number;
}
export interface TrackGeometry {
    leftBoundary: TrackBoundaryPoint[];
    rightBoundary: TrackBoundaryPoint[];
    left: RoadPolynomial;
    right: RoadPolynomial;
    center: RoadPolynomial;
    /** Position is evaluated at this observed distance, never extrapolated to the unseen car. */
    referenceY: number;
    trackWidthM: number;
    lateralOffsetM: number;
    headingDeg: number;
    curvaturePerM: number;
}
export const VISION_MAX_AGE_MS = 2000;

export interface PositionReferences {
    /** Reference-lap XYZ in unchanged world/source coordinates, used only as model input. */
    reference: { x: number; y: number; z: number };
}

export interface TrackPositionResult {
    coordinateFrame: 'car_local';
    /** Driver-to-reference offset in car-local X right, Y forward, Z up, in source units. */
    referenceDelta: [number, number, number];
    inferenceMs: number;
}

export interface TrackVisionFrame {
    capturedAt: number;
    /** Original capture timings; retained when calibration or display settings change. */
    timing?: import('./vision-timing').VisionTimingSnapshot;
    /** Immutable telemetry paired with the image before asynchronous inference. */
    telemetry?: import('../live-telemetry-store').LiveTelemetrySnapshot;
    position?: TrackPositionResult & { normalizedPosition: number; references: PositionReferences;
        referenceLap?: import('services/topLapReferenceService').TopLapReferenceEntry };
    /** Motion sampled at capture time, before inference; contains no simulator position. */
    motion?: import('./track-history').VisionMotion;
    width: number;
    height: number;
    /** Explicitly applied calibration for this capture resolution. No implicit default. */
    calibration?: CameraCalibration;
    /** Minimum confidence for filtering, scene reconstruction and coaching. */
    filterConfidence?: number;
    detections: Partial<Record<DetectionTask, VisionResult>>;
}

export interface TrackVisionDetection extends TrackVisionFrame {
    reconstruction: LocalTrackScene | null;
    /** Fitted 50-pair track ribbons and accepted traffic boxes in the capture, independent of depth and calibration. */
    reconstructedScene?: import('./reconstructed-scene').ReconstructedScene | null;
    /** Shared flat-road projection for the BEV display and Live Phrases, independent of metric depth. */
    birdsEyeScene?: import('./birds-eye-scene').BirdsEyeScene | null;
    geometry: TrackGeometry | null;
}
