/** Wall-clock phases; runMs is the ORT call, not GPU kernel execution time. */
export interface VisionModelTiming {
    queueMs: number;
    inputMs: number;
    runMs: number;
    outputMs: number;
}

export interface DepthReadbackTiming {
    queueMs: number;
    /** Shared queue wait before depth download, including pending segmentation/depth work and callback scheduling. */
    gpuWaitMs: number;
    /** Tensor download, including mapping/copy and promise scheduling. */
    downloadMs: number;
    conversionMs: number;
    totalMs: number;
}

export interface SegmentReadbackTiming {
    /** Staging allocation and final mask/metadata copy submission. */
    submissionMs: number;
    /** Mapping includes pending GPU work, transfer and promise scheduling. */
    mapMs: number;
    /** CPU instance metadata assembly and byte-mask copying. */
    assemblyMs: number;
    totalMs: number;
}

/** Pixel coverage in the letterboxed model input. */
export interface MaskRegion { width: number; height: number; mask: Uint8Array }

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
    readbackTiming?: DepthReadbackTiming;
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
    readbackTiming?: SegmentReadbackTiming;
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
    inferenceTiming?: VisionModelTiming;
    classNames: string[];
    /** Non-padding area of the model output in normalized letterbox coordinates. */
    imageRect?: VisionImageRect;
};
