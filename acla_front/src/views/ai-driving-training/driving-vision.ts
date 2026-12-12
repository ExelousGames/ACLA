import { TrackVisionModel } from 'views/live-session/track-vision/track-vision-model';
import type { TrackVisionFrame, VisionResult } from 'views/live-session/track-vision/track-vision-types';
import { VISION_INPUT_SIZE } from 'views/live-session/track-vision/vision-config';
import { readDepthValues } from 'views/live-session/track-vision/vision-gpu-depth';
import { readSegmentInstances } from 'views/live-session/track-vision/vision-gpu-segments';
import { letterboxRect } from 'views/live-session/track-vision/yolo-segmentation';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH, drivingVisionInputs, sameDrivingVisionLabels, validDrivingVisionLabels,
    type DrivingVisionFrame } from './driving-vision-frame';

export * from './driving-vision-frame';

const GRID_PIXELS = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
const RECORDED_CONFIDENCE = 0.5;

type VisionCapture = Pick<TrackVisionFrame, 'width' | 'height' | 'detections'>;

function axisCoverage(size: number, start: number, length: number, bins: number) {
    return Array.from({ length: bins }, (_, bin) => {
        const left = Math.max(0, (start + length * bin / bins) * size);
        const right = Math.min(size, (start + length * (bin + 1) / bins) * size);
        const offset = Math.floor(left);
        const weights = Array.from({ length: Math.ceil(right) - offset }, (_, i) => {
            const pixel = offset + i;
            return Math.min(right, pixel + 1) - Math.max(left, pixel);
        });
        return { offset, weights };
    });
}

/** Weight source pixels by their overlap with each cell in capture space. */
function visitCaptureGrid(capture: VisionCapture, result: VisionResult,
    visit: (cell: number, pixel: number, weight: number) => void) {
    const { width, height } = result;
    const [left, top, captureWidth, captureHeight] = result.imageRect ?? letterboxRect(capture.width, capture.height, VISION_INPUT_SIZE);
    if (![left, top, captureWidth, captureHeight].every(Number.isFinite) || captureWidth <= 0 || captureHeight <= 0) {
        throw new Error(`Invalid ${result.task} capture rectangle for driving.`);
    }
    const columns = axisCoverage(width, left, captureWidth, DRIVING_VISION_WIDTH);
    const rows = axisCoverage(height, top, captureHeight, DRIVING_VISION_HEIGHT);
    for (let y = 0; y < rows.length; y++) {
        const row = rows[y];
        for (let x = 0; x < columns.length; x++) {
            const column = columns[x], cell = y * DRIVING_VISION_WIDTH + x;
            for (let dy = 0; dy < row.weights.length; dy++) {
                const pixel = (row.offset + dy) * width + column.offset;
                for (let dx = 0; dx < column.weights.length; dx++) {
                    visit(cell, pixel + dx, row.weights[dy] * column.weights[dx]);
                }
            }
        }
    }
}

/** Encode every same-frame segmentation layer and relative depth in capture space. */
export function encodeDrivingVisionFrame(capture: VisionCapture): DrivingVisionFrame {
    const { segment, depth } = capture.detections;
    if (segment?.task !== 'segment' || depth?.task !== 'depth' || depth.scale !== 'relative') {
        throw new Error('Driving requires layered segmentation and relative depth from the same capture.');
    }
    if (!Number.isInteger(capture.width) || !Number.isInteger(capture.height) || capture.width <= 0 || capture.height <= 0) {
        throw new Error('Invalid capture size for driving vision.');
    }
    for (const { task, width, height } of [segment, depth]) {
        if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
            throw new Error(`Invalid ${task} grid for driving.`);
        }
    }
    const { classNames, instances, segmentationLayers } = segment, { values: depths } = depth;
    if (!validDrivingVisionLabels(classNames) || !classNames.length) {
        throw new Error('Driving requires valid labels from the segmentation model.');
    }
    if (!segmentationLayers || segmentationLayers.length < 2
        || new Set(segmentationLayers.map((layer) => layer.name)).size !== segmentationLayers.length
        || segmentationLayers.some((layer) => !layer.name.trim() || !layer.classNames.length)
        || !sameDrivingVisionLabels(classNames, segmentationLayers.flatMap((layer) => layer.classNames))) {
        throw new Error('Driving requires the complete Track Vision segmentation layer set in model label order.');
    }
    if (!depths) throw new Error('Driving is waiting for relative depth values.');
    if (depths.length !== depth.width * depth.height) throw new Error('The driving depth grid does not match its dimensions.');

    const depthChannel = classNames.length;
    const samples = new Float64Array(drivingVisionInputs(depthChannel));
    const segmentPixels = segment.width * segment.height;
    // A pixel can belong to classes from several layers. Additional words keep class IDs above 31 distinct.
    const wordsPerPixel = Math.ceil(classNames.length / 32);
    const masks = new Uint32Array(segmentPixels * wordsPerPixel);
    for (const { classId, mask } of instances) {
        if (!Number.isInteger(classId) || classId < 0 || classId >= classNames.length) continue;
        if (mask.length !== segmentPixels) throw new Error('The driving segmentation mask does not match its dimensions.');
        const word = Math.floor(classId / 32), bit = 1 << (classId % 32);
        for (let i = 0; i < mask.length; i++) if (mask[i]) masks[i * wordsPerPixel + word] |= bit;
    }
    const segmentCoverage = new Float64Array(GRID_PIXELS);
    visitCaptureGrid(capture, segment, (cell, pixel, weight) => {
        segmentCoverage[cell] += weight;
        for (let word = 0; word < wordsPerPixel; word++) {
            let covered = masks[pixel * wordsPerPixel + word];
            while (covered) {
                const bit = covered & -covered;
                const classId = word * 32 + (31 - Math.clz32(bit));
                samples[classId * GRID_PIXELS + cell] += weight;
                covered &= ~bit;
            }
        }
    });
    const depthCoverage = new Float64Array(GRID_PIXELS);
    visitCaptureGrid(capture, depth, (cell, pixel, weight) => {
        const value = depths[pixel];
        if (!Number.isFinite(value) || value <= 0 || value > 1) return;
        samples[depthChannel * GRID_PIXELS + cell] += weight * value;
        depthCoverage[cell] += weight;
    });
    if (!depthCoverage.some((weight) => weight > 0)) throw new Error('No usable relative depth values were found for driving.');
    const features = new Float32Array(samples.length);
    for (let channel = 0; channel <= depthChannel; channel++) {
        const coverage = channel === depthChannel ? depthCoverage : segmentCoverage;
        const offset = channel * GRID_PIXELS;
        for (let i = 0; i < GRID_PIXELS; i++) features[offset + i] = samples[offset + i] / (coverage[i] || 1);
    }
    return { classNames: [...classNames], features };
}

export async function readDrivingVisionFrame(capture: VisionCapture): Promise<DrivingVisionFrame> {
    const { segment, depth } = capture.detections;
    if (segment?.task === 'segment' && depth?.task === 'depth' && depth.scale === 'relative') {
        await Promise.all([readSegmentInstances(segment), readDepthValues(depth)]);
    }
    return encodeDrivingVisionFrame(capture);
}

class RecordedSegmentationModel {
    private constructor(private readonly model: TrackVisionModel) {}
    static async create() { return new RecordedSegmentationModel(await TrackVisionModel.loadBackend()); }
    detect(frame: HTMLCanvasElement) { return this.model.detect(frame, RECORDED_CONFIDENCE); }
    dispose() { return this.model.dispose(); }
}

class RecordedDepthModel {
    private constructor(private readonly model: TrackVisionModel) {}
    static async create() { return new RecordedDepthModel(await TrackVisionModel.loadBuiltin('depth')); }
    detect(frame: HTMLCanvasElement) { return this.model.detect(frame, RECORDED_CONFIDENCE); }
    dispose() { return this.model.dispose(); }
}

/** Owns replay's model sessions, independent of the live Track Vision component and its settings. */
export class RecordedDrivingVision {
    private pending?: Promise<DrivingVisionFrame>;
    private release?: Promise<void>;

    private constructor(private readonly segmentation: RecordedSegmentationModel, private readonly depth: RecordedDepthModel) {}

    static async create(): Promise<RecordedDrivingVision> {
        const [segmentation, depth] = await Promise.allSettled([RecordedSegmentationModel.create(), RecordedDepthModel.create()]);
        if (segmentation.status === 'rejected') {
            if (depth.status === 'fulfilled') await depth.value.dispose().catch(() => undefined);
            throw segmentation.reason;
        }
        if (depth.status === 'rejected') {
            await segmentation.value.dispose().catch(() => undefined);
            throw depth.reason;
        }
        return new RecordedDrivingVision(segmentation.value, depth.value);
    }

    async detect(frame: HTMLCanvasElement): Promise<DrivingVisionFrame> {
        if (this.release) throw new Error('The recorded driving vision models have been released.');
        if (this.pending) throw new Error('Recorded driving vision inference is already running.');
        const operation = (async () => {
            const [segment, depth] = await Promise.allSettled([this.segmentation.detect(frame), this.depth.detect(frame)]);
            try {
                if (segment.status === 'rejected') throw segment.reason;
                if (depth.status === 'rejected') throw depth.reason;
                return await readDrivingVisionFrame({ width: frame.width, height: frame.height,
                    detections: { segment: segment.value, depth: depth.value } });
            } finally {
                await Promise.allSettled([segment, depth].map((result) => result.status === 'fulfilled' && result.value.gpu?.dispose()));
            }
        })();
        this.pending = operation;
        try { return await operation; } finally { this.pending = undefined; }
    }

    dispose(): Promise<void> {
        return this.release ??= (async () => {
            await this.pending?.catch(() => undefined);
            await Promise.all([this.segmentation.dispose(), this.depth.dispose()]);
        })();
    }
}
