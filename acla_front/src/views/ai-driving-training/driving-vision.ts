import { TrackVisionModel } from 'views/live-session/track-vision/track-vision-model';
import type { TrackVisionFrame, VisionResult } from 'views/live-session/track-vision/track-vision-types';
import { VISION_INPUT_SIZE } from 'views/live-session/track-vision/vision-config';
import { readDepthValues } from 'views/live-session/track-vision/vision-gpu-depth';
import { readSegmentInstances } from 'views/live-session/track-vision/vision-gpu-segments';
import { isCarInteriorLabel, isTrackLabel } from 'views/live-session/track-vision/vision-labels';
import { letterbox } from 'views/live-session/track-vision/yolo-segmentation';
import { DRIVING_VISION_CHANNELS, DRIVING_VISION_HEIGHT, DRIVING_VISION_INPUTS, DRIVING_VISION_WIDTH,
    type DrivingVisionFrame } from './driving-vision-frame';

export * from './driving-vision-frame';

const GRID_PIXELS = DRIVING_VISION_WIDTH * DRIVING_VISION_HEIGHT;
const DEPTH_CHANNEL = DRIVING_VISION_CHANNELS - 1;
const RECORDED_CONFIDENCE = 0.5;

function maskChannel(value: string | undefined): number {
    const label = value?.trim().toLowerCase().replace(/\s+/g, ' ');
    if (isTrackLabel(label)) return 0;
    if (label === 'curb' || label === 'kerb') return 1;
    if (label && ['grass', 'sand', 'gravel', 'runoff', 'run-off', 'outfield asphalt road'].includes(label)) return 2;
    if (label && ['car', 'cars', 'vehicle', 'vehicles', 'race car', 'racecar', 'opponent', 'opponent car', 'car pack'].includes(label)) return 3;
    if (label && ['fence', 'wall', 'barrier', 'guardrail', 'guard rail', 'tire barrier', 'tyre barrier'].includes(label)) return 4;
    if (isCarInteriorLabel(label)) return 5;
    return 6;
}

type VisionCapture = Pick<TrackVisionFrame, 'width' | 'height' | 'detections'>;

function captureBins(capture: VisionCapture, result: VisionResult) {
    const { width, height } = result;
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
        throw new Error(`Invalid ${result.task} grid for driving.`);
    }
    const letterboxRect = () => {
        const { padX, padY, resizedWidth, resizedHeight } = letterbox(capture.width, capture.height, VISION_INPUT_SIZE);
        return [padX, padY, resizedWidth, resizedHeight].map((value) => value / VISION_INPUT_SIZE);
    };
    const [left, top, captureWidth, captureHeight] = result.imageRect ?? letterboxRect();
    const axisBins = (size: number, start: number, length: number, bins: number) => Int32Array.from({ length: size }, (_, i) => {
        const position = ((i + 0.5) / size - start) / length;
        return position >= 0 && position < 1 ? Math.floor(position * bins) : -1;
    });
    const columns = axisBins(width, left, captureWidth, DRIVING_VISION_WIDTH);
    const rows = axisBins(height, top, captureHeight, DRIVING_VISION_HEIGHT);
    const bins = new Int32Array(width * height).fill(-1);
    for (let y = 0; y < height; y++) {
        if (rows[y] < 0) continue;
        for (let x = 0; x < width; x++) {
            if (columns[x] >= 0) bins[y * width + x] = rows[y] * DRIVING_VISION_WIDTH + columns[x];
        }
    }
    return bins;
}

/** Encode both same-frame predictions in capture space, independent of their model resolutions. */
export function encodeDrivingVisionFrame(capture: VisionCapture): DrivingVisionFrame {
    const { segment, depth } = capture.detections;
    if (segment?.task !== 'segment' || depth?.task !== 'depth' || depth.scale !== 'relative') {
        throw new Error('Driving requires segmentation and relative depth from the same capture.');
    }
    if (!Number.isInteger(capture.width) || !Number.isInteger(capture.height) || capture.width <= 0 || capture.height <= 0) {
        throw new Error('Invalid capture size for driving vision.');
    }
    const { instances } = segment, { values: depths } = depth;
    if (!depths) throw new Error('Driving is waiting for relative depth values.');
    const segmentBins = captureBins(capture, segment);
    const depthBins = captureBins(capture, depth);
    if (depths.length !== depthBins.length) throw new Error('The driving depth grid does not match its dimensions.');

    const features = new Float32Array(DRIVING_VISION_INPUTS);
    const channelsByLabel = segment.classNames.map(maskChannel);
    const masks = new Uint8Array(segmentBins.length);
    for (const { classId, mask } of instances) {
        if (mask.length !== masks.length) throw new Error('The driving segmentation mask does not match its dimensions.');
        const bit = 1 << (channelsByLabel[classId] ?? DEPTH_CHANNEL - 1);
        for (let i = 0; i < mask.length; i++) if (mask[i]) masks[i] |= bit;
    }
    const segmentCounts = new Uint32Array(GRID_PIXELS);
    for (let i = 0; i < segmentBins.length; i++) {
        const bin = segmentBins[i];
        if (bin < 0) continue;
        segmentCounts[bin]++;
        for (let channel = 0; masks[i] && channel < DEPTH_CHANNEL; channel++) {
            if (masks[i] & (1 << channel)) features[channel * GRID_PIXELS + bin]++;
        }
    }
    const depthCounts = new Uint32Array(GRID_PIXELS);
    for (let i = 0; i < depthBins.length; i++) {
        const bin = depthBins[i], value = depths[i];
        if (bin < 0 || !Number.isFinite(value) || value <= 0 || value > 1) continue;
        features[DEPTH_CHANNEL * GRID_PIXELS + bin] += value;
        depthCounts[bin]++;
    }
    if (!depthCounts.some((count) => count > 0)) throw new Error('No usable relative depth values were found for driving.');
    for (let channel = 0; channel < DRIVING_VISION_CHANNELS; channel++) {
        const counts = channel === DEPTH_CHANNEL ? depthCounts : segmentCounts;
        for (let i = 0; i < GRID_PIXELS; i++) features[channel * GRID_PIXELS + i] /= counts[i] || 1;
    }
    return { features };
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
