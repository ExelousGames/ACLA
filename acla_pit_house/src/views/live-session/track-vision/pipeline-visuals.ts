import { AmodalMask, predictAmodalMasks } from './amodal-masks';
import { VISION_CONFIDENCE } from './semantic-scene';
import type { TrackVisionFrame } from './track-vision-types';

export const PIPELINE_STEPS = [
    { id: 'capture', label: 'Capture', title: 'Captured window' },
    { id: 'calibration', label: 'Camera position', title: 'Set the camera position' },
    { id: 'segmentation', label: 'Segmentation', title: 'Every label in the camera view' },
    { id: 'filtering', label: 'Filtering', title: 'Masks after filtering' },
    { id: 'depth-map', label: 'Depth map', title: 'Depth across the entire frame' },
    { id: 'scene', label: 'Reconstructed scene', title: 'Reconstructed scene' },
    { id: 'birds-eye', label: "Bird's-eye view", title: 'Top-down track boundaries and cars' },
] as const;
export type PipelineStep = typeof PIPELINE_STEPS[number]['id'];

export function filteredMasks(frame: TrackVisionFrame | null) {
    return frame ? predictAmodalMasks(frame, frame.filterConfidence ?? VISION_CONFIDENCE).filter((mask) => mask.bounds) : [];
}

export function filteredFrame(frame: TrackVisionFrame, masks: AmodalMask[]): TrackVisionFrame {
    const segment = frame.detections.segment;
    return segment?.task === 'segment' ? { ...frame, detections: { ...frame.detections,
        segment: { ...segment, instances: masks.map((mask) => ({ ...mask,
            box: mask.bounds ? [mask.bounds[0] / segment.width, mask.bounds[1] / segment.height,
                mask.bounds[2] / segment.width, mask.bounds[3] / segment.height] : mask.box,
        })) },
    } } : frame;
}

/** Count distinct labels with at least one observed, valid depth sample. */
export function countLabelsWithDepth(masks: AmodalMask[]): number {
    const labels = new Set<number>();
    for (const mask of masks) {
        if (!labels.has(mask.classId) && mask.depths.some((depth, i) => mask.mask[i] && mask.visibleMask[i]
            && !mask.hiddenMask[i] && Number.isFinite(depth) && depth > 0 && depth <= 200)) {
            labels.add(mask.classId);
        }
    }
    return labels.size;
}
