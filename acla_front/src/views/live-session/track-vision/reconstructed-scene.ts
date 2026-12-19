import { VISION_INPUT_SIZE } from './vision-config';
import { createSegmentationLayers } from './segmentation-layers';
import { VISION_CONFIDENCE } from './semantic-scene';
import type { TrackVisionFrame } from './track-vision-types';
import { letterboxRect } from 'common/vision/yolo-segmentation';
import { fitTrackRibbon } from './track-ribbon';
import type { ImagePoint, TrackRibbon, TrackRibbonPair } from './track-ribbon';

export type { ImagePoint } from './track-ribbon';
export interface ImageCar {
    classId: number;
    confidence: number;
    pack: boolean;
    /** Left, top, right and bottom in captured image pixels. */
    box: [number, number, number, number];
}
export interface ReconstructedScene {
    width: number;
    height: number;
    ribbons: TrackRibbon[];
    leftBoundary: ImagePoint[][];
    rightBoundary: ImagePoint[][];
    centerline: ImagePoint[][];
    cars: ImageCar[];
}

/** Fit visible track edges to ribbons in image space, independent of coaching geometry. */
export function reconstructScene(frame: TrackVisionFrame | null): ReconstructedScene | null {
    const segment = frame?.detections.segment;
    if (!frame || frame.width <= 0 || frame.height <= 0 || segment?.task !== 'segment') return null;
    const layers = createSegmentationLayers(segment, frame.filterConfidence ?? VISION_CONFIDENCE);
    if (!layers) return null;
    const { width, height } = segment;
    const { trackMask, carInteriorMask } = layers;
    const [imageLeft, imageTop, imageWidth, imageHeight] = segment.imageRect ?? letterboxRect(frame.width, frame.height, VISION_INPUT_SIZE);
    const firstColumn = Math.max(0, Math.ceil(imageLeft * width - 0.5));
    const endColumn = Math.min(width, Math.ceil((imageLeft + imageWidth) * width - 0.5));
    const firstRow = Math.max(0, Math.ceil(imageTop * height - 0.5));
    const endRow = Math.min(height, Math.ceil((imageTop + imageHeight) * height - 0.5));
    const imagePoint = (x: number, y: number): ImagePoint => ({
        x: ((x + 0.5) / width - imageLeft) / imageWidth * frame.width,
        y: ((y + 0.5) / height - imageTop) / imageHeight * frame.height,
    });
    const margin = Math.max(2, Math.ceil(Math.max(width, height) * 0.01));
    const nearInterior = (x: number, y: number) => {
        for (let row = Math.max(0, y - margin); row <= Math.min(height - 1, y + margin); row++) {
            for (let column = Math.max(0, x - margin); column <= Math.min(width - 1, x + margin); column++) {
                if (carInteriorMask[row * width + column]) return true;
            }
        }
        return false;
    };
    // Display every accepted traffic instance, including those outside the coaching analysis region.
    const cars: ImageCar[] = layers.instances.flatMap((item) => {
        if ((item.kind !== 'car' && item.kind !== 'car pack') || !item.box.every(Number.isFinite)) return [];
        const [x1, y1, x2, y2] = item.box;
        const left = Math.max(0, (x1 - imageLeft) / imageWidth * frame.width);
        const top = Math.max(0, (y1 - imageTop) / imageHeight * frame.height);
        const right = Math.min(frame.width, (x2 - imageLeft) / imageWidth * frame.width);
        const bottom = Math.min(frame.height, (y2 - imageTop) / imageHeight * frame.height);
        return right > left && bottom > top ? [{ classId: item.classId, confidence: item.confidence,
            pack: item.kind === 'car pack', box: [left, top, right, bottom] as ImageCar['box'] }] : [];
    });
    const result: ReconstructedScene = { width: frame.width, height: frame.height,
        ribbons: [], leftBoundary: [], rightBoundary: [], centerline: [], cars };
    const sections: TrackRibbonPair[][] = [];
    let previousRow = -1;
    for (let row = firstRow; row < endRow; row++) {
        let left = -1, right = -1;
        for (let column = firstColumn; column < endColumn; column++) {
            if (!trackMask[row * width + column]) continue;
            if (left < 0) left = column;
            right = column;
        }
        if (left < 0 || right <= left) continue;
        // Trace the original mask, so removing bodywork never creates a new track edge.
        const edges = [left, right].map((column, side) => {
            const outside = imagePoint(column + (side ? 1 : -1), row);
            return outside.x < 0 || outside.x >= frame.width || nearInterior(column, row)
                ? null : imagePoint(column, row);
        });
        const [leftPoint, rightPoint] = edges;
        if (!leftPoint || !rightPoint) continue;
        // Each section needs both edges; never fit through a cockpit or missing row.
        if (!sections.length || previousRow !== row - 1) sections.push([]);
        sections[sections.length - 1].push({ left: leftPoint, right: rightPoint });
        previousRow = row;
    }
    result.ribbons = sections.flatMap((observations) => {
        const ribbon = fitTrackRibbon(observations);
        return ribbon ? [ribbon] : [];
    });
    result.leftBoundary = result.ribbons.map(({ pairs }) => pairs.map(({ left }) => left));
    result.rightBoundary = result.ribbons.map(({ pairs }) => pairs.map(({ right }) => right));
    result.centerline = result.ribbons.map(({ pairs }) => pairs.map(({ left, right }) => ({
        x: (left.x + right.x) / 2, y: left.y,
    })));
    return result;
}
