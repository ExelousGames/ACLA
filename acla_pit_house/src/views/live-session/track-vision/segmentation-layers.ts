import type { SegmentResult } from './track-vision-types';
import { isCarInteriorLabel, isTrackLabel, normalizeVisionLabel } from 'common/vision/vision-labels';

const CAR_LABELS = ['car', 'cars', 'vehicle', 'vehicles', 'race car', 'racecar', 'opponent', 'opponent car'];
const ROADSIDE_LABELS = ['curb', 'grass', 'sand', 'outfield asphalt road'];
type MaskKind = 'track' | 'car' | 'car pack' | 'excluded' | 'asphalt road' | 'alternative road' | 'marking';
function maskKind(label: string, layered: boolean): MaskKind {
    if (label === 'directly drivable' || (!layered && isTrackLabel(label))) return 'track';
    if (label === 'asphalt road' || label === 'alternative road' || label === 'car pack') return label;
    if (label === 'white line' || label === 'dash line') return 'marking';
    return CAR_LABELS.includes(label) ? 'car' : 'excluded';
}

/** Analysis layers keep traffic coverage separate from the track mask. */
export function createSegmentationLayers(segment: SegmentResult & { classNames: string[] }, minimumConfidence = 0) {
    if (!Number.isInteger(segment.width) || !Number.isInteger(segment.height) || segment.width <= 0 || segment.height <= 0) return null;
    const size = segment.width * segment.height;
    const labels = segment.classNames.map(normalizeVisionLabel);
    const kinds = labels.map((label) => maskKind(label, Boolean(segment.segmentationLayers)));
    // Interior masks already accepted by detection remain exclusions at stricter analysis thresholds.
    const instances = segment.instances.filter((item) => item.confidence >= 0 && item.confidence <= 1
        && (item.confidence >= minimumConfidence || isCarInteriorLabel(labels[item.classId])))
        .map((item) => ({ ...item, kind: kinds[item.classId] ?? 'excluded' }))
        .sort((a, b) => Number(b.kind === 'track') - Number(a.kind === 'track'));
    const trackMask = new Uint8Array(size), trafficMask = new Uint8Array(size), excludedMask = new Uint8Array(size);
    const roadsideMask = new Uint8Array(size), obstacleMask = new Uint8Array(size);
    const carInteriorMask = new Uint8Array(size);
    const asphaltRoadMask = new Uint8Array(size), alternativeRoadMask = new Uint8Array(size);
    const masks = { track: trackMask, car: trafficMask, 'car pack': trafficMask, excluded: excludedMask,
        'asphalt road': asphaltRoadMask, 'alternative road': alternativeRoadMask, marking: undefined };
    for (const instance of instances) {
        if (instance.mask.length !== size) continue;
        const mask = masks[instance.kind];
        if (mask) instance.mask.forEach((active, i) => { if (active) mask[i] = 1; });
        if (instance.kind === 'excluded') {
            const surface = ROADSIDE_LABELS.includes(labels[instance.classId]) ? roadsideMask : obstacleMask;
            instance.mask.forEach((active, i) => { if (active) surface[i] = 1; });
            if (labels[instance.classId] === 'car interior') {
                instance.mask.forEach((active, i) => { if (active) carInteriorMask[i] = 1; });
            }
        }
    }
    return { instances, trackMask, asphaltRoadMask, alternativeRoadMask,
        trafficMask, excludedMask, roadsideMask, obstacleMask, carInteriorMask,
        hasCarLabels: kinds.some((kind) => kind === 'car' || kind === 'car pack') };
}
