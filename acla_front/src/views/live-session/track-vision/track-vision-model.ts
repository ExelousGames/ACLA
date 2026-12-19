import { VisionModel } from 'common/vision/vision-model';
import { readDepthWeights, readSegmentationWeights } from 'common/vision/vision-weights';

export { GpuInferenceError } from 'common/vision/vision-model';

export const TrackVisionModel = {
    async loadBuiltin(task: 'depth', inputSize?: number) {
        return VisionModel.load(await readDepthWeights(task, inputSize));
    },
    async loadBackend() {
        return VisionModel.load(await readSegmentationWeights());
    },
};
