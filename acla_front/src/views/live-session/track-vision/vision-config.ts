import { DEPTH_INPUT_SIZE, VISION_INPUT_SIZE } from 'common/vision/vision-config';
export { DEPTH_INPUT_SIZE, VISION_INPUT_SIZE };

export const POSITION_MODEL_NAMES = { v1: 'track-position', v2: 'position_model_v2' } as const;
export type PositionModelVersion = keyof typeof POSITION_MODEL_NAMES;

export const MODEL_INPUT_RESOLUTIONS = {
    segment: [
        { label: 'Low', size: 384 },
        { label: 'Medium', size: 640 },
        { label: 'High', size: VISION_INPUT_SIZE },
    ],
    depth: [
        { label: 'Low', size: 252 },
        { label: 'Medium', size: 392 },
        { label: 'High', size: DEPTH_INPUT_SIZE },
    ],
};
