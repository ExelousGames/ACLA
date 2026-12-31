import { loadBackendSegmentationModel } from './model-catalogue';
import { readVisionModel, visionAssetUrl } from './vision-assets';
import { DEPTH_INPUT_SIZE, DEPTH_MODEL_FILE } from './vision-config';
import type { SegmentationLayer } from './vision-types';

/** Resolve asset URLs in the desktop renderer before sending the graphs to a worker. */
export type VisionWeights<Bytes = ArrayBuffer> = {
    task: 'segment' | 'depth';
    name: string;
    graphs: { bytes: Bytes; classNames: string[]; inputSize: number }[];
    segmentationLayers?: SegmentationLayer[];
    wasmPaths: string;
};

export async function readDepthWeights(task: 'depth', inputSize = DEPTH_INPUT_SIZE): Promise<VisionWeights> {
    const file = inputSize === DEPTH_INPUT_SIZE ? DEPTH_MODEL_FILE : DEPTH_MODEL_FILE.replace('.onnx', `-${inputSize}.onnx`);
    const bytes = await readVisionModel(visionAssetUrl(`vision-models/${file}`));
    return { task, name: 'Depth-Anything-V2-Small', graphs: [{ bytes, classNames: [], inputSize }],
        wasmPaths: visionAssetUrl('vision-runtime/') };
}

export async function readSegmentationWeights(): Promise<VisionWeights> {
    const layers = await loadBackendSegmentationModel();
    if (!layers) throw new Error('No ONNX track-segments model with linked segmentation layers has been uploaded.');
    return { task: 'segment', name: layers[0].metadata.name, wasmPaths: visionAssetUrl('vision-runtime/'),
        graphs: layers.map(({ bytes, inputSize, metadata }) => ({ bytes, inputSize, classNames: metadata.classNames })),
        segmentationLayers: layers.map(({ name, metadata }) => ({ name, classNames: metadata.classNames })) };
}
