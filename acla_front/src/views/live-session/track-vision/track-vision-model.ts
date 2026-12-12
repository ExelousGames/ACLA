import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { loadBackendSegmentationModel } from './backend-vision-model';
import { DepthResult, DETECTION_TASKS, SegmentationLayer, SegmentResult, VisionResult } from './track-vision-types';
import { readVisionModel, visionAssetUrl } from './vision-assets';
import { runWithVisionGpuQueue } from './vision-gpu-queue';
import { MaskRegion } from './world-mask';
import { DEPTH_INPUT_SIZE } from './vision-config';
import { GpuImageGeometry, imageGeometry, VisionGpuInput } from './vision-gpu-input';
import { GpuDepth, gpuDepthShape } from './vision-gpu-depth';
import { GpuLayeredSegments, GpuSegments } from './vision-gpu-segments';
import type { VisionModelTiming } from './vision-timing';

export class GpuInferenceError extends Error {}

type GraphMetadata = { bytes: ArrayBuffer; classNames: string[]; inputSize: number };
type ModelMetadata = { task: 'segment' | 'depth'; name: string; graphs: GraphMetadata[]; segmentationLayers?: SegmentationLayer[] };
type VisionGraph = { inputSize: number; classCount: number; session: InferenceSession; input: VisionGpuInput };

async function releaseGraphs(sessions: InferenceSession[], inputs: Iterable<VisionGpuInput>) {
    Array.from(inputs).forEach((input) => input.dispose());
    const errors: unknown[] = [];
    for (const session of sessions) await session.release().catch((error) => { errors.push(error); });
    if (errors.length) throw errors[0];
}

export class TrackVisionModel {
    private pending: Promise<unknown> = Promise.resolve();
    private disposed = false;
    private busy = false;
    private depths = new Set<GpuDepth>();
    private segments = new Set<GpuLayeredSegments>();
    readonly executionProvider = 'webgpu';
    readonly task: ModelMetadata['task'];
    readonly name: string;
    readonly classNames: string[];
    readonly inputSize: number;
    readonly segmentationLayers?: readonly SegmentationLayer[];

    private constructor(metadata: ModelMetadata, private graphs: VisionGraph[], private device: GPUDevice) {
        this.task = metadata.task;
        this.name = metadata.name;
        this.classNames = metadata.graphs.flatMap((graph) => graph.classNames);
        this.inputSize = graphs[0].inputSize;
        this.segmentationLayers = metadata.segmentationLayers;
    }

    static async loadBuiltin(task: 'depth', inputSize = DEPTH_INPUT_SIZE): Promise<TrackVisionModel> {
        const definition = DETECTION_TASKS.find((definition): definition is Extract<typeof DETECTION_TASKS[number], { id: 'depth' }> => definition.id === task)!;
        const file = inputSize === DEPTH_INPUT_SIZE ? definition.file : definition.file.replace('.onnx', `-${inputSize}.onnx`);
        const bytes = await readVisionModel(visionAssetUrl(`vision-models/${file}`));
        return TrackVisionModel.load({ task, name: 'Depth-Anything-V2-Small', graphs: [{ bytes, classNames: [], inputSize }] });
    }

    static async loadBackend(): Promise<TrackVisionModel> {
        const layers = await loadBackendSegmentationModel();
        if (!layers) throw new Error('No ONNX track-segments model with linked segmentation layers has been uploaded.');
        return TrackVisionModel.load({ task: 'segment', name: layers[0].metadata.name,
            graphs: layers.map(({ bytes, inputSize, metadata }) => ({ bytes, inputSize, classNames: metadata.classNames })),
            segmentationLayers: layers.map(({ name, metadata }) => ({ name, classNames: metadata.classNames })) });
    }

    private static async load(metadata: ModelMetadata): Promise<TrackVisionModel> {
        if (!('gpu' in navigator) || !navigator.gpu) {
            throw new GpuInferenceError('GPU acceleration is unavailable in the desktop app.');
        }
        try { return await TrackVisionModel.loadOnGpu(metadata); }
        catch (error) {
            throw new GpuInferenceError(`GPU inference failed. ${error instanceof Error ? error.message : String(error)}`);
        }
    }

    private static async loadOnGpu(metadata: ModelMetadata) {
        return runWithVisionGpuQueue(async () => {
            const runtime = await import('onnxruntime-web/webgpu');
            runtime.env.wasm.wasmPaths = visionAssetUrl('vision-runtime/');
            runtime.env.wasm.numThreads = 1;
            runtime.env.wasm.proxy = false;
            runtime.env.webgpu.powerPreference = 'high-performance';
            const sessions: InferenceSession[] = [];
            const inputs = new Map<number, VisionGpuInput>();
            try {
                for (const { bytes } of metadata.graphs) {
                    const session = await runtime.InferenceSession.create(bytes, { executionProviders: ['webgpu'], preferredOutputLocation: 'gpu-buffer' });
                    sessions.push(session);
                    if (session.inputNames.length !== 1 || session.outputNames.length !== (metadata.task === 'segment' ? 2 : 1)) {
                        throw new Error(`Unexpected ${metadata.task} model inputs or outputs.`);
                    }
                }
                const device = await runtime.env.webgpu.device;
                const graphs = metadata.graphs.map(({ inputSize, classNames }, i) => {
                    let input = inputs.get(inputSize);
                    if (!input) {
                        input = new VisionGpuInput(device, runtime, inputSize);
                        inputs.set(inputSize, input);
                    }
                    return { session: sessions[i], input, inputSize, classCount: classNames.length };
                });
                const model = new TrackVisionModel(metadata, graphs, device);
                // WebGPU buffers are zero-initialized. Warm up every graph and mask pass without an upload.
                for (const graph of graphs) {
                    const result = await model.runGraph(graph, graph.input.tensor);
                    if (result instanceof GpuSegments) await result.dispose();
                }
                return model;
            } catch (error) {
                // Initialization already owns the queue; clean up without re-entering it.
                await releaseGraphs(sessions, inputs.values()).catch(() => undefined);
                throw error;
            }
        });
    }

    private async runGraph(graph: VisionGraph, tensor: Tensor, threshold = 0.5, geometry?: GpuImageGeometry, timing?: VisionModelTiming) {
        let outputs: InferenceSession.ReturnType | undefined;
        let outputStarted: number | undefined;
        try {
            const runStarted = performance.now();
            const { session } = graph;
            outputs = await session.run({ [session.inputNames[0]]: tensor });
            outputStarted = performance.now();
            if (timing) timing.runMs += outputStarted - runStarted;
            if (this.task === 'depth') {
                const output = outputs[session.outputNames[0]];
                const result: DepthResult = { task: 'depth', scale: 'relative', ...gpuDepthShape(output) };
                if (geometry) {
                    const depth: GpuDepth = new GpuDepth(this.device, output, geometry, () => this.depths.delete(depth));
                    this.depths.add(depth);
                    result.gpu = depth;
                    // The captured frame now owns this tensor, including any deferred readback.
                    outputs = undefined;
                }
                return result;
            }
            const [predictions, prototypes] = session.outputNames.map((name) => outputs![name]);
            // Mask commands are submitted by the constructor; ORT can recycle its outputs afterward.
            return new GpuSegments(this.device, predictions, prototypes, graph.inputSize, threshold, graph.classCount);
        } finally {
            if (outputs) Object.values(outputs).forEach((output) => output.dispose());
            if (timing && outputStarted !== undefined) timing.outputMs += performance.now() - outputStarted;
        }
    }

    /** Omitting the region keeps the full frame; depth always discards letterbox padding. */
    async detect(frame: HTMLCanvasElement, threshold: number, region?: MaskRegion): Promise<VisionResult> {
        if (this.disposed) throw new Error('The vision model has been released.');
        if (this.busy) throw new Error('Vision inference is already running.');
        if (!frame.width || !frame.height) throw new Error('No captured frame is available.');
        this.busy = true;
        const operation = (async () => {
            const started = performance.now();
            const depth = this.task === 'depth';
            const geometries = new Map(this.graphs.map(({ inputSize }) => [inputSize, imageGeometry(frame, inputSize, depth, region)]));
            const queuedAt = performance.now();
            const timing: VisionModelTiming = { inputMs: queuedAt - started, queueMs: 0, runMs: 0, outputMs: 0 };
            const result = await runWithVisionGpuQueue(async () => {
                timing.queueMs = performance.now() - queuedAt;
                const layers: ConstructorParameters<typeof GpuLayeredSegments>[0] = [];
                const tensors = new Map<number, Tensor>();
                let classOffset = 0;
                try {
                    for (const graph of this.graphs) {
                        const geometry = geometries.get(graph.inputSize)!;
                        let tensor = tensors.get(graph.inputSize);
                        if (!tensor) {
                            const inputStarted = performance.now();
                            tensor = graph.input.prepare(frame, geometry, depth);
                            timing.inputMs += performance.now() - inputStarted;
                            tensors.set(graph.inputSize, tensor);
                        }
                        const output = await this.runGraph(graph, tensor, threshold, geometry, timing);
                        if (!(output instanceof GpuSegments)) return output;
                        layers.push({ gpu: output, rect: geometry.rect, classOffset });
                        classOffset += graph.classCount;
                    }
                } catch (error) {
                    await Promise.allSettled(layers.map(({ gpu }) => gpu.dispose()));
                    throw error;
                }
                const gpu: GpuLayeredSegments = new GpuLayeredSegments(layers, () => this.segments.delete(gpu));
                this.segments.add(gpu);
                const segment: SegmentResult = { task: 'segment', width: gpu.width, height: gpu.height, instances: [], gpu,
                    segmentationLayers: this.segmentationLayers };
                return segment;
            });
            return { ...result, inferenceMs: performance.now() - started, inferenceTiming: timing, classNames: this.classNames,
                imageRect: geometries.get(this.inputSize)!.rect };
        })();
        this.pending = operation;
        try { return await operation; } finally { this.busy = false; }
    }

    async dispose() {
        if (this.disposed) return;
        this.disposed = true;
        await this.pending.catch(() => undefined);
        await Promise.allSettled([...Array.from(this.depths), ...Array.from(this.segments)].map((frame) => frame.dispose()));
        await runWithVisionGpuQueue(() => releaseGraphs(this.graphs.map((graph) => graph.session), new Set(this.graphs.map((graph) => graph.input))));
    }
}
