import type { InferenceSession, Tensor } from 'onnxruntime-web';
import type { DepthResult, MaskRegion, SegmentationLayer, SegmentResult, VisionModelTiming, VisionResult } from './vision-types';
import type { VisionWeights } from './vision-weights';
import { runWithVisionGpuQueue } from './vision-gpu-queue';
import { GpuImageGeometry, imageGeometry, type VisionCanvas, VisionGpuInput } from './vision-gpu-input';
import { GpuDepth, gpuDepthShape } from './vision-gpu-depth';
import { GpuLayeredSegments, GpuSegments } from './vision-gpu-segments';

export class GpuInferenceError extends Error {}

type VisionGraph = { inputSize: number; classCount: number; session: InferenceSession; input: VisionGpuInput };
type ModelSource = VisionWeights<ArrayBuffer | Blob>;

async function releaseGraphs(sessions: InferenceSession[], inputs: Iterable<VisionGpuInput>) {
    Array.from(inputs).forEach((input) => input.dispose());
    const errors: unknown[] = [];
    for (const session of sessions) await session.release().catch((error) => { errors.push(error); });
    if (errors.length) throw errors[0];
}

export class VisionModel {
    private pending: Promise<unknown> = Promise.resolve();
    private disposed = false;
    private busy = false;
    private depths = new Set<GpuDepth>();
    private segments = new Set<GpuLayeredSegments>();
    readonly executionProvider = 'webgpu';
    readonly task: VisionWeights['task'];
    readonly name: string;
    readonly classNames: string[];
    readonly inputSize: number;
    readonly segmentationLayers?: readonly SegmentationLayer[];

    private constructor(metadata: ModelSource, private graphs: VisionGraph[], private device: GPUDevice) {
        this.task = metadata.task;
        this.name = metadata.name;
        this.classNames = metadata.graphs.flatMap((graph) => graph.classNames);
        this.inputSize = graphs[0].inputSize;
        this.segmentationLayers = metadata.segmentationLayers;
    }

    static async load(metadata: ModelSource): Promise<VisionModel> {
        if (!('gpu' in navigator) || !navigator.gpu) {
            throw new GpuInferenceError('GPU acceleration is unavailable in the desktop app.');
        }
        try { return await VisionModel.loadOnGpu(metadata); }
        catch (error) {
            throw new GpuInferenceError(`GPU inference failed. ${error instanceof Error ? error.message : String(error)}`);
        }
    }

    private static async loadOnGpu(metadata: ModelSource) {
        return runWithVisionGpuQueue(async () => {
            const runtime = await import('onnxruntime-web/webgpu');
            runtime.env.wasm.wasmPaths = metadata.wasmPaths;
            runtime.env.wasm.numThreads = 1;
            runtime.env.wasm.proxy = false;
            runtime.env.webgpu.powerPreference = 'high-performance';
            const sessions: InferenceSession[] = [];
            const inputs = new Map<number, VisionGpuInput>();
            try {
                for (const graph of metadata.graphs) {
                    // Materialize one shared Blob at a time in the worker that owns this session.
                    const bytes = graph.bytes instanceof Blob ? await graph.bytes.arrayBuffer() : graph.bytes;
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
                const model = new VisionModel(metadata, graphs, device);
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
    async detect(frame: VisionCanvas, threshold: number, region?: MaskRegion): Promise<VisionResult> {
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
