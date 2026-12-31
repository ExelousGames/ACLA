// All detectors in one renderer or worker share ONNX's WebGPU runtime and must take turns.
let pending: Promise<unknown> = Promise.resolve();

/** Queue a complete GPU operation, including cleanup. Callbacks must not enqueue more work. */
export function runWithVisionGpuQueue<T>(operation: () => Promise<T>): Promise<T> {
    const result = pending.then(operation);
    // Preserve the caller's error without blocking the next detector.
    pending = result.catch(() => undefined);
    return result;
}
