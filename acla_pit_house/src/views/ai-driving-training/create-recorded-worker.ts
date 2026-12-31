export function createRecordedWorker(): Worker {
    return new Worker(new URL('./recorded-extraction.worker.ts', import.meta.url));
}
