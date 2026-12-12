export interface PreparedDrivingSamplesBridge {
    selectWorkingFolder(file: File, relativePath?: string): Promise<string>;
    begin(workFolder: string): Promise<string>;
    append(token: string, samples: unknown[]): Promise<void>;
    commit(token: string, metadata: unknown): Promise<void>;
    cancel(token: string): Promise<void>;
    open(workFolder: string): Promise<{
        token: string;
        metadata: unknown;
        batchCount: number;
    } | null>;
    read(token: string, index: number): Promise<unknown[]>;
    close(token: string): Promise<void>;
}

declare global {
    interface Window { preparedDrivingSamples?: PreparedDrivingSamplesBridge }
}
