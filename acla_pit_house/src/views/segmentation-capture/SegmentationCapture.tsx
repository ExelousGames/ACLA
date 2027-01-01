import React, { useEffect, useRef, useState } from 'react';
import { CropIcon, EyeClosedIcon, EyeOpenIcon, PlayIcon, StopIcon } from '@radix-ui/react-icons';
import { useDesktopGame } from 'contexts/DesktopGameContext';
import './SegmentationCapture.css';

type SavedFrame = {
    stem: string;
    width: number;
    height: number;
    preview: string;
    shapes: { label: string; rings: [number, number][][] }[];
};

declare global {
    interface Window {
        segmentationCapture?: {
            chooseFolder(): Promise<string | null>;
            install(): Promise<string | null>;
            frame(): Promise<SavedFrame | null>;
            stop(): Promise<void>;
        };
    }
}

const labelColors: Record<string, string> = {
    'asphalt road': '#9fb9e8', 'alternative road': '#ffb546', 'directly drivable': '#00ed91',
    'white line': '#ffffff', 'dash line': '#fcff79', curb: '#ff5364', grass: '#a8e950',
    forest: '#53cd85', sand: '#fcc581', sky: '#59bcff', fence: '#c49dff', buildings: '#d79977',
    'overhead truss structure': '#b9b7fb', car: '#ff814d', 'car pack': '#ffb78a',
    'car interior': '#47dedb', 'back mirror': '#ffe56c', 'wrong way sign': '#ff4455',
    destoryable: '#ff99c7', other: '#d0d6dc',
};

function Preview({ frame }: { frame: SavedFrame }) {
    const [outlines, setOutlines] = useState(true);
    const [selected, setSelected] = useState('');
    const labels = Array.from(new Set(frame.shapes.map(shape => shape.label)));
    const filter = labels.includes(selected) ? selected : '';

    return <figure>
        <figcaption className="seg-row">
            <strong>Last saved frame</strong>
            <span title={frame.stem}>{frame.stem}</span>
            <small>{frame.width} × {frame.height}</small>
            <button type="button" onClick={() => setOutlines(!outlines)}>
                {outlines ? <EyeClosedIcon /> : <EyeOpenIcon />}
                {outlines ? 'Hide outlines' : 'Show outlines'}
            </button>
        </figcaption>
        <svg role="img" aria-label="Last saved Assetto Corsa frame" viewBox={`0 0 ${frame.width} ${frame.height}`}>
            <image href={`data:image/jpeg;base64,${frame.preview}`} width={frame.width} height={frame.height} preserveAspectRatio="none" />
            {outlines && frame.shapes.map(({ label, rings }, index) => (!filter || filter === label) &&
                <path key={index} d={rings.map(ring => `M${ring.join(' ')}Z`).join(' ')} color={labelColors[label]}
                    fill="currentColor" fillRule="evenodd" fillOpacity=".1" stroke="currentColor" strokeWidth="1.5" vectorEffect="non-scaling-stroke">
                    <title>{label}</title>
                </path>)}
        </svg>
        {outlines && <div className="seg-legend" role="group" aria-label="Isolate a label">
            {labels.map(label => <button key={label} type="button" aria-pressed={label === filter}
                title={label === filter ? 'Show all labels' : `Show only ${label}`}
                onClick={() => setSelected(label === filter ? '' : label)}>
                <i style={{ backgroundColor: labelColors[label] }} />{label}
            </button>)}
        </div>}
    </figure>;
}

const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);

export default function SegmentationCapture() {
    const { detectedGame, detectionStatus, error: detectionError } = useDesktopGame();
    const api = window.segmentationCapture;
    const detected = detectedGame === 'ac';
    const [folder, setFolder] = useState('');
    const [installed, setInstalled] = useState(false);
    const [choosing, setChoosing] = useState(false);
    const [running, setRunning] = useState(false);
    const [waiting, setWaiting] = useState(false);
    const [count, setCount] = useState(0);
    const [last, setLast] = useState<SavedFrame | null>(null);
    const [error, setError] = useState('');
    const pending = useRef(Promise.resolve());

    async function choose(action: 'chooseFolder' | 'install') {
        if (!api) return;
        setChoosing(true);
        setError('');
        try {
            const path = await api[action]();
            if (!path) return;
            if (action === 'install') setInstalled(true);
            else if (path !== folder) {
                setFolder(path);
                setCount(0);
                setLast(null);
            }
        } catch (reason) {
            setError(message(reason));
        } finally {
            setChoosing(false);
        }
    }

    useEffect(() => {
        if (!running || !api) return;
        if (!detected) {
            setRunning(false);
            return;
        }
        let active = true;
        let timer: number;
        const schedule = () => {
            // A quick stop and restart must also wait for the old request to finish.
            pending.current = pending.current.then(async () => {
                if (!active) return;
                const started = performance.now();
                try {
                    const frame = await api.frame();
                    if (!active) return;
                    setWaiting(!frame);
                    if (frame) {
                        setCount(n => n + 1);
                        setLast(frame);
                    }
                    timer = window.setTimeout(schedule, Math.max(0, 1000 - (performance.now() - started)));
                } catch (reason) {
                    if (!active) return;
                    setError(message(reason));
                    setRunning(false);
                }
            });
        };
        schedule();
        return () => {
            active = false;
            window.clearTimeout(timer);
            pending.current = Promise.allSettled([pending.current, api.stop()]).then(() => {});
        };
    }, [api, detected, running]);

    const status = !api || detectionStatus === 'unsupported' ? 'Windows desktop required'
        : detected ? 'Assetto Corsa detected' : 'Waiting for Assetto Corsa';
    return <section className="seg-capture" aria-label="Segmentation capture">
        <header className="seg-row">
            <h1>Segmentation Capture</h1>
            <span className="seg-status" data-detected={detected} role="status"><i />{status}</span>
        </header>
        <div className="seg-panel">
            <div className="seg-row">
                <div>
                    <strong>Output folder</strong>
                    <div className="seg-folder" title={folder}>{folder || 'Choose where to save frames and labels'}</div>
                </div>
                <button type="button" disabled={!api || choosing || running} onClick={() => choose('chooseFolder')}>
                    {folder ? 'Change folder' : 'Choose folder'}
                </button>
            </div>
            {!last && <div className="seg-row">
                <p>{installed ? 'Companion installed. Restart your driving session if capture cannot connect.'
                    : 'Only needed once per game installation. Choose the folder containing acs.exe with Custom Shaders Patch 0.2.11 or newer.'}</p>
                {!installed && <button type="button" disabled={!api || choosing || running} onClick={() => choose('install')}>
                    Install companion
                </button>}
            </div>}
        </div>
        <div className="seg-row seg-controls">
            <div>
                <strong>{count} {count === 1 ? 'pair' : 'pairs'} saved</strong>
                {running && <span role="status">{waiting ? 'Waiting for driving view' : 'Capturing'}</span>}
                <p>JPG + Labelme JSON · Up to 1 frame per second</p>
            </div>
            {running ? <button type="button" className="seg-stop" onClick={() => setRunning(false)}>
                <StopIcon />Stop capture
            </button> : <button type="button" className="seg-start" disabled={!api || !detected || !folder || choosing}
                onClick={() => { setError(''); setWaiting(false); setRunning(true); }}>
                <PlayIcon />Start capture
            </button>}
        </div>
        {(error || detectionError) && <p role="alert">{error || detectionError}</p>}
        {last ? <Preview frame={last} /> : <div className="seg-empty">
            <CropIcon width={28} height={28} />
            <strong>Frame preview</strong>
            <p>Use a single screen and hide the HUD. Object outlines will appear here after the first capture.</p>
        </div>}
    </section>;
}
