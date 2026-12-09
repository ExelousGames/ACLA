import React, { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { ControlSource, detectAxisBinding, detectButtonBinding, ManualControls, ManualMapping, mapManualControls, PhysicalController } from './driving-control';

const MAPPING_KEY = 'acla.self-driving.manual-mapping.v1';
const AXES = ['steering', 'throttle', 'brake'] as const;
const BUTTONS = ['shiftUp', 'shiftDown', 'toggleControl'] as const;
const LABELS = { steering: 'Steering', throttle: 'Throttle', brake: 'Brake', shiftUp: 'Shift up',
    shiftDown: 'Shift down', toggleControl: 'Return to AI' };
const DETECTION_PROMPTS = { steering: 'Turn the wheel to the right or move your steering stick right.', throttle: 'Press the throttle pedal or trigger fully.',
    brake: 'Press the brake pedal or trigger fully.', shiftUp: 'Press your shift up button or paddle.',
    shiftDown: 'Press your shift down button or paddle.', toggleControl: 'Press the button to return control to AI.' };

function savedMapping(): ManualMapping {
    try {
        const data = JSON.parse(localStorage.getItem(MAPPING_KEY) || '{}');
        if (!data || typeof data !== 'object' || Array.isArray(data)) return {};
        for (const [key, value] of Object.entries(data) as [string, any][]) {
            if (!value || typeof value.deviceId !== 'string') return {};
            if (AXES.includes(key as any)) {
                if (typeof value.axis !== 'string' || !/^axis\d+$/.test(value.axis) || typeof value.inverted !== 'boolean') return {};
            } else if (!BUTTONS.includes(key as any) || !Number.isSafeInteger(value.button) || value.button < 0) return {};
        }
        return data;
    } catch { return {}; }
}

export interface ManualDrivingControlsHandle { read(owner: ControlSource): Promise<ManualControls | null> }

const ManualDrivingControls = forwardRef<ManualDrivingControlsHandle, {
    connected: boolean; running: boolean; source: ControlSource | null; onSourceChange(source: ControlSource): void;
    testing?: boolean; aiActive?: boolean; aiReady?: boolean; finishing?: boolean;
}>(function ManualDrivingControls({ connected, running, source, onSourceChange, testing = false, aiActive = running, aiReady = true, finishing = false }, ref) {
    const [mapping, setMapping] = useState(savedMapping);
    const [disarmed, setDisarmed] = useState(false);
    const disarmedRef = useRef(false);
    const [devices, setDevices] = useState<PhysicalController[]>([]);
    const [error, setError] = useState('');
    const [detecting, setDetecting] = useState<keyof ManualMapping | null>(null);
    const [detectionMessage, setDetectionMessage] = useState('');
    const [scan, setScan] = useState(0);
    const [scanning, setScanning] = useState(true);
    const mounted = useRef(false);
    const liveRead = useRef<Promise<PhysicalController[]> | null>(null);
    useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);

    const setTakeoverDisarmed = useCallback((next: boolean) => {
        disarmedRef.current = next;
        setDisarmed(next);
    }, []);
    const hasAxisBindings = AXES.every((axis) => mapping[axis]);
    let preview: ManualControls | undefined, mappingError = '';
    try { preview = mapManualControls(devices, mapping); }
    catch (reason) { mappingError = reason instanceof Error ? reason.message : 'Check the controller mapping.'; }
    const controlsDetected = Boolean(preview);
    useEffect(() => {
        if (!controlsDetected) setTakeoverDisarmed(false);
    }, [controlsDetected, setTakeoverDisarmed]);

    useImperativeHandle(ref, () => ({ read: async (owner) => {
        const api = window.virtualController;
        if (!hasAxisBindings || !api?.readPhysicalControls || (owner === 'ai' && detecting !== null)) return null;
        const monitoringOnly = owner === 'ai' && (!controlsDetected || disarmedRef.current);
        if (monitoringOnly && liveRead.current) return null;
        const readMapped = async () => {
            let result: PhysicalController[];
            try {
                liveRead.current ??= api.readPhysicalControls!().finally(() => { liveRead.current = null; });
                result = await liveRead.current;
                if (mounted.current) { setDevices(result); setError(''); }
            } catch (reason) {
                if (mounted.current) {
                    setDevices([]); setError(reason instanceof Error ? reason.message : 'Cannot read the controller.');
                    setTakeoverDisarmed(false);
                }
                if (owner === 'manual') throw reason;
                return null;
            }
            try {
                const controls = mapManualControls(result, mapping);
                return owner === 'manual' || !disarmedRef.current ? controls : null;
            } catch (reason) {
                if (mounted.current) setTakeoverDisarmed(false);
                if (owner === 'manual') {
                    throw new Error(`${reason instanceof Error ? reason.message : 'Cannot read the controller.'} Controls released.`);
                }
                return null;
            }
        };
        if (!monitoringOnly) return readMapped();
        // Keep detecting hot-plugged controllers without making AI wait for an inactive reader.
        void readMapped();
        return null;
    } }));

    const changeMapping = useCallback((next: ManualMapping | ((current: ManualMapping) => ManualMapping)) => {
        setMapping(next); setTakeoverDisarmed(false); setDetectionMessage('');
    }, [setTakeoverDisarmed]);
    useEffect(() => {
        try { localStorage.setItem(MAPPING_KEY, JSON.stringify(mapping)); }
        catch { setError('Controller mapping could not be saved on this device.'); }
    }, [mapping]);

    useEffect(() => {
        if (running || testing) {
            setDetecting(null); setDetectionMessage('');
            setScanning(false);
            return;
        }
        if (!window.virtualController?.readPhysicalControls) {
            setScanning(false);
            setError('Controller detection requires the updated Windows desktop app.');
            return;
        }
        let cancelled = false, busy = false;
        let baseline: PhysicalController[] | undefined, previous: PhysicalController[] | undefined;
        const finishDetection = (message: string) => {
            cancelled = true;
            setDetecting(null); setDetectionMessage(message);
        };
        const poll = async () => {
            if (busy || cancelled) return;
            busy = true;
            try {
                const result = await window.virtualController!.readPhysicalControls!();
                if (cancelled) return;
                setDevices(result); setError(''); setScanning(false);
                if (detecting) {
                    if (!result.length || baseline?.some((device) => !result.some((current) => current.id === device.id))) {
                        finishDetection('Controller disconnected. Reconnect and try Detect again.');
                        return;
                    }
                    if (baseline && previous) {
                        const binding = AXES.includes(detecting as typeof AXES[number])
                            ? detectAxisBinding(baseline, result) : detectButtonBinding(previous, result);
                        if (binding) {
                            changeMapping((current) => ({ ...current, [detecting]: binding }));
                            const device = result.find((candidate) => candidate.id === binding.deviceId)!;
                            const input = 'axis' in binding ? `axis ${binding.axis.toUpperCase()}` : `button ${binding.button + 1}`;
                            finishDetection(`${LABELS[detecting]} mapped to ${device.name} · ${input}.`);
                            return;
                        }
                    }
                    baseline ??= result;
                    previous = result;
                }
            } catch (reason) {
                if (!cancelled) {
                    setDevices([]); setScanning(false); setError(reason instanceof Error ? reason.message : 'Cannot read the controller.');
                    if (detecting) finishDetection('Detection stopped. Check the controller connection and try again.');
                }
            } finally { busy = false; }
        };
        void poll();
        const timer = setInterval(() => { void poll(); }, detecting ? 50 : 250);
        const timeout = detecting ? setTimeout(() => {
            finishDetection('No clear input detected. Center the wheel or stick, release pedals, triggers and buttons, then try Detect again.');
        }, 15000) : undefined;
        return () => { cancelled = true; clearInterval(timer); clearTimeout(timeout); };
    }, [connected, running, testing, detecting, scan, changeMapping]);

    const detectButton = (key: keyof ManualMapping) => <button type="button" aria-label={`Detect ${LABELS[key].toLowerCase()}`}
        disabled={!devices.length || detecting !== null} onClick={() => {
            setDetectionMessage(''); setDetecting(key);
        }}>{detecting === key ? 'Detecting…' : 'Detect'}</button>;
    const armed = controlsDetected && !disarmed && detecting === null;
    const humanDriving = source === 'manual';
    const liveDevices = !testing && (!running || (hasAxisBindings && !finishing));

    return <section className="driving-card driving-manual" aria-label="Human takeover">
        <div className="driving-card-title"><h2>Human takeover</h2><span>{finishing ? 'Control released' : running ? humanDriving ? 'You are driving' : 'AI is driving' : controlsDetected ? 'Controls detected' : 'Set up your controls'}</span></div>
        <p>Drive through the same vJoy wheel as the AI. Human driving works without a model, telemetry or screen capture.</p>
        <div className="driving-buttons">
            <button type="button" className="driving-primary" aria-pressed={armed}
                disabled={humanDriving || finishing || testing || !connected || detecting !== null || !controlsDetected}
                onClick={() => setTakeoverDisarmed(!disarmedRef.current)}>
                {armed && <span aria-hidden="true">✓&nbsp;</span>}Enable take over</button>
            {humanDriving && <button type="button" className="driving-primary" disabled={!connected || !running || testing || !aiActive || !aiReady}
                onClick={() => onSourceChange('ai')}>Return to AI</button>}
            {!running && !humanDriving && <button type="button" className="driving-primary" disabled={!connected || testing || detecting !== null || !controlsDetected}
                onClick={() => onSourceChange('manual')}>Start human driving</button>}
        </div>
        <p>Connect your wheelbase and pedals, then map each control below. Pedals can use the wheelbase’s axes or a separate USB device. Center steering and release pedals and buttons before clicking Detect.</p>
        <div className="driving-card-title"><h3>Wheelbase &amp; pedals</h3>
            <button type="button" disabled={running || testing || detecting !== null || scanning || !window.virtualController?.readPhysicalControls}
                onClick={() => { setScanning(true); setScan((current) => current + 1); }}>Detect devices</button></div>
        <p role="status" aria-label="Physical device detection">{scanning ? 'Detecting wheelbase and pedals…'
            : devices.length ? `${devices.length} physical device${devices.length === 1 ? '' : 's'} detected. ${liveDevices ? 'Device connections refresh automatically.' : 'Stop driving to refresh devices.'}`
                : 'No physical controllers detected. Check power, USB connections and Windows game controller settings.'}</p>
        {devices.length > 0 && <ul className="driving-device-list" aria-label="Detected physical devices">
            {devices.map((device) => <li key={device.id}>
                <strong>{device.name}</strong>
                <span>{Object.keys(device.axes).length} axes · {device.buttons.length} buttons</span>
                <span>{AXES.filter((key) => mapping[key]?.deviceId === device.id).map((key) => LABELS[key]).join(' · ') || 'No driving axes mapped yet'}</span>
                <details><summary>{liveDevices ? 'Live axes' : 'Last axis readings'}</summary>
                    {Object.entries(device.axes).map(([axis, value]) => <label key={axis}>{axis.toUpperCase()}
                        <meter min={0} max={1} value={value} aria-label={`${device.name} ${axis} input`} />
                        <output>{(value * 100).toFixed(0)}%</output>
                    </label>)}
                </details>
            </li>)}
        </ul>}
        <p className="driving-note">For MOZA, check that the wheelbase and pedals respond in Pit House. Pedals connected through the base may appear under the wheelbase name. Detect steering, throttle and brake individually to identify their axes.</p>
        {!connected && <p className="driving-note">You can detect and map controls now. Connect the shared vJoy output before driving.</p>}
        <fieldset disabled={running || testing}>
            <legend>Physical controller mapping</legend>
            {(detecting || detectionMessage) && <p role="status" aria-label="Controller detection">{detecting ? `${LABELS[detecting]}: ${DETECTION_PROMPTS[detecting]} Use only this control.` : detectionMessage}</p>}
            {detecting && <button type="button" onClick={() => { setDetecting(null); setDetectionMessage('Detection cancelled.'); }}>Cancel detection</button>}
            {AXES.map((key) => <div className="driving-manual-axis" key={key}>
                <label htmlFor={`manual-${key}`}>{LABELS[key]}</label>
                <div className="driving-manual-binding"><select id={`manual-${key}`} disabled={detecting !== null}
                    value={mapping[key] ? JSON.stringify([mapping[key]!.deviceId, mapping[key]!.axis]) : ''}
                    onChange={(event) => {
                        const [deviceId, axis] = event.target.value ? JSON.parse(event.target.value) : [];
                        changeMapping({ ...mapping, [key]: deviceId ? { deviceId, axis, inverted: false } : undefined });
                    }}>
                    <option value="">Choose axis</option>
                    {mapping[key] && !devices.some((device) => device.id === mapping[key]!.deviceId)
                        && <option value={JSON.stringify([mapping[key]!.deviceId, mapping[key]!.axis])}>Mapped device disconnected</option>}
                    {devices.flatMap((device) => Object.keys(device.axes).map((axis) =>
                        <option key={`${device.id}:${axis}`} value={JSON.stringify([device.id, axis])}>{device.name} · {axis.toUpperCase()} · {(device.axes[axis] * 100).toFixed(0)}%</option>))}
                </select>{detectButton(key)}</div>
                <label className="driving-manual-invert"><input type="checkbox" checked={mapping[key]?.inverted ?? false} disabled={!mapping[key] || detecting !== null}
                    onChange={(event) => changeMapping({ ...mapping, [key]: { ...mapping[key]!, inverted: event.target.checked } })} />Invert {LABELS[key].toLowerCase()}</label>
                <output aria-label={`Manual ${key} preview`}>{preview ? preview.action[key].toFixed(3) : '—'}</output>
            </div>)}
            <div className="driving-output-options">{BUTTONS.map((key) => <React.Fragment key={key}>
                <label htmlFor={`manual-${key}`}>{LABELS[key]} button</label>
                <div className="driving-manual-binding"><select id={`manual-${key}`} disabled={detecting !== null}
                    value={mapping[key] ? JSON.stringify([mapping[key]!.deviceId, mapping[key]!.button]) : ''}
                    onChange={(event) => {
                        const [deviceId, button] = event.target.value ? JSON.parse(event.target.value) : [];
                        changeMapping({ ...mapping, [key]: deviceId ? { deviceId, button } : undefined });
                    }}>
                    <option value="">Not mapped</option>
                    {mapping[key] && !devices.some((device) => device.id === mapping[key]!.deviceId)
                        && <option value={JSON.stringify([mapping[key]!.deviceId, mapping[key]!.button])}>Mapped device disconnected</option>}
                    {devices.flatMap((device) => device.buttons.map((pressed, button) =>
                        <option key={`${device.id}:${button}`} value={JSON.stringify([device.id, button])}>{device.name} · Button {button + 1}{pressed ? ' · Pressed' : ''}</option>))}
                </select>{detectButton(key)}</div>
            </React.Fragment>)}</div>
        </fieldset>
        {(error || (devices.length > 0 && !detecting && mappingError)) && <p className="driving-error">{error || mappingError}</p>}
        <p className="driving-note">Takeover arms automatically when your mapped controls are detected. While AI is driving, steer or press either pedal to take control. Enable take over only arms or disarms this feature; it does not switch drivers.</p>
        <p className="driving-note">You stay in control until you return it to AI. Use Return to AI here or map a controller button to return while the simulator has focus. Returning requires an active AI session with ready inputs. An axis held during the return must go back to rest before it can trigger another takeover. Keep the simulator bound to vJoy. Invert pedals if their preview is 1 at rest, and calibrate axis ranges in Windows controller settings.</p>
        <p className="driving-note">Live learning is off while you drive. A mapped controller disconnect releases controls. Manual shifts use one press per paddle pull with no cooldown. Steering passes through without a dead zone.</p>
    </section>;
});

export default ManualDrivingControls;
