import { CropIcon, GlobeIcon, LapTimerIcon, RocketIcon } from '@radix-ui/react-icons';

export const DASHBOARD_TABS = Object.freeze({
    LIVE_SESSION: 'liveSession',
    AI_DRIVING_TRAINING: 'aiDrivingTraining',
    CIRCUIT_MAPS: 'circuitMaps',
    SEGMENTATION_CAPTURE: 'segmentationCapture',
});

export const DASHBOARD_MENU = [
    { value: DASHBOARD_TABS.LIVE_SESSION, label: 'Live Session', Icon: LapTimerIcon },
    { value: DASHBOARD_TABS.AI_DRIVING_TRAINING, label: 'AI Self-Driving Training', Icon: RocketIcon },
    { value: DASHBOARD_TABS.CIRCUIT_MAPS, label: 'Circuit Maps', Icon: GlobeIcon },
    { value: DASHBOARD_TABS.SEGMENTATION_CAPTURE, label: 'Segmentation Capture', Icon: CropIcon },
] as const;
