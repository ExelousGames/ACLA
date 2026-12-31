import { Environment } from 'utils/environment';

export const DASHBOARD_TABS = Object.freeze({
    LIVE_SESSION: 'liveSession',
    AI_DRIVING: 'aiDriving',
    ANALYSIS: 'analysis',
    USER_SUMMARY: 'userSummary',
    CIRCUIT_MAPS: 'circuitMaps',
});

export interface DashboardTab {
    value: string;
    label: string;
}

const LIVE_SESSION = { value: DASHBOARD_TABS.LIVE_SESSION, label: 'Live Session' };
const CIRCUIT_MAPS = { value: DASHBOARD_TABS.CIRCUIT_MAPS, label: 'Circuit Maps' };
const ANALYSIS_TABS: DashboardTab[] = [
    { value: DASHBOARD_TABS.ANALYSIS, label: 'Analysis' },
    { value: DASHBOARD_TABS.USER_SUMMARY, label: 'User Summary' },
];

export const getDashboardTabs = (environment: Environment): DashboardTab[] => (
    environment === 'electron'
        ? [LIVE_SESSION, { value: DASHBOARD_TABS.AI_DRIVING, label: 'AI Self-Driving' }, ...ANALYSIS_TABS]
        : [...ANALYSIS_TABS, CIRCUIT_MAPS]
);

export const getDefaultDashboardTab = (environment: Environment): string => (
    environment === 'electron' ? DASHBOARD_TABS.LIVE_SESSION : DASHBOARD_TABS.ANALYSIS
);
