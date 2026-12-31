import { DASHBOARD_TABS, getDashboardTabs, getDefaultDashboardTab } from './dashboard-navigation';

describe('dashboard navigation', () => {
    it('keeps live driving and analysis in Analyst', () => {
        expect(getDashboardTabs('electron').map((tab) => tab.label)).toEqual([
            'Live Session',
            'AI Self-Driving',
            'Analysis',
            'User Summary',
        ]);
        expect(getDefaultDashboardTab('electron')).toBe(DASHBOARD_TABS.LIVE_SESSION);
    });

    it('keeps web navigation unchanged', () => {
        expect(getDashboardTabs('web').map((tab) => tab.label)).toEqual([
            'Analysis',
            'User Summary',
            'Circuit Maps',
        ]);
        expect(getDefaultDashboardTab('web')).toBe(DASHBOARD_TABS.ANALYSIS);
    });
});
