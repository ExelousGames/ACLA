import { DASHBOARD_MENU } from './dashboard-navigation';

it('puts live recording first, followed by model training and circuit maps', () => {
    expect(DASHBOARD_MENU.map(({ value, label }) => [value, label])).toEqual([
        ['liveSession', 'Live Session'],
        ['aiDrivingTraining', 'AI Self-Driving Training'],
        ['circuitMaps', 'Circuit Maps'],
    ]);
});
