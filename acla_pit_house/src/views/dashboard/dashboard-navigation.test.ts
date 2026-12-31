import { DASHBOARD_MENU } from './dashboard-navigation';

it('lists the Pit House tools in sidebar order', () => {
    expect(DASHBOARD_MENU.map(({ value, label }) => [value, label])).toEqual([
        ['liveSession', 'Live Session'],
        ['aiDrivingTraining', 'AI Self-Driving Training'],
        ['circuitMaps', 'Circuit Maps'],
        ['segmentationCapture', 'Segmentation Capture'],
    ]);
});
