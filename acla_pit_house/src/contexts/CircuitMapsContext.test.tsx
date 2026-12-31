import { act, renderHook, waitFor } from '@testing-library/react';
import apiService from 'services/api.service';
import CircuitMapsProvider, { useCircuitMaps } from './CircuitMapsContext';

jest.mock('services/api.service', () => ({ get: jest.fn() }));

it('looks up AC by exact layout and removes it without evicting the same track in ACC', async () => {
    const track = 'ks_nurburgring - layout_gp';
    const ac = { id: '1', game: 'ac', circuit_name: 'GP', source_track_key: track };
    const acc = { ...ac, id: '2', game: 'acc' };
    const maps = [ac, acc];
    (apiService.get as jest.Mock).mockImplementation(async (url, params) => ({
        data: url === '/circuit-map/list'
            ? maps.filter(map => map.game === params.game)
            : maps.find(map => url === `/circuit-map/${map.id}`),
    }));

    const { result } = renderHook(useCircuitMaps, { wrapper: CircuitMapsProvider });
    await waitFor(() => expect(result.current.mapSummaries.acc).toHaveLength(1));
    await act(async () => {
        await expect(result.current.getCircuitMapByTrack('acc', track)).resolves.toMatchObject(acc);
        await expect(result.current.getCircuitMapByTrack('ac', track)).resolves.toMatchObject(ac);
    });
    await expect(result.current.getCircuitMapByTrack('ac', 'ks_nurburgring')).resolves.toBeNull();

    act(() => result.current.removeCachedCircuitMap(ac.id));
    expect(result.current.mapSummaries.ac).toEqual([]);
    expect(result.current.mapSummaries.acc).toEqual([expect.objectContaining(acc)]);
    expect(result.current.cachedMaps).toEqual({ [acc.id]: expect.objectContaining(acc) });
});
