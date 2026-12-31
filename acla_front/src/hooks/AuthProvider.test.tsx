import { act, renderHook, waitFor } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import AuthProvider, { useAuth } from './AuthProvider';

const mockPost = jest.fn();
const mockGet = jest.fn();
jest.mock('services/api.service', () => ({
    post: (...args: unknown[]) => mockPost(...args),
    get: (...args: unknown[]) => mockGet(...args),
}));

const credentials = { email: 'driver@example.com', password: 'example' };
const renderAuth = () => renderHook(() => ({ ...useAuth(), path: useLocation().pathname }), {
    wrapper: ({ children }) => <MemoryRouter><AuthProvider>{children}</AuthProvider></MemoryRouter>,
});

describe('AuthProvider', () => {
    beforeEach(() => {
        localStorage.clear();
        jest.clearAllMocks();
    });

    it('restores a signed-in session after restart and clears it on logout', async () => {
        mockPost.mockResolvedValueOnce({ data: { access_token: 'test-token', userId: 'driver-id' } });
        mockGet.mockResolvedValue({ data: { email: credentials.email } });
        const first = renderAuth();
        await act(async () => first.result.current.login(credentials));

        expect(mockPost).toHaveBeenCalledWith('/userinfo/auth/login', credentials);
        expect(first.result.current.path).toBe('/dashboard');
        expect(localStorage.getItem('userId')).toBe('driver-id');
        first.unmount();

        const { result } = renderAuth();
        await waitFor(() => expect(result.current.userProfile).toEqual({ email: credentials.email }));
        expect(result.current.token).toBe('test-token');
        expect(result.current.userEmail).toBe(credentials.email);
        expect(mockGet).toHaveBeenCalledWith('/userinfo/profile');

        act(() => result.current.logout());
        expect(result.current.token).toBeFalsy();
        expect(result.current.userProfile).toBeNull();
        for (const key of ['token', 'username', 'userId']) {
            expect(localStorage.getItem(key)).toBeNull();
        }
    });

    it('rejects invalid credentials without starting a session', async () => {
        mockPost.mockRejectedValueOnce(new Error('Unauthorized'));
        const { result } = renderAuth();
        await expect(result.current.login(credentials)).rejects.toThrow('Unauthorized');
        expect(result.current.path).toBe('/');
        expect(result.current.token).toBeFalsy();
        expect(mockGet).not.toHaveBeenCalled();
        expect(localStorage.length).toBe(0);
    });
});
