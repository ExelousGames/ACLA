import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import RegisterUser from 'views/register-user/register-user';
import LoginUser from './login-user';

const mockLogin = jest.fn();
jest.mock('radix-ui/internal', () => jest.requireActual('radix-ui/dist/internal.js'), { virtual: true });
jest.mock('hooks/AuthProvider', () => ({ useAuth: () => ({ login: mockLogin }) }));

it('lets Pit House users visit registration and return to the sign-in form', async () => {
    render(
        <MemoryRouter>
            <Routes>
                <Route path="/" element={<LoginUser />} />
                <Route path="/login" element={<LoginUser />} />
                <Route path="/register" element={<RegisterUser />} />
            </Routes>
        </MemoryRouter>,
    );

    expect(screen.getByRole('heading', { name: 'Kestrel Motorsport Pit House' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Create an account' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back to Login' }));

    mockLogin.mockRejectedValueOnce(new Error('Unauthorized'));
    fireEvent.change(screen.getByLabelText('Email address'), { target: { value: 'driver@example.com' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'example' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
    expect(mockLogin).toHaveBeenCalledWith({ email: 'driver@example.com', password: 'example' });
    expect(await screen.findByRole('alert')).toHaveTextContent('Login failed');
});
