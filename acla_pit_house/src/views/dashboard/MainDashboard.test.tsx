import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';

jest.mock('views/header-menu/header-menu', () => () => <header>Header</header>);
jest.mock('views/side-main-menu/side-main-menu', () => ({
    activeTab,
    onTabChange,
}: {
    activeTab: string;
    onTabChange: (tab: string) => void;
}) => (
    <main>
        <span data-testid="active-dashboard-tab">{activeTab}</span>
        <button type="button" onClick={() => onTabChange('aiDrivingTraining')}>AI Self-Driving Training</button>
        <button type="button" onClick={() => onTabChange('circuitMaps')}>Circuit Maps</button>
        <button type="button" onClick={() => onTabChange('liveSession')}>Live Session</button>
    </main>
));
jest.mock('./DashboardAssistant', () => ({ activeDashboardTab }: { activeDashboardTab: string }) => (
        <aside aria-label="AI Assistant" data-active-tab={activeDashboardTab}>Assistant</aside>
));

import MainDashboard from './MainDashboard';

describe('MainDashboard desktop composition', () => {
    it('selects Live Session by default and keeps one dashboard-level assistant', () => {
        render(<MainDashboard />);

        expect(screen.getByTestId('active-dashboard-tab')).toHaveTextContent('liveSession');
        expect(screen.getAllByLabelText('AI Assistant')).toHaveLength(1);
        expect(screen.getByLabelText('AI Assistant')).toHaveAttribute('data-active-tab', 'liveSession');
    });

    it('tracks the active named owner without remounting the dashboard assistant', () => {
        render(<MainDashboard />);
        const assistant = screen.getByLabelText('AI Assistant');

        fireEvent.click(screen.getByRole('button', { name: 'AI Self-Driving Training' }));
        expect(screen.getByLabelText('AI Assistant')).toBe(assistant);
        expect(assistant).toHaveAttribute('data-active-tab', 'aiDrivingTraining');

        fireEvent.click(screen.getByRole('button', { name: 'Circuit Maps' }));
        expect(screen.getByLabelText('AI Assistant')).toBe(assistant);
        expect(assistant).toHaveAttribute('data-active-tab', 'circuitMaps');

        fireEvent.click(screen.getByRole('button', { name: 'Live Session' }));
        expect(screen.getByLabelText('AI Assistant')).toBe(assistant);
        expect(assistant).toHaveAttribute('data-active-tab', 'liveSession');
    });
});
