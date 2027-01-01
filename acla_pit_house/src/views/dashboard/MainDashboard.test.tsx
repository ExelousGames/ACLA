import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import MainDashboard from './MainDashboard';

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

describe('MainDashboard desktop composition', () => {
    it('opens Live Session without the assistant or live phrases sidebar', () => {
        render(<MainDashboard />);

        expect(screen.getByTestId('active-dashboard-tab')).toHaveTextContent('liveSession');
        expect(screen.queryByLabelText('AI Assistant')).not.toBeInTheDocument();
        expect(screen.queryByLabelText('Live phrases')).not.toBeInTheDocument();
    });

    it('switches tools and returns to the recorder without opening a sidebar', () => {
        render(<MainDashboard />);
        const activeTab = screen.getByTestId('active-dashboard-tab');

        fireEvent.click(screen.getByRole('button', { name: 'AI Self-Driving Training' }));
        expect(activeTab).toHaveTextContent('aiDrivingTraining');
        expect(screen.queryByLabelText('AI Assistant')).not.toBeInTheDocument();

        fireEvent.click(screen.getByRole('button', { name: 'Circuit Maps' }));
        expect(activeTab).toHaveTextContent('circuitMaps');

        fireEvent.click(screen.getByRole('button', { name: 'Live Session' }));
        expect(activeTab).toHaveTextContent('liveSession');
        expect(screen.queryByLabelText('Live phrases')).not.toBeInTheDocument();
    });
});
