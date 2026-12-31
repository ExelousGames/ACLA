import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { DASHBOARD_TABS } from './dashboard-navigation';
import DashboardAssistant from './DashboardAssistant';

jest.mock('views/ai-chat/ai-chat', () => (props: Record<string, unknown>) => (
    <div
        data-testid="dashboard-ai-chat"
        data-component-name={props.name}
        data-screen-component-name={(props.activeScreen as any)?.componentName}
        data-session-mode={(props.activeScreen as any)?.assistantMode}
        data-screen-label={(props.activeScreen as any)?.label}
    />
));

describe('DashboardAssistant', () => {
    it('offers the local sentence catalog in the expandable live sidebar and keeps chat mounted', () => {
        const view = render(<DashboardAssistant activeDashboardTab={DASHBOARD_TABS.LIVE_SESSION} />);
        const chat = screen.getByTestId('dashboard-ai-chat');
        fireEvent.click(screen.getByRole('button', { name: 'Open AI Assistant' }));
        fireEvent.click(screen.getByRole('button', { name: 'Live phrases' }));
        expect(screen.getByRole('region', { name: 'Sentence catalog' })).toBeVisible();
        expect(chat).not.toBeVisible();
        fireEvent.click(screen.getByRole('button', { name: 'Assistant' }));
        expect(screen.getByTestId('dashboard-ai-chat')).toBe(chat);
        expect(chat).toBeVisible();
        view.rerender(<DashboardAssistant activeDashboardTab={DASHBOARD_TABS.CIRCUIT_MAPS} />);
        expect(screen.queryByRole('button', { name: 'Live phrases' })).not.toBeInTheDocument();
    });

    it.each([
        [DASHBOARD_TABS.LIVE_SESSION, 'live', 'live-session', 'Live Session'],
        [DASHBOARD_TABS.AI_DRIVING_TRAINING, 'front_desk', null, 'Front Desk'],
        [DASHBOARD_TABS.CIRCUIT_MAPS, 'front_desk', null, 'Front Desk'],
    ])('tracks the %s dashboard screen', (activeDashboardTab, mode, componentName, label) => {
        render(<DashboardAssistant activeDashboardTab={activeDashboardTab} />);

        const chat = screen.getByTestId('dashboard-ai-chat');
        expect(chat).toHaveAttribute('data-session-mode', mode);
        if (componentName === null) {
            expect(chat).not.toHaveAttribute('data-screen-component-name');
        } else {
            expect(chat).toHaveAttribute('data-screen-component-name', componentName);
        }
        expect(chat).toHaveAttribute('data-screen-label', label);
    });

    it('keeps fold state in the dashboard component while the active screen changes', () => {
        const view = render(<DashboardAssistant activeDashboardTab={DASHBOARD_TABS.LIVE_SESSION} />);
        const chat = screen.getByTestId('dashboard-ai-chat');

        fireEvent.click(screen.getByRole('button', { name: 'Open AI Assistant' }));
        expect(screen.getByLabelText('AI Assistant')).toHaveClass('main-dashboard-assistant--open');

        view.rerender(<DashboardAssistant activeDashboardTab={DASHBOARD_TABS.AI_DRIVING_TRAINING} />);

        expect(screen.getByLabelText('AI Assistant')).toHaveClass('main-dashboard-assistant--open');
        expect(screen.getByTestId('dashboard-ai-chat')).toBe(chat);
        expect(screen.getByTestId('dashboard-ai-chat')).toHaveAttribute('data-session-mode', 'front_desk');

        fireEvent.click(screen.getByRole('button', { name: 'Fold AI Assistant' }));
        expect(screen.getByTestId('dashboard-ai-chat')).toBe(chat);
    });
});
