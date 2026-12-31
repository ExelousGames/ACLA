import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import SideMainMenu from '../side-main-menu';

jest.mock('@radix-ui/themes', () => ({
    Box: ({ children, ...props }: any) => <div {...props}>{children}</div>,
}));

jest.mock('radix-ui', () => ({
    ScrollArea: {
        Root: ({ children, asChild: _asChild, ...props }: any) => <div {...props}>{children}</div>,
        Viewport: ({ children, ...props }: any) => <div {...props}>{children}</div>,
        Scrollbar: ({ children, ...props }: any) => <div {...props}>{children}</div>,
        Thumb: (props: any) => <div {...props} />,
        Corner: (props: any) => <div {...props} />,
    },
    Tabs: {
        Root: ({ children, onValueChange: _onValueChange, ...props }: any) => <div {...props}>{children}</div>,
        List: ({ children, ...props }: any) => <div role="tablist" {...props}>{children}</div>,
        Trigger: ({ children, ...props }: any) => <button role="tab" {...props}>{children}</button>,
        Content: ({ children, forceMount: _forceMount, ...props }: any) => <div {...props}>{children}</div>,
    },
    Tooltip: {
        Provider: ({ children }: any) => <>{children}</>,
        Root: ({ children }: any) => <>{children}</>,
        Trigger: ({ children }: any) => <>{children}</>,
        Portal: ({ children }: any) => <>{children}</>,
        Content: ({ children, side: _side, sideOffset: _sideOffset, ...props }: any) => (
            <div role="tooltip" {...props}>{children}</div>
        ),
        Arrow: (props: any) => <span {...props} />,
    },
}));

jest.mock('views/circuit-maps/circuit-maps', () => () => <div>Circuit Maps Content</div>);
jest.mock('views/segmentation-capture/SegmentationCapture', () => () => <div>Segmentation Capture Content</div>);
jest.mock('views/live-session/LiveSessionView', () => () => <div>Live Session Content</div>);
jest.mock('views/ai-driving-training/AiDrivingTraining', () => ({ onOpenLiveSession }: {
    onOpenLiveSession: () => void;
}) => (
    <button onClick={onOpenLiveSession}>AI Training Content</button>
));

describe('SideMainMenu', () => {
    it('shows the Pit House tools with icons and tooltips', () => {
        render(<SideMainMenu activeTab="liveSession" onTabChange={jest.fn()} />);
        const tabs = screen.getAllByRole('tab');
        const labels = ['Live Session', 'AI Self-Driving Training', 'Circuit Maps', 'Segmentation Capture'];
        expect(tabs.map(tab => tab.textContent)).toEqual(labels);
        expect(tabs.every(tab => Boolean(tab.querySelector('svg')))).toBe(true);
        expect(screen.getAllByRole('tooltip').map(tooltip => tooltip.textContent))
            .toEqual(expect.arrayContaining(labels));
        expect(screen.queryByText('AI Training Content')).not.toBeInTheDocument();
        expect(screen.queryByText('Circuit Maps Content')).not.toBeInTheDocument();
        expect(screen.queryByText('Segmentation Capture Content')).not.toBeInTheDocument();
    });

    it('keeps the recorder and training state mounted while editing maps', async () => {
        const onTabChange = jest.fn();
        const view = render(<SideMainMenu activeTab="liveSession" onTabChange={onTabChange} />);
        const recorder = screen.getByText('Live Session Content');
        view.rerender(<SideMainMenu activeTab="aiDrivingTraining" onTabChange={onTabChange} />);
        const training = screen.getByRole('button', { name: 'AI Training Content' });
        fireEvent.click(training);
        expect(onTabChange).toHaveBeenCalledWith('liveSession');
        view.rerender(<SideMainMenu activeTab="circuitMaps" onTabChange={onTabChange} />);
        expect(await screen.findByText('Circuit Maps Content')).toBeInTheDocument();
        view.rerender(<SideMainMenu activeTab="segmentationCapture" onTabChange={onTabChange} />);
        expect(await screen.findByText('Segmentation Capture Content')).toBeInTheDocument();
        expect(screen.getByText('Live Session Content')).toBe(recorder);
        expect(screen.getByText('AI Training Content')).toBe(training);
    });

    it('collapses and expands the menu from the toggle', () => {
        const { container } = render(<SideMainMenu activeTab="liveSession" onTabChange={jest.fn()} />);
        const root = container.querySelector('.TabsRoot');
        const collapseButton = screen.getByRole('button', { name: 'Collapse main menu' });

        expect(root).toHaveAttribute('data-menu-collapsed', 'false');
        expect(collapseButton).toHaveAttribute('aria-expanded', 'true');

        fireEvent.click(collapseButton);

        expect(root).toHaveAttribute('data-menu-collapsed', 'true');
        expect(screen.getByRole('button', { name: 'Expand main menu' })).toHaveAttribute('aria-expanded', 'false');
    });
});
