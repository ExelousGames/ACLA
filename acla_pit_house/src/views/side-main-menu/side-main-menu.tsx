import * as React from "react";
import { ScrollArea, Tabs, Tooltip } from "radix-ui";
import "./side-main-menu.css";
import { Box } from "@radix-ui/themes";
import { ChevronLeftIcon, ChevronRightIcon } from "@radix-ui/react-icons";
import LiveSessionView from "views/live-session/LiveSessionView";
import AiDrivingTraining from "views/ai-driving-training/AiDrivingTraining";
import { DASHBOARD_MENU, DASHBOARD_TABS } from "views/dashboard/dashboard-navigation";
import { OPERATION_COMPONENT_NAMES } from "contexts/OperationComponentRefContext";

const CircuitMaps = React.lazy(() => import('views/circuit-maps/circuit-maps'));
const SegmentationCapture = React.lazy(() => import('views/segmentation-capture/SegmentationCapture'));

type SideMainMenuProps = {
    activeTab: string;
    onTabChange: (value: string) => void;
};

const SideMainMenu = ({ activeTab, onTabChange }: SideMainMenuProps) => {
    const [isCollapsed, setIsCollapsed] = React.useState(false);
    const [openedTabs, setOpenedTabs] = React.useState<Set<string>>(() => new Set([activeTab]));
    React.useEffect(() => {
        setOpenedTabs((current) => current.has(activeTab)
            ? current
            : new Set([...Array.from(current), activeTab]));
    }, [activeTab]);
    const isOpened = (value: string) => openedTabs.has(value) || activeTab === value;

    return (
        <Tabs.Root
            className="TabsRoot"
            data-menu-collapsed={isCollapsed}
            value={activeTab}
            onValueChange={onTabChange}
        >
            <Tooltip.Provider delayDuration={250} skipDelayDuration={100}>
                <ScrollArea.Root className="ScrollAreaRoot" asChild>
                    <nav aria-label="Main navigation">
                        <div className="SideMenuHeader">
                            <Tooltip.Root disableHoverableContent>
                                <Tooltip.Trigger asChild>
                                    <button
                                        type="button"
                                        className="SideMenuToggle"
                                        aria-controls="dashboard-sidebar-navigation"
                                        aria-expanded={!isCollapsed}
                                        aria-label={isCollapsed ? "Expand main menu" : "Collapse main menu"}
                                        onClick={() => setIsCollapsed((collapsed) => !collapsed)}
                                    >
                                        {isCollapsed ? <ChevronRightIcon /> : <ChevronLeftIcon />}
                                    </button>
                                </Tooltip.Trigger>
                                <Tooltip.Portal>
                                    <Tooltip.Content className="SideMenuTooltip" side="right" sideOffset={10}>
                                        {isCollapsed ? "Expand menu" : "Collapse menu"}
                                        <Tooltip.Arrow className="SideMenuTooltipArrow" />
                                    </Tooltip.Content>
                                </Tooltip.Portal>
                            </Tooltip.Root>
                        </div>

                        <ScrollArea.Viewport className="ScrollAreaViewport">
                            <Tabs.List className="TabsList" id="dashboard-sidebar-navigation">
                                {DASHBOARD_MENU.map(({ value, label, Icon }) => (
                                    <Tooltip.Root key={value} disableHoverableContent>
                                        <Tooltip.Trigger asChild>
                                            <Tabs.Trigger
                                                className="TabsTrigger"
                                                value={value}
                                                aria-label={label}
                                            >
                                                <span className="TabsTriggerIcon" aria-hidden="true">
                                                    <Icon width={19} height={19} />
                                                </span>
                                                <span className="TabsTriggerLabel">{label}</span>
                                            </Tabs.Trigger>
                                        </Tooltip.Trigger>
                                        <Tooltip.Portal>
                                            <Tooltip.Content className="SideMenuTooltip" side="right" sideOffset={10}>
                                                {label}
                                                <Tooltip.Arrow className="SideMenuTooltipArrow" />
                                            </Tooltip.Content>
                                        </Tooltip.Portal>
                                    </Tooltip.Root>
                                ))}
                            </Tabs.List>
                        </ScrollArea.Viewport>
                        <ScrollArea.Scrollbar className="ScrollAreaScrollbar" orientation="vertical">
                            <ScrollArea.Thumb className="ScrollAreaThumb" />
                        </ScrollArea.Scrollbar>
                        <ScrollArea.Scrollbar className="ScrollAreaScrollbar" orientation="horizontal">
                            <ScrollArea.Thumb className="ScrollAreaThumb" />
                        </ScrollArea.Scrollbar>
                        <ScrollArea.Corner className="ScrollAreaCorner" />
                    </nav>
                </ScrollArea.Root>
            </Tooltip.Provider>

            <Box className="Container">
                <Tabs.Content className="TabsContent" value={DASHBOARD_TABS.LIVE_SESSION} forceMount>
                    <LiveSessionView name={OPERATION_COMPONENT_NAMES.LIVE_SESSION} />
                </Tabs.Content>

                {isOpened(DASHBOARD_TABS.AI_DRIVING_TRAINING) && (
                    <Tabs.Content className="TabsContent" value={DASHBOARD_TABS.AI_DRIVING_TRAINING} forceMount>
                        <AiDrivingTraining onOpenLiveSession={() => onTabChange(DASHBOARD_TABS.LIVE_SESSION)} />
                    </Tabs.Content>
                )}

                {isOpened(DASHBOARD_TABS.CIRCUIT_MAPS) && (
                    <Tabs.Content className="TabsContent" value={DASHBOARD_TABS.CIRCUIT_MAPS} forceMount>
                        <React.Suspense fallback="Loading circuit maps…"><CircuitMaps /></React.Suspense>
                    </Tabs.Content>
                )}

                {isOpened(DASHBOARD_TABS.SEGMENTATION_CAPTURE) && (
                    <Tabs.Content className="TabsContent" value={DASHBOARD_TABS.SEGMENTATION_CAPTURE} forceMount>
                        <React.Suspense fallback="Loading segmentation capture…"><SegmentationCapture /></React.Suspense>
                    </Tabs.Content>
                )}
            </Box>
        </Tabs.Root>
    );
};

export default SideMainMenu;
