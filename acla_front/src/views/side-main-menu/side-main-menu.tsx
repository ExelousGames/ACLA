import * as React from "react";
import { ScrollArea, Tabs, Tooltip } from "radix-ui";
import "./side-main-menu.css";
import { Box, Text, Button } from "@radix-ui/themes";
import {
    BarChartIcon,
    ChevronLeftIcon,
    ChevronRightIcon,
    DownloadIcon,
    FileIcon,
    DashboardIcon,
    GlobeIcon,
    LapTimerIcon,
    PersonIcon,
    RocketIcon,
} from "@radix-ui/react-icons";
import ProtectedComponent from "components/ProtectedComponent";
import LiveSessionView from "views/live-session/LiveSessionView";
import AiDrivingTraining from "views/ai-driving-training/AiDrivingTraining";
import { useEnvironment } from "contexts/EnvironmentContext";
import {
    DASHBOARD_TABS,
    getDashboardTabs,
    getDefaultDashboardTab,
} from "views/dashboard/dashboard-navigation";
import { OPERATION_COMPONENT_NAMES } from "contexts/OperationComponentRefContext";

// Include the map editor only in the web build.
const CircuitMaps = process.env.REACT_APP_DESKTOP_PRODUCT === 'analyst' ? null
    : React.lazy(() => import('views/circuit-maps/circuit-maps'));
const SessionAnalysis = React.lazy(() => import('views/recorded-session/session-analysis'));
const UserSummary = React.lazy(() => import('views/user-summary/user-summary'));

type SideMainMenuProps = {
    activeTab?: string;
    onTabChange?: (value: string) => void;
};

const TAB_ICONS: Record<string, React.ComponentType<React.ComponentProps<typeof LapTimerIcon>>> = {
    [DASHBOARD_TABS.LIVE_SESSION]: LapTimerIcon,
    [DASHBOARD_TABS.AI_DRIVING]: RocketIcon,
    [DASHBOARD_TABS.ANALYSIS]: BarChartIcon,
    [DASHBOARD_TABS.USER_SUMMARY]: PersonIcon,
    [DASHBOARD_TABS.CIRCUIT_MAPS]: GlobeIcon,
};

const SideMainMenu = ({ activeTab, onTabChange }: SideMainMenuProps) => {
    const environment = useEnvironment();
    const dashboardTabs = getDashboardTabs(environment);
    const defaultTab = getDefaultDashboardTab(environment);
    const [isCollapsed, setIsCollapsed] = React.useState(false);
    const [analysisSource, setAnalysisSource] = React.useState<'cloud' | 'iracing'>('cloud');
    const [uncontrolledTab, setUncontrolledTab] = React.useState(defaultTab);
    const requestedTab = activeTab ?? uncontrolledTab;
    const selectedTab = dashboardTabs.some(tab => tab.value === requestedTab) ? requestedTab : defaultTab;
    const [openedTabs, setOpenedTabs] = React.useState<Set<string>>(
        () => new Set([selectedTab]),
    );
    React.useEffect(() => {
        setOpenedTabs((current) => current.has(selectedTab)
            ? current
            : new Set([...Array.from(current), selectedTab]));
    }, [selectedTab]);
    const isOpened = (value: string) => openedTabs.has(value) || selectedTab === value;
    const handleTabChange = (value: string) => {
        setOpenedTabs((current) => current.has(value)
            ? current
            : new Set([...Array.from(current), value]));
        if (activeTab === undefined) setUncontrolledTab(value);
        onTabChange?.(value);
    };

    return (
        <Tabs.Root
            className="TabsRoot"
            data-menu-collapsed={isCollapsed}
            value={selectedTab}
            onValueChange={handleTabChange}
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
                                {dashboardTabs.map((tab) => {
                                    const TabIcon = TAB_ICONS[tab.value] ?? DashboardIcon;

                                    return (
                                        <React.Fragment key={tab.value}>
                                        <Tooltip.Root disableHoverableContent>
                                            <Tooltip.Trigger asChild>
                                                <Tabs.Trigger
                                                    className="TabsTrigger"
                                                    value={tab.value}
                                                    aria-label={tab.label}
                                                >
                                                    <span className="TabsTriggerIcon" aria-hidden="true">
                                                        <TabIcon width={19} height={19} />
                                                    </span>
                                                    <span className="TabsTriggerLabel">{tab.label}</span>
                                                </Tabs.Trigger>
                                            </Tooltip.Trigger>
                                            <Tooltip.Portal>
                                                <Tooltip.Content className="SideMenuTooltip" side="right" sideOffset={10}>
                                                    {tab.label}
                                                    <Tooltip.Arrow className="SideMenuTooltipArrow" />
                                                </Tooltip.Content>
                                            </Tooltip.Portal>
                                        </Tooltip.Root>
                                        {tab.value === DASHBOARD_TABS.ANALYSIS && selectedTab === DASHBOARD_TABS.ANALYSIS && (
                                            <div className="SideMenuSubsections" role="group" aria-label="Recorded analysis sources">
                                                {([
                                                    { value: 'cloud', label: 'Cloud saved', Icon: DownloadIcon },
                                                    { value: 'iracing', label: 'iRacing recorded telemetry', Icon: FileIcon },
                                                ] as const).map(({ value, label, Icon }) => (
                                                    <Tooltip.Root key={value} disableHoverableContent>
                                                        <Tooltip.Trigger asChild>
                                                            <button
                                                                type="button"
                                                                className="TabsTrigger SideMenuSubsection"
                                                                aria-label={label}
                                                                aria-pressed={analysisSource === value}
                                                                onClick={() => setAnalysisSource(value)}
                                                            >
                                                                <span className="TabsTriggerIcon" aria-hidden="true"><Icon width={17} height={17} /></span>
                                                                <span className="TabsTriggerLabel">{label}</span>
                                                            </button>
                                                        </Tooltip.Trigger>
                                                        <Tooltip.Portal>
                                                            <Tooltip.Content className="SideMenuTooltip" side="right" sideOffset={10}>
                                                                {label}
                                                                <Tooltip.Arrow className="SideMenuTooltipArrow" />
                                                            </Tooltip.Content>
                                                        </Tooltip.Portal>
                                                    </Tooltip.Root>
                                                ))}
                                            </div>
                                        )}
                                        </React.Fragment>
                                    );
                                })}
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
                {environment === 'electron' && (isOpened('liveSession') || isOpened(DASHBOARD_TABS.AI_DRIVING)) ? (
                    <Tabs.Content className="TabsContent" value="liveSession" forceMount>
                        <LiveSessionView name={OPERATION_COMPONENT_NAMES.LIVE_SESSION} />
                    </Tabs.Content>
                ) : null}

                {environment === 'electron' && isOpened(DASHBOARD_TABS.AI_DRIVING) ? (
                    <Tabs.Content className="TabsContent" value={DASHBOARD_TABS.AI_DRIVING} forceMount>
                        <AiDrivingTraining liveOnly onOpenLiveSession={() => handleTabChange(DASHBOARD_TABS.LIVE_SESSION)} />
                    </Tabs.Content>
                ) : null}

                {isOpened('analysis') ? (
                    <Tabs.Content className="TabsContent" value="analysis" forceMount>
                        <React.Suspense fallback="Loading analysis…">
                            <SessionAnalysis key={analysisSource} name={OPERATION_COMPONENT_NAMES.SESSION_ANALYSIS} source={analysisSource} />
                        </React.Suspense>
                    </Tabs.Content>
                ) : null}

                {isOpened('userSummary') ? (
                    <Tabs.Content className="TabsContent" value="userSummary" forceMount>
                        <React.Suspense fallback="Loading summary…">
                            <UserSummary name={OPERATION_COMPONENT_NAMES.USER_SUMMARY} />
                        </React.Suspense>
                    </Tabs.Content>
                ) : null}

                {CircuitMaps && isOpened('circuitMaps') ? (
                    <Tabs.Content className="TabsContent" value="circuitMaps" forceMount>
                        <React.Suspense fallback="Loading circuit maps…"><CircuitMaps /></React.Suspense>
                    </Tabs.Content>
                ) : null}

                {isOpened('adminPanel') ? <Tabs.Content className="TabsContent" value="adminPanel" forceMount>
                    <ProtectedComponent
                        requiredPermission={{ action: 'create', resource: 'user' }}
                        fallback="Admin access required"
                    >
                        <Box p="4">
                            <Text>Admin Panel - Create Users</Text>
                            <Button>Create New User</Button>
                        </Box>
                    </ProtectedComponent>
                </Tabs.Content> : null}

                {isOpened('adminonly') ? <Tabs.Content className="TabsContent" value="adminonly" forceMount>
                    <ProtectedComponent
                        requiredRole="admin"
                        fallback="Admin access required"
                    >
                        <Box p="4">
                            <Text>Admin Only Section</Text>
                        </Box>
                    </ProtectedComponent>
                </Tabs.Content> : null}
            </Box >

        </Tabs.Root>
    );
};



export default SideMainMenu;
