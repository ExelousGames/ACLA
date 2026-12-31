import React, { useState } from 'react';
import './MainDashboard.css';
import SideMainMenu from 'views/side-main-menu/side-main-menu';
import HeaderMenu from 'views/header-menu/header-menu';
import { DASHBOARD_TABS } from './dashboard-navigation';
import { OperationComponentRefProvider } from 'contexts/OperationComponentRefContext';
import DashboardAssistant from './DashboardAssistant';

const MainDashboard = () => {
    const [mainMenuTab, setMainMenuTab] = useState(DASHBOARD_TABS.LIVE_SESSION);
    return (
        <OperationComponentRefProvider>
            <div className="main-dashboard-container">
                <div className="main-dashboard-header">
                    <HeaderMenu />
                </div>

                <div className="main-dashboard-content">
                    <div className="main-dashboard-primary">
                        <SideMainMenu activeTab={mainMenuTab} onTabChange={setMainMenuTab} />
                    </div>
                    <DashboardAssistant activeDashboardTab={mainMenuTab} />
                </div>
            </div>
        </OperationComponentRefProvider>
    );
};

export default MainDashboard;
