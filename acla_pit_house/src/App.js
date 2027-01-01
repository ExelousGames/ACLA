import './App.css';
import React from 'react';
import LoginUser from 'views/login-user/login-user';
import RegisterUser from 'views/register-user/register-user';
import AuthProvider from "hooks/AuthProvider";
import { HashRouter as Router, Route, Routes, Navigate, Outlet } from "react-router-dom"
import PrivateRoute from "views/routers/PrivateRoute";
import MainDashboard from 'views/dashboard/MainDashboard'
import UserProfile from 'views/user-profile/user-profile'
import EnvironmentProvider from 'contexts/EnvironmentContext'
import DesktopGameProvider from 'contexts/DesktopGameContext'
import AiLabelsProvider from 'contexts/AiLabelsContext'
import CircuitMapsProvider from 'contexts/CircuitMapsContext'
import { useAuth } from 'hooks/AuthProvider'
import WindowFrame from 'components/window-frame/WindowFrame'

/* Redirects authenticated users away from public pages to dashboard */
const PublicRoute = ({ children }) => {
  const { token } = useAuth();
  if (token) return <Navigate to="/dashboard" />;
  return children;
};

const PostLoginProviders = () => (
  <AiLabelsProvider>
    <CircuitMapsProvider>
      <Outlet />
    </CircuitMapsProvider>
  </AiLabelsProvider>
);

function App() {
  const hasCustomWindowFrame = typeof window !== 'undefined'
    && Boolean(window.electronAPI?.windowControls);

  return (
    <div className={`App${hasCustomWindowFrame ? ' App--desktop' : ''}`}>
      <WindowFrame />
      <main className="App__viewport">
        <Router>
          <EnvironmentProvider>
            <DesktopGameProvider>
              <AuthProvider>
                <Routes>
                  <Route path="/" element={<PublicRoute><LoginUser /></PublicRoute>} />
                  <Route path="/login" element={<PublicRoute><LoginUser /></PublicRoute>} />
                  <Route path="/register" element={<PublicRoute><RegisterUser /></PublicRoute>} />
                  {/*The <PrivateRoute /> component serves as a guard for protecting  */}
                  <Route element={<PrivateRoute />}>
                    <Route element={<PostLoginProviders />}>
                      <Route path="/dashboard" element={<MainDashboard />} />
                      <Route path="/profile" element={<UserProfile />} />
                    </Route>
                  </Route>
                </Routes>
              </AuthProvider>
            </DesktopGameProvider>
          </EnvironmentProvider>
        </Router>
      </main>
    </div>
  );
}

export default App;
