import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Toaster } from 'sonner';
import { AuthProvider } from '@/context/AuthContext';
import { ThemeProvider } from '@/context/ThemeContext';
import { AppShell } from '@/components/Layout';
import { LandingPage } from '@/pages/LandingPage';
import { LoginPage, RegisterPage } from '@/pages/AuthPages';

const DashboardPage = lazy(() => import('@/pages/DashboardPage').then((m) => ({ default: m.DashboardPage })));
const ScannerPage = lazy(() => import('@/pages/ScannerPage').then((m) => ({ default: m.ScannerPage })));
const EncyclopediaPage = lazy(() => import('@/pages/EncyclopediaPage').then((m) => ({ default: m.EncyclopediaPage })));
const HistoryPage = lazy(() => import('@/pages/HistoryPage').then((m) => ({ default: m.HistoryPage })));
const AnalyticsPage = lazy(() => import('@/pages/AnalyticsPage').then((m) => ({ default: m.AnalyticsPage })));
const TrainingCenterPage = lazy(() => import('@/pages/TrainingCenterPage').then((m) => ({ default: m.TrainingCenterPage })));
const FederatedLabPage = lazy(() => import('@/pages/FederatedLabPage').then((m) => ({ default: m.FederatedLabPage })));
const AssistantPage = lazy(() => import('@/pages/AssistantPage').then((m) => ({ default: m.AssistantPage })));
const SettingsPage = lazy(() => import('@/pages/SettingsPage').then((m) => ({ default: m.SettingsPage })));
const AdminPage = lazy(() => import('@/pages/AdminPage').then((m) => ({ default: m.AdminPage })));

const PageLoader = () => (
  <div className="p-12 text-center text-sm text-emerald-400 animate-pulse">Loading module...</div>
);

const Wrapped: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <AppShell>
    <Suspense fallback={<PageLoader />}>{children}</Suspense>
  </AppShell>
);

export function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <BrowserRouter>
          <Toaster position="top-right" richColors theme="dark" />
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />
            <Route path="/dashboard" element={<Wrapped><DashboardPage /></Wrapped>} />
            <Route path="/scanner" element={<Wrapped><ScannerPage /></Wrapped>} />
            <Route path="/encyclopedia" element={<Wrapped><EncyclopediaPage /></Wrapped>} />
            <Route path="/history" element={<Wrapped><HistoryPage /></Wrapped>} />
            <Route path="/analytics" element={<Wrapped><AnalyticsPage /></Wrapped>} />
            <Route path="/training" element={<Wrapped><TrainingCenterPage /></Wrapped>} />
            <Route path="/federated" element={<Wrapped><FederatedLabPage /></Wrapped>} />
            <Route path="/assistant" element={<Wrapped><AssistantPage /></Wrapped>} />
            <Route path="/settings" element={<Wrapped><SettingsPage /></Wrapped>} />
            <Route path="/admin" element={<Wrapped><AdminPage /></Wrapped>} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </ThemeProvider>
  );
}

export default App;
