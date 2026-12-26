import React, { useState } from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import {
  Activity,
  BookOpen,
  Cpu,
  Globe,
  History,
  LayoutDashboard,
  Leaf,
  LogOut,
  Menu,
  MessageSquare,
  Moon,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  ScanLine,
  Settings,
  ShieldCheck,
  Sun,
  X,
} from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { useTheme } from '@/context/ThemeContext';

const LANGS = [
  { code: 'en', label: 'EN' },
  { code: 'te', label: 'తె' },
  { code: 'hi', label: 'हि' },
];

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { t, i18n } = useTranslation();
  const { user, logout } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const navigate = useNavigate();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const navItems = [
    { to: '/dashboard', icon: LayoutDashboard, label: t('nav.dashboard') },
    { to: '/scanner', icon: ScanLine, label: t('nav.scanner') },
    { to: '/encyclopedia', icon: BookOpen, label: t('nav.encyclopedia') },
    { to: '/history', icon: History, label: t('nav.history') },
    { to: '/analytics', icon: Activity, label: t('nav.analytics') },
    { to: '/training', icon: Cpu, label: t('nav.training') },
    { to: '/federated', icon: Network, label: t('nav.federated') },
    { to: '/assistant', icon: MessageSquare, label: t('nav.assistant') },
    { to: '/settings', icon: Settings, label: t('nav.settings') },
  ];

  if (user?.role === 'admin') {
    navItems.push({ to: '/admin', icon: ShieldCheck, label: t('nav.admin') });
  }

  const handleLangChange = (code: string) => {
    i18n.changeLanguage(code);
    localStorage.setItem('fg_lang', code);
  };

  const handleLogout = async () => {
    await logout();
    navigate('/');
  };

  const SidebarBody = () => (
    <div className="flex h-full flex-col">
      <Link
        to="/"
        onClick={() => setMobileOpen(false)}
        className="flex items-center gap-3 px-4 py-5 border-b border-emerald-500/15"
      >
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#10B981] to-[#052E16] text-[#A3E635] shadow-md shadow-emerald-950/40">
          <Leaf className="h-5 w-5" />
        </div>
        {!collapsed && (
          <div className="overflow-hidden">
            <div className="font-display text-base font-bold tracking-tight truncate">
              {t('brand')}
            </div>
            <div className="text-[11px] text-emerald-700 dark:text-emerald-300/80 truncate">
              MobileNetV2 • XAI
            </div>
          </div>
        )}
      </Link>

      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
        {navItems.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                isActive
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-[#A3E635] border border-emerald-500/30 shadow-sm'
                  : 'text-[#3F624E] dark:text-[#A7C4B5] hover:bg-emerald-500/10 hover:text-[#052E16] dark:hover:text-[#F8FAF5] border border-transparent'
              }`
            }
            title={collapsed ? label : undefined}
          >
            <Icon className="h-4 w-4 shrink-0" />
            {!collapsed && <span className="truncate">{label}</span>}
          </NavLink>
        ))}
      </nav>

      <div className="p-3 border-t border-emerald-500/15 space-y-2">
        {user ? (
          <div className="flex items-center gap-2.5 rounded-xl bg-emerald-500/10 px-3 py-2">
            <div className="h-8 w-8 shrink-0 rounded-full bg-emerald-600/30 border border-emerald-500/40 flex items-center justify-center text-xs font-bold uppercase text-emerald-700 dark:text-[#A3E635]">
              {user.full_name.slice(0, 2)}
            </div>
            {!collapsed && (
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold truncate">{user.full_name}</div>
                <div className="text-[11px] capitalize text-emerald-700 dark:text-emerald-300/75">
                  {user.role}
                </div>
              </div>
            )}
            {!collapsed && (
              <button
                onClick={handleLogout}
                className="p-1.5 rounded-lg hover:bg-rose-500/15 text-rose-500"
                title={t('nav.logout')}
                aria-label="Sign out"
              >
                <LogOut className="h-4 w-4" />
              </button>
            )}
          </div>
        ) : (
          !collapsed && (
            <div className="grid grid-cols-2 gap-2">
              <Link to="/login" className="btn-secondary !py-2 !px-2 !text-xs">
                {t('nav.login')}
              </Link>
              <Link to="/register" className="btn-primary !py-2 !px-2 !text-xs">
                {t('nav.register')}
              </Link>
            </div>
          )
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-[#F8FAF5] dark:bg-[#07130D] text-[#052E16] dark:text-[#F8FAF5]">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:flex flex-col shrink-0 border-r border-emerald-500/15 bg-white/80 dark:bg-[#040B07]/90 backdrop-blur-xl transition-all duration-200 sticky top-0 h-screen ${
          collapsed ? 'w-[72px]' : 'w-64'
        }`}
      >
        <SidebarBody />
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="fixed inset-0 bg-black/60 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-64 max-w-[80vw] bg-[#F8FAF5] dark:bg-[#040B07] border-r border-emerald-500/20 h-full">
            <button
              onClick={() => setMobileOpen(false)}
              className="absolute top-4 right-3 p-1.5 rounded-lg hover:bg-emerald-500/15"
              aria-label="Close navigation menu"
            >
              <X className="h-5 w-5" />
            </button>
            <SidebarBody />
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 h-16 px-4 lg:px-6 flex items-center justify-between border-b border-emerald-500/15 bg-[#F8FAF5]/85 dark:bg-[#07130D]/80 backdrop-blur-xl">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 rounded-xl hover:bg-emerald-500/10"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <button
              onClick={() => setCollapsed((c) => !c)}
              className="hidden lg:inline-flex p-2 rounded-xl hover:bg-emerald-500/10 text-[#3F624E] dark:text-[#A7C4B5]"
              aria-label="Toggle sidebar"
            >
              {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
            </button>
            <span className="hidden sm:inline-block text-xs font-medium text-[#3F624E] dark:text-[#A7C4B5]">
              {t('tagline')}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {/* Language Switcher */}
            <div className="flex items-center rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-0.5">
              <Globe className="h-3.5 w-3.5 mx-1.5 text-emerald-600 dark:text-emerald-400" />
              {LANGS.map((l) => (
                <button
                  key={l.code}
                  onClick={() => handleLangChange(l.code)}
                  className={`px-2 py-1 rounded-lg text-xs font-semibold transition-colors ${
                    i18n.language === l.code
                      ? 'bg-[#10B981] text-[#052E16]'
                      : 'text-[#3F624E] dark:text-[#A7C4B5] hover:text-emerald-400'
                  }`}
                >
                  {l.label}
                </button>
              ))}
            </div>

            {/* Theme Toggle */}
            <button
              onClick={toggleTheme}
              className="p-2 rounded-xl border border-emerald-500/20 bg-emerald-500/5 hover:bg-emerald-500/15 transition-colors"
              aria-label="Toggle theme"
              title="Toggle light / dark theme"
            >
              {theme === 'dark' ? (
                <Sun className="h-4 w-4 text-[#A3E635]" />
              ) : (
                <Moon className="h-4 w-4 text-[#052E16]" />
              )}
            </button>

            <Link to="/scanner" className="hidden sm:inline-flex btn-primary !py-2 !px-3.5 !text-xs">
              <ScanLine className="h-3.5 w-3.5" />
              {t('hero.ctaDetect')}
            </Link>
          </div>
        </header>

        <main className="flex-1 p-4 md:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
};
