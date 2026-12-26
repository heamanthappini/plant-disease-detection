import React, { createContext, useContext, useEffect, useState } from 'react';
import { api } from '@/services/api';
import i18n from '@/i18n';

export interface UserPreferences {
  theme: 'dark' | 'light';
  language: 'en' | 'te' | 'hi';
  save_images_by_default: boolean;
  reduced_motion: boolean;
}

export interface AuthUser {
  id: number;
  email: string;
  full_name: string;
  role: 'farmer' | 'researcher' | 'admin';
  organization?: string | null;
  is_active: boolean;
  preferences: UserPreferences;
  created_at: string;
}

interface AuthContextValue {
  user: AuthUser | null;
  token: string | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (payload: {
    email: string;
    full_name: string;
    password: string;
    organization?: string;
    role?: 'farmer' | 'researcher';
  }) => Promise<void>;
  logout: () => Promise<void>;
  refreshProfile: () => Promise<void>;
  setUser: React.Dispatch<React.SetStateAction<AuthUser | null>>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => localStorage.getItem('fg_token'));
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState<boolean>(Boolean(localStorage.getItem('fg_token')));

  const refreshProfile = async () => {
    const t = localStorage.getItem('fg_token');
    if (!t) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const { data } = await api.get<AuthUser>('/api/auth/profile');
      setUser(data);
      if (data.preferences?.language) {
        i18n.changeLanguage(data.preferences.language);
        localStorage.setItem('fg_lang', data.preferences.language);
      }
    } catch {
      localStorage.removeItem('fg_token');
      setToken(null);
      setUser(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshProfile();
  }, []);

  const login = async (email: string, password: string) => {
    const { data } = await api.post('/api/auth/login', { email, password });
    localStorage.setItem('fg_token', data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  };

  const register = async (payload: {
    email: string;
    full_name: string;
    password: string;
    organization?: string;
    role?: 'farmer' | 'researcher';
  }) => {
    const { data } = await api.post('/api/auth/register', payload);
    localStorage.setItem('fg_token', data.access_token);
    setToken(data.access_token);
    setUser(data.user);
  };

  const logout = async () => {
    try {
      if (token) await api.post('/api/auth/logout');
    } catch {
      // ignore network failure on logout
    }
    localStorage.removeItem('fg_token');
    setToken(null);
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, token, loading, login, register, logout, refreshProfile, setUser }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
