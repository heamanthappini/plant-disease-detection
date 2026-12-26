import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import { Leaf, Loader2, Lock, Mail, User as UserIcon } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { extractErrorMessage } from '@/services/api';
import heroFarmImg from '@/assets/images/hero-farm.webp';

export const LoginPage: React.FC = () => {
  const { t } = useTranslation();
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      await login(email, password);
      toast.success('Welcome back to FloraGuard AI!');
      navigate('/dashboard');
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Invalid credentials'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen grid lg:grid-cols-2 bg-[#07130D] text-[#F8FAF5]">
      <div className="hidden lg:block relative overflow-hidden">
        <img src={heroFarmImg} alt="Agricultural field" className="w-full h-full object-cover" />
        <div className="absolute inset-0 bg-gradient-to-t from-[#07130D] via-[#052E16]/70 to-[#07130D]/40 p-12 flex flex-col justify-between">
          <Link to="/" className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-[#10B981] text-[#052E16] flex items-center justify-center">
              <Leaf className="h-5 w-5" />
            </div>
            <span className="font-display text-xl font-bold">{t('brand')}</span>
          </Link>
          <div className="space-y-3 max-w-md">
            <h2 className="font-display text-3xl font-bold text-white">
              Precision Diagnostics & Transparent Agricultural AI.
            </h2>
            <p className="text-sm text-[#D5E6DC]">
              Manage private scan histories, generate PDF diagnostic reports, inspect Grad-CAM heatmaps, and monitor MobileNetV2 training runs.
            </p>
          </div>
        </div>
      </div>

      <div className="flex items-center justify-center p-6 sm:p-12">
        <form onSubmit={handleSubmit} className="glass-card w-full max-w-md p-8 space-y-6">
          <div className="space-y-1.5">
            <h1 className="font-display text-2xl font-bold text-white">{t('nav.login')}</h1>
            <p className="text-sm text-[#A7C4B5]">Access your FloraGuard AI workspace.</p>
          </div>

          <div className="space-y-4">
            <label className="block space-y-1.5">
              <span className="text-xs font-semibold text-[#A7C4B5]">Email Address</span>
              <div className="relative">
                <Mail className="h-4 w-4 absolute left-3.5 top-3 text-emerald-400" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="input-field pl-10"
                  placeholder="farmer@example.com"
                />
              </div>
            </label>

            <label className="block space-y-1.5">
              <span className="text-xs font-semibold text-[#A7C4B5]">Password</span>
              <div className="relative">
                <Lock className="h-4 w-4 absolute left-3.5 top-3 text-emerald-400" />
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="input-field pl-10"
                  placeholder="••••••••"
                />
              </div>
            </label>
          </div>

          <button type="submit" disabled={submitting} className="btn-primary w-full py-3">
            {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
            {t('nav.login')}
          </button>

          <p className="text-center text-xs text-[#A7C4B5]">
            New to FloraGuard AI?{' '}
            <Link to="/register" className="text-[#A3E635] font-semibold hover:underline">
              {t('nav.register')}
            </Link>
          </p>
          <p className="text-center text-xs text-[#A7C4B5]/70">
            <Link to="/scanner" className="hover:underline">Continue to Disease Scanner as guest →</Link>
          </p>
        </form>
      </div>
    </div>
  );
};

export const RegisterPage: React.FC = () => {
  const { t } = useTranslation();
  const { register } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({
    full_name: '',
    email: '',
    password: '',
    organization: '',
    role: 'farmer' as 'farmer' | 'researcher',
  });
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (form.password.length < 8) {
      toast.error('Password must be at least 8 characters.');
      return;
    }
    setSubmitting(true);
    try {
      await register(form);
      toast.success('Account created successfully!');
      navigate('/dashboard');
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Registration failed'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-6 bg-[#07130D] text-[#F8FAF5] relative overflow-hidden">
      <img src={heroFarmImg} alt="" className="absolute inset-0 w-full h-full object-cover opacity-20" />
      <form onSubmit={handleSubmit} className="relative z-10 glass-card w-full max-w-md p-8 space-y-5">
        <div className="flex items-center gap-3 mb-2">
          <div className="h-9 w-9 rounded-xl bg-[#10B981] text-[#052E16] flex items-center justify-center">
            <Leaf className="h-5 w-5" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold text-white">{t('nav.register')}</h1>
            <p className="text-xs text-[#A7C4B5]">Create your farmer or researcher workspace.</p>
          </div>
        </div>

        <label className="block space-y-1">
          <span className="text-xs font-semibold text-[#A7C4B5]">Full Name</span>
          <div className="relative">
            <UserIcon className="h-4 w-4 absolute left-3.5 top-3 text-emerald-400" />
            <input
              required
              value={form.full_name}
              onChange={(e) => setForm({ ...form, full_name: e.target.value })}
              className="input-field pl-10"
              placeholder="Dr. Ananya Rao"
            />
          </div>
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-semibold text-[#A7C4B5]">Email Address</span>
          <input
            type="email"
            required
            value={form.email}
            onChange={(e) => setForm({ ...form, email: e.target.value })}
            className="input-field"
            placeholder="name@university.edu"
          />
        </label>

        <label className="block space-y-1">
          <span className="text-xs font-semibold text-[#A7C4B5]">Password (min. 8 characters)</span>
          <input
            type="password"
            required
            minLength={8}
            value={form.password}
            onChange={(e) => setForm({ ...form, password: e.target.value })}
            className="input-field"
            placeholder="Create a strong password"
          />
        </label>

        <div className="grid grid-cols-2 gap-3">
          <label className="block space-y-1">
            <span className="text-xs font-semibold text-[#A7C4B5]">Account Role</span>
            <select
              value={form.role}
              onChange={(e) => setForm({ ...form, role: e.target.value as 'farmer' | 'researcher' })}
              className="input-field"
            >
              <option value="farmer">Farmer</option>
              <option value="researcher">Researcher</option>
            </select>
          </label>
          <label className="block space-y-1">
            <span className="text-xs font-semibold text-[#A7C4B5]">Organization</span>
            <input
              value={form.organization}
              onChange={(e) => setForm({ ...form, organization: e.target.value })}
              className="input-field"
              placeholder="Optional"
            />
          </label>
        </div>

        <button type="submit" disabled={submitting} className="btn-primary w-full py-3">
          {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
          {t('nav.register')}
        </button>

        <p className="text-center text-xs text-[#A7C4B5]">
          Already registered?{' '}
          <Link to="/login" className="text-[#A3E635] font-semibold hover:underline">
            {t('nav.login')}
          </Link>
        </p>
      </form>
    </div>
  );
};
