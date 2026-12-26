import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import { Save, Shield, Trash2 } from 'lucide-react';
import { api, extractErrorMessage } from '@/services/api';
import { useAuth } from '@/context/AuthContext';
import { useTheme } from '@/context/ThemeContext';

export const SettingsPage: React.FC = () => {
  const { i18n } = useTranslation();
  const { user, setUser } = useAuth();
  const { theme, setTheme } = useTheme();
  const [fullName, setFullName] = useState(user?.full_name || '');
  const [organization, setOrganization] = useState(user?.organization || '');
  const [saveDefault, setSaveDefault] = useState(user?.preferences?.save_images_by_default || false);
  const [language, setLanguage] = useState(i18n.language || 'en');
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');

  const handleChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newPassword.length < 8) {
      toast.error('New password must be at least 8 characters.');
      return;
    }
    try {
      await api.post('/api/auth/change-password', {
        current_password: currentPassword,
        new_password: newPassword,
      });
      setCurrentPassword('');
      setNewPassword('');
      toast.success('Password updated successfully.');
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to update password'));
    }
  };

  const savePrefs = async () => {
    i18n.changeLanguage(language);
    localStorage.setItem('fg_lang', language);
    if (!user) {
      toast.success('Local display preferences updated.');
      return;
    }
    try {
      await api.patch('/api/auth/profile', { full_name: fullName, organization });
      const { data } = await api.patch('/api/auth/preferences', {
        theme,
        language,
        save_images_by_default: saveDefault,
      });
      setUser(data);
      toast.success('Profile and preferences saved.');
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to save preferences'));
    }
  };

  const deleteMyData = async () => {
    if (!user) return;
    if (!window.confirm('Delete ALL your saved scans, private images, and reports permanently?')) return;
    try {
      const { data } = await api.delete('/api/auth/my-data');
      toast.success(`Deleted ${data.scans_deleted} scans and ${data.files_removed} files.`);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Deletion failed'));
    }
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold">Settings & Privacy</h1>
        <p className="text-sm text-[#A7C4B5]">Control theme, language, profile, and uploaded image privacy.</p>
      </div>

      <div className="glass-card p-6 space-y-5">
        <div className="grid sm:grid-cols-2 gap-4 text-sm">
          <label className="space-y-1">
            <span className="text-xs font-semibold text-[#A7C4B5]">Theme</span>
            <select value={theme} onChange={(e) => setTheme(e.target.value as 'dark' | 'light')} className="input-field">
              <option value="dark">Deep Forest Dark</option>
              <option value="light">Botanical Light</option>
            </select>
          </label>
          <label className="space-y-1">
            <span className="text-xs font-semibold text-[#A7C4B5]">Language</span>
            <select value={language} onChange={(e) => setLanguage(e.target.value)} className="input-field">
              <option value="en">English</option>
              <option value="te">తెలుగు (Telugu)</option>
              <option value="hi">हिन्दी (Hindi)</option>
            </select>
          </label>
        </div>

        {user && (
          <>
            <div className="grid sm:grid-cols-2 gap-4 text-sm pt-2 border-t border-emerald-500/15">
              <label className="space-y-1">
                <span className="text-xs font-semibold text-[#A7C4B5]">Full Name</span>
                <input value={fullName} onChange={(e) => setFullName(e.target.value)} className="input-field" />
              </label>
              <label className="space-y-1">
                <span className="text-xs font-semibold text-[#A7C4B5]">Organization</span>
                <input value={organization} onChange={(e) => setOrganization(e.target.value)} className="input-field" />
              </label>
            </div>

            <label className="flex items-center justify-between text-sm rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-4">
              <div>
                <div className="font-semibold">Save uploaded leaf images privately by default</div>
                <div className="text-xs text-[#A7C4B5]">
                  When off, predictions can be logged without retaining raw leaf photographs on disk.
                </div>
              </div>
              <input
                type="checkbox"
                checked={saveDefault}
                onChange={(e) => setSaveDefault(e.target.checked)}
                className="accent-[#10B981] h-4 w-4"
              />
            </label>
          </>
        )}

        <button onClick={savePrefs} className="btn-primary">
          <Save className="h-4 w-4" /> Save Preferences
        </button>
      </div>

      {user && (
        <form onSubmit={handleChangePassword} className="glass-card p-6 space-y-4">
          <h2 className="font-display text-lg font-semibold">Change Password</h2>
          <div className="grid sm:grid-cols-2 gap-4 text-sm">
            <label className="space-y-1">
              <span className="text-xs font-semibold text-[#A7C4B5]">Current Password</span>
              <input
                type="password"
                required
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                className="input-field"
              />
            </label>
            <label className="space-y-1">
              <span className="text-xs font-semibold text-[#A7C4B5]">New Password (min 8 chars)</span>
              <input
                type="password"
                required
                minLength={8}
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                className="input-field"
              />
            </label>
          </div>
          <button type="submit" className="btn-secondary !text-xs">Update Password</button>
        </form>
      )}

      {user && (
        <div className="glass-card p-6 border-rose-500/30 space-y-3">
          <div className="flex items-center gap-2 text-rose-400 font-semibold">
            <Shield className="h-5 w-5" /> Privacy & Local Data Erasure
          </div>
          <p className="text-xs text-[#A7C4B5]">
            Permanently remove every plant scan, Grad-CAM overlay, uploaded image, and generated PDF report linked to your account.
          </p>
          <button onClick={deleteMyData} className="btn-secondary !text-xs border-rose-500/40 text-rose-400 hover:bg-rose-500/10">
            <Trash2 className="h-4 w-4" /> Delete All My Data
          </button>
        </div>
      )}
    </div>
  );
};
