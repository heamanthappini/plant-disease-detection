import React, { useEffect, useState } from 'react';
import { toast } from 'sonner';
import { Cpu, Server, ShieldCheck, Users } from 'lucide-react';
import { api, extractErrorMessage } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

export const AdminPage: React.FC = () => {
  const { user } = useAuth();
  const [users, setUsers] = useState<any[]>([]);
  const [health, setHealth] = useState<any>(null);
  const [logs, setLogs] = useState<any[]>([]);
  const [models, setModels] = useState<any>(null);

  const loadAll = () => {
    api.get('/api/admin/users').then((r) => setUsers(r.data)).catch(() => {});
    api.get('/api/admin/system-health').then((r) => setHealth(r.data)).catch(() => {});
    api.get('/api/admin/audit-logs').then((r) => setLogs(r.data)).catch(() => {});
    api.get('/api/admin/models').then((r) => setModels(r.data)).catch(() => {});
  };

  useEffect(() => {
    if (user?.role === 'admin') loadAll();
  }, [user]);

  const activateModel = async (path: string) => {
    try {
      await api.post('/api/admin/models/activate', { model_path: path });
      toast.success('Active inference model updated.');
      loadAll();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Model activation failed'));
    }
  };

  if (user?.role !== 'admin') {
    return (
      <div className="glass-card p-12 text-center space-y-3">
        <ShieldCheck className="h-10 w-10 mx-auto text-rose-400" />
        <h2 className="font-display text-xl font-bold">Administrator Access Required</h2>
        <p className="text-sm text-[#A7C4B5]">Sign in with an administrator account to manage users, models, and audit logs.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <h1 className="font-display text-2xl sm:text-3xl font-bold">Admin Panel</h1>

      {health && (
        <div className="grid sm:grid-cols-4 gap-4">
          <div className="glass-card p-4">
            <div className="text-xs text-[#A7C4B5] flex items-center gap-1.5"><Cpu className="h-3.5 w-3.5" /> CPU Usage</div>
            <div className="font-display text-2xl font-bold mt-1">{health.cpu_percent}%</div>
          </div>
          <div className="glass-card p-4">
            <div className="text-xs text-[#A7C4B5] flex items-center gap-1.5"><Server className="h-3.5 w-3.5" /> RAM Used</div>
            <div className="font-display text-2xl font-bold mt-1">{health.memory_used_percent}%</div>
          </div>
          <div className="glass-card p-4">
            <div className="text-xs text-[#A7C4B5]">Disk Free</div>
            <div className="font-display text-2xl font-bold mt-1">{health.disk_free_gb} GB</div>
          </div>
          <div className="glass-card p-4">
            <div className="text-xs text-[#A7C4B5] flex items-center gap-1.5"><Users className="h-3.5 w-3.5" /> Users / Scans</div>
            <div className="font-display text-2xl font-bold mt-1">
              {health.database_counts.users} / {health.database_counts.scans}
            </div>
          </div>
        </div>
      )}

      <div className="glass-card p-6 space-y-3">
        <h2 className="font-display text-lg font-semibold">Registered Model Artifacts</h2>
        {(models?.models || []).length === 0 ? (
          <p className="text-sm text-[#A7C4B5]">No model files found in models/ yet.</p>
        ) : (
          <div className="space-y-2">
            {models.models.map((m: any) => (
              <div key={m.path} className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3 text-sm">
                <div>
                  <div className="font-mono font-semibold">{m.name}</div>
                  <div className="text-xs text-[#A7C4B5]">{m.format.toUpperCase()} • {m.size_mb} MB</div>
                </div>
                <button onClick={() => activateModel(m.path)} className="btn-secondary !py-1.5 !px-3 !text-xs">
                  Activate
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="glass-card overflow-hidden">
        <div className="p-5 border-b border-emerald-500/15">
          <h2 className="font-display text-lg font-semibold">Users ({users.length})</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-xs uppercase text-[#A7C4B5] bg-emerald-500/5">
              <tr>
                <th className="py-2.5 px-4 text-left">Name</th>
                <th className="py-2.5 px-4 text-left">Email</th>
                <th className="py-2.5 px-4 text-left">Role</th>
                <th className="py-2.5 px-4 text-right">Scans</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-emerald-500/10">
              {users.map((u) => (
                <tr key={u.id}>
                  <td className="py-2.5 px-4">{u.full_name}</td>
                  <td className="py-2.5 px-4 font-mono text-xs">{u.email}</td>
                  <td className="py-2.5 px-4 capitalize">{u.role}</td>
                  <td className="py-2.5 px-4 text-right">{u.scan_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="glass-card p-6 space-y-3">
        <h2 className="font-display text-lg font-semibold">Recent Audit Logs</h2>
        <div className="max-h-64 overflow-y-auto space-y-1.5 font-mono text-xs">
          {logs.map((l) => (
            <div key={l.id} className="flex justify-between gap-4 border-b border-emerald-500/10 py-1.5">
              <span className="text-emerald-300">{l.action}</span>
              <span className="text-[#A7C4B5]">{new Date(l.created_at).toLocaleString()}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
