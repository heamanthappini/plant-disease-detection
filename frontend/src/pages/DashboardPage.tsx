import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  ScanLine,
  Sprout,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

interface DashboardData {
  total_scans: number;
  healthy_count: number;
  diseased_count: number;
  uncertain_count: number;
  recent_predictions: any[];
  top_diseases: { name: string; count: number }[];
  crop_distribution: { crop: string; count: number }[];
  daily_trends: { date: string; healthy: number; diseased: number }[];
  model_info: any;
  encyclopedia_count: number;
  authenticated: boolean;
}

export const DashboardPage: React.FC = () => {
  const { user } = useAuth();
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .get<DashboardData>('/api/dashboard')
      .then((res) => setData(res.data))
      .catch(() => setData(null))
      .finally(() => setLoading(false));
  }, [user]);

  if (loading) {
    return (
      <div className="space-y-6 animate-pulse">
        <div className="h-10 w-64 rounded-xl bg-emerald-500/10" />
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {[1, 2, 3, 4].map((k) => (
            <div key={k} className="h-28 rounded-2xl bg-emerald-500/10" />
          ))}
        </div>
      </div>
    );
  }

  const modelReady = data?.model_info?.status === 'ready';

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold">
            {user ? `Welcome, ${user.full_name.split(' ')[0]}` : 'Platform Overview'}
          </h1>
          <p className="text-sm text-[#3F624E] dark:text-[#A7C4B5]">
            Live database-backed plant health monitoring and model status.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <span className={modelReady ? 'badge-healthy' : 'badge-warn'}>
            <Cpu className="h-3.5 w-3.5" />
            {modelReady
              ? `Model Ready (${data?.model_info?.engine?.toUpperCase()})`
              : 'Model Not Trained'}
          </span>
          <Link to="/scanner" className="btn-primary !py-2 !px-4 !text-xs">
            <ScanLine className="h-4 w-4" /> New Leaf Scan
          </Link>
        </div>
      </div>

      {!user && (
        <div className="glass-card p-4 border-amber-500/30 bg-amber-500/5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <p className="text-sm text-amber-800 dark:text-amber-200">
            Sign in to persist your private scan history, view health trends, and download PDF reports.
          </p>
          <div className="flex gap-2">
            <Link to="/login" className="btn-secondary !py-1.5 !px-3 !text-xs">Sign In</Link>
            <Link to="/register" className="btn-primary !py-1.5 !px-3 !text-xs">Register</Link>
          </div>
        </div>
      )}

      {/* KPI Grid */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-5">
        {[
          { label: 'Total Scans', value: data?.total_scans ?? 0, icon: Activity, color: 'text-emerald-400' },
          { label: 'Healthy Detections', value: data?.healthy_count ?? 0, icon: CheckCircle2, color: 'text-[#16A34A]' },
          { label: 'Diseased Detections', value: data?.diseased_count ?? 0, icon: AlertTriangle, color: 'text-rose-400' },
          { label: 'Encyclopedia Classes', value: data?.encyclopedia_count ?? 38, icon: BookOpen, color: 'text-[#A3E635]' },
        ].map(({ label, value, icon: Icon, color }) => (
          <div key={label} className="glass-card p-5 flex items-start justify-between">
            <div>
              <div className="text-xs font-medium text-[#3F624E] dark:text-[#A7C4B5]">{label}</div>
              <div className="font-display text-3xl font-bold mt-2">{value}</div>
            </div>
            <div className={`p-2.5 rounded-xl bg-emerald-500/10 ${color}`}>
              <Icon className="h-5 w-5" />
            </div>
          </div>
        ))}
      </div>

      {/* Charts */}
      <div className="grid lg:grid-cols-2 gap-6">
        <div className="glass-card p-6">
          <h2 className="font-display text-lg font-semibold mb-4">Plant Health Trend</h2>
          {data && data.daily_trends.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data.daily_trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,185,129,0.12)" />
                  <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#07130D',
                      border: '1px solid rgba(16,185,129,0.3)',
                      borderRadius: '12px',
                    }}
                  />
                  <Area type="monotone" dataKey="healthy" stroke="#10B981" fill="#10B981" fillOpacity={0.25} />
                  <Area type="monotone" dataKey="diseased" stroke="#F43F5E" fill="#F43F5E" fillOpacity={0.2} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex flex-col items-center justify-center text-center text-sm text-[#A7C4B5] gap-2">
              <Sprout className="h-8 w-8 text-emerald-500/60" />
              <span>No scans recorded yet. Upload a leaf image in the Disease Scanner to populate trends.</span>
            </div>
          )}
        </div>

        <div className="glass-card p-6">
          <h2 className="font-display text-lg font-semibold mb-4">Most Detected Diseases</h2>
          {data && data.top_diseases.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.top_diseases} layout="vertical" margin={{ left: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,185,129,0.12)" />
                  <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <YAxis type="category" dataKey="name" width={140} tick={{ fontSize: 10, fill: '#A7C4B5' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#07130D',
                      border: '1px solid rgba(16,185,129,0.3)',
                      borderRadius: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#16A34A" radius={[0, 8, 8, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center text-sm text-[#A7C4B5]">
              Disease distribution appears here once diseased samples are scanned.
            </div>
          )}
        </div>
      </div>

      {/* Model Card & Recent Predictions */}
      <div className="grid lg:grid-cols-3 gap-6">
        <div className="glass-card p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold">Active Model Status</h2>
          <dl className="space-y-2 text-sm">
            <div className="flex justify-between">
              <dt className="text-[#A7C4B5]">Architecture</dt>
              <dd className="font-semibold">{data?.model_info?.architecture || 'MobileNetV2'}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#A7C4B5]">Status</dt>
              <dd className="font-semibold capitalize">{(data?.model_info?.status || 'model_not_trained').replace(/_/g, ' ')}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#A7C4B5]">Classes</dt>
              <dd className="font-mono">{data?.model_info?.num_classes || '—'}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#A7C4B5]">Input Size</dt>
              <dd className="font-mono">{data?.model_info?.image_size || 224}×{data?.model_info?.image_size || 224}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-[#A7C4B5]">Model Size</dt>
              <dd className="font-mono">{data?.model_info?.model_size_mb ? `${data.model_info.model_size_mb} MB` : '—'}</dd>
            </div>
          </dl>
          <div className="flex gap-2 pt-2">
            <Link to="/training" className="btn-secondary !text-xs !py-2 flex-1">Training Center</Link>
            <Link to="/analytics" className="btn-secondary !text-xs !py-2 flex-1">Analytics</Link>
          </div>
        </div>

        <div className="glass-card p-6 lg:col-span-2">
          <div className="flex items-center justify-between mb-4">
            <h2 className="font-display text-lg font-semibold">Recent Predictions</h2>
            <Link to="/history" className="text-xs font-semibold text-emerald-500 hover:underline">
              View All →
            </Link>
          </div>
          {data && data.recent_predictions.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="text-xs uppercase text-[#A7C4B5] border-b border-emerald-500/15">
                  <tr>
                    <th className="py-2 text-left">File</th>
                    <th className="py-2 text-left">Crop</th>
                    <th className="py-2 text-left">Condition</th>
                    <th className="py-2 text-right">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-emerald-500/10">
                  {data.recent_predictions.map((s) => (
                    <tr key={s.id}>
                      <td className="py-2.5 truncate max-w-[160px]">{s.original_filename}</td>
                      <td className="py-2.5">{s.prediction?.crop}</td>
                      <td className="py-2.5">
                        <span className={s.prediction?.is_healthy ? 'badge-healthy' : 'badge-diseased'}>
                          {s.prediction?.disease}
                        </span>
                      </td>
                      <td className="py-2.5 text-right font-mono">
                        {s.prediction ? `${(s.prediction.confidence * 100).toFixed(1)}%` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-10 text-center text-sm text-[#A7C4B5]">
              No prediction history available yet.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
