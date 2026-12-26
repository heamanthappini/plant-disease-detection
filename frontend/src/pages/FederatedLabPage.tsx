import React, { useEffect, useState } from 'react';
import { toast } from 'sonner';
import { Network, Play, ShieldAlert, Square } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, extractErrorMessage, WS_BASE_URL } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

export const FederatedLabPage: React.FC = () => {
  const { user } = useAuth();
  const canManage = user?.role === 'admin' || user?.role === 'researcher';

  const [status, setStatus] = useState<any>(null);
  const [clients, setClients] = useState<any[]>([]);
  const [metrics, setMetrics] = useState<any>(null);
  const [cfg, setCfg] = useState({
    num_clients: 4,
    num_rounds: 10,
    local_epochs: 2,
    partition_strategy: 'iid',
    dirichlet_alpha: 0.5,
    dropout_probability: 0.0,
    dp_noise_multiplier: 0.0,
    is_smoke_test: false,
  });

  const refresh = () => {
    api.get('/api/federated/status').then((r) => setStatus(r.data)).catch(() => {});
    api.get('/api/federated/clients').then((r) => setClients(r.data.clients || [])).catch(() => {});
    api.get('/api/federated/metrics').then((r) => setMetrics(r.data)).catch(() => {});
  };

  useEffect(() => {
    refresh();
    const ws = new WebSocket(`${WS_BASE_URL}/ws/federated`);
    ws.onmessage = () => refresh();
    const timer = setInterval(refresh, 5000);
    return () => {
      ws.close();
      clearInterval(timer);
    };
  }, []);

  const startFL = async () => {
    try {
      await api.post('/api/federated/start', cfg);
      toast.success('Federated Learning simulation started.');
      refresh();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to start federated run'));
    }
  };

  const cancelFL = async () => {
    try {
      await api.post('/api/federated/cancel');
      toast.info('Cancellation requested.');
      refresh();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to cancel'));
    }
  };

  const isRunning = status?.status === 'running';
  const rounds = metrics?.rounds || [];
  const clientPositions = [
    { x: 110, y: 80 },
    { x: 490, y: 80 },
    { x: 110, y: 260 },
    { x: 490, y: 260 },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold">Federated Learning Laboratory</h1>
          <p className="text-sm text-[#A7C4B5]">
            Optional extension — 4 simulated agricultural clients, Weighted FedAvg, progressive fine-tuning after Round 5.
          </p>
        </div>
        <span className={isRunning ? 'badge-healthy' : 'badge-warn'}>
          <Network className="h-3.5 w-3.5" />
          {isRunning ? `Running Round ${status?.job?.current_round || 0}/${status?.job?.total_rounds}` : 'Idle Simulation'}
        </span>
      </div>

      <div className="glass-card p-4 border-amber-500/30 bg-amber-500/5 flex items-start gap-3 text-xs text-amber-200/90">
        <ShieldAlert className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <strong>Local Simulation Disclosure:</strong>{' '}
          {status?.privacy_disclaimer ||
            'Runs all simulated clients on one machine. Raw images stay inside client partitions, but weight updates alone do not guarantee complete privacy without secure aggregation and calibrated differential privacy.'}
        </div>
      </div>

      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 glass-card p-6 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-lg font-semibold">FedAvg Aggregation Topology</h2>
            <span className="text-xs font-mono text-[#A7C4B5]">
              W = Σ(nₖ · Wₖ) / Σnₖ
            </span>
          </div>

          <svg viewBox="0 0 600 340" className="w-full h-auto rounded-xl bg-[#040B07]/70 border border-emerald-500/15">
            {clientPositions.map((pos, i) => {
              const c = clients[i];
              const active = c?.status === 'training' || c?.status === 'synced' || isRunning;
              return (
                <g key={i}>
                  <line
                    x1={pos.x}
                    y1={pos.y}
                    x2={300}
                    y2={170}
                    stroke={active ? '#10B981' : 'rgba(16,185,129,0.22)'}
                    strokeWidth={active ? 2.5 : 1.5}
                    strokeDasharray={isRunning ? '6 6' : undefined}
                  >
                    {isRunning && (
                      <animate attributeName="stroke-dashoffset" from="24" to="0" dur="1.2s" repeatCount="indefinite" />
                    )}
                  </line>
                </g>
              );
            })}

            <g transform="translate(300,170)">
              <circle r="48" fill="#052E16" stroke={isRunning ? '#A3E635' : '#10B981'} strokeWidth="2.5" />
              <text textAnchor="middle" y="-6" fill="#F8FAF5" fontSize="12" fontWeight="700">FedAvg</text>
              <text textAnchor="middle" y="10" fill="#A3E635" fontSize="10">Aggregator</text>
              <text textAnchor="middle" y="26" fill="#A7C4B5" fontSize="9">
                {rounds.length > 0 ? `Round ${rounds.length}` : 'Idle'}
              </text>
            </g>

            {clientPositions.map((pos, i) => {
              const c = clients[i] || { display_name: `Farm Node ${i + 1}`, sample_count: 0, status: 'idle' };
              const training = c.status === 'training';
              return (
                <g key={i} transform={`translate(${pos.x},${pos.y})`}>
                  <rect
                    x="-76"
                    y="-32"
                    width="152"
                    height="64"
                    rx="14"
                    fill="#07130D"
                    stroke={training ? '#A3E635' : 'rgba(16,185,129,0.35)'}
                    strokeWidth={training ? 2.5 : 1.5}
                  />
                  <text textAnchor="middle" y="-8" fill="#F8FAF5" fontSize="12" fontWeight="600">
                    {c.display_name}
                  </text>
                  <text textAnchor="middle" y="8" fill="#10B981" fontSize="10">
                    {c.sample_count > 0 ? `${c.sample_count.toLocaleString()} samples` : 'Awaiting partition'}
                  </text>
                  <text textAnchor="middle" y="23" fill="#A7C4B5" fontSize="9">
                    Status: {c.status}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="lg:col-span-5 glass-card p-6 space-y-4">
          <h2 className="font-display text-lg font-semibold">Simulation Parameters</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span>Clients</span>
              <input type="number" min={2} max={10} value={cfg.num_clients} onChange={(e) => setCfg({ ...cfg, num_clients: Number(e.target.value) })} className="input-field !py-2" />
            </label>
            <label className="space-y-1">
              <span>Rounds</span>
              <input type="number" min={1} max={50} value={cfg.num_rounds} onChange={(e) => setCfg({ ...cfg, num_rounds: Number(e.target.value) })} className="input-field !py-2" />
            </label>
            <label className="space-y-1">
              <span>Local Epochs</span>
              <input type="number" min={1} max={15} value={cfg.local_epochs} onChange={(e) => setCfg({ ...cfg, local_epochs: Number(e.target.value) })} className="input-field !py-2" />
            </label>
            <label className="space-y-1">
              <span>Partitioning</span>
              <select value={cfg.partition_strategy} onChange={(e) => setCfg({ ...cfg, partition_strategy: e.target.value })} className="input-field !py-2">
                <option value="iid">IID Stratified</option>
                <option value="non_iid">Dirichlet Non-IID</option>
              </select>
            </label>
            {cfg.partition_strategy === 'non_iid' && (
              <label className="space-y-1">
                <span>Dirichlet α</span>
                <input type="number" step="0.1" min="0.1" value={cfg.dirichlet_alpha} onChange={(e) => setCfg({ ...cfg, dirichlet_alpha: Number(e.target.value) })} className="input-field !py-2" />
              </label>
            )}
            <label className="space-y-1">
              <span>Dropout Prob</span>
              <input type="number" step="0.05" min="0" max="0.5" value={cfg.dropout_probability} onChange={(e) => setCfg({ ...cfg, dropout_probability: Number(e.target.value) })} className="input-field !py-2" />
            </label>
          </div>

          <label className="flex items-center justify-between text-xs">
            <span>Lightweight Smoke-Test Mode</span>
            <input type="checkbox" checked={cfg.is_smoke_test} onChange={(e) => setCfg({ ...cfg, is_smoke_test: e.target.checked })} className="accent-[#10B981]" />
          </label>

          <div className="flex gap-2">
            <button onClick={startFL} disabled={!canManage || isRunning} className="btn-primary flex-1 !py-2.5 !text-xs">
              <Play className="h-3.5 w-3.5" /> Start FedAvg Run
            </button>
            <button onClick={cancelFL} disabled={!canManage || !isRunning} className="btn-secondary !py-2.5 !px-3 !text-xs text-rose-400">
              <Square className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="text-xs text-[#A7C4B5] pt-2 border-t border-emerald-500/15 space-y-1">
            <div>Total Communication: <span className="font-mono text-white">{metrics?.total_communication_mb ?? 0} MB</span></div>
            <div>Completed Rounds: <span className="font-mono text-white">{rounds.length}</span></div>
          </div>
        </div>
      </div>

      <div className="glass-card p-6">
        <h2 className="font-display text-lg font-semibold mb-4">Global Round Convergence</h2>
        {rounds.length > 0 ? (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rounds}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,185,129,0.12)" />
                <XAxis dataKey="round" tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                <YAxis tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                <Tooltip contentStyle={{ backgroundColor: '#07130D', border: '1px solid rgba(16,185,129,0.3)', borderRadius: 12 }} />
                <Line type="monotone" dataKey="global_val_accuracy" stroke="#10B981" strokeWidth={2.5} name="Global Val Accuracy" />
                <Line type="monotone" dataKey="global_val_loss" stroke="#F59E0B" strokeWidth={2} name="Global Val Loss" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="py-10 text-center text-sm text-[#A7C4B5]">
            Idle — no federated rounds recorded yet. Real convergence curves appear here as rounds complete.
          </div>
        )}
      </div>
    </div>
  );
};
