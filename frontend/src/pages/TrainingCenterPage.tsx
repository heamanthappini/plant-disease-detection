import React, { useEffect, useState } from 'react';
import { toast } from 'sonner';
import { Cpu, Database, Download, Play, RotateCcw, Square } from 'lucide-react';
import { api, extractErrorMessage, WS_BASE_URL } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

export const TrainingCenterPage: React.FC = () => {
  const { user } = useAuth();
  const canManage = user?.role === 'admin' || user?.role === 'researcher';

  const [datasets, setDatasets] = useState<any>(null);
  const [statusData, setStatusData] = useState<any>(null);
  const [cfg, setCfg] = useState({
    architecture: 'mobilenetv2',
    image_size: 224,
    batch_size: 32,
    stage1_epochs: 12,
    stage2_epochs: 25,
    stage1_lr: 0.001,
    stage2_lr: 0.00003,
    dropout_rate: 0.3,
    use_class_weights: true,
    is_smoke_test: false,
  });

  const refresh = () => {
    api.get('/api/datasets').then((r) => setDatasets(r.data)).catch(() => {});
    api.get('/api/training/status').then((r) => setStatusData(r.data)).catch(() => {});
  };

  useEffect(() => {
    refresh();
    const ws = new WebSocket(`${WS_BASE_URL}/ws/training`);
    ws.onmessage = () => refresh();
    const timer = setInterval(refresh, 5000);
    return () => {
      ws.close();
      clearInterval(timer);
    };
  }, []);

  const startTraining = async () => {
    try {
      await api.post('/api/training/start', cfg);
      toast.success('Centralized MobileNetV2 training started!');
      refresh();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to start training'));
    }
  };

  const cancelTraining = async () => {
    try {
      await api.post('/api/training/cancel');
      toast.info('Cancellation signal sent.');
      refresh();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Cancel failed'));
    }
  };

  const resumeTraining = async () => {
    try {
      await api.post('/api/training/resume');
      toast.success('Resuming training from checkpoint.');
      refresh();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'No resumable checkpoint available'));
    }
  };

  const triggerDownload = async (dataset: string) => {
    try {
      await api.post('/api/datasets/download', { dataset, source: 'github' });
      toast.success(`Background download started for ${dataset}.`);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Download failed to start'));
    }
  };

  const job = statusData?.job;
  const isRunning = statusData?.is_busy;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold">AI Training Center</h1>
        <p className="text-sm text-[#A7C4B5]">
          Single-client MobileNetV2 transfer learning (primary academic system), dataset management, and real epoch logs.
        </p>
      </div>

      <div className="grid md:grid-cols-3 gap-5">
        {(datasets?.datasets || []).map((ds: any) => (
          <div key={ds.id} className="glass-card p-5 space-y-3 flex flex-col justify-between">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <Database className="h-4 w-4 text-emerald-400" />
                <span className={ds.status === 'ready' ? 'badge-healthy' : 'badge-warn'}>
                  {ds.status.replace(/_/g, ' ')}
                </span>
              </div>
              <h3 className="font-display font-semibold">{ds.name}</h3>
              <p className="text-xs text-[#A7C4B5]">{ds.description}</p>
              <div className="text-xs font-mono text-emerald-300 pt-1">
                {ds.image_count.toLocaleString()} images • {ds.class_count} classes
              </div>
            </div>
            {canManage && ds.name.toLowerCase().includes('plantvillage') && (
              <button onClick={() => triggerDownload('plantvillage')} className="btn-secondary !py-1.5 !text-xs">
                <Download className="h-3.5 w-3.5" /> Download PlantVillage
              </button>
            )}
            {canManage && ds.name.toLowerCase().includes('plantdoc') && (
              <button onClick={() => triggerDownload('plantdoc')} className="btn-secondary !py-1.5 !text-xs">
                <Download className="h-3.5 w-3.5" /> Download PlantDoc
              </button>
            )}
          </div>
        ))}
      </div>

      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 glass-card p-6 space-y-4">
          <h2 className="font-display text-lg font-semibold flex items-center gap-2">
            <Cpu className="h-5 w-5 text-emerald-400" /> Training Configuration
          </h2>
          {!canManage && (
            <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3 text-xs text-amber-200">
              Sign in as a Researcher or Administrator to launch or cancel training jobs.
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span>Architecture</span>
              <select
                value={cfg.architecture}
                onChange={(e) => setCfg({ ...cfg, architecture: e.target.value })}
                className="input-field !py-2"
              >
                <option value="mobilenetv2">MobileNetV2 (Official)</option>
                <option value="efficientnetb0">EfficientNetB0</option>
                <option value="mobilenetv3small">MobileNetV3Small</option>
              </select>
            </label>
            <label className="space-y-1">
              <span>Image Size</span>
              <select
                value={cfg.image_size}
                onChange={(e) => setCfg({ ...cfg, image_size: Number(e.target.value) })}
                className="input-field !py-2"
              >
                <option value={224}>224 × 224 (Default)</option>
                <option value={128}>128 × 128 (Report Variant)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span>Stage 1 Epochs</span>
              <input
                type="number"
                value={cfg.stage1_epochs}
                onChange={(e) => setCfg({ ...cfg, stage1_epochs: Number(e.target.value) })}
                className="input-field !py-2"
              />
            </label>
            <label className="space-y-1">
              <span>Stage 2 Epochs</span>
              <input
                type="number"
                value={cfg.stage2_epochs}
                onChange={(e) => setCfg({ ...cfg, stage2_epochs: Number(e.target.value) })}
                className="input-field !py-2"
              />
            </label>
            <label className="space-y-1">
              <span>Batch Size</span>
              <input
                type="number"
                value={cfg.batch_size}
                onChange={(e) => setCfg({ ...cfg, batch_size: Number(e.target.value) })}
                className="input-field !py-2"
              />
            </label>
            <label className="space-y-1">
              <span>Dropout</span>
              <input
                type="number"
                step="0.05"
                min="0.1"
                max="0.6"
                value={cfg.dropout_rate}
                onChange={(e) => setCfg({ ...cfg, dropout_rate: Number(e.target.value) })}
                className="input-field !py-2"
              />
            </label>
          </div>

          <label className="flex items-center justify-between text-xs">
            <span>Class-Weighted Loss</span>
            <input
              type="checkbox"
              checked={cfg.use_class_weights}
              onChange={(e) => setCfg({ ...cfg, use_class_weights: e.target.checked })}
              className="accent-[#10B981]"
            />
          </label>
          <label className="flex items-center justify-between text-xs">
            <span>Lightweight Smoke-Test Mode</span>
            <input
              type="checkbox"
              checked={cfg.is_smoke_test}
              onChange={(e) => setCfg({ ...cfg, is_smoke_test: e.target.checked })}
              className="accent-[#10B981]"
            />
          </label>

          <div className="flex flex-wrap gap-2 pt-2">
            <button onClick={startTraining} disabled={!canManage || isRunning} className="btn-primary flex-1 !py-2.5 !text-xs">
              <Play className="h-3.5 w-3.5" /> Start Training
            </button>
            <button onClick={cancelTraining} disabled={!canManage || !isRunning} className="btn-secondary !py-2.5 !px-3 !text-xs text-rose-400">
              <Square className="h-3.5 w-3.5" />
            </button>
            <button onClick={resumeTraining} disabled={!canManage || isRunning} className="btn-secondary !py-2.5 !px-3 !text-xs" title="Resume from Stage 1 checkpoint">
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="lg:col-span-7 glass-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-lg font-semibold">Live Training Telemetry</h2>
            <span className={statusData?.status === 'running' ? 'badge-healthy' : 'badge-warn'}>
              {statusData?.status || 'idle'}
            </span>
          </div>

          {!job ? (
            <div className="py-12 text-center text-sm text-[#A7C4B5]">
              Idle — no training job has been started yet. CLI alternative:{' '}
              <code className="font-mono text-xs bg-black/30 px-1.5 py-0.5 rounded">
                python scripts/train_model.py
              </code>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-3 gap-3 text-xs">
                <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                  <div className="text-[#A7C4B5]">Stage</div>
                  <div className="font-mono font-semibold mt-0.5">{job.stage || '—'}</div>
                </div>
                <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                  <div className="text-[#A7C4B5]">Progress</div>
                  <div className="font-mono font-semibold mt-0.5">
                    {job.current_epoch} / {job.total_epochs}
                  </div>
                </div>
                <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                  <div className="text-[#A7C4B5]">Job ID</div>
                  <div className="font-mono font-semibold mt-0.5">#{job.id}</div>
                </div>
              </div>

              <div className="rounded-xl bg-[#040B07] border border-emerald-500/15 p-3 font-mono text-xs text-emerald-300/90 h-60 overflow-y-auto space-y-1">
                {(job.logs || []).map((line: string, i: number) => (
                  <div key={i}>{line}</div>
                ))}
              </div>
              {job.error_message && (
                <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-xl p-3">
                  {job.error_message}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
