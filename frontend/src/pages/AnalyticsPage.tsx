import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Cpu, Gauge } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, artifactUrl } from '@/services/api';

export const AnalyticsPage: React.FC = () => {
  const [payload, setPayload] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .get('/api/model/metrics')
      .then((r) => setPayload(r.data))
      .catch(() => setPayload(null))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="glass-card p-12 animate-pulse text-center text-[#A7C4B5]">Loading model analytics...</div>;
  }

  if (!payload || payload.status === 'no_metrics' || !payload.metrics) {
    return (
      <div className="space-y-6">
        <h1 className="font-display text-2xl sm:text-3xl font-bold">Model Analytics</h1>
        <div className="glass-card p-12 text-center space-y-3">
          <Activity className="h-10 w-10 mx-auto text-emerald-500/60" />
          <h2 className="font-display text-xl font-semibold">No Measured Evaluation Metrics Yet</h2>
          <p className="text-sm text-[#A7C4B5] max-w-lg mx-auto">
            FloraGuard AI never displays hardcoded or fabricated benchmark numbers. Run{' '}
            <code className="font-mono text-xs bg-black/30 px-1.5 py-0.5 rounded">
              python scripts/evaluate_model.py
            </code>{' '}
            after training MobileNetV2 to inspect genuine test accuracy, confusion matrix, ROC-AUC, ECE calibration, and per-class F1 scores.
          </p>
        </div>
      </div>
    );
  }

  const m = payload.metrics;
  const cmName = payload.available_artifacts?.includes('confusion_matrix.png')
    ? 'confusion_matrix.png'
    : payload.available_artifacts?.includes('confusion_matrix_smoke.png')
    ? 'confusion_matrix_smoke.png'
    : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold">Model Analytics</h1>
          <p className="text-sm text-[#A7C4B5]">
            Genuine untouched test-set metrics ({m.test_samples} images, {m.num_classes} classes, {m.image_size}×{m.image_size}).
          </p>
        </div>
        {payload.is_smoke_test && (
          <span className="badge-warn">
            <AlertTriangle className="h-3.5 w-3.5" /> Smoke-Test Run (Not Official Benchmark)
          </span>
        )}
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {[
          { label: 'Test Accuracy', value: `${(m.accuracy * 100).toFixed(2)}%`, met: m.targets_met?.accuracy_gt_95 },
          { label: 'Macro Precision', value: `${(m.macro_precision * 100).toFixed(2)}%`, met: m.targets_met?.macro_precision_gt_95 },
          { label: 'Macro Recall', value: `${(m.macro_recall * 100).toFixed(2)}%`, met: m.targets_met?.macro_recall_gt_95 },
          { label: 'Macro F1', value: `${(m.macro_f1 * 100).toFixed(2)}%`, met: m.targets_met?.macro_f1_gt_95 },
          { label: 'Top-3 Accuracy', value: `${(m.top3_accuracy * 100).toFixed(2)}%`, met: null },
        ].map((k) => (
          <div key={k.label} className="glass-card p-5 space-y-1">
            <div className="text-xs text-[#A7C4B5] flex items-center justify-between">
              <span>{k.label}</span>
              {k.met === true && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />}
            </div>
            <div className="font-display text-2xl font-bold text-[#A3E635]">{k.value}</div>
          </div>
        ))}
      </div>

      <div className="grid sm:grid-cols-4 gap-4">
        <div className="glass-card p-4 flex items-center gap-3">
          <Gauge className="h-5 w-5 text-emerald-400" />
          <div>
            <div className="text-xs text-[#A7C4B5]">Calibration ECE</div>
            <div className="font-mono font-semibold">{m.calibration?.ece ?? '—'}</div>
          </div>
        </div>
        <div className="glass-card p-4 flex items-center gap-3">
          <Gauge className="h-5 w-5 text-emerald-400" />
          <div>
            <div className="text-xs text-[#A7C4B5]">Brier Score</div>
            <div className="font-mono font-semibold">{m.calibration?.brier_score ?? '—'}</div>
          </div>
        </div>
        <div className="glass-card p-4 flex items-center gap-3">
          <Cpu className="h-5 w-5 text-emerald-400" />
          <div>
            <div className="text-xs text-[#A7C4B5]">Single-Image Latency</div>
            <div className="font-mono font-semibold">{m.single_image_latency_ms} ms</div>
          </div>
        </div>
        <div className="glass-card p-4 flex items-center gap-3">
          <Activity className="h-5 w-5 text-emerald-400" />
          <div>
            <div className="text-xs text-[#A7C4B5]">ROC-AUC (OvR) / Size</div>
            <div className="font-mono font-semibold">
              {m.roc_auc_ovr_macro ?? 'N/A'} • {m.model_size_mb} MB
            </div>
          </div>
        </div>
      </div>

      {payload.training_history?.length > 0 && (
        <div className="grid lg:grid-cols-2 gap-6">
          <div className="glass-card p-6">
            <h2 className="font-display text-lg font-semibold mb-4">Training & Validation Accuracy</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={payload.training_history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,185,129,0.12)" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#07130D', border: '1px solid rgba(16,185,129,0.3)', borderRadius: 12 }} />
                  <Line type="monotone" dataKey="accuracy" stroke="#16A34A" strokeWidth={2} name="Train Acc" />
                  <Line type="monotone" dataKey="val_accuracy" stroke="#A3E635" strokeWidth={2} name="Val Acc" />
                  <Line type="monotone" dataKey="val_macro_f1" stroke="#38BDF8" strokeWidth={2} name="Val Macro F1" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="glass-card p-6">
            <h2 className="font-display text-lg font-semibold mb-4">Training & Validation Loss</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={payload.training_history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(16,185,129,0.12)" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#A7C4B5' }} />
                  <Tooltip contentStyle={{ backgroundColor: '#07130D', border: '1px solid rgba(16,185,129,0.3)', borderRadius: 12 }} />
                  <Line type="monotone" dataKey="loss" stroke="#F43F5E" strokeWidth={2} name="Train Loss" />
                  <Line type="monotone" dataKey="val_loss" stroke="#F59E0B" strokeWidth={2} name="Val Loss" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Model Comparison Table (Real Optimization Suite) */}
      {payload.optimization_comparison?.models?.length > 0 && (
        <div className="glass-card overflow-hidden">
          <div className="p-5 border-b border-emerald-500/15 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-lg font-semibold">Optimization Model Comparison</h2>
              <p className="text-xs text-[#A7C4B5]">
                Champion promoted strictly on held-out selection validation: <strong className="text-[#A3E635]">{payload.optimization_comparison.promoted_champion}</strong>
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-[#052E16] text-[#A3E635]">
                <tr>
                  <th className="py-2.5 px-4 text-left">Candidate</th>
                  <th className="py-2.5 px-3 text-right">Sel-Val Acc</th>
                  <th className="py-2.5 px-3 text-right">Test Acc</th>
                  <th className="py-2.5 px-3 text-right">Test Macro F1</th>
                  <th className="py-2.5 px-3 text-right">Cal ECE</th>
                  <th className="py-2.5 px-3 text-right">PlantDoc Test</th>
                  <th className="py-2.5 px-3 text-right">Temp T</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-emerald-500/10 font-mono">
                {payload.optimization_comparison.models
                  .filter((r: any) => r.test)
                  .map((row: any) => (
                    <tr
                      key={row.name}
                      className={row.name === payload.optimization_comparison.promoted_champion ? 'bg-emerald-500/10' : 'hover:bg-emerald-500/5'}
                    >
                      <td className="py-2.5 px-4 font-sans">
                        <div className="font-semibold text-white">{row.name}</div>
                        <div className="text-[11px] text-[#A7C4B5]">{row.description}</div>
                      </td>
                      <td className="py-2.5 px-3 text-right">{(row.sel_val.accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 text-right text-[#A3E635] font-semibold">{(row.test.accuracy * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 text-right">{(row.test.macro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-2.5 px-3 text-right">{row.sel_val_cal_ece?.toFixed(4) ?? '—'}</td>
                      <td className="py-2.5 px-3 text-right">
                        {row.plantdoc_test ? `${(row.plantdoc_test.accuracy * 100).toFixed(2)}%` : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right">{row.temperature?.toFixed(3) ?? '—'}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Temperature Calibration + 5-Tier Empirical Accuracy */}
      {payload.calibration && (
        <div className="grid lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 glass-card p-6 space-y-3">
            <h2 className="font-display text-lg font-semibold">Probability Calibration (Temperature Scaling)</h2>
            <div className="grid grid-cols-3 gap-3 text-xs font-mono">
              <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                <div className="text-[#A7C4B5] font-sans">Temperature T</div>
                <div className="text-lg font-bold text-[#A3E635]">{payload.calibration.temperature}</div>
              </div>
              <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                <div className="text-[#A7C4B5] font-sans">Test ECE (Raw → Cal)</div>
                <div className="font-bold mt-1">
                  {payload.calibration.test_ece_before?.toFixed(4)} → <span className="text-[#A3E635]">{payload.calibration.test_ece_after?.toFixed(4)}</span>
                </div>
              </div>
              <div className="rounded-xl bg-emerald-500/5 p-3 border border-emerald-500/15">
                <div className="text-[#A7C4B5] font-sans">Cal NLL (Raw → Cal)</div>
                <div className="font-bold mt-1">
                  {payload.calibration.cal_nll_before?.toFixed(4)} → <span className="text-[#A3E635]">{payload.calibration.cal_nll_after?.toFixed(4)}</span>
                </div>
              </div>
            </div>
            {payload.available_artifacts?.includes('calibration_curve.png') && (
              <div className="bg-white rounded-xl p-2">
                <img src={artifactUrl('calibration_curve.png')} alt="Reliability Diagram" className="mx-auto max-h-[340px]" />
              </div>
            )}
          </div>

          <div className="lg:col-span-6 glass-card p-6 space-y-4">
            <h2 className="font-display text-lg font-semibold">5-Tier Reliability Validation (Test Set)</h2>
            <table className="w-full text-xs">
              <thead className="text-[#A7C4B5] border-b border-emerald-500/15">
                <tr>
                  <th className="py-2 text-left">Tier</th>
                  <th className="py-2 text-left">Range</th>
                  <th className="py-2 text-right">Samples</th>
                  <th className="py-2 text-right">Empirical Acc</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-emerald-500/10 font-mono">
                {(payload.calibration.confidence_tiers_test || []).map((tier: any) => (
                  <tr key={tier.tier_key}>
                    <td className="py-2.5 font-sans font-medium">{tier.tier_label}</td>
                    <td className="py-2.5">{tier.range_label}</td>
                    <td className="py-2.5 text-right">{tier.count} ({tier.coverage_pct}%)</td>
                    <td className="py-2.5 text-right text-[#A3E635]">
                      {tier.empirical_accuracy !== null ? `${(tier.empirical_accuracy * 100).toFixed(2)}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {payload.tta_benchmark && (
              <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3.5 text-xs space-y-1.5">
                <div className="font-semibold text-emerald-400">
                  Test-Time Augmentation (TTA) Benchmark ({payload.tta_benchmark.sample_count} val imgs)
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono">
                  <div>Std: {(payload.tta_benchmark.standard.accuracy * 100).toFixed(1)}% ({payload.tta_benchmark.standard.avg_ms_per_image}ms)</div>
                  <div>5-view: {(payload.tta_benchmark.tta_5_views.accuracy * 100).toFixed(1)}% ({payload.tta_benchmark.tta_5_views.avg_ms_per_image}ms)</div>
                  <div>7-view: {(payload.tta_benchmark.tta_7_views.accuracy * 100).toFixed(1)}% ({payload.tta_benchmark.tta_7_views.avg_ms_per_image}ms)</div>
                </div>
              </div>
            )}

            {payload.label_noise_audit && (
              <div className="text-xs text-[#A7C4B5] bg-black/20 rounded-xl p-3 border border-emerald-500/15">
                <strong>Label-Noise Audit:</strong> {payload.label_noise_audit.high_loss_misclassified_count} high-loss training samples flagged for manual review (no labels silently altered).
              </div>
            )}
          </div>
        </div>
      )}

      {m.external_field_validation && (
        <div className="glass-card p-6 space-y-2 border-emerald-500/30">
          <h2 className="font-display text-lg font-semibold">External Field Validation ({m.external_field_validation.dataset})</h2>
          <div className="flex flex-wrap gap-6 text-sm font-mono">
            <span>Samples: {m.external_field_validation.sample_count}</span>
            <span>Accuracy: {(m.external_field_validation.accuracy * 100).toFixed(2)}%</span>
            <span>Macro F1: {(m.external_field_validation.macro_f1 * 100).toFixed(2)}%</span>
          </div>
          <p className="text-xs text-[#A7C4B5]">{m.external_field_validation.note}</p>
        </div>
      )}

      {cmName && (
        <div className="glass-card p-6 space-y-3">
          <h2 className="font-display text-lg font-semibold">Normalized Confusion Matrix</h2>
          <div className="bg-white rounded-xl p-3 overflow-auto">
            <img src={artifactUrl(cmName)} alt="Confusion Matrix" className="mx-auto max-h-[700px]" />
          </div>
        </div>
      )}

      {payload.classification_report?.length > 0 && (
        <div className="glass-card overflow-hidden">
          <div className="p-5 border-b border-emerald-500/15">
            <h2 className="font-display text-lg font-semibold">Per-Class Classification Report</h2>
          </div>
          <div className="overflow-x-auto max-h-[420px]">
            <table className="w-full text-xs font-mono">
              <thead className="sticky top-0 bg-[#052E16] text-[#A3E635]">
                <tr>
                  <th className="py-2.5 px-4 text-left">Class</th>
                  <th className="py-2.5 px-3 text-right">Precision</th>
                  <th className="py-2.5 px-3 text-right">Recall</th>
                  <th className="py-2.5 px-3 text-right">F1-Score</th>
                  <th className="py-2.5 px-3 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-emerald-500/10">
                {payload.classification_report.map((row: any, i: number) => (
                  <tr key={i} className="hover:bg-emerald-500/5">
                    <td className="py-2 px-4">{row.class_name}</td>
                    <td className="py-2 px-3 text-right">{parseFloat(row.precision || 0).toFixed(4)}</td>
                    <td className="py-2 px-3 text-right">{parseFloat(row.recall || 0).toFixed(4)}</td>
                    <td className="py-2 px-3 text-right">{parseFloat(row['f1-score'] || 0).toFixed(4)}</td>
                    <td className="py-2 px-3 text-right">{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
