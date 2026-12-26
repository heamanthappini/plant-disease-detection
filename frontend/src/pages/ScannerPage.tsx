import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toast } from 'sonner';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  ExternalLink,
  Eye,
  FileDown,
  Layers,
  Loader2,
  ScanLine,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { api, extractErrorMessage } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

export const ScannerPage: React.FC = () => {
  const { t, i18n } = useTranslation();
  const { user } = useAuth();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [useTta, setUseTta] = useState(false);
  const [saveHistory, setSaveHistory] = useState(true);
  const [saveImage, setSaveImage] = useState(false);
  const [opacity, setOpacity] = useState(0.45);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [batchResults, setBatchResults] = useState<any[]>([]);
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    api.get('/api/model/info').then((r) => setModelInfo(r.data)).catch(() => {});
  }, []);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
      }
    };
  }, []);

  const addFiles = useCallback((incoming: FileList | File[]) => {
    const valid = Array.from(incoming).filter((f) =>
      ['image/jpeg', 'image/png', 'image/webp'].includes(f.type) ||
      /\.(jpg|jpeg|png|webp)$/i.test(f.name)
    );
    if (valid.length === 0) {
      toast.error('Please select JPG, JPEG, PNG, or WEBP image files.');
      return;
    }
    const nextFiles = [...files, ...valid].slice(0, 12);
    setFiles(nextFiles);
    setPreviews(nextFiles.map((f) => URL.createObjectURL(f)));
    setResult(null);
    setBatchResults([]);
  }, [files]);

  const removeFile = (idx: number) => {
    const next = files.filter((_, i) => i !== idx);
    setFiles(next);
    setPreviews(next.map((f) => URL.createObjectURL(f)));
    setSelectedIdx(Math.max(0, Math.min(selectedIdx, next.length - 1)));
    setResult(null);
  };

  const openCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
      streamRef.current = stream;
      setCameraOpen(true);
      setTimeout(() => {
        if (videoRef.current) videoRef.current.srcObject = stream;
      }, 100);
    } catch {
      toast.error('Camera permission denied or no camera available on this device.');
    }
  };

  const closeCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    setCameraOpen(false);
  };

  const capturePhoto = () => {
    if (!videoRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `camera_leaf_${Date.now()}.jpg`, { type: 'image/jpeg' });
      addFiles([file]);
      closeCamera();
      toast.success('Leaf photo captured!');
    }, 'image/jpeg', 0.92);
  };

  const analyze = async () => {
    if (files.length === 0) {
      toast.error('Please upload or capture a leaf image first.');
      return;
    }
    setLoading(true);
    setResult(null);
    setBatchResults([]);
    try {
      if (files.length === 1) {
        const fd = new FormData();
        fd.append('file', files[0]);
        fd.append('include_gradcam', String(includeGradcam));
        fd.append('use_tta', String(useTta));
        fd.append('gradcam_alpha', String(opacity));
        fd.append('save_to_history', String(saveHistory));
        fd.append('save_image', String(saveImage));
        fd.append('language', i18n.language || 'en');
        const { data } = await api.post('/api/predict', fd);
        setResult(data);
        if (data.status === 'model_not_trained') {
          toast.warning('Model not trained yet.');
        } else if (data.status === 'uncertain') {
          toast.warning('Low confidence or non-leaf screening alert.');
        } else {
          toast.success(`Detected: ${data.crop} — ${data.disease}`);
        }
      } else {
        const fd = new FormData();
        files.forEach((f) => fd.append('files', f));
        fd.append('save_to_history', String(saveHistory));
        fd.append('language', i18n.language || 'en');
        const { data } = await api.post('/api/predict/batch', fd);
        setBatchResults(data.results || []);
        toast.success(`Batch scan complete (${data.count} images).`);
      }
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Prediction request failed'));
    } finally {
      setLoading(false);
    }
  };

  const regenerateGradcam = async (newAlpha: number) => {
    setOpacity(newAlpha);
    if (!files[selectedIdx] || !result || result.status === 'model_not_trained') return;
    try {
      const fd = new FormData();
      fd.append('file', files[selectedIdx]);
      fd.append('class_index', String(result.predicted_class_index));
      fd.append('alpha', String(newAlpha));
      const { data } = await api.post('/api/explain', fd);
      if (data.status === 'ok') {
        setResult((prev: any) => ({ ...prev, gradcam: data }));
      }
    } catch {
      // keep previous heatmap
    }
  };

  const downloadBase64 = (dataUri: string, filename: string) => {
    const a = document.createElement('a');
    a.href = dataUri;
    a.download = filename;
    a.click();
  };

  const downloadPdfReport = async (scanId: number) => {
    try {
      const res = await api.get(`/api/reports/${scanId}`, { responseType: 'blob' });
      const url = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = url;
      a.download = `floraguard_report_${scanId}.pdf`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to download PDF report'));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold">{t('scanner.title')}</h1>
          <p className="text-sm text-[#3F624E] dark:text-[#A7C4B5]">{t('scanner.subtitle')}</p>
        </div>
        {modelInfo && (
          <span className={modelInfo.status === 'ready' ? 'badge-healthy' : 'badge-warn'}>
            {modelInfo.status === 'ready'
              ? `${modelInfo.architecture} • ${modelInfo.num_classes} classes • ${modelInfo.engine}`
              : t('common.modelNotTrained')}
          </span>
        )}
      </div>

      {modelInfo?.status === 'model_not_trained' && (
        <div className="glass-card p-4 border-amber-500/40 bg-amber-500/10 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="text-sm">
            <strong className="text-amber-300">Model not trained yet.</strong>{' '}
            FloraGuard AI never fabricates predictions. Run <code className="font-mono text-xs bg-black/30 px-1.5 py-0.5 rounded">python scripts/setup_project.py --download --prepare --train --evaluate</code> or use the AI Training Center to train MobileNetV2 first.
          </div>
        </div>
      )}

      <div className="grid lg:grid-cols-12 gap-6">
        {/* Upload Panel */}
        <div className="lg:col-span-5 space-y-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              addFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`glass-card p-8 border-2 border-dashed cursor-pointer text-center transition-all ${
              dragActive ? 'border-[#A3E635] bg-emerald-500/10' : 'border-emerald-500/30 hover:border-emerald-400/60'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              multiple
              className="hidden"
              onChange={(e) => e.target.files && addFiles(e.target.files)}
            />
            <div className="mx-auto h-14 w-14 rounded-2xl bg-emerald-500/15 flex items-center justify-center text-[#A3E635] mb-3">
              <Upload className="h-6 w-6" />
            </div>
            <p className="text-sm font-semibold">{t('scanner.dropHint')}</p>
            <p className="text-xs text-[#A7C4B5] mt-1">Up to 12 images • max 10 MB each • EXIF auto-corrected</p>
          </div>

          <div className="flex gap-3">
            <button onClick={openCamera} className="btn-secondary flex-1 !py-2.5">
              <Camera className="h-4 w-4" /> {t('scanner.camera')}
            </button>
            {files.length > 0 && (
              <button
                onClick={() => {
                  setFiles([]);
                  setPreviews([]);
                  setResult(null);
                  setBatchResults([]);
                }}
                className="btn-secondary !py-2.5 !px-3.5 text-rose-400 border-rose-500/30"
                title="Clear all images"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            )}
          </div>

          {/* Previews */}
          {previews.length > 0 && (
            <div className="glass-card p-4 space-y-3">
              <div className="text-xs font-semibold text-[#A7C4B5]">
                Selected Leaf Images ({previews.length})
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                {previews.map((src, i) => (
                  <div
                    key={i}
                    onClick={() => setSelectedIdx(i)}
                    className={`relative rounded-xl overflow-hidden aspect-square border-2 cursor-pointer ${
                      i === selectedIdx ? 'border-[#A3E635]' : 'border-transparent'
                    }`}
                  >
                    <img src={src} alt={files[i]?.name} className="w-full h-full object-cover" />
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        removeFile(i);
                      }}
                      className="absolute top-1 right-1 h-6 w-6 rounded-full bg-black/70 text-white flex items-center justify-center hover:bg-rose-600"
                      aria-label="Remove image"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Options */}
          <div className="glass-card p-5 space-y-3 text-sm">
            <label className="flex items-center justify-between cursor-pointer">
              <span className="flex items-center gap-2">
                <Eye className="h-4 w-4 text-emerald-400" /> {t('scanner.includeGradcam')}
              </span>
              <input
                type="checkbox"
                checked={includeGradcam}
                onChange={(e) => setIncludeGradcam(e.target.checked)}
                className="accent-[#10B981] h-4 w-4"
              />
            </label>
            <label className="flex items-center justify-between cursor-pointer">
              <span className="flex flex-col">
                <span>Test-Time Augmentation (5 Views)</span>
                <span className="text-[11px] text-[#A7C4B5]">Orig, flip, brightness, contrast, center crop</span>
              </span>
              <input
                type="checkbox"
                checked={useTta}
                onChange={(e) => setUseTta(e.target.checked)}
                className="accent-[#10B981] h-4 w-4"
              />
            </label>
            {user && (
              <>
                <label className="flex items-center justify-between cursor-pointer">
                  <span>{t('scanner.saveHistory')}</span>
                  <input
                    type="checkbox"
                    checked={saveHistory}
                    onChange={(e) => setSaveHistory(e.target.checked)}
                    className="accent-[#10B981] h-4 w-4"
                  />
                </label>
                <label className="flex items-center justify-between cursor-pointer">
                  <span>{t('scanner.saveImage')}</span>
                  <input
                    type="checkbox"
                    checked={saveImage}
                    onChange={(e) => setSaveImage(e.target.checked)}
                    className="accent-[#10B981] h-4 w-4"
                  />
                </label>
              </>
            )}

            <button
              onClick={analyze}
              disabled={loading || files.length === 0}
              className="btn-primary w-full py-3 mt-2"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanLine className="h-4 w-4" />}
              {loading ? 'Analyzing...' : files.length > 1 ? `Analyze Batch (${files.length})` : t('scanner.analyze')}
            </button>
          </div>
        </div>

        {/* Results Panel */}
        <div className="lg:col-span-7 space-y-5">
          {!result && batchResults.length === 0 && (
            <div className="glass-card p-12 text-center space-y-3">
              <Layers className="h-10 w-10 mx-auto text-emerald-500/60" />
              <h3 className="font-display text-lg font-semibold">Ready for Leaf Diagnostics</h3>
              <p className="text-sm text-[#A7C4B5] max-w-md mx-auto">
                Upload a clear, well-lit leaf photograph to run MobileNetV2 disease classification, quality screening, Top-3 probability ranking, and authentic Grad-CAM visual attribution.
              </p>
            </div>
          )}

          {result && result.status === 'model_not_trained' && (
            <div className="glass-card p-8 border-amber-500/40 space-y-2">
              <h3 className="font-display text-lg font-semibold text-amber-300">Model Not Trained</h3>
              <p className="text-sm text-[#A7C4B5]">{result.message}</p>
            </div>
          )}

          {result && result.status !== 'model_not_trained' && (
            <div className="space-y-5">
              {/* Primary Diagnosis Card */}
              <div className="glass-card p-6 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                      {result.crop}
                    </div>
                    <h2 className="font-display text-2xl sm:text-3xl font-bold mt-0.5">
                      {result.disease}
                    </h2>
                  </div>
                  <div className="flex items-center gap-2">
                    {result.is_uncertain ? (
                      <span className="badge-warn">
                        <AlertTriangle className="h-3.5 w-3.5" /> Uncertain
                      </span>
                    ) : result.is_healthy ? (
                      <span className="badge-healthy">
                        <CheckCircle2 className="h-3.5 w-3.5" /> Healthy
                      </span>
                    ) : (
                      <span className="badge-diseased">
                        <AlertTriangle className="h-3.5 w-3.5" /> Diseased
                      </span>
                    )}
                  </div>
                </div>

                {result.is_uncertain && (
                  <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3.5 text-sm text-amber-800 dark:text-amber-200">
                    {result.message || t('scanner.uncertainMsg')}
                  </div>
                )}

                {result.reliability_label && (
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span
                      className={
                        result.reliability_tier === 'very_high' || result.reliability_tier === 'high'
                          ? 'badge-healthy'
                          : result.reliability_tier === 'moderate'
                          ? 'badge-warn'
                          : 'badge-diseased'
                      }
                    >
                      Reliability: {result.reliability_label}
                    </span>
                    {result.calibration_applied && (
                      <span className="rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-mono text-emerald-300">
                        Temp-Scaled (T={result.temperature}) • Raw: {(result.confidence_raw * 100).toFixed(1)}%
                      </span>
                    )}
                    {result.tta?.enabled && (
                      <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-mono text-sky-300">
                        TTA {result.tta.num_views}v ({Math.round(result.tta.view_agreement * 100)}% agreement)
                      </span>
                    )}
                  </div>
                )}

                {result.is_smoke_test_model && (
                  <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 text-xs text-rose-300">
                    Warning: Prediction came from a lightweight smoke-test model, NOT a full benchmark MobileNetV2 run.
                  </div>
                )}

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3">
                    <div className="text-[#A7C4B5]">Confidence</div>
                    <div className="font-mono text-lg font-bold text-[#A3E635]">
                      {(result.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3">
                    <div className="text-[#A7C4B5]">Latency</div>
                    <div className="font-mono text-lg font-bold">{result.inference_time_ms} ms</div>
                  </div>
                  <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3">
                    <div className="text-[#A7C4B5]">Model</div>
                    <div className="font-mono text-xs font-semibold truncate mt-1">{result.model_version}</div>
                  </div>
                  <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3">
                    <div className="text-[#A7C4B5]">Entropy</div>
                    <div className="font-mono text-lg font-bold">{result.entropy}</div>
                  </div>
                </div>

                {/* Top 3 */}
                <div className="space-y-2">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#A7C4B5]">
                    Top-3 Predictions
                  </div>
                  {(result.top_predictions || []).map((p: any, i: number) => (
                    <div key={i} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span>{p.crop} — {p.disease}</span>
                        <span className="font-mono font-semibold">{(p.confidence * 100).toFixed(2)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-emerald-500/10 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${i === 0 ? 'bg-[#10B981]' : 'bg-emerald-700/60'}`}
                          style={{ width: `${Math.max(2, p.confidence * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Image Quality Screening */}
                {result.quality_check?.warnings?.length > 0 && (
                  <div className="rounded-xl bg-amber-500/10 border border-amber-500/25 p-3.5 text-xs space-y-1">
                    <div className="font-semibold text-amber-300">Image Quality Notes</div>
                    <ul className="list-disc pl-4 text-amber-200/90 space-y-0.5">
                      {result.quality_check.warnings.map((w: string, i: number) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Experimental Severity */}
                {result.severity_estimate && (
                  <div className="rounded-xl bg-emerald-500/5 border border-emerald-500/20 p-3.5 text-xs space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-emerald-300">
                        Experimental Severity Estimate
                      </span>
                      <span className="badge-warn !text-[10px]">Experimental</span>
                    </div>
                    <p>
                      Category: <strong>{result.severity_estimate.category || 'Unavailable'}</strong>
                      {result.severity_estimate.estimated_affected_area_pct !== null && (
                        <> • Approx. discolored area: <strong>{result.severity_estimate.estimated_affected_area_pct}%</strong></>
                      )}
                    </p>
                    <p className="text-[#A7C4B5]">{result.severity_estimate.limitation}</p>
                  </div>
                )}

                {result.scan_id && (
                  <button
                    type="button"
                    onClick={() => downloadPdfReport(result.scan_id)}
                    className="btn-secondary !py-2 !text-xs"
                  >
                    <FileDown className="h-4 w-4" /> Download Diagnostic PDF Report
                  </button>
                )}
              </div>

              {/* Authentic Grad-CAM Panel */}
              {result.gradcam && result.gradcam.status === 'ok' && (
                <div className="glass-card p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="font-display text-lg font-semibold">Grad-CAM Visual Explanation</h3>
                      <p className="text-xs text-[#A7C4B5]">
                        Layer: <code className="font-mono">{result.gradcam.target_layer}</code> • {result.gradcam.processing_time_ms} ms
                      </p>
                    </div>
                    <button
                      onClick={() => downloadBase64(result.gradcam.overlay_png_base64, 'floraguard_gradcam_overlay.png')}
                      className="btn-secondary !py-1.5 !px-3 !text-xs"
                    >
                      <Download className="h-3.5 w-3.5" /> Save Heatmap
                    </button>
                  </div>

                  <div className="grid sm:grid-cols-3 gap-3">
                    {[
                      { label: 'Original Leaf', src: result.gradcam.original_png_base64 },
                      { label: 'Grad-CAM Heatmap', src: result.gradcam.heatmap_png_base64 },
                      { label: 'Attribution Overlay', src: result.gradcam.overlay_png_base64 },
                    ].map((im) => (
                      <div key={im.label} className="space-y-1.5">
                        <img
                          src={im.src}
                          alt={im.label}
                          className="w-full aspect-square object-cover rounded-xl border border-emerald-500/20"
                        />
                        <div className="text-center text-xs text-[#A7C4B5]">{im.label}</div>
                      </div>
                    ))}
                  </div>

                  <label className="block space-y-1">
                    <div className="flex justify-between text-xs text-[#A7C4B5]">
                      <span>Overlay Opacity</span>
                      <span className="font-mono">{Math.round(opacity * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={opacity}
                      onChange={(e) => regenerateGradcam(parseFloat(e.target.value))}
                      className="w-full accent-[#10B981]"
                    />
                  </label>

                  <p className="text-xs text-[#A7C4B5] bg-black/20 rounded-xl p-3 border border-emerald-500/15">
                    {result.gradcam.disclaimer}
                  </p>
                </div>
              )}

              {/* Disease Guidance */}
              {result.disease_info && (
                <div className="glass-card p-6 space-y-4">
                  <h3 className="font-display text-lg font-semibold">
                    Agricultural Profile — {result.disease_info.disease}
                  </h3>
                  <p className="text-sm text-[#A7C4B5]">{result.disease_info.description}</p>
                  <div className="grid sm:grid-cols-2 gap-4 text-xs">
                    {[
                      { title: 'Symptoms', items: result.disease_info.symptoms },
                      { title: 'Likely Causes', items: result.disease_info.causes },
                      { title: 'Prevention', items: result.disease_info.prevention },
                      { title: 'General Management', items: result.disease_info.management },
                    ].map((sec) => (
                      <div key={sec.title} className="rounded-xl bg-emerald-500/5 border border-emerald-500/15 p-3.5 space-y-1.5">
                        <div className="font-semibold text-emerald-400">{sec.title}</div>
                        <ul className="list-disc pl-4 space-y-1 text-[#D5E6DC]">
                          {(sec.items || []).map((it: string, idx: number) => (
                            <li key={idx}>{it}</li>
                          ))}
                        </ul>
                      </div>
                    ))}
                  </div>
                  {result.disease_info.references?.length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {result.disease_info.references.map((ref: any, idx: number) => (
                        <a
                          key={idx}
                          href={ref.url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 text-xs text-[#A3E635] hover:underline"
                        >
                          <ExternalLink className="h-3.5 w-3.5" /> {ref.title}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Batch Results */}
          {batchResults.length > 0 && (
            <div className="glass-card p-6 space-y-4">
              <h3 className="font-display text-lg font-semibold">Batch Scan Results ({batchResults.length})</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="text-xs uppercase text-[#A7C4B5] border-b border-emerald-500/15">
                    <tr>
                      <th className="py-2 text-left">File</th>
                      <th className="py-2 text-left">Crop</th>
                      <th className="py-2 text-left">Prediction</th>
                      <th className="py-2 text-right">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-emerald-500/10">
                    {batchResults.map((r, idx) => (
                      <tr key={idx}>
                        <td className="py-2.5 truncate max-w-[160px]">{r.filename}</td>
                        <td className="py-2.5">{r.crop || '—'}</td>
                        <td className="py-2.5">
                          {r.status === 'model_not_trained' || r.status === 'error' ? (
                            <span className="badge-warn">{r.message}</span>
                          ) : (
                            <span className={r.is_healthy ? 'badge-healthy' : 'badge-diseased'}>{r.disease}</span>
                          )}
                        </td>
                        <td className="py-2.5 text-right font-mono">
                          {typeof r.confidence === 'number' ? `${(r.confidence * 100).toFixed(1)}%` : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Camera Capture Modal */}
      {cameraOpen && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="glass-card max-w-lg w-full p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="font-display font-semibold">Capture Leaf Photograph</h3>
              <button onClick={closeCamera} className="p-1.5 rounded-lg hover:bg-white/10">
                <X className="h-5 w-5" />
              </button>
            </div>
            <video ref={videoRef} autoPlay playsInline className="w-full rounded-xl bg-black aspect-video object-cover" />
            <div className="flex justify-end gap-3">
              <button onClick={closeCamera} className="btn-secondary">Cancel</button>
              <button onClick={capturePhoto} className="btn-primary">
                <Camera className="h-4 w-4" /> {t('scanner.capture')}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
