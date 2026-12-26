import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { toast } from 'sonner';
import { Download, FileDown, History, Search, Trash2 } from 'lucide-react';
import { api, extractErrorMessage } from '@/services/api';
import { useAuth } from '@/context/AuthContext';

export const HistoryPage: React.FC = () => {
  const { user } = useAuth();
  const [items, setItems] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [cropFilter, setCropFilter] = useState('');
  const [crops, setCrops] = useState<string[]>([]);
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.get('/api/crops').then((r) => setCrops((r.data || []).map((c: any) => c.name))).catch(() => {});
  }, []);

  const fetchHistory = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    try {
      const params: Record<string, string | number> = { page, page_size: 15 };
      if (search.trim()) params.search = search.trim();
      if (cropFilter) params.crop = cropFilter;
      if (dateFrom) params.date_from = dateFrom;
      if (dateTo) params.date_to = dateTo;
      if (statusFilter) params.status_filter = statusFilter;
      const { data } = await api.get('/api/history', { params });
      setItems(data.items || []);
      setTotal(data.total || 0);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Failed to load history'));
    } finally {
      setLoading(false);
    }
  }, [user, page, search, cropFilter, dateFrom, dateTo, statusFilter]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleDelete = async (id: number) => {
    try {
      await api.delete(`/api/history/${id}`);
      toast.success('Scan record deleted.');
      fetchHistory();
    } catch (err) {
      toast.error(extractErrorMessage(err, 'Delete failed'));
    }
  };

  const handleCsvExport = async () => {
    try {
      const res = await api.get('/api/history/export', { responseType: 'blob' });
      const url = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'floraguard_history.csv';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'CSV export failed'));
    }
  };

  const handlePdfDownload = async (scanId: number) => {
    try {
      const res = await api.get(`/api/reports/${scanId}`, { responseType: 'blob' });
      const url = URL.createObjectURL(res.data);
      const a = document.createElement('a');
      a.href = url;
      a.download = `floraguard_report_${scanId}.pdf`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } catch (err) {
      toast.error(extractErrorMessage(err, 'PDF download failed'));
    }
  };

  if (!user) {
    return (
      <div className="glass-card p-12 text-center space-y-4">
        <History className="h-10 w-10 mx-auto text-emerald-400" />
        <h2 className="font-display text-2xl font-bold">Sign In to View Detection History</h2>
        <p className="text-sm text-[#A7C4B5] max-w-md mx-auto">
          Detection records are isolated per user account for privacy.
        </p>
        <Link to="/login" className="btn-primary">Sign In</Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold">Detection History</h1>
          <p className="text-sm text-[#A7C4B5]">{total} total saved scan records.</p>
        </div>
        <button onClick={handleCsvExport} className="btn-secondary !py-2 !text-xs">
          <Download className="h-4 w-4" /> Export CSV
        </button>
      </div>

      <div className="glass-card p-4 grid sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="lg:col-span-2 relative">
          <Search className="h-4 w-4 absolute left-3.5 top-3 text-emerald-400" />
          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search filename, crop, or disease..."
            className="input-field pl-10"
          />
        </div>
        <select
          value={cropFilter}
          onChange={(e) => {
            setCropFilter(e.target.value);
            setPage(1);
          }}
          className="input-field"
        >
          <option value="">All Crops</option>
          {crops.map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>
        <select
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(1);
          }}
          className="input-field"
        >
          <option value="">All Statuses</option>
          <option value="healthy">Healthy</option>
          <option value="diseased">Diseased</option>
          <option value="uncertain">Uncertain</option>
        </select>
        <div className="flex gap-2">
          <input
            type="date"
            aria-label="From date"
            value={dateFrom}
            onChange={(e) => {
              setDateFrom(e.target.value);
              setPage(1);
            }}
            className="input-field !px-2.5 text-xs"
          />
          <input
            type="date"
            aria-label="To date"
            value={dateTo}
            onChange={(e) => {
              setDateTo(e.target.value);
              setPage(1);
            }}
            className="input-field !px-2.5 text-xs"
          />
        </div>
      </div>

      <div className="glass-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-xs uppercase text-[#A7C4B5] bg-emerald-500/5 border-b border-emerald-500/15">
              <tr>
                <th className="py-3 px-4 text-left">Date</th>
                <th className="py-3 px-4 text-left">File</th>
                <th className="py-3 px-4 text-left">Crop</th>
                <th className="py-3 px-4 text-left">Condition</th>
                <th className="py-3 px-4 text-right">Confidence</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-emerald-500/10">
              {loading ? (
                <tr><td colSpan={6} className="py-10 text-center text-[#A7C4B5]">Loading...</td></tr>
              ) : items.length === 0 ? (
                <tr><td colSpan={6} className="py-10 text-center text-[#A7C4B5]">No scans found.</td></tr>
              ) : (
                items.map((s) => (
                  <tr key={s.id} className="hover:bg-emerald-500/5">
                    <td className="py-3 px-4 text-xs text-[#A7C4B5] whitespace-nowrap">
                      {new Date(s.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 px-4 truncate max-w-[160px]">{s.original_filename}</td>
                    <td className="py-3 px-4">{s.prediction?.crop}</td>
                    <td className="py-3 px-4">
                      <span className={s.prediction?.is_uncertain ? 'badge-warn' : s.prediction?.is_healthy ? 'badge-healthy' : 'badge-diseased'}>
                        {s.prediction?.disease}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right font-mono">
                      {s.prediction ? `${(s.prediction.confidence * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handlePdfDownload(s.id)}
                          className="p-1.5 rounded-lg hover:bg-emerald-500/15 text-emerald-400"
                          title="Download PDF Report"
                        >
                          <FileDown className="h-4 w-4" />
                        </button>
                        <button
                          onClick={() => handleDelete(s.id)}
                          className="p-1.5 rounded-lg hover:bg-rose-500/15 text-rose-400"
                          title="Delete scan"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        {total > 15 && (
          <div className="flex items-center justify-between px-4 py-3 border-t border-emerald-500/15 text-xs">
            <span>Page {page} of {Math.ceil(total / 15)}</span>
            <div className="flex gap-2">
              <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="btn-secondary !py-1 !px-3">Prev</button>
              <button disabled={page * 15 >= total} onClick={() => setPage((p) => p + 1)} className="btn-secondary !py-1 !px-3">Next</button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
