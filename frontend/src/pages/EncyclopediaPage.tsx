import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { BookOpen, ExternalLink, Search, X } from 'lucide-react';
import { api } from '@/services/api';

export const EncyclopediaPage: React.FC = () => {
  const { i18n } = useTranslation();
  const [params] = useSearchParams();
  const [items, setItems] = useState<any[]>([]);
  const [crops, setCrops] = useState<any[]>([]);
  const [search, setSearch] = useState('');
  const [cropFilter, setCropFilter] = useState(params.get('crop') || 'all');
  const [healthFilter, setHealthFilter] = useState<'all' | 'healthy' | 'diseased'>('all');
  const [selected, setSelected] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get('/api/crops').then((r) => setCrops(r.data)).catch(() => {});
  }, []);

  useEffect(() => {
    setLoading(true);
    const query: Record<string, string> = { language: i18n.language || 'en' };
    if (search.trim()) query.search = search.trim();
    if (cropFilter !== 'all') query.crop = cropFilter;
    if (healthFilter === 'healthy') query.healthy_only = 'true';
    if (healthFilter === 'diseased') query.healthy_only = 'false';

    api
      .get('/api/diseases', { params: query })
      .then((r) => setItems(r.data.items || []))
      .catch(() => setItems([]))
      .finally(() => setLoading(false));
  }, [search, cropFilter, healthFilter, i18n.language]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold">Disease Encyclopedia</h1>
        <p className="text-sm text-[#3F624E] dark:text-[#A7C4B5]">
          Searchable catalog of all 38 PlantVillage crop conditions grounded in university extension sources.
        </p>
      </div>

      {/* Filters */}
      <div className="glass-card p-4 grid sm:grid-cols-4 gap-3">
        <div className="sm:col-span-2 relative">
          <Search className="h-4 w-4 absolute left-3.5 top-3 text-emerald-400" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search crop, disease, or pathogen..."
            className="input-field pl-10"
          />
        </div>
        <select value={cropFilter} onChange={(e) => setCropFilter(e.target.value)} className="input-field">
          <option value="all">All Crops ({crops.length})</option>
          {crops.map((c) => (
            <option key={c.id} value={c.name}>{c.name}</option>
          ))}
        </select>
        <select value={healthFilter} onChange={(e) => setHealthFilter(e.target.value as any)} className="input-field">
          <option value="all">All Conditions</option>
          <option value="diseased">Diseased Only</option>
          <option value="healthy">Healthy Only</option>
        </select>
      </div>

      {loading ? (
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-5 animate-pulse">
          {[1, 2, 3, 4, 5, 6].map((i) => <div key={i} className="h-44 rounded-2xl bg-emerald-500/10" />)}
        </div>
      ) : items.length === 0 ? (
        <div className="glass-card p-12 text-center text-sm text-[#A7C4B5]">
          No disease records match your filters.
        </div>
      ) : (
        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
          {items.map((d) => (
            <button
              key={d.id}
              onClick={() => setSelected(d)}
              className="glass-card-hover p-5 text-left space-y-3 flex flex-col justify-between"
            >
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                    {d.crop_localized || d.crop}
                  </span>
                  <span className={d.is_healthy ? 'badge-healthy' : 'badge-diseased'}>
                    {d.is_healthy ? 'Healthy' : d.pathogen_type}
                  </span>
                </div>
                <h3 className="font-display text-lg font-semibold leading-snug">
                  {d.disease_localized || d.disease}
                </h3>
                {d.pathogen_name && (
                  <p className="text-xs italic text-[#A7C4B5]">{d.pathogen_name}</p>
                )}
                <p className="text-xs text-[#3F624E] dark:text-[#A7C4B5] line-clamp-3">
                  {d.description}
                </p>
              </div>
              <div className="text-xs font-semibold text-[#A3E635] flex items-center gap-1.5 pt-2">
                <BookOpen className="h-3.5 w-3.5" /> Read Full Profile →
              </div>
            </button>
          ))}
        </div>
      )}

      {/* Detail Modal */}
      {selected && (
        <div
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setSelected(null)}
        >
          <div
            className="glass-card max-w-2xl w-full max-h-[88vh] overflow-y-auto p-6 space-y-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  {selected.crop_localized || selected.crop} • {selected.pathogen_type}
                </div>
                <h2 className="font-display text-2xl font-bold mt-1">
                  {selected.disease_localized || selected.disease}
                </h2>
                {selected.pathogen_name && (
                  <p className="text-sm italic text-[#A7C4B5]">{selected.pathogen_name}</p>
                )}
              </div>
              <button onClick={() => setSelected(null)} className="p-2 rounded-xl hover:bg-white/10">
                <X className="h-5 w-5" />
              </button>
            </div>

            <p className="text-sm text-[#D5E6DC]">{selected.description}</p>

            {[
              { title: 'Common Symptoms', data: selected.symptoms },
              { title: 'Likely Causes', data: selected.causes },
              { title: 'Prevention Methods', data: selected.prevention },
              { title: 'General Management', data: selected.management },
            ].map((sec) =>
              sec.data?.length > 0 ? (
                <div key={sec.title} className="space-y-1.5">
                  <h4 className="text-sm font-semibold text-[#A3E635]">{sec.title}</h4>
                  <ul className="list-disc pl-5 text-sm text-[#D5E6DC] space-y-1">
                    {sec.data.map((it: string, i: number) => <li key={i}>{it}</li>)}
                  </ul>
                </div>
              ) : null
            )}

            {selected.references?.length > 0 && (
              <div className="border-t border-emerald-500/15 pt-4 space-y-1.5">
                <div className="text-xs font-semibold uppercase tracking-wider text-[#A7C4B5]">
                  Verified Agricultural References
                </div>
                {selected.references.map((r: any, i: number) => (
                  <a
                    key={i}
                    href={r.url}
                    target="_blank"
                    rel="noreferrer"
                    className="flex items-center gap-2 text-sm text-emerald-400 hover:underline"
                  >
                    <ExternalLink className="h-4 w-4" /> {r.title}
                  </a>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
