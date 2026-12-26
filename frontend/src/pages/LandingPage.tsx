import React from 'react';
import { Link } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  Cpu,
  Eye,
  Globe,
  Leaf,
  Lock,
  Network,
  ScanLine,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import heroFarmImg from '@/assets/images/hero-farm.webp';
import macroLeafImg from '@/assets/images/macro-leaf.webp';

const SUPPORTED_CROPS = [
  'Apple',
  'Blueberry',
  'Cherry',
  'Corn (Maize)',
  'Grape',
  'Orange',
  'Peach',
  'Pepper (Bell)',
  'Potato',
  'Raspberry',
  'Soybean',
  'Squash',
  'Strawberry',
  'Tomato',
];

const PARTICLES = [
  { left: '10%', size: 8, delay: '0s', duration: '18s' },
  { left: '24%', size: 6, delay: '3s', duration: '22s' },
  { left: '42%', size: 10, delay: '7s', duration: '19s' },
  { left: '61%', size: 7, delay: '1s', duration: '24s' },
  { left: '78%', size: 9, delay: '5s', duration: '20s' },
  { left: '90%', size: 6, delay: '9s', duration: '25s' },
];

export const LandingPage: React.FC = () => {
  const { t, i18n } = useTranslation();

  const changeLang = (code: string) => {
    i18n.changeLanguage(code);
    localStorage.setItem('fg_lang', code);
  };

  return (
    <div className="min-h-screen bg-[#07130D] text-[#F8FAF5] overflow-x-hidden">
      {/* Top Navbar */}
      <header className="fixed top-0 inset-x-0 z-40 h-16 px-6 lg:px-12 flex items-center justify-between bg-[#07130D]/60 backdrop-blur-xl border-b border-emerald-500/15">
        <Link to="/" className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#10B981] to-[#052E16] text-[#A3E635]">
            <Leaf className="h-5 w-5" />
          </div>
          <span className="font-display text-lg font-bold tracking-tight">{t('brand')}</span>
        </Link>

        <nav className="hidden md:flex items-center gap-7 text-sm text-[#A7C4B5]">
          <a href="#features" className="hover:text-[#A3E635] transition-colors">Features</a>
          <a href="#crops" className="hover:text-[#A3E635] transition-colors">Crops</a>
          <a href="#explainability" className="hover:text-[#A3E635] transition-colors">Grad-CAM</a>
          <a href="#federated" className="hover:text-[#A3E635] transition-colors">Federated AI</a>
          <Link to="/encyclopedia" className="hover:text-[#A3E635] transition-colors">Encyclopedia</Link>
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center rounded-xl border border-emerald-500/20 bg-emerald-950/50 p-0.5 text-xs">
            <Globe className="h-3.5 w-3.5 mx-1.5 text-emerald-400" />
            {(['en', 'te', 'hi'] as const).map((code) => (
              <button
                key={code}
                onClick={() => changeLang(code)}
                className={`px-2 py-1 rounded-lg font-semibold ${
                  i18n.language === code ? 'bg-[#10B981] text-[#052E16]' : 'text-[#A7C4B5]'
                }`}
              >
                {code.toUpperCase()}
              </button>
            ))}
          </div>
          <Link to="/login" className="text-sm font-medium text-[#A7C4B5] hover:text-white transition-colors">
            {t('nav.login')}
          </Link>
          <Link to="/scanner" className="btn-primary !py-2 !px-4 !text-xs">
            {t('hero.ctaDetect')}
          </Link>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative min-h-[96vh] flex items-center pt-20 pb-16 overflow-hidden">
        <img
          src={heroFarmImg}
          alt="Lush emerald green agricultural crop rows at sunrise"
          className="absolute inset-0 w-full h-full object-cover object-center scale-[1.02]"
        />
        <div className="absolute inset-0 bg-gradient-to-r from-[#07130D]/95 via-[#052E16]/80 to-[#07130D]/55" />
        <div className="absolute inset-0 bg-gradient-to-t from-[#07130D] via-transparent to-[#07130D]/40" />

        {/* Subtle animated leaf particles */}
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          {PARTICLES.map((p, idx) => (
            <span
              key={idx}
              className="leaf-particle absolute -bottom-6 rounded-full bg-[#A3E635]/40 blur-[1px]"
              style={{
                left: p.left,
                width: p.size,
                height: p.size * 1.4,
                animationDelay: p.delay,
                animationDuration: p.duration,
              }}
            />
          ))}
        </div>

        <div className="relative z-10 max-w-7xl mx-auto px-6 lg:px-12 grid lg:grid-cols-12 gap-12 items-center">
          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7 }}
            className="lg:col-span-7 space-y-7"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-[#A3E635]/30 bg-[#052E16]/75 px-4 py-1.5 text-xs font-semibold text-[#A3E635] backdrop-blur-md">
              <Sparkles className="h-3.5 w-3.5" />
              {t('hero.badge')}
            </div>

            <h1 className="font-display text-4xl sm:text-5xl lg:text-6xl font-bold leading-[1.08] tracking-tight text-white">
              {t('hero.title')}
            </h1>

            <p className="text-base sm:text-lg text-[#D5E6DC] max-w-2xl leading-relaxed">
              {t('hero.subtitle')}
            </p>

            <div className="flex flex-wrap gap-4 pt-2">
              <Link to="/scanner" className="btn-primary !px-7 !py-3.5 !text-sm">
                <ScanLine className="h-4 w-4" />
                {t('hero.ctaDetect')}
              </Link>
              <Link to="/dashboard" className="btn-secondary !px-7 !py-3.5 !text-sm !text-white">
                {t('hero.ctaStart')}
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>

            <div className="grid grid-cols-3 gap-4 max-w-lg pt-4">
              {[
                { label: 'Crop Species', value: '14' },
                { label: 'Disease Classes', value: '38' },
                { label: 'Languages', value: 'EN / TE / HI' },
              ].map((stat) => (
                <div key={stat.label} className="rounded-xl border border-emerald-500/20 bg-[#040B07]/60 backdrop-blur-md p-3.5">
                  <div className="font-display text-xl font-bold text-[#A3E635]">{stat.value}</div>
                  <div className="text-xs text-[#A7C4B5]">{stat.label}</div>
                </div>
              ))}
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.8, delay: 0.15 }}
            className="hidden lg:block lg:col-span-5"
          >
            <div className="relative rounded-3xl overflow-hidden border border-emerald-400/25 shadow-2xl shadow-emerald-950/60 bg-[#052E16]/40 backdrop-blur-xl p-3">
              <img
                src={macroLeafImg}
                alt="Dew-covered healthy plant leaf showing crisp vein structure"
                className="w-full h-[360px] object-cover rounded-2xl"
              />
              <div className="p-4 flex items-center justify-between">
                <div>
                  <div className="text-xs uppercase tracking-wider text-emerald-300 font-semibold">
                    Architecture Pipeline
                  </div>
                  <div className="font-display font-semibold text-white">
                    MobileNetV2 • Grad-CAM • FedAvg
                  </div>
                </div>
                <span className="badge-healthy">224×224 RGB</span>
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Core Capabilities */}
      <section id="features" className="max-w-7xl mx-auto px-6 lg:px-12 py-20">
        <div className="text-center max-w-2xl mx-auto mb-14">
          <h2 className="font-display text-3xl sm:text-4xl font-bold text-white mb-3">
            End-to-End Agricultural Intelligence
          </h2>
          <p className="text-[#A7C4B5]">
            Built for scientific reproducibility — zero fabricated scores, genuine TensorFlow inference, and transparent model uncertainty handling.
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
          {[
            {
              icon: ScanLine,
              title: 'MobileNetV2 Diagnostics',
              desc: 'Two-stage transfer learning with single-pass preprocess_input normalization, blur/exposure screening, and uncertainty rejection.',
            },
            {
              icon: Eye,
              title: 'Authentic Grad-CAM',
              desc: 'Real GradientTape saliency maps over the final MobileNetV2 convolutional layer with adjustable overlay opacity and download.',
            },
            {
              icon: Network,
              title: 'Optional Federated Lab',
              desc: 'Weighted FedAvg simulation across 4 agricultural nodes, 10 rounds, IID or Dirichlet non-IID partitions, and live event streams.',
            },
            {
              icon: Lock,
              title: 'Privacy-First Design',
              desc: 'JWT + bcrypt RBAC, private image opt-in, instant local data deletion, PDF/CSV reports, and honest simulation disclosures.',
            },
          ].map(({ icon: Icon, title, desc }) => (
            <div key={title} className="glass-card-hover p-6 space-y-4">
              <div className="h-11 w-11 rounded-xl bg-emerald-500/15 border border-emerald-500/25 flex items-center justify-center text-[#A3E635]">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="font-display text-lg font-semibold text-white">{title}</h3>
              <p className="text-sm text-[#A7C4B5] leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Supported Crops */}
      <section id="crops" className="max-w-7xl mx-auto px-6 lg:px-12 py-14">
        <div className="glass-card p-8 lg:p-10">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
            <div>
              <h2 className="font-display text-2xl sm:text-3xl font-bold text-white">
                14 Supported Crops • 38 Classes
              </h2>
              <p className="text-sm text-[#A7C4B5] mt-1">
                Authoritative PlantVillage RGB taxonomy with curated university-extension knowledge profiles.
              </p>
            </div>
            <Link to="/encyclopedia" className="btn-secondary !text-xs !py-2 !text-white">
              Explore Encyclopedia <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="flex flex-wrap gap-2.5">
            {SUPPORTED_CROPS.map((crop) => (
              <Link
                key={crop}
                to={`/encyclopedia?crop=${encodeURIComponent(crop)}`}
                className="rounded-xl border border-emerald-500/20 bg-[#052E16]/50 px-4 py-2 text-sm font-medium text-[#D5E6DC] hover:border-[#A3E635]/50 hover:text-[#A3E635] transition-colors"
              >
                {crop}
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* Explainability & Federated Split */}
      <section id="explainability" className="max-w-7xl mx-auto px-6 lg:px-12 py-14 grid lg:grid-cols-2 gap-8">
        <div className="glass-card p-8 space-y-4">
          <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#A3E635]">
            <Eye className="h-4 w-4" /> Explainable AI
          </div>
          <h3 className="font-display text-2xl font-bold text-white">
            Transparent Predictions with Grad-CAM
          </h3>
          <p className="text-sm text-[#A7C4B5] leading-relaxed">
            Every diagnosis can be inspected with Gradient-weighted Class Activation Mapping directly from MobileNetV2’s final convolutional layer. Side-by-side comparison and opacity controls help researchers verify whether the network attends to leaf lesions rather than background noise.
          </p>
          <p className="text-xs text-amber-300/80 bg-amber-500/10 border border-amber-500/20 rounded-xl p-3">
            Note: Grad-CAM visualizes influential classification regions and is not a validated pixel-level segmentation of infected tissue.
          </p>
        </div>

        <div id="federated" className="glass-card p-8 space-y-4">
          <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-400">
            <Network className="h-4 w-4" /> Optional Extension
          </div>
          <h3 className="font-display text-2xl font-bold text-white">
            Multi-Client Weighted FedAvg Simulation
          </h3>
          <p className="text-sm text-[#A7C4B5] leading-relaxed">
            Single-client local training is the primary academic baseline. Researchers can additionally simulate 4 agricultural nodes training over 10 communication rounds with progressive fine-tuning after Round 5 and optional Dirichlet non-IID skew.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link to="/federated" className="btn-secondary !text-xs !py-2 !text-white">
              Open Federated Lab
            </Link>
            <Link to="/analytics" className="btn-secondary !text-xs !py-2 !text-white">
              View Model Analytics
            </Link>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-emerald-500/15 mt-16 py-10 px-6 lg:px-12">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-[#A7C4B5]">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[#10B981]" />
            <span>
              FloraGuard AI — Official Academic Project: <strong className="text-white">Plant Disease Detection Using MobileNetV2</strong>
            </span>
          </div>
          <div className="flex items-center gap-4">
            <Cpu className="h-3.5 w-3.5 text-emerald-400" />
            <span>Real metrics only • No fabricated results</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
