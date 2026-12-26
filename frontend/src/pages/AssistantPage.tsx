import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Bot, ExternalLink, Loader2, Send, User } from 'lucide-react';
import { api } from '@/services/api';

interface Message {
  role: 'user' | 'assistant';
  text: string;
  references?: { title: string; url: string }[];
  disclaimer?: string;
}

const STARTER_PROMPTS = [
  'What is tomato early blight?',
  'How can I prevent potato late blight?',
  'What are common signs of apple scab?',
  'Why is my prediction confidence low?',
  'How does Grad-CAM work?',
];

export const AssistantPage: React.FC = () => {
  const { i18n } = useTranslation();
  const [messages, setMessages] = useState<Message[]>([
    {
      role: 'assistant',
      text: 'Welcome to the FloraGuard AI Agricultural Assistant! Ask about any of the 38 supported crop conditions, prevention practices, Grad-CAM, or why prediction confidence might be low. Answers are grounded strictly in curated university extension profiles — no external paid LLM API required.',
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);

  const send = async (queryText?: string) => {
    const q = (queryText ?? input).trim();
    if (!q) return;
    setInput('');
    setMessages((m) => [...m, { role: 'user', text: q }]);
    setLoading(true);
    try {
      const { data } = await api.post('/api/assistant', {
        query: q,
        language: i18n.language || 'en',
      });
      setMessages((m) => [
        ...m,
        {
          role: 'assistant',
          text: data.answer,
          references: data.references,
          disclaimer: data.disclaimer,
        },
      ]);
    } catch {
      setMessages((m) => [
        ...m,
        { role: 'assistant', text: 'Unable to reach the assistant endpoint right now.' },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5 max-w-4xl mx-auto">
      <div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold">Multilingual Agricultural Assistant</h1>
        <p className="text-sm text-[#A7C4B5]">
          Grounded in verified university extension records (English • Telugu • Hindi).
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {STARTER_PROMPTS.map((p) => (
          <button
            key={p}
            onClick={() => send(p)}
            className="text-xs rounded-full border border-emerald-500/25 bg-emerald-500/10 px-3.5 py-1.5 text-emerald-300 hover:bg-emerald-500/20 transition-colors"
          >
            {p}
          </button>
        ))}
      </div>

      <div className="glass-card p-5 h-[460px] overflow-y-auto space-y-4">
        {messages.map((msg, i) => (
          <div key={i} className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : ''}`}>
            {msg.role === 'assistant' && (
              <div className="h-8 w-8 shrink-0 rounded-xl bg-emerald-500/20 text-[#A3E635] flex items-center justify-center">
                <Bot className="h-4 w-4" />
              </div>
            )}
            <div
              className={`max-w-[82%] rounded-2xl px-4 py-3 text-sm whitespace-pre-line ${
                msg.role === 'user'
                  ? 'bg-[#10B981] text-[#052E16] font-medium'
                  : 'bg-[#052E16]/60 border border-emerald-500/20 text-[#F8FAF5]'
              }`}
            >
              {msg.text}
              {msg.references && msg.references.length > 0 && (
                <div className="mt-3 pt-2 border-t border-emerald-500/20 flex flex-wrap gap-3">
                  {msg.references.map((r, idx) => (
                    <a key={idx} href={r.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-xs text-[#A3E635] hover:underline">
                      <ExternalLink className="h-3 w-3" /> {r.title}
                    </a>
                  ))}
                </div>
              )}
              {msg.disclaimer && (
                <p className="mt-2 text-[11px] text-[#A7C4B5]/80 italic">{msg.disclaimer}</p>
              )}
            </div>
            {msg.role === 'user' && (
              <div className="h-8 w-8 shrink-0 rounded-xl bg-emerald-700/40 text-white flex items-center justify-center">
                <User className="h-4 w-4" />
              </div>
            )}
          </div>
        ))}
        {loading && (
          <div className="flex items-center gap-2 text-xs text-[#A7C4B5]">
            <Loader2 className="h-4 w-4 animate-spin text-emerald-400" /> Consulting verified disease catalog...
          </div>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
        className="flex gap-3"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about crop symptoms, prevention, or confidence scores..."
          className="input-field flex-1"
        />
        <button type="submit" disabled={loading || !input.trim()} className="btn-primary">
          <Send className="h-4 w-4" /> Ask
        </button>
      </form>
    </div>
  );
};
