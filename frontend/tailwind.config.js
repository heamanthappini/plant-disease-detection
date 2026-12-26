/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        forest: {
          950: '#040B07',
          900: '#07130D',
          800: '#052E16',
          700: '#0A3E21',
          600: '#11532E',
        },
        emerald: {
          brand: '#10B981',
          agri: '#16A34A',
        },
        lime: {
          accent: '#A3E635',
        },
        earth: {
          500: '#795548',
          600: '#5D4037',
        },
        ivory: '#F8FAF5',
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', '"Inter"', 'system-ui', 'sans-serif'],
        display: ['"Space Grotesk"', '"Plus Jakarta Sans"', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      backgroundImage: {
        'radial-glow':
          'radial-gradient(ellipse at top, rgba(16, 185, 129, 0.16), transparent 60%)',
      },
    },
  },
  plugins: [],
};
