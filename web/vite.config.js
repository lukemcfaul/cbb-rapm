import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// In dev, serve the Python-generated data files from ../site/data at /data.
// In prod, `npm run build` copies them into dist/data after the Vite build.
const DATA = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../site/data');
const MIME = { '.js': 'text/javascript', '.json': 'application/json', '.csv': 'text/csv' };
const serveSiteData = {
  name: 'serve-site-data',
  configureServer(server) {
    server.middlewares.use('/data', (req, res, next) => {
      const rel = decodeURIComponent((req.url || '').split('?')[0]);
      const p = path.join(DATA, rel);
      if (!p.startsWith(DATA) || !fs.existsSync(p) || !fs.statSync(p).isFile()) return next();
      res.setHeader('Content-Type', MIME[path.extname(p)] || 'application/octet-stream');
      fs.createReadStream(p).pipe(res);
    });
  },
};

export default defineConfig({
  base: './',
  plugins: [react(), serveSiteData],
});
