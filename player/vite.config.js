import { defineConfig } from 'vite';
import { attachStudioMiddleware } from './server.mjs';

function studioApiPlugin() {
  return {
    name: 'video-upscaler-studio-api',
    configureServer(server) {
      attachStudioMiddleware(server.middlewares);
    },
    configurePreviewServer(server) {
      attachStudioMiddleware(server.middlewares);
    },
  };
}

export default defineConfig({
  plugins: [studioApiPlugin()],
});
