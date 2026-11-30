# StemNauta by JoApps (Familia JoApps)

Aplicación web **100% en el navegador (sin servidor backend)** que separa canciones en **5 pistas fijas** con **Demucs ONNX (WebAssembly)** y agrega **metrónomo inteligente**, **velocidad de práctica sin cambiar el tono** y **exportación WAV/MP3/ZIP estéreo**, usando exclusivamente la CPU/RAM del usuario.

> **Tu audio nunca sale de tu dispositivo. Se procesa en tu computadora.** Cero servidores, cero costos de backend, 100% estática para **Cloudflare Pages**.

## Cómo funciona la IA en el navegador

- Usa `onnxruntime-web` (WASM + SIMD + multithreading automático con `SharedArrayBuffer` cuando está disponible, con fallback seguro de 1 hilo) dentro de un **Web Worker** para no congelar la interfaz.
- **Modelo Demucs ONNX (`htdemucs_6s_fp16weights.onnx`, ~130 MB)**:
  - Por defecto se descarga automáticamente una única vez desde Hugging Face (`StemSplitio/htdemucs-6s-onnx`) con barra de progreso real y queda cacheado en **IndexedDB** para usos posteriores 100% offline.
  - Opcionalmente, podés alojar el archivo localmente en `public/models/demucs.onnx` (si existe, la app lo usa antes que el CDN).

## Desarrollo local

```bash
npm install
npm run dev
```

Abrí `http://localhost:5173`. No necesitás Python ni ningún servidor backend.

## Build estático para Cloudflare Pages

```bash
npm run build
```

- **Build command:** `npm run build`
- **Build output directory:** `dist`
- Incluye `public/_headers` (`Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: credentialless`) para habilitar multithreading WASM y descargas CORS desde Hugging Face, manteniendo todos los archivos estáticos por debajo del límite de 25 MiB de Cloudflare Pages.
