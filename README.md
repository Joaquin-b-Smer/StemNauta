# StemNauta by JoApps (Familia JoApps)

Aplicación **web** de la familia **JoApps** (como PDFNauta) que separa cualquier canción en **5 pistas fijas** con **Demucs** y le agrega un **metrónomo inteligente** con detección de tempo variable, compás y acentuación, usando **100% los recursos locales de tu equipo**.

> **Tu música nunca sale de tu equipo.** Todo el procesamiento es 100% local y offline. Ningún audio se sube a ningún servidor.

## Funcionalidades

1. **Separación fija en 5 pistas con Demucs (local)**:
   - Formatos soportados: **MP3, WAV, FLAC, M4A**.
   - **Siempre 5 pistas fijas**: **Voz**, **Batería**, **Bajo**, **Guitarra**, **Otros** (Piano, Sintetizadores, Efectos y todo lo demás).
   - Barra de progreso con tiempo estimado restante (ETA) y uso automático de **GPU** (CUDA / Apple MPS) o **CPU**.
   - La primera vez descarga el modelo Demucs una sola vez (~175 MB); luego funciona **100% offline**.

2. **Metrónomo Inteligente**:
   - Detección real de tempo con beat tracking, incluyendo **cambios de tempo** (no un BPM fijo).
   - Detección automática del **compás** (**4/4**, **3/4**, **6/8**) con cambio manual en tiempo real.
   - Pista **Click** integrada al mezclador (`Voz`, `Batería`, `Bajo`, `Guitarra`, `Otros`, `Click`).
   - **Sonidos del click**: **Palito**, **Campana en el 1**, **Shaker**.
   - **Acentuación del click**: **Acentuado** (tiempo 1 distinto), **Sin acentuación** (constante), **Solo tiempo 1**.
   - Activar / desactivar click y volumen independiente.

3. **Mezclador Multipista + Paneo Estéreo (L / R)**:
   - 6 canales: **Voz, Batería, Bajo, Guitarra, Otros, Click**.
   - Por canal: **Mute (M)**, **Solo (S)**, fader de **Volumen** y **Paneo L / R (-100 a +100)** con lectura (`Pan: L 40` / `Pan: Centro` / `Pan: R 70`) y botones rápidos (**Solo Izq.**, **Centro**, **Solo Der.**).
   - Botones rápidos: **Karaoke**, **Practicar Batería**, **Practicar Bajo**, **Practicar Guitarra** y **Mezcla completa**.
   - **Lo que escuchás en el mezclador es exactamente lo que descargás.**

4. **Descargas en WAV y MP3 Estéreo**:
   - **Opción A — Pistas individuales (ZIP)**: `voz`, `bateria`, `bajo`, `guitarra`, `otros`, `click_metronomo`, respetando volumen y paneo en estéreo.
   - **Opción B — Mezcla actual**: un solo archivo estéreo con exactamente Mute, Solo, volúmenes, paneo y Click aplicados, con **normalización automática** anti-saturación.

---

## Cómo iniciar la aplicación web local

```bash
# Modo desarrollo (Vite + motor local Demucs):
npm run dev
# Abrí http://localhost:5173 en tu navegador

# Modo producción (compila y sirve la web desde el servidor local):
npm start
# Abrí http://127.0.0.1:8765 en tu navegador
```
