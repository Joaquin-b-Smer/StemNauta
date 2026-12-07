import * as React from "react";
import type { TrackId } from "@/types/stemnauta";
import {
  applyRouteSeoToHead,
  getRoutePath,
  isWebHttpRuntime,
  resolveRouteFromPath,
  SEO_ROUTES,
  type SeoRouteDef,
} from "@/lib/seo";

export type Language = "es" | "en";

const STORAGE_KEY = "stemnauta-lang";

const es = {
  navbar: {
    backToJoApps: "Volver a JoApps",
    tagline: "Separador de 5 pistas y metrónomo inteligente 100% local",
    localBadge: "100% Local",
    engineTitlePrefix: "Motor local detectado",
    languageAria: "Seleccionar idioma",
    switchToLight: "Cambiar a modo claro",
    switchToDark: "Cambiar a modo oscuro",
    bannerStrong: "Tu música nunca sale de tu equipo.",
    bannerMiddle:
      "Todo el procesamiento Demucs (GPU WebGPU + CPU), beat tracking, compás y mezcla se ejecuta",
    bannerHighlight: "100% local en tu navegador",
    bannerAfter: "sin instalar nada y sin subir ningún audio a servidores.",
    dismissBanner: "Ocultar aviso",
  },
  footer: {
    privacyStrong: "Tu música nunca sale de tu equipo.",
    privacyText:
      "Separación en 5 pistas con Demucs usando tu GPU (WebGPU) + CPU en el navegador, detección dinámica de tempo y compás, velocidad de práctica sin cambiar el tono y exportación WAV/MP3 estéreo 100% local.",
    badgeLocal: "Procesamiento 100% Local",
    badgeEngine: "GPU WebGPU + CPU • 5 Pistas + Click",
    freeTag: "100% Gratuita",
  },
  hero: {
    pillWeb: "Familia JoApps • 100% Web sin instalar nada (GPU + CPU)",
    pillDesktop: "App de Escritorio • Motor C++ Nativo (GPU + CPU AVX2)",
    titleBefore: "Separá tu canción en",
    titleHighlight: "5 pistas reales",
    titleAfter: "con metrónomo inteligente",
    descStrong: "Tu música nunca sale de tu equipo.",
    descRest:
      "Separá Voz, Batería, Bajo, Guitarra y Otros (Piano, sintes y efectos) con Demucs acelerado en tu GPU (WebGPU) + CPU en el navegador, detectá tempo variable y compás (4/4, 3/4, 6/8), practicá a otra velocidad sin cambiar el tono y descargá el ZIP o tu mezcla exacta.",
    badgePrivacy: "Tu música nunca sale de tu equipo",
    badgeNoInstall: "Sin instalar nada • Sin servidor",
    badgeDesktop: "App de Escritorio • Motor C++ Nativo",
    detectingDevice: "Detectando GPU/CPU...",
    winCtaTitle: "¿Querés procesar aún más rápido en tu PC o laptop?",
    winCtaDesc:
      "La app instalable de Windows usa motor nativo C++ AVX2 + GPU (hasta 2×–3× más rápida en laptops y PCs, 100% offline y sin instalar Python).",
    winCtaBtn: "Descargar para Windows",
    fixedStemsTitle: "Separación fija en 5 pistas + Metrónomo Click",
    stemsChips: [
      "Voz",
      "Batería",
      "Bajo",
      "Guitarra",
      "Otros (Piano, sintes, FX)",
      "Click inteligente",
    ],
    resourcesLabel: "Recursos de tu equipo:",
    modeAutoGpu: "GPU WebGPU + CPU",
    modeAutoCpu: "Automático (CPU)",
    modeCpuOnly: "Solo CPU",
    threadSingular: "hilo",
    threadPlural: "hilos",
    gpuDetectedPrefix: "GPU detectada:",
    gpuDetectedSuffix: "núcleos) — separación rápida en 1 sola pasada.",
    cpuFallbackDescPrefix: "Usando CPU local con",
    cpuFallbackDescSuffix: "WASM SIMD (respaldo automático si no hay WebGPU).",
    speedLabel: "Velocidad:",
    speedFast: "Rápido",
    speedStudio: "Estudio",
    turboLabel: "Turbo GPU+CPU:",
    turboTitle:
      "Procesa distintos bloques en tu GPU y CPU al mismo tiempo (+30% a +45% más rápido en canciones de >25s)",
    modelCached: "Modelo Demucs guardado en caché local • Listo 100% offline",
    modelFirstTimeBefore: "Primera vez: descarga única del modelo Demucs (~",
    modelFirstTimeAfter: "MB), luego queda guardado en tu equipo",
    wasmBlocked:
      "Tu navegador no soporta WebAssembly (WASM). Actualizá Chrome, Edge, Firefox o Safari para usar StemNauta.",
    startBtnProcessing: "Procesando en tu equipo...",
    startBtnIdle: "Separar en 5 pistas y detectar metrónomo",
    demoBtn: "Probar ahora con audio de ejemplo corto (8 seg • 120 BPM)",
    cancelledErr: "Separación cancelada.",
    genericSepErr: "Ocurrió un error al separar el audio en tu navegador.",
    steps: [
      {
        step: "Paso 1",
        title: "Subí tu canción",
        desc: "Compatible con MP3, WAV, FLAC y M4A. Tu música nunca sale de tu equipo.",
      },
      {
        step: "Paso 2",
        title: "GPU WebGPU + CPU",
        desc: "Demucs 6s optimizado para WebGPU separa las 5 pistas en una sola pasada local.",
      },
      {
        step: "Paso 3",
        title: "Mezclar + Click + Pan",
        desc: "Tempo variable por zonas, modo tema viejo, TAP manual, velocidad sin alterar tono y Pan L/R.",
      },
      {
        step: "Paso 4",
        title: "Descargar ZIP o Mezcla",
        desc: "Exportá las 5 pistas + Click en ZIP o tu mezcla normalizada en WAV o MP3 estéreo.",
      },
    ],
    mixerSummaryDone: "5 pistas separadas en tu equipo en",
    mixerSummaryMetronome: "Metrónomo:",
    mixerSummaryStandard: "Detección automática",
    mixerSummaryVintage: "Modo tema viejo",
    mixerSummaryTap: "TAP manual",
    mixerSummaryCustom: "Editado por zonas",
    newSongBtn: "Separar otra canción",
    exportDoneZipPrefix: "¡Listo! Se descargó el ZIP con las 5 pistas + Click en",
    exportDoneMixPrefix: "¡Listo! Se descargó tu mezcla actual normalizada en",
    exportStereoWord: "estéreo:",
    exportGenericErr: "Error al exportar el audio.",
  },
  dropzone: {
    dropNow: "¡Soltá tu canción ahora!",
    dragOrClick: "Arrastrá tu canción acá o hacé clic para elegir",
    changeHint: "Hacé clic o arrastrá otro archivo si querés cambiar de canción",
    localHint: "Procesamiento 100% local en tu equipo • Sin límites de nube",
    changeBtn: "Cambiar canción",
    chooseBtn: "Elegir archivo de audio",
  },
  separation: {
    downloadingTitle: "Descargando modelo Demucs...",
    separatingTitle: "Separando en 5 pistas...",
    badgeStems: "5 pistas + Click",
    fileLabel: "Archivo:",
    phase1Desc: "Fase 1 de 2 • Descarga única inicial",
    phase2Desc: "Fase 2 de 2 • Procesamiento local en tu equipo",
    cancelBtn: "Cancelar",
    turboBannerBefore: "Modo Turbo simultáneo: tu GPU (",
    turboBannerMid: ") y tu CPU (",
    turboBannerAfter: "hilos) están separando bloques en paralelo al mismo tiempo.",
    gpuBannerBefore: "Usando tu GPU (",
    gpuBannerAfter:
      ") para la red neuronal Demucs + tu CPU para mezcla, overlap y metrónomo.",
    cpuBannerBefore: "Usando tu CPU (",
    cpuBannerAfter: "WASM SIMD) en modo compatible local.",
    step1Downloading: "Descargando...",
    step1Ready: "Listo",
    step2Label: "2. Separación 5 pistas",
    step2Waiting: "En espera",
    etaLabel: "Tiempo estimado restante:",
    privacyNote: "Tu música nunca sale de tu equipo.",
    cacheNoteStrongBefore: "Descarga única inicial (~",
    cacheNoteStrongAfter: "MB):",
    cacheNoteMid:
      "el modelo Demucs optimizado para tu GPU/CPU se guarda en tu navegador (IndexedDB). Las próximas canciones no vuelven a descargarlo y funcionan",
    cacheNoteOffline: "100% offline",
  },
  transport: {
    play: "Reproducir",
    pause: "Pausar",
    stop: "Detener",
    stopTitle: "Detener y volver al inicio",
    restart: "Reiniciar",
    restartTitle: "Volver al inicio (0:00)",
    badgeStems: "5 pistas + Click",
    editCurrentBpmTitle: "Editar BPM de la sección que está sonando",
    speedIn: "En",
    originalWord: "Original:",
    sectionWord: "Sección",
    variableTempo: "Tempo variable",
    stableTempo: "Tempo estable",
    meterLabel: "Compás",
    practiceSpeedLabel: "Velocidad de práctica",
    speedPrefix: "Velocidad:",
    wholeSongSuffix: "- Todo el tema",
    pitchIntact: "Sin cambiar el tono (Pitch intacto)",
    backTo1x: "Volver a 1x",
    normal1x: "1x (Normal)",
    sliderDoubleClickTitle: "Doble clic para volver a 1x (Normal)",
    sliderAria: "Control fino de velocidad global (0.5x a 1.5x)",
    waveAria: "Línea de tiempo de la canción",
    waveHelper: "Tocá un cambio de tempo abajo para corregirlo",
    loopActive: "Loop de zona activo (clic para salir)",
    editBpmTitle: "Corregir BPM — Sección",
    toWord: "a",
    stopLoopZone: "Detener loop de esta zona",
    listenLoopZone: "Escuchar solo esta zona en loop",
    saveBtn: "Guardar",
    cancelBtn: "Cancelar",
    tempoChangesLabel: "Cambios de tempo detectados",
    sectionsWord: "secciones",
    resetAutoBtn: "Restablecer detección automática",
    editedWord: "Editado",
    jumpToSection: "Saltar a sección",
    editSectionBpm: "Editar BPM de la sección",
  },
  mixer: {
    presetsTitle: "Accesos rápidos de práctica",
    presetsHint: "Lo que escuchás en el mezclador es exactamente lo que descargás",
    presets: {
      karaoke: { label: "Karaoke", subtitle: "Mutea Voz" },
      drums: { label: "Practicar Batería", subtitle: "Mutea Batería" },
      bass: { label: "Practicar Bajo", subtitle: "Mutea Bajo" },
      guitar: { label: "Practicar Guitarra", subtitle: "Mutea Guitarra" },
      full: { label: "Mezcla completa", subtitle: "Todo al 100%" },
    },
    metronomeTitle: "Metrónomo inteligente",
    detectedMeter: "Compás detectado:",
    clickActive: "Click Activo",
    clickOff: "Click Desactivado",
    meterHeading: "Compás",
    detectedWord: "Detectado",
    manualWord: "Manual",
    clickSoundHeading: "Sonido del click",
    clickSounds: {
      palito: { label: "Palito", desc: "Madera clásico" },
      campana: { label: "Campana en el 1", desc: "Cencerro + palito" },
      shaker: { label: "Shaker", desc: "Shaker rítmico" },
    },
    clickAccentHeading: "Acentuación del click",
    clickAccents: {
      accented: { label: "Acentuado", desc: "Tiempo 1 distinto" },
      flat: { label: "Sin acentuación", desc: "Todos iguales" },
      downbeat_only: { label: "Solo tiempo 1", desc: "Un golpe por compás" },
    },
    clickVolumeLabel: "Volumen del Click",
    vintageModeBtn: "Modo tema viejo / sin metrónomo",
    activeTag: "ACTIVO",
    tapActiveBadge: "TAP manual activo",
    customActiveBadge: "Ajuste manual activo",
    restoreAutoBtn: "Restablecer detección automática",
    tapBtn: "TAP Manual (Espacio)",
    tapPromptTitle:
      "Tocá la barra espaciadora (o el botón TAP) marcando el pulso del tema",
    tapPromptZero:
      "Podés reproducir la canción y tocar Espacio en cada golpe para ajustar tempo y fase exactos.",
    tapPromptOne: "1 golpe registrado • Seguí tocando Espacio (mín. 2 golpes)",
    tapPromptManyPrefix: "golpes registrados • Tempo medido:",
    applyTapBtn: "Aplicar TAP",
    cancelBtn: "Cancelar",
    boardTitle: "Mezclador multipista (5 pistas + Click) con Paneo Estéreo (L / R)",
    boardSubtitle:
      "Ajustá Mute, Solo, Volumen y Paneo en tiempo real. Doble clic en un control para restablecerlo.",
    soloActiveBadge: "Modo Solo activo",
    masterTitle: "Volumen general (Pista total)",
    masterSubtitle: "Controla las 5 pistas musicales (sin afectar el Click)",
    masterMuteTitle: "Silenciar pista total",
    masterUnmuteTitle: "Activar sonido general",
    masterResetTitle: "Restablecer volumen general al 100%",
    masterDoubleClickTitle: "Doble clic para volver al 100%",
    channelVolume: "Volumen",
    channelResetVolTitle: "Restablecer volumen al 100%",
    channelMuteTitle: "Mutear",
    channelSoloTitle: "Solo",
    panCenter: "Pan: Centro",
    panLeft: "Izq.",
    panRight: "Der.",
    panOnlyLeft: "Solo Izq.",
    panCenterBtn: "Centro",
    panOnlyRight: "Solo Der.",
    tracks: {
      vocals: { label: "Voz", subtitle: "voz.wav" },
      drums: { label: "Batería", subtitle: "bateria.wav" },
      bass: { label: "Bajo", subtitle: "bajo.wav" },
      guitar: { label: "Guitarra", subtitle: "guitarra.wav" },
      other: { label: "Otros", subtitle: "Piano, sintes, FX" },
      click: { label: "Click", subtitle: "Metrónomo" },
    } as Record<TrackId, { label: string; subtitle: string }>,
  },
  exportPanel: {
    title: "Exportar y Descargar Audio",
    badgeStereo: "Estéreo L/R garantizado",
    badgeNorm: "Normalización automática",
    desc: "Elegí el formato de exportación. Tanto WAV como MP3 se exportan en estéreo real para respetar el paneo de cada pista.",
    wavTitle: "WAV • Estudio",
    wavDesc: "Máxima calidad estéreo",
    mp3Title: "MP3 • Practicar",
    mp3Desc: "Pesa menos • 256k estéreo",
    speedTitle: "Velocidad de exportación",
    speedModifiedBefore: "Se exportará TODO el tema a",
    speedModifiedMid: "(tono original) • ej: tema_",
    speedNormalDesc: "Se exportará todo el tema a velocidad normal (1x)",
    speedCurrentBtn: "Exportar a velocidad actual",
    speedNormalBtn: "Exportar a velocidad normal (1x)",
    optionA: "Opción A",
    optionATitle: "Descargar pistas individuales (ZIP)",
    optionADesc1: "Descargá un archivo",
    optionADesc2:
      "con cada pista por separado (voz, bateria, bajo, guitarra, otros, click_metronomo) en",
    optionADesc3: "estéreo",
    optionADesc4:
      ". Cada pista respeta su volumen, paneo L/R y configuración de Click",
    optionABtnBusy: "Generando ZIP",
    optionABtnIdle: "Descargar pistas en ZIP",
    optionB: "Opción B",
    optionBTitle: "Descargar mezcla actual",
    optionBDesc1: "Descargá",
    optionBDescStrong: "un solo archivo estéreo",
    optionBDesc2:
      "con exactamente lo que está sonando ahora (Mute, Solo, volúmenes, paneo y Click en",
    optionBDesc3: "), con normalización automática para evitar saturación.",
    activeTracksLabel: "Activas:",
    noActiveTracks: "Ninguna (silencio)",
    panActiveIn: "Paneo activo en",
    optionBBtnBusy: "Renderizando mezcla",
    optionBBtnIdle: "Descargar mezcla actual",
  },
};

export type Translations = typeof es;

const en: Translations = {
  navbar: {
    backToJoApps: "Back to JoApps",
    tagline: "100% local 5-stem splitter & smart metronome",
    localBadge: "100% Local",
    engineTitlePrefix: "Detected local engine",
    languageAria: "Select language",
    switchToLight: "Switch to light mode",
    switchToDark: "Switch to dark mode",
    bannerStrong: "Your music never leaves your device.",
    bannerMiddle:
      "All Demucs AI processing (WebGPU + CPU), beat tracking, time signature and mixing runs",
    bannerHighlight: "100% locally in your browser",
    bannerAfter: "with zero installs and zero audio uploaded to servers.",
    dismissBanner: "Dismiss notice",
  },
  footer: {
    privacyStrong: "Your music never leaves your device.",
    privacyText:
      "5-stem separation with Demucs using your GPU (WebGPU) + CPU right in the browser, dynamic tempo & meter detection, pitch-preserving practice speed, and 100% local stereo WAV/MP3 export.",
    badgeLocal: "100% Local Processing",
    badgeEngine: "WebGPU + CPU • 5 Stems + Click",
    freeTag: "100% Free",
  },
  hero: {
    pillWeb: "JoApps Family • 100% Web, no install required (GPU + CPU)",
    pillDesktop: "Desktop App • Native C++ Engine (GPU + CPU AVX2)",
    titleBefore: "Split your song into",
    titleHighlight: "5 real stems",
    titleAfter: "with a smart metronome",
    descStrong: "Your music never leaves your device.",
    descRest:
      "Separate Vocals, Drums, Bass, Guitar and Other (Piano, synths & FX) with Demucs accelerated on your GPU (WebGPU) + CPU in the browser, detect variable tempo and time signature (4/4, 3/4, 6/8), practice at any speed without changing pitch, and export stems ZIP or your exact mix.",
    badgePrivacy: "Your music never leaves your device",
    badgeNoInstall: "No install • No server",
    badgeDesktop: "Desktop App • Native C++ Engine",
    detectingDevice: "Detecting GPU/CPU...",
    winCtaTitle: "Want even faster processing on your PC or laptop?",
    winCtaDesc:
      "The installable Windows app uses a native C++ AVX2 + GPU engine (up to 2×–3× faster on laptops and PCs, 100% offline, no Python required).",
    winCtaBtn: "Download for Windows",
    fixedStemsTitle: "Fixed 5-stem separation + Smart Click Metronome",
    stemsChips: [
      "Vocals",
      "Drums",
      "Bass",
      "Guitar",
      "Other (Piano, synths, FX)",
      "Smart Click",
    ],
    resourcesLabel: "Your device resources:",
    modeAutoGpu: "WebGPU + CPU",
    modeAutoCpu: "Automatic (CPU)",
    modeCpuOnly: "CPU Only",
    threadSingular: "thread",
    threadPlural: "threads",
    gpuDetectedPrefix: "GPU detected:",
    gpuDetectedSuffix: "cores) — fast single-pass separation.",
    cpuFallbackDescPrefix: "Using local CPU with",
    cpuFallbackDescSuffix: "WASM SIMD (automatic fallback if WebGPU is unavailable).",
    speedLabel: "Speed:",
    speedFast: "Fast",
    speedStudio: "Studio",
    turboLabel: "Turbo GPU+CPU:",
    turboTitle:
      "Processes different chunks on your GPU and CPU simultaneously (+30% to +45% faster on songs >25s)",
    modelCached: "Demucs model cached locally • Ready 100% offline",
    modelFirstTimeBefore: "First time: one-time Demucs model download (~",
    modelFirstTimeAfter: "MB), then cached locally on your device",
    wasmBlocked:
      "Your browser does not support WebAssembly (WASM). Update Chrome, Edge, Firefox or Safari to use StemNauta.",
    startBtnProcessing: "Processing on your device...",
    startBtnIdle: "Separate into 5 stems & detect metronome",
    demoBtn: "Try now with short demo audio (8 sec • 120 BPM)",
    cancelledErr: "Separation cancelled.",
    genericSepErr: "An error occurred while separating audio in your browser.",
    steps: [
      {
        step: "Step 1",
        title: "Load your song",
        desc: "Supports MP3, WAV, FLAC and M4A. Your music never leaves your device.",
      },
      {
        step: "Step 2",
        title: "WebGPU + CPU",
        desc: "WebGPU-optimized Demucs 6s extracts all 5 stems in a single local pass.",
      },
      {
        step: "Step 3",
        title: "Mix + Click + Pan",
        desc: "Dynamic tempo zones, vintage mode, manual TAP, pitch-preserving speed and L/R Pan.",
      },
      {
        step: "Step 4",
        title: "Download ZIP or Mix",
        desc: "Export all 5 stems + Click as ZIP or your normalized stereo mix in WAV or MP3.",
      },
    ],
    mixerSummaryDone: "5 stems separated locally in",
    mixerSummaryMetronome: "Metronome:",
    mixerSummaryStandard: "Auto detection",
    mixerSummaryVintage: "Vintage mode",
    mixerSummaryTap: "Manual TAP",
    mixerSummaryCustom: "Edited by zones",
    newSongBtn: "Separate another song",
    exportDoneZipPrefix: "Done! Downloaded ZIP with 5 stems + Click in",
    exportDoneMixPrefix: "Done! Downloaded your normalized current mix in",
    exportStereoWord: "stereo:",
    exportGenericErr: "Error exporting audio.",
  },
  dropzone: {
    dropNow: "Drop your song now!",
    dragOrClick: "Drag & drop your song here or click to browse",
    changeHint: "Click or drag another file to change song",
    localHint: "100% local processing on your device • No cloud limits",
    changeBtn: "Change song",
    chooseBtn: "Choose audio file",
  },
  separation: {
    downloadingTitle: "Downloading Demucs model...",
    separatingTitle: "Separating into 5 stems...",
    badgeStems: "5 stems + Click",
    fileLabel: "File:",
    phase1Desc: "Phase 1 of 2 • One-time initial download",
    phase2Desc: "Phase 2 of 2 • Local processing on your device",
    cancelBtn: "Cancel",
    turboBannerBefore: "Simultaneous Turbo mode: your GPU (",
    turboBannerMid: ") and CPU (",
    turboBannerAfter: "threads) are separating chunks in parallel.",
    gpuBannerBefore: "Using your GPU (",
    gpuBannerAfter:
      ") for the Demucs neural network + your CPU for mixing, overlap and metronome.",
    cpuBannerBefore: "Using your CPU (",
    cpuBannerAfter: "WASM SIMD) in local compatibility mode.",
    step1Downloading: "Downloading...",
    step1Ready: "Ready",
    step2Label: "2. 5-stem separation",
    step2Waiting: "Waiting",
    etaLabel: "Estimated time remaining:",
    privacyNote: "Your music never leaves your device.",
    cacheNoteStrongBefore: "One-time download (~",
    cacheNoteStrongAfter: "MB):",
    cacheNoteMid:
      "the Demucs model optimized for your GPU/CPU is saved in your browser (IndexedDB). Future songs never download it again and work",
    cacheNoteOffline: "100% offline",
  },
  transport: {
    play: "Play",
    pause: "Pause",
    stop: "Stop",
    stopTitle: "Stop and return to start",
    restart: "Restart",
    restartTitle: "Return to start (0:00)",
    badgeStems: "5 stems + Click",
    editCurrentBpmTitle: "Edit BPM of the currently playing section",
    speedIn: "At",
    originalWord: "Original:",
    sectionWord: "Section",
    variableTempo: "Variable tempo",
    stableTempo: "Steady tempo",
    meterLabel: "Meter",
    practiceSpeedLabel: "Practice speed",
    speedPrefix: "Speed:",
    wholeSongSuffix: "- Full song",
    pitchIntact: "Pitch preserved (no key change)",
    backTo1x: "Back to 1x",
    normal1x: "1x (Normal)",
    sliderDoubleClickTitle: "Double-click to reset to 1x (Normal)",
    sliderAria: "Fine global speed control (0.5x to 1.5x)",
    waveAria: "Song timeline",
    waveHelper: "Click a tempo change below to fine-tune it",
    loopActive: "Zone loop active (click to exit)",
    editBpmTitle: "Edit BPM — Section",
    toWord: "to",
    stopLoopZone: "Stop looping this zone",
    listenLoopZone: "Loop only this zone",
    saveBtn: "Save",
    cancelBtn: "Cancel",
    tempoChangesLabel: "Detected tempo changes",
    sectionsWord: "sections",
    resetAutoBtn: "Restore auto detection",
    editedWord: "Edited",
    jumpToSection: "Jump to section",
    editSectionBpm: "Edit section BPM",
  },
  mixer: {
    presetsTitle: "Quick practice presets",
    presetsHint: "What you hear in the mixer is exactly what you download",
    presets: {
      karaoke: { label: "Karaoke", subtitle: "Mutes Vocals" },
      drums: { label: "Practice Drums", subtitle: "Mutes Drums" },
      bass: { label: "Practice Bass", subtitle: "Mutes Bass" },
      guitar: { label: "Practice Guitar", subtitle: "Mutes Guitar" },
      full: { label: "Full Mix", subtitle: "All at 100%" },
    },
    metronomeTitle: "Smart metronome",
    detectedMeter: "Detected meter:",
    clickActive: "Click Active",
    clickOff: "Click Muted",
    meterHeading: "Time signature",
    detectedWord: "Detected",
    manualWord: "Manual",
    clickSoundHeading: "Click sound",
    clickSounds: {
      palito: { label: "Woodstick", desc: "Classic wood" },
      campana: { label: "Cowbell on 1", desc: "Cowbell + stick" },
      shaker: { label: "Shaker", desc: "Rhythmic shaker" },
    },
    clickAccentHeading: "Click accent",
    clickAccents: {
      accented: { label: "Accented", desc: "Distinct beat 1" },
      flat: { label: "Unaccented", desc: "All equal" },
      downbeat_only: { label: "Beat 1 only", desc: "One hit per bar" },
    },
    clickVolumeLabel: "Click Volume",
    vintageModeBtn: "Vintage / live-tempo mode",
    activeTag: "ACTIVE",
    tapActiveBadge: "Manual TAP active",
    customActiveBadge: "Manual edit active",
    restoreAutoBtn: "Restore auto detection",
    tapBtn: "Manual TAP (Space)",
    tapPromptTitle: "Press Spacebar (or the TAP button) along with the song beat",
    tapPromptZero:
      "Play the song and press Space on every beat to lock exact tempo and phase.",
    tapPromptOne: "1 tap recorded • Keep tapping Space (min. 2 taps)",
    tapPromptManyPrefix: "taps recorded • Measured tempo:",
    applyTapBtn: "Apply TAP",
    cancelBtn: "Cancel",
    boardTitle: "Multitrack Mixer (5 stems + Click) with Stereo Pan (L / R)",
    boardSubtitle:
      "Adjust Mute, Solo, Volume and Pan in real time. Double-click any slider to reset.",
    soloActiveBadge: "Solo mode active",
    masterTitle: "Master Volume (Full track)",
    masterSubtitle: "Controls the 5 music stems (without affecting the Click)",
    masterMuteTitle: "Mute full track",
    masterUnmuteTitle: "Unmute full track",
    masterResetTitle: "Reset master volume to 100%",
    masterDoubleClickTitle: "Double-click to reset to 100%",
    channelVolume: "Volume",
    channelResetVolTitle: "Reset volume to 100%",
    channelMuteTitle: "Mute",
    channelSoloTitle: "Solo",
    panCenter: "Pan: Center",
    panLeft: "L",
    panRight: "R",
    panOnlyLeft: "Left only",
    panCenterBtn: "Center",
    panOnlyRight: "Right only",
    tracks: {
      vocals: { label: "Vocals", subtitle: "vocals.wav" },
      drums: { label: "Drums", subtitle: "drums.wav" },
      bass: { label: "Bass", subtitle: "bass.wav" },
      guitar: { label: "Guitar", subtitle: "guitar.wav" },
      other: { label: "Other", subtitle: "Piano, synths, FX" },
      click: { label: "Click", subtitle: "Metronome" },
    } as Record<TrackId, { label: string; subtitle: string }>,
  },
  exportPanel: {
    title: "Export & Download Audio",
    badgeStereo: "Guaranteed L/R Stereo",
    badgeNorm: "Auto normalization",
    desc: "Choose your export format. Both WAV and MP3 export in true stereo to preserve each stem's panning.",
    wavTitle: "WAV • Studio",
    wavDesc: "Maximum stereo quality",
    mp3Title: "MP3 • Practice",
    mp3Desc: "Smaller file • 256k stereo",
    speedTitle: "Export speed",
    speedModifiedBefore: "Exports the FULL song at",
    speedModifiedMid: "(original pitch) • e.g. song_",
    speedNormalDesc: "Exports the full song at normal speed (1x)",
    speedCurrentBtn: "Export at current speed",
    speedNormalBtn: "Export at normal speed (1x)",
    optionA: "Option A",
    optionATitle: "Download individual stems (ZIP)",
    optionADesc1: "Download a",
    optionADesc2:
      "archive with each stem separated (vocals, drums, bass, guitar, other, click_metronome) in",
    optionADesc3: "stereo",
    optionADesc4:
      ". Each stem preserves its volume, L/R pan, and Click settings",
    optionABtnBusy: "Generating ZIP",
    optionABtnIdle: "Download stems ZIP",
    optionB: "Option B",
    optionBTitle: "Download current mix",
    optionBDesc1: "Download",
    optionBDescStrong: "a single stereo file",
    optionBDesc2:
      "with exactly what you hear right now (Mute, Solo, volumes, pan and Click in",
    optionBDesc3: "), with automatic normalization to prevent clipping.",
    activeTracksLabel: "Active:",
    noActiveTracks: "None (silence)",
    panActiveIn: "Pan active on",
    optionBBtnBusy: "Rendering mix",
    optionBBtnIdle: "Download current mix",
  },
};

const DICTIONARIES: Record<Language, Translations> = { es, en };

interface LanguageContextValue {
  language: Language;
  setLanguage: (lang: Language) => void;
  t: Translations;
  activeRoute: SeoRouteDef;
  navigateToRoute: (route: SeoRouteDef, nextLang?: Language) => void;
}

const LanguageContext = React.createContext<LanguageContextValue | undefined>(
  undefined
);

function getInitialRouteAndLang(): { route: SeoRouteDef; lang: Language } {
  if (typeof window === "undefined") {
    return { route: SEO_ROUTES[0], lang: "es" };
  }
  const match = resolveRouteFromPath(window.location.pathname);
  if (match.lang) {
    return { route: match.route, lang: match.lang };
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "es" || saved === "en") {
      return { route: match.route, lang: saved };
    }
  } catch {
    // ignore
  }
  return { route: match.route, lang: "es" };
}

export function LanguageProvider({ children }: { children: React.ReactNode }) {
  const initial = React.useMemo(() => getInitialRouteAndLang(), []);
  const [activeRoute, setActiveRoute] = React.useState<SeoRouteDef>(initial.route);
  const [language, setLanguageState] = React.useState<Language>(initial.lang);

  const navigateToRoute = React.useCallback(
    (route: SeoRouteDef, nextLang?: Language) => {
      const targetLang = nextLang ?? language;
      if (isWebHttpRuntime()) {
        const targetPath = getRoutePath(route, targetLang);
        if (window.location.pathname !== targetPath) {
          window.history.pushState({}, "", targetPath);
        }
      }
      setActiveRoute(route);
      setLanguageState(targetLang);
      if (typeof document !== "undefined") {
        document.documentElement.lang = targetLang;
      }
      try {
        window.localStorage.setItem(STORAGE_KEY, targetLang);
      } catch {
        // ignore
      }
    },
    [language]
  );

  const setLanguage = React.useCallback(
    (next: Language) => {
      navigateToRoute(activeRoute, next);
    },
    [activeRoute, navigateToRoute]
  );

  React.useEffect(() => {
    if (!isWebHttpRuntime()) return;
    const onPopState = () => {
      const match = resolveRouteFromPath(window.location.pathname);
      setActiveRoute(match.route);
      setLanguageState(match.lang ?? "es");
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  React.useEffect(() => {
    applyRouteSeoToHead(activeRoute, language);
  }, [activeRoute, language]);

  const value = React.useMemo<LanguageContextValue>(
    () => ({
      language,
      setLanguage,
      t: DICTIONARIES[language],
      activeRoute,
      navigateToRoute,
    }),
    [language, setLanguage, activeRoute, navigateToRoute]
  );

  return (
    <LanguageContext.Provider value={value}>{children}</LanguageContext.Provider>
  );
}

export function useLanguage(): LanguageContextValue {
  const ctx = React.useContext(LanguageContext);
  if (!ctx) {
    throw new Error("useLanguage must be used within LanguageProvider");
  }
  return ctx;
}
