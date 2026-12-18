import * as React from "react";
import {
  AlertCircle,
  ArrowRight,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Disc3,
  Download,
  HardDrive,
  Loader2,
  Lock,
  Music,
  PlusCircle,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { Navbar, LocalPrivacyBanner } from "@/components/navbar";
import { Footer } from "@/components/footer";
import { SupportToast, triggerSupportPrompt } from "@/components/support-prompt";
import { SeoFaqSection } from "@/components/seo-faq-section";
import { AudioDropzone } from "@/components/audio-dropzone";
import { SEO_ROUTES } from "@/lib/seo";
import { SeparationPanel } from "@/components/separation-panel";
import { TransportBar } from "@/components/transport-bar";
import { MixerBoard } from "@/components/mixer-board";
import { ExportPanel } from "@/components/export-panel";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { useLanguage } from "@/context/language-context";
import { formatBytes } from "@/lib/utils";
import { StemAudioEngine } from "@/lib/audio-engine";
import {
  checkBrowserCapabilities,
  separateInBrowser,
  type BrowserCapabilities,
  type BrowserSeparationResult,
  type ComputeModePreference,
  type SeparationProgressEvent,
  type SeparationQualityMode,
} from "@/lib/separateInBrowser";
import {
  analyzeBeatsAndTempoInBrowser,
  applyZoneBpmOverridesInBrowser,
  buildMetronomeFromTapsInBrowser,
  synthesizeClickTrackInBrowser,
} from "@/lib/browser-metronome";
import { createDemoSongFile, exportAudioInBrowser } from "@/lib/browser-export";
import type {
  ClickAccent,
  ClickSound,
  ExportFormat,
  MetronomeData,
  MetronomeMode,
  MixerChannelState,
  MixerPreset,
  TempoZoneItem,
  TimeSignature,
  TrackId,
} from "@/types/stemnauta";

type AppView = "upload" | "processing" | "mixer";

const METER_BEATS: Record<TimeSignature, number> = {
  "4/4": 4,
  "3/4": 3,
  "6/8": 6,
};

function buildAutoZonesFromMetronome(
  metronome: MetronomeData | null,
  totalDuration: number
): TempoZoneItem[] {
  if (!metronome) return [];
  const dur = totalDuration || metronome.duration || 0;
  const changes = metronome.tempo_changes || [];

  if (changes.length === 0) {
    if (dur <= 0) return [];
    return [
      {
        id: "sec_0_0",
        start: 0,
        end: dur,
        bpm: metronome.avg_bpm,
        edited: false,
      },
    ];
  }

  return changes.map((tc, idx) => {
    const start = tc.start ?? tc.time;
    const nextStart =
      idx + 1 < changes.length
        ? (changes[idx + 1].start ?? changes[idx + 1].time)
        : dur;
    const end = tc.end ?? Math.max(start + 1.0, nextStart);
    return {
      id: tc.id ?? `sec_${idx}_${Math.round(start * 10)}`,
      start,
      end: Math.max(start + 0.5, end),
      bpm: tc.bpm ?? tc.to_bpm,
      fromBpm: idx === 0 ? undefined : tc.from_bpm,
      reason: tc.reason,
      edited: false,
    };
  });
}

export function App() {
  const { language, t, activeRoute, navigateToRoute } = useLanguage();
  const isCustomSeoRoute = activeRoute.id !== "home";
  const routeCopy = activeRoute[language];
  const [isDark, setIsDark] = React.useState<boolean>(() => {
    const saved = localStorage.getItem("stemnauta-theme");
    return saved ? saved === "dark" : true;
  });

  React.useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    localStorage.setItem("stemnauta-theme", isDark ? "dark" : "light");
  }, [isDark]);

  // Detect client GPU (WebGPU) + CPU Multithreading capabilities
  const [capabilities, setCapabilities] =
    React.useState<BrowserCapabilities | null>(null);
  const [computeMode, setComputeMode] =
    React.useState<ComputeModePreference>("auto");
  const [qualityMode, setQualityMode] =
    React.useState<SeparationQualityMode>("fast");
  const [turboDualEngine, setTurboDualEngine] = React.useState<boolean>(true);

  const refreshCapabilities = React.useCallback(async () => {
    const caps = await checkBrowserCapabilities();
    setCapabilities(caps);
  }, []);

  React.useEffect(() => {
    void refreshCapabilities();
  }, [refreshCapabilities]);

  // Upload & Local Browser Separation state
  const [view, setView] = React.useState<AppView>("upload");
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [processing, setProcessing] = React.useState(false);
  const abortControllerRef = React.useRef<AbortController | null>(null);

  const [sepProgress, setSepProgress] = React.useState<SeparationProgressEvent>({
    phase: "decoding",
    percent: 2,
    message: "Preparando separación local en tu equipo...",
    etaSeconds: null,
    downloadingModel: false,
  });

  // In-memory 5-stem separation result + Smart Metronome
  const [sessionResult, setSessionResult] =
    React.useState<BrowserSeparationResult | null>(null);
  const [activeMetronome, setActiveMetronome] =
    React.useState<MetronomeData | null>(null);
  const vintageMetroRef = React.useRef<MetronomeData | null>(null);
  const tapMetroRef = React.useRef<MetronomeData | null>(null);

  const engineRef = React.useRef<StemAudioEngine | null>(null);
  const [channels, setChannels] = React.useState<MixerChannelState[]>([]);
  const [clickSound, setClickSound] = React.useState<ClickSound>("palito");
  const [timeSignature, setTimeSignature] = React.useState<TimeSignature>("4/4");
  const [clickAccent, setClickAccent] = React.useState<ClickAccent>("accented");
  const [metronomeMode, setMetronomeMode] =
    React.useState<MetronomeMode>("standard");
  const [baseAutoMode, setBaseAutoMode] = React.useState<
    "standard" | "vintage" | "tap"
  >("standard");
  const [switchingMode, setSwitchingMode] = React.useState<boolean>(false);
  const [activePreset, setActivePreset] = React.useState<MixerPreset | null>("full");

  const [zones, setZones] = React.useState<TempoZoneItem[]>([]);
  const [highlightedZoneId, setHighlightedZoneId] = React.useState<string | null>(
    null
  );
  const [loopingZoneId, setLoopingZoneId] = React.useState<string | null>(null);
  const [savingZoneEdit, setSavingZoneEdit] = React.useState<boolean>(false);

  const [tapCapturing, setTapCapturing] = React.useState<boolean>(false);
  const [tapTimestamps, setTapTimestamps] = React.useState<number[]>([]);
  const [tapWasLive, setTapWasLive] = React.useState<boolean>(true);

  const [isPlaying, setIsPlaying] = React.useState(false);
  const [currentTime, setCurrentTime] = React.useState(0);
  const [duration, setDuration] = React.useState(0);
  const [levels, setLevels] = React.useState<Record<string, number>>({});
  const [activeBeatInBar, setActiveBeatInBar] = React.useState<number>(0);
  const [liveBpm, setLiveBpm] = React.useState<number>(120);

  const [playbackSpeed, setPlaybackSpeed] = React.useState<number>(1.0);
  const [changingSpeed, setChangingSpeed] = React.useState<boolean>(false);
  const [masterVolume, setMasterVolume] = React.useState<number>(1.0);
  const [masterMuted, setMasterMuted] = React.useState<boolean>(false);
  const [exportSpeedMode, setExportSpeedMode] = React.useState<"current" | "normal">(
    "current"
  );

  const [exportFormat, setExportFormat] = React.useState<ExportFormat>("wav");
  const [exportingKind, setExportingKind] = React.useState<"mix" | "stems" | null>(
    null
  );
  const [lastExportMessage, setLastExportMessage] = React.useState<string | null>(
    null
  );
  const [exportError, setExportError] = React.useState<string | null>(null);

  React.useEffect(() => {
    engineRef.current = new StemAudioEngine();
    return () => {
      abortControllerRef.current?.abort();
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  React.useEffect(() => {
    if (channels.length > 0 && engineRef.current) {
      engineRef.current.applyMixerState(channels);
    }
  }, [channels]);

  React.useEffect(() => {
    engineRef.current?.setMasterVolume(masterMuted ? 0 : masterVolume);
  }, [masterVolume, masterMuted]);

  React.useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (loopingZoneId) {
      const z = zones.find((item) => item.id === loopingZoneId);
      if (z && z.end - z.start >= 0.4) {
        engine.setLoopRegion({ start: z.start, end: z.end });
        return;
      }
    }
    engine.setLoopRegion(null);
  }, [loopingZoneId, zones]);

  const refreshLiveClick = React.useCallback(
    (
      metro: MetronomeData,
      snd: ClickSound,
      meter: TimeSignature,
      accent: ClickAccent,
      spd: number
    ) => {
      const engine = engineRef.current;
      if (!engine) return;
      const targetLen = engine.getStretchedSampleCount(spd);
      const clickAudio = synthesizeClickTrackInBrowser(
        metro,
        44100,
        snd,
        meter,
        accent,
        spd,
        targetLen
      );
      engine.setClickTrackAudio(clickAudio);
    },
    []
  );

  React.useEffect(() => {
    if (view !== "mixer") return;
    let rafId = 0;

    const tick = () => {
      const engine = engineRef.current;
      if (engine) {
        const t = engine.getCurrentTime();
        const playing = engine.getPlaying();
        setCurrentTime(t);
        setIsPlaying(playing);
        setLevels(engine.getChannelLevels());

        const metro = activeMetronome;
        const beats = metro?.beats;
        if (metro && beats && beats.length > 0) {
          let lo = 0;
          let hi = beats.length - 1;
          let foundIdx = 0;
          while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (beats[mid].time <= t + 0.02) {
              foundIdx = mid;
              lo = mid + 1;
            } else {
              hi = mid - 1;
            }
          }
          const beat = beats[foundIdx];
          if (beat) {
            setLiveBpm(beat.bpm);
            if (Math.abs(t - beat.time) <= 0.16) {
              const period = METER_BEATS[timeSignature] ?? 4;
              const phase = metro.bar_phases?.[timeSignature] ?? 0;
              const beatInBar =
                ((((foundIdx - phase) % period) + period) % period) + 1;
              setActiveBeatInBar(beatInBar);
            } else {
              setActiveBeatInBar(0);
            }
          }
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [view, activeMetronome, timeSignature]);

  const tapPreviewBpm = React.useMemo(() => {
    if (tapTimestamps.length < 2) return null;
    const diffs: number[] = [];
    for (let i = 1; i < tapTimestamps.length; i++) {
      const dt = tapTimestamps[i] - tapTimestamps[i - 1];
      if (dt >= 0.18 && dt <= 2.0) diffs.push(dt);
    }
    if (diffs.length === 0) return null;
    diffs.sort((a, b) => a - b);
    const med = diffs[Math.floor(diffs.length / 2)];
    return Math.round((60 / med) * 10) / 10;
  }, [tapTimestamps]);

  const handleRecordTap = React.useCallback(() => {
    const engine = engineRef.current;
    const playing = engine?.getPlaying() ?? false;
    setTapTimestamps((prev) => {
      if (prev.length === 0) setTapWasLive(playing);
      const ts =
        (prev.length === 0 ? playing : tapWasLive) && engine
          ? engine.getCurrentTime()
          : performance.now() / 1000;
      return [...prev, ts];
    });
  }, [tapWasLive]);

  const handleApplyTap = React.useCallback(() => {
    if (!sessionResult || tapTimestamps.length < 2) return;
    setSwitchingMode(true);
    try {
      const updated = buildMetronomeFromTapsInBrowser(
        tapTimestamps,
        sessionResult.duration,
        sessionResult.mixStereo.left.length,
        tapWasLive,
        timeSignature
      );
      tapMetroRef.current = updated;
      setActiveMetronome(updated);
      setMetronomeMode("tap");
      setBaseAutoMode("tap");
      setTapCapturing(false);
      setTapTimestamps([]);
      setZones(buildAutoZonesFromMetronome(updated, sessionResult.duration));
      setLiveBpm(updated.avg_bpm);
      refreshLiveClick(
        updated,
        clickSound,
        timeSignature,
        clickAccent,
        playbackSpeed
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "No se pudo aplicar el TAP manual."
      );
    } finally {
      setSwitchingMode(false);
    }
  }, [
    sessionResult,
    tapTimestamps,
    tapWasLive,
    timeSignature,
    clickSound,
    clickAccent,
    playbackSpeed,
    refreshLiveClick,
  ]);

  React.useEffect(() => {
    if (view !== "mixer") return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;

      if (tapCapturing) {
        if (e.code === "Space") {
          e.preventDefault();
          handleRecordTap();
        } else if (e.code === "Enter" && tapTimestamps.length >= 2) {
          e.preventDefault();
          handleApplyTap();
        } else if (e.code === "Escape") {
          setTapCapturing(false);
          setTapTimestamps([]);
        }
        return;
      }

      if (tag === "BUTTON") return;
      if (e.code === "Space") {
        e.preventDefault();
        const engine = engineRef.current;
        if (!engine) return;
        if (engine.getPlaying()) {
          engine.pause();
          setIsPlaying(false);
        } else {
          void engine.play().then(() => setIsPlaying(true));
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [view, tapCapturing, tapTimestamps.length, handleRecordTap, handleApplyTap]);

  const runBrowserSeparation = async (fileToProcess: File) => {
    setUploadError(null);
    setLastExportMessage(null);
    setExportError(null);
    setProcessing(true);
    setView("processing");
    setSepProgress({
      phase: "decoding",
      percent: 2,
      message: "Decodificando audio en tu CPU...",
      etaSeconds: null,
      downloadingModel: false,
    });

    engineRef.current?.stop();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const result = await separateInBrowser(fileToProcess, {
        preferredMode: computeMode,
        qualityMode,
        turboDualEngine,
        signal: controller.signal,
        onProgress: (evt) => setSepProgress(evt),
      });

      void refreshCapabilities();

      const detectedMeter: TimeSignature =
        result.metronomeStandard.detected_time_signature ?? "4/4";

      const initChannels: MixerChannelState[] = result.tracks.map((tr) => ({
        id: tr.id,
        label: tr.label,
        subtitle: tr.subtitle,
        export_name: tr.export_name,
        is_click: tr.is_click,
        volume: tr.is_click ? 0.75 : 1.0,
        pan: 0,
        muted: tr.is_click,
        solo: false,
      }));

      const initialClick = synthesizeClickTrackInBrowser(
        result.metronomeStandard,
        44100,
        "palito",
        detectedMeter,
        "accented",
        1.0,
        result.stems.vocals.left.length
      );

      engineRef.current?.loadInMemoryTracks(
        result.stems,
        initialClick,
        initChannels
      );

      vintageMetroRef.current = null;
      tapMetroRef.current = null;
      setSessionResult(result);
      setActiveMetronome(result.metronomeStandard);
      setChannels(initChannels);
      setClickSound("palito");
      setTimeSignature(detectedMeter);
      setClickAccent("accented");
      setMetronomeMode("standard");
      setBaseAutoMode("standard");
      setPlaybackSpeed(1.0);
      setMasterVolume(1.0);
      setMasterMuted(false);
      setExportSpeedMode("current");
      setActivePreset("full");
      setHighlightedZoneId(null);
      setLoopingZoneId(null);
      setTapCapturing(false);
      setTapTimestamps([]);
      setDuration(result.duration);
      setCurrentTime(0);
      setIsPlaying(false);
      setLiveBpm(result.metronomeStandard.avg_bpm);
      setZones(
        buildAutoZonesFromMetronome(result.metronomeStandard, result.duration)
      );
      setView("mixer");
      triggerSupportPrompt(2000);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setUploadError("Separación cancelada.");
      } else {
        setUploadError(
          err instanceof Error
            ? err.message
            : "Ocurrió un error al separar el audio en tu navegador."
        );
      }
      setView("upload");
    } finally {
      abortControllerRef.current = null;
      setProcessing(false);
    }
  };

  const handleStartSeparation = () => {
    if (!selectedFile || processing) return;
    void runBrowserSeparation(selectedFile);
  };

  const handleTestWithDemoSong = () => {
    if (processing) return;
    const demoFile = createDemoSongFile();
    setSelectedFile(demoFile);
    void runBrowserSeparation(demoFile);
  };

  const handleCancelSeparation = () => {
    abortControllerRef.current?.abort();
  };

  const handleResetToUpload = () => {
    engineRef.current?.stop();
    setIsPlaying(false);
    setCurrentTime(0);
    setLastExportMessage(null);
    setExportError(null);
    setHighlightedZoneId(null);
    setLoopingZoneId(null);
    setPlaybackSpeed(1.0);
    setView("upload");
  };

  const handleChannelChange = (id: TrackId, patch: Partial<MixerChannelState>) => {
    setActivePreset(null);
    setChannels((prev) =>
      prev.map((ch) => (ch.id === id ? { ...ch, ...patch } : ch))
    );
  };

  const handleToggleMute = (id: TrackId) => {
    setActivePreset(null);
    setChannels((prev) =>
      prev.map((ch) => {
        if (ch.id !== id) return ch;
        const nextMuted = !ch.muted;
        return { ...ch, muted: nextMuted, solo: nextMuted ? false : ch.solo };
      })
    );
  };

  const handleToggleSolo = (id: TrackId) => {
    setActivePreset(null);
    setChannels((prev) =>
      prev.map((ch) => {
        if (ch.id !== id) return ch;
        const nextSolo = !ch.solo;
        return { ...ch, solo: nextSolo, muted: nextSolo ? false : ch.muted };
      })
    );
  };

  const handleApplyPreset = (preset: MixerPreset) => {
    setActivePreset(preset);
    setChannels((prev) =>
      prev.map((ch) => {
        if (ch.id === "click") {
          return { ...ch, solo: false };
        }
        if (preset === "full") {
          return { ...ch, volume: 1.0, muted: false, solo: false };
        }
        if (preset === "karaoke") {
          return { ...ch, volume: 1.0, muted: ch.id === "vocals", solo: false };
        }
        if (preset === "drums") {
          return { ...ch, volume: 1.0, muted: ch.id === "drums", solo: false };
        }
        if (preset === "bass") {
          return { ...ch, volume: 1.0, muted: ch.id === "bass", solo: false };
        }
        if (preset === "guitar") {
          return { ...ch, volume: 1.0, muted: ch.id === "guitar", solo: false };
        }
        return ch;
      })
    );
  };

  const handleClickSoundChange = (snd: ClickSound) => {
    setClickSound(snd);
    if (activeMetronome) {
      refreshLiveClick(
        activeMetronome,
        snd,
        timeSignature,
        clickAccent,
        playbackSpeed
      );
    }
  };

  const handleTimeSignatureChange = (meter: TimeSignature) => {
    setTimeSignature(meter);
    if (activeMetronome) {
      refreshLiveClick(
        activeMetronome,
        clickSound,
        meter,
        clickAccent,
        playbackSpeed
      );
    }
  };

  const handleClickAccentChange = (accent: ClickAccent) => {
    setClickAccent(accent);
    if (activeMetronome) {
      refreshLiveClick(
        activeMetronome,
        clickSound,
        timeSignature,
        accent,
        playbackSpeed
      );
    }
  };

  const handlePlaybackSpeedChange = async (nextSpeed: number) => {
    const rounded = Math.max(0.5, Math.min(1.5, Math.round(nextSpeed * 20) / 20));
    setPlaybackSpeed(rounded);
    if (!sessionResult || !activeMetronome || !engineRef.current) return;
    setChangingSpeed(true);
    setExportError(null);
    try {
      const expectedSamples = Math.max(
        1,
        Math.round(sessionResult.stems.vocals.left.length / rounded)
      );
      const clickAtSpeed = synthesizeClickTrackInBrowser(
        activeMetronome,
        44100,
        clickSound,
        timeSignature,
        clickAccent,
        rounded,
        expectedSamples
      );
      await engineRef.current.setPlaybackSpeed(rounded, clickAtSpeed);
    } catch (err) {
      setExportError(
        err instanceof Error
          ? err.message
          : "No se pudo cambiar la velocidad global."
      );
    } finally {
      setChangingSpeed(false);
    }
  };

  const handleToggleVintageMode = async () => {
    if (!sessionResult || switchingMode) return;
    const nextAuto: "standard" | "vintage" =
      baseAutoMode === "vintage" ? "standard" : "vintage";
    setSwitchingMode(true);
    setExportError(null);
    await new Promise((r) => setTimeout(r, 15));

    try {
      let nextMetro: MetronomeData;
      if (nextAuto === "vintage") {
        if (!vintageMetroRef.current) {
          vintageMetroRef.current = analyzeBeatsAndTempoInBrowser(
            sessionResult.mixStereo,
            sessionResult.stems.drums,
            sessionResult.stems.bass,
            true
          );
        }
        nextMetro = vintageMetroRef.current;
      } else {
        nextMetro = sessionResult.metronomeStandard;
      }

      setBaseAutoMode(nextAuto);
      setMetronomeMode(nextAuto);
      setActiveMetronome(nextMetro);
      setZones(buildAutoZonesFromMetronome(nextMetro, sessionResult.duration));
      setHighlightedZoneId(null);
      setLoopingZoneId(null);
      setLiveBpm(nextMetro.avg_bpm);
      refreshLiveClick(
        nextMetro,
        clickSound,
        timeSignature,
        clickAccent,
        playbackSpeed
      );
    } catch (err) {
      setExportError(
        err instanceof Error
          ? err.message
          : "No se pudo cambiar el modo de detección."
      );
    } finally {
      setSwitchingMode(false);
    }
  };

  const handleClickZoneChip = (zone: TempoZoneItem) => {
    setHighlightedZoneId(zone.id);
    if (loopingZoneId && loopingZoneId !== zone.id) {
      setLoopingZoneId(null);
      engineRef.current?.setLoopRegion(null);
    }
    engineRef.current?.seek(zone.start);
    setCurrentTime(zone.start);
  };

  const handleToggleLoopZone = (zone: TempoZoneItem) => {
    const engine = engineRef.current;
    if (loopingZoneId === zone.id) {
      setLoopingZoneId(null);
      engine?.setLoopRegion(null);
      return;
    }
    setHighlightedZoneId(zone.id);
    setLoopingZoneId(zone.id);
    if (engine) {
      engine.setLoopRegion({ start: zone.start, end: zone.end });
      void engine.play(zone.start).then(() => setIsPlaying(true));
    }
    setCurrentTime(zone.start);
  };

  const handleStopLoop = () => {
    setLoopingZoneId(null);
    engineRef.current?.setLoopRegion(null);
  };

  const handleSaveZoneBpm = (targetZone: TempoZoneItem, newBpm: number) => {
    if (!sessionResult) return;
    setSavingZoneEdit(true);
    setExportError(null);
    try {
      const updatedZones: TempoZoneItem[] = zones.map((z) =>
        z.id === targetZone.id ? { ...z, bpm: newBpm, edited: true } : z
      );

      const baseMetro =
        baseAutoMode === "vintage" && vintageMetroRef.current
          ? vintageMetroRef.current
          : baseAutoMode === "tap" && tapMetroRef.current
            ? tapMetroRef.current
            : sessionResult.metronomeStandard;

      const editedPayload = updatedZones
        .filter((z) => z.edited)
        .map((z) => ({
          id: z.id,
          start: z.start,
          end: z.end,
          bpm: z.bpm,
        }));

      const updatedMetro = applyZoneBpmOverridesInBrowser(
        baseMetro,
        editedPayload
      );

      setZones(updatedZones);
      setHighlightedZoneId(targetZone.id);
      setMetronomeMode("custom");
      setActiveMetronome(updatedMetro);
      setLiveBpm(newBpm);
      refreshLiveClick(
        updatedMetro,
        clickSound,
        timeSignature,
        clickAccent,
        playbackSpeed
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "No se pudo guardar el ajuste de BPM."
      );
    } finally {
      setSavingZoneEdit(false);
    }
  };

  const handleResetAutoMetronome = () => {
    if (!sessionResult) return;
    const restored = sessionResult.metronomeStandard;
    setBaseAutoMode("standard");
    setMetronomeMode("standard");
    setTapCapturing(false);
    setTapTimestamps([]);
    setHighlightedZoneId(null);
    setLoopingZoneId(null);
    engineRef.current?.setLoopRegion(null);
    setActiveMetronome(restored);
    setZones(buildAutoZonesFromMetronome(restored, sessionResult.duration));
    setLiveBpm(restored.avg_bpm);
    refreshLiveClick(
      restored,
      clickSound,
      timeSignature,
      clickAccent,
      playbackSpeed
    );
  };

  const handlePlayPause = () => {
    const engine = engineRef.current;
    if (!engine) return;
    if (engine.getPlaying()) {
      engine.pause();
      setIsPlaying(false);
    } else {
      void engine.play().then(() => setIsPlaying(true));
    }
  };

  const handleStop = () => {
    engineRef.current?.stop();
    setIsPlaying(false);
    setCurrentTime(0);
  };

  const handleSeek = (seconds: number) => {
    engineRef.current?.seek(seconds);
    setCurrentTime(seconds);
  };

  const handleExport = async (kind: "mix" | "stems") => {
    if (!sessionResult || !activeMetronome) return;
    setExportingKind(kind);
    setExportError(null);
    setLastExportMessage(null);

    try {
      const effectiveSpeed = exportSpeedMode === "current" ? playbackSpeed : 1.0;
      const savedName = await exportAudioInBrowser({
        kind,
        originalFilename: sessionResult.filename,
        format: exportFormat,
        clickSound,
        timeSignature,
        clickAccent,
        speed: effectiveSpeed,
        channels,
        baseStems: sessionResult.stems,
        metronome: activeMetronome,
      });

      triggerSupportPrompt(1600);
      setLastExportMessage(
        kind === "stems"
          ? `${t.hero.exportDoneZipPrefix} ${exportFormat.toUpperCase()} ${t.hero.exportStereoWord} ${savedName}`
          : `${t.hero.exportDoneMixPrefix} ${exportFormat.toUpperCase()} ${t.hero.exportStereoWord} ${savedName}`
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : t.hero.exportGenericErr
      );
    } finally {
      setExportingKind(null);
    }
  };

  const currentStep = view === "upload" ? 1 : view === "processing" ? 2 : 3;
  const hasManualEdits =
    metronomeMode === "custom" ||
    metronomeMode === "tap" ||
    zones.some((z) => z.edited);

  const currentSection = React.useMemo(() => {
    if (zones.length === 0) return null;
    for (let i = zones.length - 1; i >= 0; i--) {
      if (currentTime >= zones[i].start - 0.05) {
        return zones[i];
      }
    }
    return zones[0];
  }, [zones, currentTime]);

  const displayBpm = currentSection ? currentSection.bpm : liveBpm;
  const wasmBlocked = capabilities !== null && !capabilities.wasmSupported;

  return (
    <div className="flex min-h-screen flex-col">
      <Navbar
        isDark={isDark}
        onToggleTheme={() => setIsDark((v) => !v)}
        device={sessionResult?.device ?? capabilities?.deviceInfo ?? null}
        onResetHome={view === "mixer" ? handleResetToUpload : undefined}
      />
      <LocalPrivacyBanner />

      <main className="flex-1">
        {/* Hero Header Band — exact PDFNauta / JoApps visual style */}
        {view === "upload" && (
          <section className="relative overflow-hidden border-b border-border/70 bg-joapps-grid">
            <div className="pointer-events-none absolute inset-x-0 -top-24 mx-auto h-72 max-w-3xl rounded-full bg-[#FACC15]/10 blur-3xl dark:bg-[#FACC15]/[0.08]" />

            <div className="relative mx-auto max-w-7xl px-4 pb-10 pt-8 sm:px-6 sm:pb-14 sm:pt-12 lg:px-8">
              <div className="grid items-center gap-6 sm:gap-8 lg:grid-cols-12">
                <div className="min-w-0 lg:col-span-6">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="inline-flex max-w-full items-center gap-2 rounded-full border border-[#FACC15]/35 bg-[#FACC15]/10 px-3 py-1 text-[11px] font-semibold leading-snug text-[#A16207] dark:text-[#FACC15] sm:px-3.5 sm:text-xs">
                      <Sparkles className="h-3.5 w-3.5 shrink-0" />
                      <span className="break-words">
                        {capabilities?.isDesktopNative
                          ? t.hero.pillDesktop
                          : isCustomSeoRoute
                            ? routeCopy.pill
                            : t.hero.pillWeb}
                      </span>
                    </div>
                    {isCustomSeoRoute && (
                      <button
                        type="button"
                        onClick={() => navigateToRoute(SEO_ROUTES[0], language)}
                        className="rounded-full border border-border bg-card/80 px-3 py-1 text-xs font-semibold text-muted-foreground transition-colors hover:border-[#FACC15]/60 hover:text-foreground"
                      >
                        ← {language === "en" ? "All StemNauta tools" : "Todas las funciones"}
                      </button>
                    )}
                  </div>

                  <h1 className="mt-4 break-words text-2xl font-extrabold leading-tight tracking-tight text-foreground sm:text-5xl sm:leading-[1.1]">
                    {isCustomSeoRoute ? (
                      <>
                        {routeCopy.h1Before}
                        <span className="text-[#EAB308] dark:text-[#FACC15]">
                          {routeCopy.h1Highlight}
                        </span>
                        {routeCopy.h1After}
                      </>
                    ) : (
                      <>
                        {t.hero.titleBefore}{" "}
                        <span className="text-[#EAB308] dark:text-[#FACC15]">
                          {t.hero.titleHighlight}
                        </span>{" "}
                        {t.hero.titleAfter}
                      </>
                    )}
                  </h1>

                  <p className="mt-4 max-w-2xl text-sm leading-relaxed text-muted-foreground sm:text-base">
                    {isCustomSeoRoute ? (
                      routeCopy.subtitle
                    ) : (
                      <>
                        <strong className="text-foreground">
                          {t.hero.descStrong}
                        </strong>{" "}
                        {t.hero.descRest}
                      </>
                    )}
                  </p>

                  <div className="mt-5 flex flex-wrap gap-2 text-xs font-medium text-muted-foreground sm:mt-6 sm:gap-2.5">
                    <span className="inline-flex max-w-full items-center gap-1.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 font-semibold text-emerald-700 dark:text-emerald-300">
                      <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-500" />
                      <span className="break-words">{t.hero.badgePrivacy}</span>
                    </span>
                    <span className="inline-flex max-w-full items-center gap-1.5 rounded-xl border border-border bg-card/80 px-3 py-1.5">
                      <Lock className="h-4 w-4 shrink-0 text-[#FACC15]" />
                      <span className="break-words">
                        {capabilities?.isDesktopNative
                          ? t.hero.badgeDesktop
                          : t.hero.badgeNoInstall}
                      </span>
                    </span>
                    <span className="inline-flex max-w-full items-center gap-1.5 rounded-xl border border-border bg-card/80 px-3 py-1.5">
                      {capabilities?.webgpuSupported ? (
                        <Zap className="h-4 w-4 shrink-0 text-[#FACC15]" />
                      ) : (
                        <Cpu className="h-4 w-4 shrink-0 text-[#FACC15]" />
                      )}
                      <span className="break-words">
                        {capabilities?.deviceInfo.label ?? t.hero.detectingDevice}
                      </span>
                    </span>
                  </div>

                  {!capabilities?.isDesktopNative && (
                    <div className="mt-5 flex flex-col gap-3 rounded-2xl border border-[#FACC15]/30 bg-[#FACC15]/[0.07] p-3.5 text-xs sm:flex-row sm:items-center">
                      <div className="min-w-0 flex-1">
                        <p className="font-bold text-foreground">
                          {t.hero.winCtaTitle}
                        </p>
                        <p className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">
                          {t.hero.winCtaDesc}
                        </p>
                      </div>
                      <a
                        href="https://github.com/Joaquin-b-Smer/StemNauta/releases/latest"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex w-full shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#FACC15] px-3.5 py-2 text-xs font-extrabold text-[#0A0A0A] shadow-sm transition-colors hover:bg-[#EAB308] sm:w-auto"
                      >
                        <Download className="h-3.5 w-3.5 shrink-0" />
                        {t.hero.winCtaBtn}
                      </a>
                    </div>
                  )}
                </div>

                <div className="min-w-0 lg:col-span-6">
                  <Card className="p-4 sm:p-6">
                    <AudioDropzone
                      onFileSelected={(file) => {
                        setSelectedFile(file);
                        setUploadError(null);
                      }}
                      selectedFile={selectedFile}
                      disabled={processing}
                    />

                    {selectedFile && (
                      <div className="mt-3 flex items-center justify-between rounded-xl border border-border bg-background/80 px-3.5 py-2 text-xs">
                        <span className="truncate font-semibold text-foreground">
                          {selectedFile.name}
                        </span>
                        <span className="shrink-0 font-mono text-muted-foreground">
                          {formatBytes(selectedFile.size)}
                        </span>
                      </div>
                    )}

                    <div className="mt-4 rounded-xl border border-[#FACC15]/30 bg-[#FACC15]/[0.06] p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-extrabold text-foreground">
                          {t.hero.fixedStemsTitle}
                        </span>
                        <Badge variant="default" className="text-[10px]">
                          Demucs 6s WebGPU
                        </Badge>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {t.hero.stemsChips.map((stem) => (
                          <span
                            key={stem}
                            className="rounded-lg border border-border bg-card px-2 py-0.5 text-[11px] font-semibold text-foreground"
                          >
                            {stem}
                          </span>
                        ))}
                      </div>
                    </div>

                    {/* Hardware Acceleration Selector (GPU WebGPU + CPU vs CPU Multihilo) */}
                    {capabilities && capabilities.wasmSupported && (
                      <div className="mt-3 rounded-xl border border-border bg-secondary/40 p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                          <span className="font-bold text-foreground">
                            {t.hero.resourcesLabel}
                          </span>
                          <div className="grid w-full grid-cols-2 rounded-lg border border-border bg-card p-0.5 sm:inline-flex sm:w-auto">
                            <button
                              type="button"
                              onClick={() => setComputeMode("auto")}
                              className={`rounded-md px-2 py-1 text-center text-[11px] font-bold leading-tight transition-colors sm:px-2.5 ${
                                computeMode === "auto"
                                  ? "bg-[#FACC15] text-[#0A0A0A]"
                                  : "text-muted-foreground hover:text-foreground"
                              }`}
                            >
                              {capabilities.webgpuSupported
                                ? t.hero.modeAutoGpu
                                : t.hero.modeAutoCpu}
                            </button>
                            <button
                              type="button"
                              onClick={() => setComputeMode("cpu")}
                              className={`rounded-md px-2 py-1 text-center text-[11px] font-bold leading-tight transition-colors sm:px-2.5 ${
                                computeMode === "cpu"
                                  ? "bg-[#FACC15] text-[#0A0A0A]"
                                  : "text-muted-foreground hover:text-foreground"
                              }`}
                            >
                              {t.hero.modeCpuOnly} ({capabilities.activeCpuThreads}{" "}
                              {capabilities.activeCpuThreads === 1
                                ? t.hero.threadSingular
                                : t.hero.threadPlural}
                              )
                            </button>
                          </div>
                        </div>
                        <p className="mt-1.5 text-[11px] text-muted-foreground">
                          {computeMode === "auto" && capabilities.webgpuSupported ? (
                            <span className="font-medium text-emerald-700 dark:text-emerald-400">
                              {t.hero.gpuDetectedPrefix}{" "}
                              <strong>{capabilities.adapterName ?? "WebGPU"}</strong> + CPU (
                              {capabilities.cpuCores} {t.hero.gpuDetectedSuffix}
                            </span>
                          ) : (
                            <span>
                              {t.hero.cpuFallbackDescPrefix} {capabilities.activeCpuThreads}{" "}
                              {capabilities.activeCpuThreads === 1
                                ? t.hero.threadSingular
                                : t.hero.threadPlural}{" "}
                              {t.hero.cpuFallbackDescSuffix}
                            </span>
                          )}
                        </p>

                        {/* Speed & Turbo Parallel Engine controls */}
                        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2.5 text-[11px]">
                          <div className="flex items-center gap-1.5">
                            <span className="font-bold text-foreground">
                              {t.hero.speedLabel}
                            </span>
                            <div className="inline-flex rounded-lg border border-border bg-card p-0.5">
                              <button
                                type="button"
                                onClick={() => setQualityMode("fast")}
                                className={`rounded-md px-2 py-0.5 text-[11px] font-bold transition-colors ${
                                  qualityMode === "fast"
                                    ? "bg-[#FACC15] text-[#0A0A0A]"
                                    : "text-muted-foreground hover:text-foreground"
                                }`}
                              >
                                {t.hero.speedFast}
                              </button>
                              <button
                                type="button"
                                onClick={() => setQualityMode("studio")}
                                className={`rounded-md px-2 py-0.5 text-[11px] font-bold transition-colors ${
                                  qualityMode === "studio"
                                    ? "bg-[#FACC15] text-[#0A0A0A]"
                                    : "text-muted-foreground hover:text-foreground"
                                }`}
                              >
                                {t.hero.speedStudio}
                              </button>
                            </div>
                          </div>

                          {computeMode === "auto" && capabilities.turboDualSupported && (
                            <button
                              type="button"
                              onClick={() => setTurboDualEngine((v) => !v)}
                              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-bold transition-colors ${
                                turboDualEngine
                                  ? "border-[#FACC15]/50 bg-[#FACC15]/15 text-[#CA8A04] dark:text-[#FACC15]"
                                  : "border-border bg-card text-muted-foreground hover:text-foreground"
                              }`}
                              title={t.hero.turboTitle}
                            >
                              <Zap className="h-3 w-3" />
                              {t.hero.turboLabel} {turboDualEngine ? "ON" : "OFF"}
                            </button>
                          )}
                        </div>
                      </div>
                    )}

                    <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-border/70 bg-secondary/40 px-3 py-2 text-[11px] text-muted-foreground">
                      <span className="inline-flex items-center gap-1.5">
                        <HardDrive className="h-3.5 w-3.5 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
                        {capabilities?.modelCached ? (
                          <span className="font-medium text-emerald-700 dark:text-emerald-400">
                            {t.hero.modelCached}
                          </span>
                        ) : (
                          <span>
                            {t.hero.modelFirstTimeBefore}
                            {capabilities?.approxModelMb ?? 109}{" "}
                            {t.hero.modelFirstTimeAfter}
                          </span>
                        )}
                      </span>
                    </div>

                    {wasmBlocked && (
                      <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 p-3 text-xs text-red-500">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{t.hero.wasmBlocked}</span>
                      </div>
                    )}

                    {uploadError && (
                      <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 p-3 text-xs text-red-500">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{uploadError}</span>
                      </div>
                    )}

                    <div className="mt-4 flex flex-col gap-2">
                      <Button
                        type="button"
                        size="lg"
                        disabled={!selectedFile || processing || wasmBlocked}
                        onClick={handleStartSeparation}
                        className="w-full text-xs font-extrabold sm:text-sm"
                      >
                        {processing ? (
                          <>
                            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
                            <span>{t.hero.startBtnProcessing}</span>
                          </>
                        ) : (
                          <>
                            <AudioWaveform className="h-4 w-4 shrink-0" />
                            <span>{t.hero.startBtnIdle}</span>
                            <ArrowRight className="h-4 w-4 shrink-0" />
                          </>
                        )}
                      </Button>

                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={processing || wasmBlocked}
                        onClick={handleTestWithDemoSong}
                        className="w-full border-[#FACC15]/35 text-xs font-bold hover:border-[#FACC15] hover:bg-[#FACC15]/10"
                      >
                        <Music className="h-3.5 w-3.5 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
                        <span>{t.hero.demoBtn}</span>
                      </Button>
                    </div>
                  </Card>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* Workflow Feature Overview Cards */}
        {view === "upload" && (
          <section className="mx-auto max-w-7xl px-4 pt-10 sm:px-6 lg:px-8">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {t.hero.steps.map((item) => (
                <Card
                  key={item.step}
                  className="p-5 transition-all duration-200 hover:-translate-y-0.5 hover:border-[#FACC15]/60"
                >
                  <Badge variant="beta" className="text-[11px]">
                    {item.step}
                  </Badge>
                  <h3 className="mt-3 text-base font-extrabold text-foreground">
                    {item.title}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                    {item.desc}
                  </p>
                </Card>
              ))}
            </div>
          </section>
        )}

        {/* Processing View */}
        {view === "processing" && (
          <section className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
            <SeparationPanel
              filename={selectedFile?.name ?? "cancion.mp3"}
              progress={sepProgress}
              device={capabilities?.deviceInfo ?? null}
              onCancel={handleCancelSeparation}
            />
          </section>
        )}

        {/* Full Local Studio Mixer & Export View */}
        {view === "mixer" && sessionResult && activeMetronome && (
          <section className="mx-auto max-w-7xl space-y-6 px-4 pt-6 sm:px-6 lg:px-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="local" className="py-1 text-xs">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {t.hero.mixerSummaryDone} {sessionResult.elapsedSeconds}s
                </Badge>
                <Badge variant="outline" className="py-1 text-xs">
                  <Disc3 className="h-3.5 w-3.5 text-[#FACC15]" />
                  {language === "en"
                    ? `Step ${currentStep} of 4 • Mixer & Stereo Export`
                    : `Paso ${currentStep} de 4 • Mezclador y Exportación Estéreo`}
                </Badge>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  size="sm"
                  disabled={exportingKind !== null}
                  onClick={() => void handleExport("stems")}
                  className="font-extrabold"
                >
                  {exportingKind === "stems" ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      {language === "en" ? "Building ZIP..." : "Armando ZIP..."}
                    </>
                  ) : (
                    <>
                      <Download className="h-4 w-4" />
                      {language === "en"
                        ? "Download ZIP (5 stems + Click)"
                        : "Descargar ZIP (5 pistas + Click)"}
                    </>
                  )}
                </Button>

                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={handleResetToUpload}
                  className="border-[#FACC15]/40 hover:border-[#FACC15] hover:bg-[#FACC15]/10"
                >
                  <PlusCircle className="h-4 w-4 text-[#CA8A04] dark:text-[#FACC15]" />
                  {t.hero.newSongBtn}
                </Button>
              </div>
            </div>

            <TransportBar
              filename={sessionResult.filename}
              isPlaying={isPlaying}
              currentTime={currentTime}
              duration={duration || sessionResult.duration}
              waveform={sessionResult.waveform}
              metronome={activeMetronome}
              timeSignature={timeSignature}
              clickAccent={clickAccent}
              activeBeatInBar={activeBeatInBar}
              currentSection={currentSection}
              displayBpm={displayBpm}
              playbackSpeed={playbackSpeed}
              changingSpeed={changingSpeed}
              zones={zones}
              highlightedZoneId={highlightedZoneId}
              loopingZoneId={loopingZoneId}
              hasManualEdits={hasManualEdits}
              savingZoneEdit={savingZoneEdit}
              onPlayPause={handlePlayPause}
              onStop={handleStop}
              onSeek={handleSeek}
              onPlaybackSpeedChange={(spd) => void handlePlaybackSpeedChange(spd)}
              onClickZoneChip={handleClickZoneChip}
              onToggleLoopZone={handleToggleLoopZone}
              onStopLoop={handleStopLoop}
              onSaveZoneBpm={handleSaveZoneBpm}
              onResetAuto={handleResetAutoMetronome}
            />

            <MixerBoard
              channels={channels}
              clickSound={clickSound}
              timeSignature={timeSignature}
              detectedTimeSignature={
                activeMetronome.detected_time_signature ?? "4/4"
              }
              clickAccent={clickAccent}
              metronomeMode={metronomeMode}
              vintageActive={baseAutoMode === "vintage"}
              switchingMetronomeMode={switchingMode}
              tapCaptureActive={tapCapturing}
              tapCount={tapTimestamps.length}
              tapPreviewBpm={tapPreviewBpm}
              tapApplying={switchingMode}
              tapError={exportError}
              levels={levels}
              activePreset={activePreset}
              masterVolume={masterVolume}
              masterMuted={masterMuted}
              onMasterVolumeChange={setMasterVolume}
              onToggleMasterMute={() => setMasterMuted((m) => !m)}
              onApplyPreset={handleApplyPreset}
              onClickSoundChange={handleClickSoundChange}
              onTimeSignatureChange={handleTimeSignatureChange}
              onClickAccentChange={handleClickAccentChange}
              onToggleVintageMode={() => void handleToggleVintageMode()}
              onStartTapCapture={() => {
                setTapTimestamps([]);
                setTapCapturing(true);
              }}
              onRecordTap={handleRecordTap}
              onApplyTap={handleApplyTap}
              onCancelTapCapture={() => {
                setTapCapturing(false);
                setTapTimestamps([]);
              }}
              onRestoreAutoMetronome={handleResetAutoMetronome}
              onChannelChange={handleChannelChange}
              onToggleMute={handleToggleMute}
              onToggleSolo={handleToggleSolo}
            />

            <ExportPanel
              format={exportFormat}
              onFormatChange={setExportFormat}
              playbackSpeed={playbackSpeed}
              exportSpeedMode={exportSpeedMode}
              onExportSpeedModeChange={setExportSpeedMode}
              channels={channels}
              clickSound={clickSound}
              timeSignature={timeSignature}
              clickAccent={clickAccent}
              exportingKind={exportingKind}
              lastExportMessage={lastExportMessage}
              exportError={exportError}
              onExportStems={() => void handleExport("stems")}
              onExportMix={() => void handleExport("mix")}
            />
          </section>
        )}
        {view === "upload" && <SeoFaqSection />}
      </main>

      <Footer />
      <SupportToast
        lang={language}
        appName="StemNauta"
        titleEs="¡Tus 5 pistas están listas!"
        titleEn="Your 5 stems are ready!"
        bodyEs="StemNauta separa canciones 100% local, gratis y sin límites. Si te sirvió para practicar, podés apoyarnos."
        bodyEn="StemNauta splits songs 100% locally for free with no limits. If it helped you practice, support us."
      />
    </div>
  );
}

export default App;
