import * as React from "react";
import {
  AlertCircle,
  ArrowRight,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Disc3,
  HardDrive,
  Loader2,
  Lock,
  PlusCircle,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { Navbar, LocalPrivacyBanner } from "@/components/navbar";
import { Footer } from "@/components/footer";
import { AudioDropzone } from "@/components/audio-dropzone";
import { SeparationPanel } from "@/components/separation-panel";
import { TransportBar } from "@/components/transport-bar";
import { MixerBoard } from "@/components/mixer-board";
import { ExportPanel } from "@/components/export-panel";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { formatBytes } from "@/lib/utils";
import {
  applyManualTap,
  applyZoneBpmEdits,
  deleteJob,
  downloadExport,
  fetchHealth,
  fetchJobStatus,
  resetMetronomeAuto,
  startSeparationJob,
  switchMetronomeMode,
} from "@/lib/api";
import { StemAudioEngine } from "@/lib/audio-engine";
import type {
  ClickAccent,
  ClickSound,
  ExportFormat,
  HealthResponse,
  JobStatus,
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

  // Backend health & local hardware status
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [backendError, setBackendError] = React.useState<string | null>(null);

  const refreshHealth = React.useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setBackendError(null);
      return true;
    } catch {
      return false;
    }
  }, []);

  React.useEffect(() => {
    let cancelled = false;
    let attempt = 0;

    const pollHealth = async () => {
      const ok = await refreshHealth();
      if (!ok && !cancelled) {
        attempt += 1;
        if (attempt > 12) {
          setBackendError(
            "No se pudo conectar con el motor local de Python (puerto 8765). Iniciá el servidor local de StemNauta."
          );
        }
        window.setTimeout(pollHealth, 1200);
      }
    };
    void pollHealth();
    return () => {
      cancelled = true;
    };
  }, [refreshHealth]);

  // Upload & Separation state
  const [view, setView] = React.useState<AppView>("upload");
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [uploadError, setUploadError] = React.useState<string | null>(null);
  const [starting, setStarting] = React.useState(false);

  const [job, setJob] = React.useState<JobStatus | null>(null);
  const [loadingAudioText, setLoadingAudioText] = React.useState<string | null>(null);

  // Mixer & Smart Metronome state
  const engineRef = React.useRef<StemAudioEngine | null>(null);
  const [channels, setChannels] = React.useState<MixerChannelState[]>([]);
  const [clickSound, setClickSound] = React.useState<ClickSound>("palito");
  const [timeSignature, setTimeSignature] = React.useState<TimeSignature>("4/4");
  const [clickAccent, setClickAccent] = React.useState<ClickAccent>("accented");
  const [metronomeMode, setMetronomeMode] = React.useState<MetronomeMode>("standard");
  const [baseAutoMode, setBaseAutoMode] = React.useState<"standard" | "vintage" | "tap">(
    "standard"
  );
  const [clickRevision, setClickRevision] = React.useState<number>(0);
  const [switchingMode, setSwitchingMode] = React.useState<boolean>(false);
  const [activePreset, setActivePreset] = React.useState<MixerPreset | null>("full");

  // Pre-selected AI tempo sections, highlight & single-zone loop
  const [zones, setZones] = React.useState<TempoZoneItem[]>([]);
  const [highlightedZoneId, setHighlightedZoneId] = React.useState<string | null>(null);
  const [loopingZoneId, setLoopingZoneId] = React.useState<string | null>(null);
  const [savingZoneEdit, setSavingZoneEdit] = React.useState<boolean>(false);

  // Manual Spacebar TAP state
  const [tapCapturing, setTapCapturing] = React.useState<boolean>(false);
  const [tapTimestamps, setTapTimestamps] = React.useState<number[]>([]);
  const [tapWasLive, setTapWasLive] = React.useState<boolean>(true);

  const [isPlaying, setIsPlaying] = React.useState(false);
  const [currentTime, setCurrentTime] = React.useState(0);
  const [duration, setDuration] = React.useState(0);
  const [levels, setLevels] = React.useState<Record<string, number>>({});
  const [activeBeatInBar, setActiveBeatInBar] = React.useState<number>(0);
  const [liveBpm, setLiveBpm] = React.useState<number>(120);

  // Global Practice Speed (0.5x .. 2.0x, pitch-preserving across entire song)
  const [playbackSpeed, setPlaybackSpeed] = React.useState<number>(1.0);
  const [changingSpeed, setChangingSpeed] = React.useState<boolean>(false);
  const [exportSpeedMode, setExportSpeedMode] = React.useState<"current" | "normal">(
    "current"
  );

  // Export state
  const [exportFormat, setExportFormat] = React.useState<ExportFormat>("wav");
  const [exportingKind, setExportingKind] = React.useState<"mix" | "stems" | null>(null);
  const [lastExportMessage, setLastExportMessage] = React.useState<string | null>(null);
  const [exportError, setExportError] = React.useState<string | null>(null);

  // Init & cleanup Web Audio engine
  React.useEffect(() => {
    engineRef.current = new StemAudioEngine();
    return () => {
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  // Apply mixer channel changes to Web Audio engine in real time
  React.useEffect(() => {
    if (channels.length > 0 && engineRef.current) {
      engineRef.current.applyMixerState(channels);
    }
  }, [channels]);

  // Sync single-zone loop region to Web Audio engine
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

  // Real-time playhead, live BPM, dynamic Compás beat-in-bar highlight & VU meters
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

        const metro = job?.metronome;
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
  }, [view, job, timeSignature]);

  // Compute live preview BPM from recorded taps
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
      if (prev.length === 0) {
        setTapWasLive(playing);
      }
      const ts =
        (prev.length === 0 ? playing : tapWasLive) && engine
          ? engine.getCurrentTime()
          : performance.now() / 1000;
      return [...prev, ts];
    });
  }, [tapWasLive]);

  const handleApplyTap = React.useCallback(async () => {
    if (!job || tapTimestamps.length < 2) return;
    setSwitchingMode(true);
    try {
      const updated = await applyManualTap(
        job.job_id,
        tapTimestamps,
        tapWasLive,
        timeSignature
      );
      const nextRev = clickRevision + 1;
      setClickRevision(nextRev);
      setMetronomeMode("tap");
      setBaseAutoMode("tap");
      setTapCapturing(false);
      setTapTimestamps([]);
      setJob((prev) => (prev ? { ...prev, metronome: updated } : prev));
      setZones(buildAutoZonesFromMetronome(updated, duration || job.duration));
      setLiveBpm(updated.avg_bpm);
      await engineRef.current?.setClickConfig(
        clickSound,
        timeSignature,
        clickAccent,
        "tap",
        nextRev,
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
    job,
    tapTimestamps,
    tapWasLive,
    timeSignature,
    clickRevision,
    duration,
    clickSound,
    clickAccent,
    playbackSpeed,
  ]);

  // Spacebar: records TAP when tapCapturing is ON, otherwise toggles Play/Pause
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
          void handleApplyTap();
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

  // Poll separation job until completion or error
  React.useEffect(() => {
    if (view !== "processing" || !job?.job_id) return;
    let active = true;

    const poll = async () => {
      try {
        const status = await fetchJobStatus(job.job_id);
        if (!active) return;
        setJob(status);

        if (status.status === "completed") {
          void refreshHealth();
          const detectedMeter: TimeSignature =
            status.metronome?.detected_time_signature ?? "4/4";

          const initChannels: MixerChannelState[] = status.tracks.map((tr) => ({
            id: tr.id,
            label: tr.label,
            subtitle: tr.subtitle,
            export_name: tr.export_name,
            is_click: tr.is_click,
            volume: tr.is_click ? 0.75 : 1.0,
            pan: 0,
            muted: false,
            solo: false,
          }));
          setChannels(initChannels);
          setClickSound("palito");
          setTimeSignature(detectedMeter);
          setClickAccent("accented");
          setMetronomeMode("standard");
          setBaseAutoMode("standard");
          setClickRevision(0);
          setPlaybackSpeed(1.0);
          setExportSpeedMode("current");
          setActivePreset("full");
          setHighlightedZoneId(null);
          setLoopingZoneId(null);
          setTapCapturing(false);
          setTapTimestamps([]);
          setLiveBpm(status.metronome?.avg_bpm ?? 120);
          setLoadingAudioText("Cargando las 5 pistas y el Click en el mezclador...");

          const engine = engineRef.current;
          let finalDur = status.duration;
          if (engine) {
            const loadedDur = await engine.loadJobTracks(
              status.job_id,
              initChannels,
              "palito",
              detectedMeter,
              "accented",
              "standard",
              0,
              (done, total) => {
                if (active) {
                  setLoadingAudioText(
                    `Cargando pistas estéreo en memoria local (${done}/${total})...`
                  );
                }
              }
            );
            if (!active) return;
            finalDur = loadedDur || status.duration;
            setDuration(finalDur);
          }
          setZones(buildAutoZonesFromMetronome(status.metronome, finalDur));
          setLoadingAudioText(null);
          setView("mixer");
          return;
        }

        if (status.status === "error") {
          setUploadError(status.error || status.message);
          setView("upload");
          return;
        }

        window.setTimeout(poll, 700);
      } catch (err) {
        if (!active) return;
        setUploadError(
          err instanceof Error ? err.message : "Error consultando el proceso local."
        );
        setView("upload");
      }
    };

    const timer = window.setTimeout(poll, 450);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [view, job?.job_id, refreshHealth]);

  const handleStartSeparation = async () => {
    if (!selectedFile) return;
    setUploadError(null);
    setLastExportMessage(null);
    setExportError(null);
    setStarting(true);

    try {
      if (job?.job_id) {
        void deleteJob(job.job_id);
      }
      engineRef.current?.stop();

      const res = await startSeparationJob(selectedFile);
      setJob({
        job_id: res.job_id,
        filename: selectedFile.name,
        status: "queued",
        stage: "queued",
        message: "Iniciando separación local en 5 pistas con Demucs...",
        progress: 2,
        eta_seconds: null,
        downloading_model: false,
        duration: 0,
        waveform: [],
        tracks: [],
        metronome: null,
        device: health?.device ?? null,
        error: null,
      });
      setView("processing");
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "No se pudo iniciar la separación."
      );
    } finally {
      setStarting(false);
    }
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
        if (preset === "full") {
          return { ...ch, volume: 1.0, muted: false, solo: false };
        }
        if (ch.id === "click") {
          return { ...ch, solo: false };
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
    void engineRef.current?.setClickConfig(
      snd,
      timeSignature,
      clickAccent,
      metronomeMode,
      clickRevision,
      playbackSpeed
    );
  };

  const handleTimeSignatureChange = (meter: TimeSignature) => {
    setTimeSignature(meter);
    void engineRef.current?.setClickConfig(
      clickSound,
      meter,
      clickAccent,
      metronomeMode,
      clickRevision,
      playbackSpeed
    );
  };

  const handleClickAccentChange = (accent: ClickAccent) => {
    setClickAccent(accent);
    void engineRef.current?.setClickConfig(
      clickSound,
      timeSignature,
      accent,
      metronomeMode,
      clickRevision,
      playbackSpeed
    );
  };

  // Global Practice Speed handler (0.5x .. 2.0x, pitch-preserving across entire song)
  const handlePlaybackSpeedChange = async (nextSpeed: number) => {
    const rounded = Math.max(0.5, Math.min(2.0, Math.round(nextSpeed * 20) / 20));
    setPlaybackSpeed(rounded);
    if (!job || !engineRef.current) return;
    setChangingSpeed(true);
    setExportError(null);
    try {
      await engineRef.current.setPlaybackSpeed(
        rounded,
        clickSound,
        timeSignature,
        clickAccent,
        metronomeMode,
        clickRevision
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "No se pudo cambiar la velocidad global."
      );
    } finally {
      setChangingSpeed(false);
    }
  };

  // Toggle "Modo tema viejo / sin metrónomo"
  const handleToggleVintageMode = async () => {
    if (!job || switchingMode) return;
    const nextAuto: "standard" | "vintage" =
      baseAutoMode === "vintage" ? "standard" : "vintage";
    setSwitchingMode(true);
    setExportError(null);
    try {
      const updated = await switchMetronomeMode(job.job_id, nextAuto);
      const nextRev = clickRevision + 1;
      setClickRevision(nextRev);
      setBaseAutoMode(nextAuto);
      setMetronomeMode(nextAuto);
      setJob((prev) => (prev ? { ...prev, metronome: updated } : prev));
      setZones(buildAutoZonesFromMetronome(updated, duration || job.duration));
      setHighlightedZoneId(null);
      setLoopingZoneId(null);
      setLiveBpm(updated.avg_bpm);
      await engineRef.current?.setClickConfig(
        clickSound,
        timeSignature,
        clickAccent,
        nextAuto,
        nextRev,
        playbackSpeed
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "No se pudo cambiar el modo de detección."
      );
    } finally {
      setSwitchingMode(false);
    }
  };

  // Clicking a chip highlights its section on the waveform and jumps to that part
  const handleClickZoneChip = (zone: TempoZoneItem) => {
    setHighlightedZoneId(zone.id);
    if (loopingZoneId && loopingZoneId !== zone.id) {
      setLoopingZoneId(null);
      engineRef.current?.setLoopRegion(null);
    }
    engineRef.current?.seek(zone.start);
    setCurrentTime(zone.start);
  };

  // Toggle "Escuchar solo esta zona en loop" inside the inline BPM editor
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

  // Saving BPM edit -> updates chip to "Editado", recalculates click ONLY in that section!
  const handleSaveZoneBpm = async (targetZone: TempoZoneItem, newBpm: number) => {
    if (!job) return;
    setSavingZoneEdit(true);
    setExportError(null);

    try {
      const updatedZones: TempoZoneItem[] = zones.map((z) =>
        z.id === targetZone.id ? { ...z, bpm: newBpm, edited: true } : z
      );

      const editedPayload = updatedZones
        .filter((z) => z.edited)
        .map((z) => ({
          id: z.id,
          start: z.start,
          end: z.end,
          bpm: z.bpm,
        }));

      const updatedMetro = await applyZoneBpmEdits(
        job.job_id,
        baseAutoMode,
        editedPayload
      );

      const nextRev = clickRevision + 1;
      setZones(updatedZones);
      setHighlightedZoneId(targetZone.id);
      setMetronomeMode("custom");
      setClickRevision(nextRev);
      setJob((prev) => (prev ? { ...prev, metronome: updatedMetro } : prev));
      setLiveBpm(newBpm);

      await engineRef.current?.setClickConfig(
        clickSound,
        timeSignature,
        clickAccent,
        "custom",
        nextRev,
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

  // Reset all manual BPM edits & TAP back to automatic detection
  const handleResetAutoMetronome = async () => {
    if (!job) return;
    setSwitchingMode(true);
    setExportError(null);
    try {
      const restored = await resetMetronomeAuto(job.job_id);
      const nextRev = clickRevision + 1;
      setClickRevision(nextRev);
      setBaseAutoMode("standard");
      setMetronomeMode("standard");
      setTapCapturing(false);
      setTapTimestamps([]);
      setHighlightedZoneId(null);
      setLoopingZoneId(null);
      engineRef.current?.setLoopRegion(null);
      setJob((prev) => (prev ? { ...prev, metronome: restored } : prev));
      setZones(buildAutoZonesFromMetronome(restored, duration || job.duration));
      setLiveBpm(restored.avg_bpm);
      await engineRef.current?.setClickConfig(
        clickSound,
        timeSignature,
        clickAccent,
        "standard",
        nextRev,
        playbackSpeed
      );
    } catch (err) {
      setExportError(
        err instanceof Error
          ? err.message
          : "No se pudo restablecer la detección automática."
      );
    } finally {
      setSwitchingMode(false);
    }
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
    if (!job) return;
    setExportingKind(kind);
    setExportError(null);
    setLastExportMessage(null);

    try {
      const fallback =
        kind === "stems"
          ? `stemnauta_pistas_${exportFormat}.zip`
          : `stemnauta_mezcla.${exportFormat}`;

      const effectiveSpeed = exportSpeedMode === "current" ? playbackSpeed : 1.0;
      const savedName = await downloadExport(
        job.job_id,
        kind,
        exportFormat,
        clickSound,
        timeSignature,
        clickAccent,
        metronomeMode,
        effectiveSpeed,
        channels,
        fallback
      );

      setLastExportMessage(
        kind === "stems"
          ? `¡Listo! Se descargó el ZIP con las 5 pistas + Click en ${exportFormat.toUpperCase()} estéreo: ${savedName}`
          : `¡Listo! Se descargó tu mezcla actual normalizada en ${exportFormat.toUpperCase()} estéreo: ${savedName}`
      );
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Error al exportar el audio."
      );
    } finally {
      setExportingKind(null);
    }
  };

  const modelInfo = health?.models?.model;
  const currentStep = view === "upload" ? 1 : view === "processing" ? 2 : 3;
  const hasManualEdits =
    metronomeMode === "custom" ||
    metronomeMode === "tap" ||
    zones.some((z) => z.edited);

  // Determine the section currently playing at `currentTime` for the main BPM display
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

  return (
    <div className="flex min-h-screen flex-col">
      <Navbar
        isDark={isDark}
        onToggleTheme={() => setIsDark((v) => !v)}
        device={health?.device ?? job?.device ?? null}
        onResetHome={view === "mixer" ? handleResetToUpload : undefined}
      />
      <LocalPrivacyBanner />

      <main className="flex-1">
        {/* Hero Header Band — exact PDFNauta web app style */}
        {view === "upload" && (
          <section className="relative overflow-hidden border-b border-border/70 bg-joapps-grid">
            <div className="pointer-events-none absolute inset-x-0 -top-24 mx-auto h-72 max-w-3xl rounded-full bg-[#FACC15]/10 blur-3xl dark:bg-[#FACC15]/[0.08]" />

            <div className="relative mx-auto max-w-7xl px-4 pb-12 pt-10 sm:px-6 sm:pb-14 sm:pt-12 lg:px-8">
              <div className="grid items-center gap-8 lg:grid-cols-12">
                <div className="lg:col-span-6">
                  <div className="inline-flex items-center gap-2 rounded-full border border-[#FACC15]/35 bg-[#FACC15]/10 px-3.5 py-1 text-xs font-semibold text-[#A16207] dark:text-[#FACC15]">
                    <Sparkles className="h-3.5 w-3.5" />
                    Familia JoApps • Aplicación Web 100% Local
                  </div>

                  <h1 className="mt-4 text-3xl font-extrabold tracking-tight text-foreground sm:text-5xl sm:leading-[1.1]">
                    Separá tu canción en{" "}
                    <span className="text-[#EAB308] dark:text-[#FACC15]">
                      5 pistas reales
                    </span>{" "}
                    con metrónomo inteligente
                  </h1>

                  <p className="mt-4 max-w-2xl text-sm leading-relaxed text-muted-foreground sm:text-base">
                    <strong className="text-foreground">
                      Tu música nunca sale de tu equipo.
                    </strong>{" "}
                    Separá Voz, Batería, Bajo, Guitarra y Otros (Piano, sintes y efectos) con
                    Demucs en local, detectá tempo variable y compás (4/4, 3/4, 6/8), paneá
                    cada pista en estéreo y descargá el ZIP o tu mezcla exacta.
                  </p>

                  <div className="mt-6 flex flex-wrap gap-2.5 text-xs font-medium text-muted-foreground">
                    <span className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 font-semibold text-emerald-700 dark:text-emerald-300">
                      <ShieldCheck className="h-4 w-4 text-emerald-500" />
                      Tu música nunca sale de tu equipo
                    </span>
                    <span className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-card/80 px-3 py-1.5">
                      <Lock className="h-4 w-4 text-[#FACC15]" />
                      100% Local y Offline
                    </span>
                    <span className="inline-flex items-center gap-1.5 rounded-xl border border-border bg-card/80 px-3 py-1.5">
                      {health?.device?.is_gpu ? (
                        <Zap className="h-4 w-4 text-[#FACC15]" />
                      ) : (
                        <Cpu className="h-4 w-4 text-[#FACC15]" />
                      )}
                      {health?.device ? health.device.label : "Detectando GPU / CPU..."}
                    </span>
                  </div>
                </div>

                <div className="lg:col-span-6">
                  <Card className="p-5 sm:p-6">
                    <AudioDropzone
                      onFileSelected={(file) => {
                        setSelectedFile(file);
                        setUploadError(null);
                      }}
                      selectedFile={selectedFile}
                      disabled={starting}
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
                          Separación fija en 5 pistas + Metrónomo Click
                        </span>
                        <Badge variant="default" className="text-[10px]">
                          Demucs Local
                        </Badge>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {[
                          "Voz",
                          "Batería",
                          "Bajo",
                          "Guitarra",
                          "Otros (Piano, sintes, FX)",
                          "Click inteligente",
                        ].map((stem) => (
                          <span
                            key={stem}
                            className="rounded-lg border border-border bg-card px-2 py-0.5 text-[11px] font-semibold text-foreground"
                          >
                            {stem}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-border/70 bg-secondary/40 px-3 py-2 text-[11px] text-muted-foreground">
                      <span className="inline-flex items-center gap-1.5">
                        <HardDrive className="h-3.5 w-3.5 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
                        {modelInfo?.cached ? (
                          <span className="font-medium text-emerald-700 dark:text-emerald-400">
                            Modelo Demucs ya descargado localmente • Listo 100% offline
                          </span>
                        ) : (
                          <span>
                            Primera vez: descarga única del modelo Demucs (~
                            {modelInfo?.approx_mb ?? 175} MB), después funciona 100% offline
                          </span>
                        )}
                      </span>
                    </div>

                    {backendError && (
                      <div className="mt-3 flex items-start gap-2 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-[#FACC15]">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{backendError}</span>
                      </div>
                    )}

                    {uploadError && (
                      <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 p-3 text-xs text-red-500">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{uploadError}</span>
                      </div>
                    )}

                    <Button
                      type="button"
                      size="lg"
                      disabled={!selectedFile || starting || !health}
                      onClick={handleStartSeparation}
                      className="mt-4 w-full text-sm font-extrabold"
                    >
                      {starting ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          Iniciando separación local...
                        </>
                      ) : !health ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          Iniciando motor local Demucs...
                        </>
                      ) : (
                        <>
                          <AudioWaveform className="h-4 w-4" />
                          Separar en 5 pistas y detectar metrónomo
                          <ArrowRight className="h-4 w-4" />
                        </>
                      )}
                    </Button>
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
              {[
                {
                  step: "Paso 1",
                  title: "Subí tu canción",
                  desc: "Compatible con MP3, WAV, FLAC y M4A. Procesado 100% en tu propio equipo.",
                },
                {
                  step: "Paso 2",
                  title: "Separar en 5 pistas",
                  desc: "Voz, Batería, Bajo, Guitarra y Otros (piano, sintes y efectos) con Demucs + GPU/CPU.",
                },
                {
                  step: "Paso 3",
                  title: "Mezclar + Click + Pan",
                  desc: "Tempo real variable, compás (4/4, 3/4, 6/8), acentuación, Mute, Solo, Volumen y Paneo L/R.",
                },
                {
                  step: "Paso 4",
                  title: "Descargar ZIP o Mezcla",
                  desc: "Pistas individuales en ZIP o mezcla actual normalizada en WAV o MP3 estéreo.",
                },
              ].map((item) => (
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
        {view === "processing" && job && (
          <section className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
            <SeparationPanel job={job} />
            {loadingAudioText && (
              <div className="mx-auto mt-4 flex max-w-3xl items-center justify-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                <Loader2 className="h-4 w-4 animate-spin" />
                {loadingAudioText}
              </div>
            )}
          </section>
        )}

        {/* Full Studio Mixer & Export View */}
        {view === "mixer" && job && (
          <section className="mx-auto max-w-7xl space-y-6 px-4 pt-6 sm:px-6 lg:px-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="local" className="py-1 text-xs">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  5 pistas separadas localmente
                  {job.elapsed_seconds ? ` en ${job.elapsed_seconds}s` : ""}
                </Badge>
                <Badge variant="outline" className="py-1 text-xs">
                  <Disc3 className="h-3.5 w-3.5 text-[#FACC15]" />
                  Paso {currentStep} de 4 • Mezclador y Exportación Estéreo
                </Badge>
              </div>

              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={handleResetToUpload}
                className="border-[#FACC15]/40 hover:border-[#FACC15] hover:bg-[#FACC15]/10"
              >
                <PlusCircle className="h-4 w-4 text-[#CA8A04] dark:text-[#FACC15]" />
                Cargar otra canción
              </Button>
            </div>

            <TransportBar
              filename={job.filename}
              isPlaying={isPlaying}
              currentTime={currentTime}
              duration={duration || job.duration}
              waveform={job.waveform}
              metronome={job.metronome}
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
              onSaveZoneBpm={(z, bpm) => void handleSaveZoneBpm(z, bpm)}
              onResetAuto={() => void handleResetAutoMetronome()}
            />

            <MixerBoard
              channels={channels}
              clickSound={clickSound}
              timeSignature={timeSignature}
              detectedTimeSignature={
                job.metronome?.detected_time_signature ?? "4/4"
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
              onApplyTap={() => void handleApplyTap()}
              onCancelTapCapture={() => {
                setTapCapturing(false);
                setTapTimestamps([]);
              }}
              onRestoreAutoMetronome={() => void handleResetAutoMetronome()}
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
      </main>

      <Footer />
    </div>
  );
}

export default App;
