import * as React from "react";
import {
  Activity,
  Check,
  Gauge,
  Loader2,
  Pause,
  Pencil,
  Play,
  Repeat,
  RotateCcw,
  Square,
  TrendingUp,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { useLanguage } from "@/context/language-context";
import { cn, formatSpeedLabel, formatTime } from "@/lib/utils";
import type {
  ClickAccent,
  MetronomeData,
  TempoZoneItem,
  TimeSignature,
} from "@/types/stemnauta";

interface TransportBarProps {
  filename: string;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  waveform: number[];
  metronome: MetronomeData | null;
  timeSignature: TimeSignature;
  clickAccent: ClickAccent;
  activeBeatInBar: number;
  currentSection: TempoZoneItem | null;
  displayBpm: number;
  playbackSpeed: number;
  changingSpeed: boolean;
  zones: TempoZoneItem[];
  highlightedZoneId: string | null;
  loopingZoneId: string | null;
  hasManualEdits: boolean;
  savingZoneEdit: boolean;
  onPlayPause: () => void;
  onStop: () => void;
  onSeek: (seconds: number) => void;
  onPlaybackSpeedChange: (speed: number) => void;
  onClickZoneChip: (zone: TempoZoneItem) => void;
  onToggleLoopZone: (zone: TempoZoneItem) => void;
  onStopLoop: () => void;
  onSaveZoneBpm: (zone: TempoZoneItem, newBpm: number) => void;
  onResetAuto: () => void;
}

const BEATS_PER_BAR: Record<TimeSignature, number> = {
  "4/4": 4,
  "3/4": 3,
  "6/8": 6,
};

const SPEED_PRESETS: Array<{ value: number; label: string }> = [
  { value: 0.5, label: "0.5x" },
  { value: 0.75, label: "0.75x" },
  { value: 0.85, label: "0.85x" },
  { value: 1.0, label: "1x (Normal)" },
  { value: 1.15, label: "1.15x" },
  { value: 1.25, label: "1.25x" },
  { value: 1.5, label: "1.5x" },
];

export function TransportBar({
  filename,
  isPlaying,
  currentTime,
  duration,
  waveform,
  metronome,
  timeSignature,
  clickAccent,
  activeBeatInBar,
  currentSection,
  displayBpm,
  playbackSpeed,
  changingSpeed,
  zones,
  highlightedZoneId,
  loopingZoneId,
  hasManualEdits,
  savingZoneEdit,
  onPlayPause,
  onStop,
  onSeek,
  onPlaybackSpeedChange,
  onClickZoneChip,
  onToggleLoopZone,
  onStopLoop,
  onSaveZoneBpm,
  onResetAuto,
}: TransportBarProps) {
  const { t } = useLanguage();
  const waveRef = React.useRef<HTMLDivElement>(null);

  // Inline BPM editor state (shared by top-right main BPM pencil AND every chip pencil)
  const [editingZone, setEditingZone] = React.useState<TempoZoneItem | null>(null);
  const [bpmInput, setBpmInput] = React.useState<string>("120.0");

  // Fine slider local draft so sliding stays buttery smooth and commits cleanly
  const [sliderSpeed, setSliderSpeed] = React.useState<number>(playbackSpeed);
  React.useEffect(() => {
    setSliderSpeed(playbackSpeed);
  }, [playbackSpeed]);

  const effectiveBpm = Math.round(displayBpm * playbackSpeed * 10) / 10;
  const isModifiedSpeed = Math.abs(playbackSpeed - 1.0) >= 0.005;

  // Simple click-to-seek on the visual-only waveform (no dragging/selecting)
  const handleWaveClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!waveRef.current || duration <= 0) return;
    const rect = waveRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(ratio * duration);
  };

  const openEditorForZone = (zone: TempoZoneItem) => {
    setEditingZone(zone);
    setBpmInput(zone.bpm.toFixed(1));
  };

  const openEditorForCurrentSection = () => {
    if (currentSection) {
      openEditorForZone(currentSection);
      return;
    }
    if (zones.length > 0) {
      openEditorForZone(zones[0]);
      return;
    }
    openEditorForZone({
      id: "sec_full",
      start: 0,
      end: Math.max(1, duration),
      bpm: Number(displayBpm.toFixed(1)),
      edited: false,
    });
  };

  const adjustDraftBpm = (delta: number) => {
    const parsed = parseFloat(bpmInput);
    const base = Number.isFinite(parsed) ? parsed : displayBpm;
    const next = Math.max(30, Math.min(260, Math.round((base + delta) * 10) / 10));
    setBpmInput(next.toFixed(1));
  };

  const commitDraftBpm = () => {
    if (!editingZone) return;
    const parsed = parseFloat(bpmInput);
    if (!Number.isFinite(parsed) || parsed < 30 || parsed > 260) return;
    const rounded = Math.round(parsed * 10) / 10;
    onSaveZoneBpm(editingZone, rounded);
    setEditingZone(null);
  };

  const handleCloseEditor = () => {
    if (editingZone && loopingZoneId === editingZone.id) {
      onStopLoop();
    }
    setEditingZone(null);
  };

  const progressRatio = duration > 0 ? Math.min(1, currentTime / duration) : 0;
  const beatCount = BEATS_PER_BAR[timeSignature] ?? 4;
  const beatSlots = Array.from({ length: beatCount }, (_, idx) => idx + 1);

  const highlightedZone = React.useMemo(() => {
    if (editingZone) return editingZone;
    if (highlightedZoneId) {
      const found = zones.find((z) => z.id === highlightedZoneId);
      if (found) return found;
    }
    return currentSection;
  }, [editingZone, highlightedZoneId, zones, currentSection]);

  // Keep waveform vertical markers non-overlapping and legible
  const visibleWaveMarkers = React.useMemo(() => {
    if (!metronome || duration <= 0) return [];
    const result: Array<{ time: number; bpm: number; edited: boolean }> = [];
    let lastPct = -10;
    for (const z of zones) {
      const pct = (z.start / duration) * 100;
      if (z.edited || pct - lastPct >= 8.5) {
        result.push({ time: z.start, bpm: z.bpm, edited: z.edited });
        lastPct = pct;
      }
    }
    return result;
  }, [zones, metronome, duration]);

  const isEditingZoneLooping =
    editingZone !== null && loopingZoneId === editingZone.id;

  return (
    <Card className="p-4 sm:p-6">
      {/* Top row: Song title + Main Section BPM (Editable!) & Dynamic Compás */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
        <div className="flex min-w-0 flex-wrap items-center gap-3 sm:flex-nowrap">
          <div className="flex shrink-0 items-center gap-2">
            <Button
              type="button"
              size="lg"
              onClick={onPlayPause}
              className="h-12 w-12 rounded-2xl p-0"
              aria-label={isPlaying ? t.transport.pause : t.transport.play}
            >
              {isPlaying ? (
                <Pause className="h-5 w-5 fill-current" />
              ) : (
                <Play className="ml-0.5 h-5 w-5 fill-current" />
              )}
            </Button>
            <Button
              type="button"
              variant="outline"
              size="icon"
              onClick={onStop}
              className="h-10 w-10 rounded-xl"
              title={t.transport.stopTitle}
              aria-label={t.transport.stop}
            >
              <Square className="h-4 w-4 fill-current" />
            </Button>
            <Button
              type="button"
              variant="outline"
              size="icon"
              onClick={() => onSeek(0)}
              className="h-10 w-10 rounded-xl"
              title={t.transport.restartTitle}
              aria-label={t.transport.restart}
            >
              <RotateCcw className="h-4 w-4" />
            </Button>
          </div>

          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="max-w-xs truncate text-base font-extrabold text-foreground sm:max-w-md sm:text-lg">
                {filename}
              </h2>
              <Badge variant="beta" className="text-[11px]">
                {t.transport.badgeStems}
              </Badge>
            </div>
            <p className="mt-0.5 font-mono text-xs text-muted-foreground tabular-nums">
              {formatTime(currentTime)} / {formatTime(duration)}
            </p>
          </div>
        </div>

        {/* Main BPM of currently playing section (with pencil button) + Compás */}
        {metronome && (
          <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-border bg-background/70 px-4 py-2.5">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] dark:text-[#FACC15]">
                <Activity className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="text-xl font-extrabold tabular-nums text-foreground">
                    {effectiveBpm.toFixed(1)}
                  </span>
                  <span className="text-xs font-bold text-[#CA8A04] dark:text-[#FACC15]">
                    BPM
                  </span>
                  <button
                    type="button"
                    onClick={openEditorForCurrentSection}
                    title={t.transport.editCurrentBpmTitle}
                    aria-label={t.transport.editCurrentBpmTitle}
                    className="ml-0.5 inline-flex h-6 w-6 items-center justify-center rounded-lg border border-border bg-secondary/70 text-muted-foreground transition-colors hover:border-[#FACC15] hover:bg-[#FACC15]/15 hover:text-[#CA8A04] dark:hover:text-[#FACC15]"
                  >
                    <Pencil className="h-3 w-3" />
                  </button>
                </div>
                <p className="text-[11px] text-muted-foreground">
                  {isModifiedSpeed
                    ? `${t.transport.speedIn} ${formatSpeedLabel(playbackSpeed)} (${t.transport.originalWord} ${displayBpm.toFixed(1)} BPM)`
                    : currentSection
                      ? `${t.transport.sectionWord} ${formatTime(currentSection.start)} – ${formatTime(currentSection.end)}`
                      : metronome.has_tempo_changes
                        ? `${t.transport.variableTempo} (${metronome.min_bpm.toFixed(0)}–${metronome.max_bpm.toFixed(0)} BPM)`
                        : `${t.transport.stableTempo} (~${metronome.avg_bpm.toFixed(1)} BPM)`}
                </p>
              </div>
            </div>

            <div className="hidden h-8 w-px bg-border sm:block" />

            {/* Beat slots adapted to selected Compás (4/4, 3/4, 6/8) */}
            <div className="flex flex-col items-center gap-1">
              <div className="flex items-center gap-1.5">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                  {t.transport.meterLabel}
                </span>
                <span className="rounded bg-[#FACC15]/20 px-1.5 py-0.5 font-mono text-[10px] font-extrabold text-[#CA8A04] dark:text-[#FACC15]">
                  {timeSignature}
                </span>
              </div>
              <div className="flex items-center gap-1">
                {beatSlots.map((beatNum) => {
                  const isHit = isPlaying && activeBeatInBar === beatNum;
                  const isOne = beatNum === 1;
                  const emphasizeOne = clickAccent !== "flat";
                  const mutedSlot = clickAccent === "downbeat_only" && !isOne;

                  return (
                    <span
                      key={beatNum}
                      className={cn(
                        "flex h-6 w-6 items-center justify-center rounded-lg border text-[11px] font-extrabold transition-all duration-75",
                        isHit && isOne && emphasizeOne
                          ? "scale-110 border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-md shadow-[#FACC15]/40"
                          : isHit && !mutedSlot
                            ? "scale-105 border-emerald-400 bg-emerald-500 text-white"
                            : isOne && emphasizeOne
                              ? "border-[#FACC15]/40 bg-[#FACC15]/10 text-[#CA8A04] dark:text-[#FACC15]"
                              : mutedSlot
                                ? "border-border/50 bg-secondary/30 text-muted-foreground/45"
                                : "border-border bg-secondary/60 text-muted-foreground"
                      )}
                    >
                      {beatNum}
                    </span>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Global Practice Speed Section ("Velocidad de práctica") */}
      <div className="mt-4 rounded-2xl border border-border bg-background/70 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] dark:text-[#FACC15]">
              {changingSpeed ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Gauge className="h-4 w-4" />
              )}
            </div>
            <div>
              <span className="block text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
                {t.transport.practiceSpeedLabel}
              </span>
              <span className="text-base font-extrabold tracking-tight text-foreground sm:text-lg">
                {t.transport.speedPrefix}{" "}
                <span className="text-[#CA8A04] dark:text-[#FACC15]">
                  {formatSpeedLabel(sliderSpeed)}
                </span>{" "}
                {t.transport.wholeSongSuffix}
              </span>
            </div>
            <Badge variant="local" className="text-[10px]">
              {t.transport.pitchIntact}
            </Badge>
          </div>

          <Button
            type="button"
            variant={isModifiedSpeed ? "default" : "outline"}
            size="sm"
            disabled={!isModifiedSpeed || changingSpeed}
            onClick={() => onPlaybackSpeedChange(1.0)}
            className="h-8 text-xs font-extrabold"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t.transport.backTo1x}
          </Button>
        </div>

        <div className="mt-3 flex flex-col gap-3 lg:flex-row lg:items-center">
          {/* Quick Global Speed Preset Buttons */}
          <div className="flex flex-wrap items-center gap-1.5">
            {SPEED_PRESETS.map((preset) => {
              const active = Math.abs(playbackSpeed - preset.value) < 0.005;
              const presetLabel =
                preset.value === 1.0 ? t.transport.normal1x : preset.label;
              return (
                <button
                  key={preset.value}
                  type="button"
                  disabled={changingSpeed}
                  onClick={() => onPlaybackSpeedChange(preset.value)}
                  className={cn(
                    "rounded-xl border px-2.5 py-1.5 font-mono text-xs font-extrabold transition-all disabled:opacity-60",
                    active
                      ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                      : "border-border bg-card text-foreground hover:border-[#FACC15]/60 hover:bg-secondary/70"
                  )}
                >
                  {presetLabel}
                </button>
              );
            })}
          </div>

          {/* Fine Slider 0.5x -> 1.5x in 0.05x increments (1.0x dead center) */}
          <div className="flex flex-1 items-center gap-2.5 lg:pl-2">
            <span className="font-mono text-[11px] font-bold text-muted-foreground">
              0.5x
            </span>
            <input
              type="range"
              min={0.5}
              max={1.5}
              step={0.05}
              disabled={changingSpeed}
              value={sliderSpeed}
              onChange={(e) => setSliderSpeed(Number(e.target.value))}
              onDoubleClick={() => {
                if (!changingSpeed && Math.abs(playbackSpeed - 1.0) >= 0.005) {
                  onPlaybackSpeedChange(1.0);
                }
              }}
              onMouseUp={() => {
                if (Math.abs(sliderSpeed - playbackSpeed) >= 0.005) {
                  onPlaybackSpeedChange(sliderSpeed);
                }
              }}
              onTouchEnd={() => {
                if (Math.abs(sliderSpeed - playbackSpeed) >= 0.005) {
                  onPlaybackSpeedChange(sliderSpeed);
                }
              }}
              onKeyUp={() => {
                if (Math.abs(sliderSpeed - playbackSpeed) >= 0.005) {
                  onPlaybackSpeedChange(sliderSpeed);
                }
              }}
              title="Doble clic para volver a 1x (Normal)"
              aria-label="Control fino de velocidad global (0.5x a 1.5x)"
              className="stemnauta-slider flex-1"
            />
            <span className="font-mono text-[11px] font-bold text-muted-foreground">
              1.5x
            </span>
          </div>
        </div>
      </div>

      {/* Visual-only Waveform (click to seek, highlights active & edited AI sections) */}
      <div className="mt-5">
        <div
          ref={waveRef}
          onClick={handleWaveClick}
          role="slider"
          aria-label="Línea de tiempo de la canción"
          aria-valuemin={0}
          aria-valuemax={Math.round(duration)}
          aria-valuenow={Math.round(currentTime)}
          tabIndex={0}
          className="relative flex h-20 w-full cursor-pointer select-none items-center gap-[2px] overflow-hidden rounded-xl border border-border bg-background/80 px-2 py-2"
        >
          {/* Shaded overlay for edited AI sections */}
          {duration > 0 &&
            zones
              .filter((z) => z.edited)
              .map((z) => {
                const leftPct = Math.max(0, Math.min(100, (z.start / duration) * 100));
                const widthPct = Math.max(
                  0.6,
                  Math.min(100 - leftPct, ((z.end - z.start) / duration) * 100)
                );
                return (
                  <div
                    key={`edited_${z.id}`}
                    className="pointer-events-none absolute inset-y-0 border-x border-[#FACC15]/55 bg-[#FACC15]/15"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                );
              })}

          {/* Shaded overlay for currently highlighted / active section */}
          {highlightedZone && duration > 0 && (
            <div
              className="pointer-events-none absolute inset-y-0 z-10 border-x-2 border-sky-400 bg-sky-500/22 transition-all duration-150"
              style={{
                left: `${Math.max(0, Math.min(100, (highlightedZone.start / duration) * 100))}%`,
                width: `${Math.max(
                  0.8,
                  Math.min(
                    100,
                    ((highlightedZone.end - highlightedZone.start) / duration) * 100
                  )
                )}%`,
              }}
            >
              <span className="absolute bottom-1 left-1 rounded bg-sky-500/90 px-1.5 py-0.5 font-mono text-[9px] font-bold text-white shadow">
                {formatTime(highlightedZone.start)} – {formatTime(highlightedZone.end)}
              </span>
            </div>
          )}

          {/* Waveform bars */}
          {(waveform.length > 0 ? waveform : new Array(120).fill(0.25)).map(
            (peak, idx, arr) => {
              const barRatio = idx / arr.length;
              const passed = barRatio <= progressRatio;
              const heightPct = Math.max(12, Math.round(peak * 100));
              return (
                <div
                  key={idx}
                  className={cn(
                    "flex-1 rounded-full transition-colors duration-75",
                    passed
                      ? "bg-[#FACC15]"
                      : "bg-muted-foreground/25 hover:bg-muted-foreground/40"
                  )}
                  style={{ height: `${heightPct}%` }}
                />
              );
            }
          )}

          {/* Clean non-overlapping section markers */}
          {visibleWaveMarkers.map((m, i) => {
            if (duration <= 0) return null;
            const leftPct = Math.max(0, Math.min(95, (m.time / duration) * 100));
            return (
              <div
                key={i}
                className={cn(
                  "pointer-events-none absolute inset-y-0 w-0.5",
                  m.edited ? "bg-[#FACC15]/90" : "bg-emerald-400/70"
                )}
                style={{ left: `${leftPct}%` }}
              >
                <span
                  className={cn(
                    "absolute left-1 top-1 whitespace-nowrap rounded px-1 py-0.5 text-[9px] font-bold shadow",
                    m.edited
                      ? "bg-[#FACC15] text-[#0A0A0A]"
                      : "bg-emerald-500/90 text-white"
                  )}
                >
                  {m.bpm.toFixed(m.edited ? 1 : 0)} BPM
                </span>
              </div>
            );
          })}

          {/* Playhead line */}
          <div
            className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-foreground shadow-[0_0_8px_rgba(250,204,21,0.9)]"
            style={{ left: `${progressRatio * 100}%` }}
          />
        </div>

        {/* Helper caption */}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
          <span>{t.transport.waveHelper}</span>

          {loopingZoneId && (
            <button
              type="button"
              onClick={onStopLoop}
              className="inline-flex items-center gap-1 rounded-md border border-[#FACC15] bg-[#FACC15]/20 px-2 py-0.5 text-[11px] font-bold text-[#CA8A04] dark:text-[#FACC15]"
            >
              <Repeat className="h-3 w-3" />
              {t.transport.loopActive}
            </button>
          )}
        </div>

        {/* Inline Editor right above the chips when editing any section */}
        {editingZone && (
          <div className="mt-3 flex flex-col gap-3 rounded-2xl border border-[#FACC15]/55 bg-[#FACC15]/[0.08] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-extrabold text-foreground">
                <Pencil className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
                <span>
                  {t.transport.editBpmTitle} {formatTime(editingZone.start)}{" "}
                  {t.transport.toWord} {formatTime(editingZone.end)}
                </span>
              </div>

              <button
                type="button"
                onClick={() => onToggleLoopZone(editingZone)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-bold transition-all",
                  isEditingZoneLooping
                    ? "border-sky-400 bg-sky-500 text-white shadow-sm"
                    : "border-border bg-card text-foreground hover:border-[#FACC15] hover:bg-[#FACC15]/15"
                )}
              >
                <Repeat className="h-3.5 w-3.5" />
                {isEditingZoneLooping
                  ? t.transport.stopLoopZone
                  : t.transport.listenLoopZone}
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => adjustDraftBpm(-1)}
                  className="h-8 px-2.5 font-mono text-xs"
                >
                  -1
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => adjustDraftBpm(-0.1)}
                  className="h-8 px-2.5 font-mono text-xs"
                >
                  -0.1
                </Button>

                <div className="relative flex items-center">
                  <input
                    type="number"
                    step="0.1"
                    min="30"
                    max="260"
                    value={bpmInput}
                    onChange={(e) => setBpmInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        commitDraftBpm();
                      } else if (e.key === "Escape") {
                        handleCloseEditor();
                      }
                    }}
                    aria-label="Valor de BPM de la sección"
                    className="h-8 w-24 rounded-lg border border-[#FACC15]/60 bg-background px-2.5 pr-9 text-center font-mono text-xs font-extrabold text-foreground focus:outline-none focus:ring-2 focus:ring-[#FACC15]"
                  />
                  <span className="pointer-events-none absolute right-2 text-[10px] font-bold text-muted-foreground">
                    BPM
                  </span>
                </div>

                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => adjustDraftBpm(0.1)}
                  className="h-8 px-2.5 font-mono text-xs"
                >
                  +0.1
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => adjustDraftBpm(1)}
                  className="h-8 px-2.5 font-mono text-xs"
                >
                  +1
                </Button>
              </div>

              <div className="flex items-center gap-1.5">
                <Button
                  type="button"
                  size="sm"
                  disabled={savingZoneEdit}
                  onClick={commitDraftBpm}
                  className="h-8 px-3.5 text-xs font-extrabold"
                >
                  {savingZoneEdit ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Check className="h-3.5 w-3.5" />
                  )}
                  {t.transport.saveBtn}
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={handleCloseEditor}
                  className="h-8 px-3 text-xs"
                >
                  {t.transport.cancelBtn}
                </Button>
              </div>
            </div>
          </div>
        )}

        {/* Pre-selected AI "Cambios de tempo detectados" Chips */}
        {zones.length > 0 && (
          <div className="mt-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700 dark:text-emerald-400">
                <TrendingUp className="h-3.5 w-3.5" />
                {t.transport.tempoChangesLabel} ({zones.length}{" "}
                {t.transport.sectionsWord}):
              </span>

              {hasManualEdits && (
                <button
                  type="button"
                  onClick={() => {
                    setEditingZone(null);
                    onResetAuto();
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-secondary/70 px-2.5 py-1 text-[11px] font-bold text-foreground transition-colors hover:border-[#FACC15] hover:bg-[#FACC15]/15"
                >
                  <RotateCcw className="h-3 w-3 text-[#CA8A04] dark:text-[#FACC15]" />
                  {t.transport.resetAutoBtn}
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {zones.map((z) => {
                const isActive =
                  editingZone?.id === z.id ||
                  highlightedZoneId === z.id ||
                  (!highlightedZoneId && currentSection?.id === z.id);
                const hasShift =
                  z.fromBpm !== undefined && Math.abs(z.bpm - z.fromBpm) >= 1.5;

                const labelText = z.edited
                  ? `${formatTime(z.start)} • ${z.bpm.toFixed(1)} BPM - ${t.transport.editedWord}`
                  : hasShift
                    ? `${formatTime(z.start)} • ${Math.round(z.fromBpm!)} → ${Math.round(z.bpm)} BPM`
                    : `${formatTime(z.start)} • ${Math.round(z.bpm)} BPM`;

                return (
                  <div
                    key={z.id}
                    className={cn(
                      "inline-flex items-center overflow-hidden rounded-lg border text-[11px] font-semibold transition-all",
                      z.edited
                        ? isActive
                          ? "border-[#FACC15] bg-[#FACC15]/25 text-foreground ring-1 ring-[#FACC15]/60"
                          : "border-[#FACC15]/65 bg-[#FACC15]/15 text-[#A16207] dark:text-[#FACC15]"
                        : isActive
                          ? "border-sky-400 bg-sky-500/20 text-sky-700 ring-1 ring-sky-400/50 dark:text-sky-200"
                          : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => onClickZoneChip(z)}
                      title={`Saltar a sección ${formatTime(z.start)} – ${formatTime(z.end)}`}
                      className="px-2.5 py-1 transition-colors hover:bg-black/5 dark:hover:bg-white/10"
                    >
                      {labelText}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onClickZoneChip(z);
                        openEditorForZone(z);
                      }}
                      title={`Editar BPM de la sección ${formatTime(z.start)} – ${formatTime(z.end)}`}
                      aria-label={`Editar BPM sección ${formatTime(z.start)}`}
                      className="flex items-center justify-center border-l border-current/20 px-1.5 py-1 opacity-80 transition-all hover:bg-black/10 hover:opacity-100 dark:hover:bg-white/15"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}
