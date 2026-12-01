import {
  Bell,
  Check,
  Disc3,
  Drum,
  Guitar,
  Hand,
  Loader2,
  MicOff,
  Music2,
  RotateCcw,
  Sliders,
  Sparkles,
  Timer,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { MixerChannel } from "@/components/mixer-channel";
import { cn } from "@/lib/utils";
import type {
  ClickAccent,
  ClickSound,
  MetronomeMode,
  MixerChannelState,
  MixerPreset,
  TimeSignature,
  TrackId,
} from "@/types/stemnauta";

interface MixerBoardProps {
  channels: MixerChannelState[];
  clickSound: ClickSound;
  timeSignature: TimeSignature;
  detectedTimeSignature: TimeSignature;
  clickAccent: ClickAccent;
  metronomeMode: MetronomeMode;
  vintageActive: boolean;
  switchingMetronomeMode: boolean;
  tapCaptureActive: boolean;
  tapCount: number;
  tapPreviewBpm: number | null;
  tapApplying: boolean;
  tapError: string | null;
  levels: Record<string, number>;
  activePreset: MixerPreset | null;
  masterVolume: number;
  masterMuted: boolean;
  onMasterVolumeChange: (volume: number) => void;
  onToggleMasterMute: () => void;
  onApplyPreset: (preset: MixerPreset) => void;
  onClickSoundChange: (sound: ClickSound) => void;
  onTimeSignatureChange: (meter: TimeSignature) => void;
  onClickAccentChange: (accent: ClickAccent) => void;
  onToggleVintageMode: () => void;
  onStartTapCapture: () => void;
  onRecordTap: () => void;
  onApplyTap: () => void;
  onCancelTapCapture: () => void;
  onRestoreAutoMetronome: () => void;
  onChannelChange: (id: TrackId, patch: Partial<MixerChannelState>) => void;
  onToggleMute: (id: TrackId) => void;
  onToggleSolo: (id: TrackId) => void;
}

const CLICK_OPTIONS: { id: ClickSound; label: string; desc: string }[] = [
  { id: "palito", label: "Palito", desc: "Madera clásico" },
  { id: "campana", label: "Campana en el 1", desc: "Cencerro + palito" },
  { id: "shaker", label: "Shaker", desc: "Shaker rítmico" },
];

const METER_OPTIONS: TimeSignature[] = ["4/4", "3/4", "6/8"];

const ACCENT_OPTIONS: { id: ClickAccent; label: string; desc: string }[] = [
  { id: "accented", label: "Acentuado", desc: "Tiempo 1 distinto" },
  { id: "flat", label: "Sin acentuación", desc: "Todos iguales" },
  { id: "downbeat_only", label: "Solo tiempo 1", desc: "Un golpe por compás" },
];

const PRESET_BUTTONS: {
  id: MixerPreset;
  label: string;
  subtitle: string;
  icon: typeof MicOff;
}[] = [
  { id: "karaoke", label: "Karaoke", subtitle: "Mutea Voz", icon: MicOff },
  {
    id: "drums",
    label: "Practicar Batería",
    subtitle: "Mutea Batería",
    icon: Drum,
  },
  { id: "bass", label: "Practicar Bajo", subtitle: "Mutea Bajo", icon: Music2 },
  {
    id: "guitar",
    label: "Practicar Guitarra",
    subtitle: "Mutea Guitarra",
    icon: Guitar,
  },
  {
    id: "full",
    label: "Mezcla completa",
    subtitle: "Todo al 100%",
    icon: Sliders,
  },
];

export function MixerBoard({
  channels,
  clickSound,
  timeSignature,
  detectedTimeSignature,
  clickAccent,
  metronomeMode,
  vintageActive,
  switchingMetronomeMode,
  tapCaptureActive,
  tapCount,
  tapPreviewBpm,
  tapApplying,
  tapError,
  levels,
  activePreset,
  masterVolume,
  masterMuted,
  onMasterVolumeChange,
  onToggleMasterMute,
  onApplyPreset,
  onClickSoundChange,
  onTimeSignatureChange,
  onClickAccentChange,
  onToggleVintageMode,
  onStartTapCapture,
  onRecordTap,
  onApplyTap,
  onCancelTapCapture,
  onRestoreAutoMetronome,
  onChannelChange,
  onToggleMute,
  onToggleSolo,
}: MixerBoardProps) {
  const anySolo = channels.some((c) => c.solo);
  const clickChannel = channels.find((c) => c.id === "click");
  const clickEnabled = clickChannel ? !clickChannel.muted : false;

  return (
    <div className="space-y-5">
      {/* Quick Presets Card */}
      <Card className="p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#CA8A04] dark:text-[#FACC15]" />
            <h3 className="text-sm font-extrabold text-foreground">
              Accesos rápidos de práctica
            </h3>
          </div>
          <span className="text-[11px] text-muted-foreground">
            Lo que escuchás en el mezclador es exactamente lo que descargás
          </span>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
          {PRESET_BUTTONS.map((preset) => {
            const Icon = preset.icon;
            const isActive = activePreset === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onApplyPreset(preset.id)}
                className={cn(
                  "flex flex-col items-start rounded-xl border px-3 py-2.5 text-left transition-all",
                  isActive
                    ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                    : "border-border bg-background/80 text-foreground hover:border-[#FACC15]/60 hover:bg-card"
                )}
              >
                <div className="flex items-center gap-1.5">
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span className="text-xs font-extrabold">{preset.label}</span>
                </div>
                <span
                  className={cn(
                    "mt-0.5 text-[10px] font-medium",
                    isActive ? "text-[#0A0A0A]/80" : "text-muted-foreground"
                  )}
                >
                  {preset.subtitle}
                </span>
              </button>
            );
          })}
        </div>
      </Card>

      {/* Smart Metronome Full Controls: Compás + Sonido + Acentuación + Volumen */}
      <Card className="p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 pb-3.5">
          <div className="flex flex-wrap items-center gap-2">
            <Timer className="h-4 w-4 text-emerald-500" />
            <h3 className="text-sm font-extrabold text-foreground">
              Metrónomo inteligente
            </h3>
            <Badge variant="local" className="text-[11px]">
              Compás detectado: {detectedTimeSignature}
            </Badge>
          </div>

          {clickChannel && (
            <button
              type="button"
              onClick={() => onToggleMute("click")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-bold transition-all",
                clickEnabled
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                  : "border-border bg-secondary text-muted-foreground hover:text-foreground"
              )}
            >
              <span
                className={cn(
                  "h-2 w-2 rounded-full",
                  clickEnabled ? "bg-emerald-500" : "bg-muted-foreground/50"
                )}
              />
              {clickEnabled ? "Click Activo" : "Click Desactivado"}
            </button>
          )}
        </div>

        <div className="mt-4 grid gap-4 lg:grid-cols-12">
          {/* Compás (manual override) */}
          <div className="lg:col-span-3">
            <label className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
              Compás
            </label>
            <div className="grid grid-cols-3 gap-1.5">
              {METER_OPTIONS.map((m) => {
                const selected = timeSignature === m;
                const isDetected = detectedTimeSignature === m;
                return (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onTimeSignatureChange(m)}
                    className={cn(
                      "flex flex-col items-center justify-center rounded-xl border px-2 py-2 transition-all",
                      selected
                        ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm"
                        : "border-border bg-background/70 text-foreground hover:border-[#FACC15]/50"
                    )}
                  >
                    <span className="font-mono text-sm font-extrabold">{m}</span>
                    <span
                      className={cn(
                        "text-[9px] font-semibold",
                        selected ? "text-[#0A0A0A]/80" : "text-muted-foreground"
                      )}
                    >
                      {isDetected ? "Detectado" : "Manual"}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Sonido del Click */}
          <div className="lg:col-span-4">
            <label className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
              Sonido del click
            </label>
            <div className="grid grid-cols-3 gap-1.5">
              {CLICK_OPTIONS.map((opt) => {
                const selected = clickSound === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onClickSoundChange(opt.id)}
                    className={cn(
                      "flex flex-col items-start rounded-xl border px-2.5 py-2 text-left transition-all",
                      selected
                        ? "border-[#FACC15] bg-[#FACC15]/15 text-foreground"
                        : "border-border bg-background/70 text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
                    )}
                  >
                    <span className="inline-flex items-center gap-1 text-xs font-bold text-foreground">
                      {opt.id === "campana" && (
                        <Bell className="h-3 w-3 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
                      )}
                      {opt.label}
                    </span>
                    <span className="mt-0.5 text-[10px] leading-tight text-muted-foreground">
                      {opt.desc}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Acentuación del Click */}
          <div className="lg:col-span-5">
            <label className="mb-1.5 block text-[11px] font-bold uppercase tracking-wider text-muted-foreground">
              Acentuación del click
            </label>
            <div className="grid grid-cols-3 gap-1.5">
              {ACCENT_OPTIONS.map((opt) => {
                const selected = clickAccent === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onClickAccentChange(opt.id)}
                    className={cn(
                      "flex flex-col items-start rounded-xl border px-2.5 py-2 text-left transition-all",
                      selected
                        ? "border-[#FACC15] bg-[#FACC15]/15 text-foreground"
                        : "border-border bg-background/70 text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
                    )}
                  >
                    <span className="text-xs font-bold text-foreground">
                      {opt.label}
                    </span>
                    <span className="mt-0.5 text-[10px] leading-tight text-muted-foreground">
                      {opt.desc}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Click Quick Volume */}
        {clickChannel && (
          <div className="mt-4 flex items-center gap-3 border-t border-border/60 pt-3.5">
            <span className="inline-flex shrink-0 items-center gap-1.5 text-xs font-semibold text-muted-foreground">
              <Volume2 className="h-4 w-4 text-emerald-500" />
              Volumen del Click
            </span>
            <input
              type="range"
              min={0}
              max={125}
              step={1}
              value={Math.round(clickChannel.volume * 100)}
              onChange={(e) =>
                onChannelChange("click", {
                  volume: Number(e.target.value) / 100,
                })
              }
              aria-label="Volumen del metrónomo click"
              className="stemnauta-slider flex-1"
            />
            <span className="w-10 text-right font-mono text-xs font-bold tabular-nums text-foreground">
              {Math.round(clickChannel.volume * 100)}%
            </span>
          </div>
        )}

        {/* Dynamic Drift / Vintage Mode + Manual Spacebar TAP Tempo Row */}
        <div className="mt-4 space-y-2.5 border-t border-border/60 pt-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {/* Modo tema viejo / sin metrónomo */}
            <button
              type="button"
              disabled={switchingMetronomeMode || tapApplying}
              onClick={onToggleVintageMode}
              className={cn(
                "inline-flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-bold transition-all disabled:opacity-60",
                vintageActive
                  ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                  : "border-border bg-background/80 text-foreground hover:border-[#FACC15]/60 hover:bg-card"
              )}
            >
              {switchingMetronomeMode ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Disc3 className="h-3.5 w-3.5" />
              )}
              <span>Modo tema viejo / sin metrónomo</span>
              <span
                className={cn(
                  "rounded-md px-1.5 py-0.5 text-[10px] font-extrabold",
                  vintageActive
                    ? "bg-[#0A0A0A]/15 text-[#0A0A0A]"
                    : "bg-secondary text-muted-foreground"
                )}
              >
                {vintageActive ? "ACTIVO" : "OFF"}
              </span>
            </button>

            {/* TAP Manual (Barra Espaciadora) */}
            <div className="flex flex-wrap items-center gap-2">
              {(metronomeMode === "tap" || metronomeMode === "custom") &&
                !tapCaptureActive && (
                  <>
                    <Badge variant="local" className="py-1 text-[11px]">
                      {metronomeMode === "tap"
                        ? "TAP manual activo"
                        : "Ajuste manual activo"}
                    </Badge>
                    <button
                      type="button"
                      onClick={onRestoreAutoMetronome}
                      className="inline-flex items-center gap-1 rounded-xl border border-border bg-background/80 px-2.5 py-1.5 text-xs font-semibold text-muted-foreground transition-colors hover:border-[#FACC15]/50 hover:text-foreground"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Restablecer detección automática
                    </button>
                  </>
                )}

              {!tapCaptureActive && (
                <button
                  type="button"
                  disabled={switchingMetronomeMode || tapApplying}
                  onClick={onStartTapCapture}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#FACC15]/45 bg-[#FACC15]/10 px-3 py-2 text-xs font-bold text-[#A16207] transition-all hover:border-[#FACC15] hover:bg-[#FACC15]/20 dark:text-[#FACC15]"
                >
                  <Hand className="h-3.5 w-3.5" />
                  TAP Manual (Espacio)
                </button>
              )}
            </div>
          </div>

          {/* Active Manual TAP Capture Strip */}
          {tapCaptureActive && (
            <div className="flex flex-col justify-between gap-3 rounded-xl border border-[#FACC15] bg-[#FACC15]/10 p-3 sm:flex-row sm:items-center">
              <div className="space-y-0.5">
                <p className="text-xs font-extrabold text-foreground">
                  Tocá la barra espaciadora (o el botón TAP) marcando el pulso del tema
                </p>
                <p className="text-[11px] text-muted-foreground">
                  {tapCount === 0
                    ? "Podés reproducir la canción y tocar Espacio en cada golpe para ajustar tempo y fase exactos."
                    : tapPreviewBpm
                      ? `${tapCount} golpes registrados • Tempo medido: ${tapPreviewBpm.toFixed(1)} BPM`
                      : `${tapCount} golpe registrado • Seguí tocando Espacio (mín. 2 golpes)`}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={onRecordTap}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#FACC15] px-3.5 py-2 text-xs font-extrabold text-[#0A0A0A] shadow-sm transition-transform active:scale-95"
                >
                  <Hand className="h-3.5 w-3.5" />
                  TAP ({tapCount})
                </button>

                <button
                  type="button"
                  disabled={tapCount < 2 || tapApplying}
                  onClick={onApplyTap}
                  className="inline-flex items-center gap-1 rounded-xl border border-emerald-500/40 bg-emerald-500 px-3 py-2 text-xs font-bold text-white transition-opacity disabled:opacity-45"
                >
                  {tapApplying ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Check className="h-3.5 w-3.5" />
                  )}
                  Aplicar TAP
                </button>

                <button
                  type="button"
                  onClick={onCancelTapCapture}
                  className="inline-flex items-center gap-1 rounded-xl border border-border bg-card px-2.5 py-2 text-xs font-semibold text-muted-foreground hover:text-foreground"
                >
                  <X className="h-3.5 w-3.5" />
                  Cancelar
                </button>
              </div>
            </div>
          )}

          {tapError && (
            <p className="text-xs font-medium text-red-500">{tapError}</p>
          )}
        </div>
      </Card>

      {/* Section Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-base font-extrabold tracking-tight text-foreground">
            Mezclador multipista (5 pistas + Click) con Paneo Estéreo (L / R)
          </h3>
          <p className="text-xs text-muted-foreground">
            Ajustá Mute, Solo, Volumen y Paneo en tiempo real. Doble clic en un control
            para restablecerlo.
          </p>
        </div>
        {anySolo && (
          <Badge variant="default" className="text-xs">
            Modo Solo activo
          </Badge>
        )}
      </div>

      {/* Master Volume Bar ("Volumen general — Pista total") */}
      <Card className="p-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="flex items-center gap-2.5 sm:min-w-[235px]">
            <button
              type="button"
              onClick={onToggleMasterMute}
              title={masterMuted ? "Activar sonido general" : "Silenciar pista total"}
              aria-label={masterMuted ? "Activar sonido general" : "Silenciar pista total"}
              className={cn(
                "flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border transition-colors",
                masterMuted || masterVolume === 0
                  ? "border-red-500/50 bg-red-500/15 text-red-500"
                  : "border-[#FACC15]/40 bg-[#FACC15]/15 text-[#CA8A04] hover:border-[#FACC15] dark:text-[#FACC15]"
              )}
            >
              {masterMuted || masterVolume === 0 ? (
                <VolumeX className="h-4 w-4" />
              ) : (
                <Volume2 className="h-4 w-4" />
              )}
            </button>
            <div>
              <span className="block text-xs font-extrabold text-foreground">
                Volumen general (Pista total)
              </span>
              <span className="block text-[11px] text-muted-foreground">
                Controla las 5 pistas musicales (sin afectar el Click)
              </span>
            </div>
          </div>

          <div className="flex flex-1 items-center gap-3">
            <input
              type="range"
              min={0}
              max={150}
              step={1}
              value={masterMuted ? 0 : Math.round(masterVolume * 100)}
              onChange={(e) => {
                const next = Number(e.target.value) / 100;
                if (masterMuted && next > 0) onToggleMasterMute();
                onMasterVolumeChange(next);
              }}
              onDoubleClick={() => {
                if (masterMuted) onToggleMasterMute();
                onMasterVolumeChange(1.0);
              }}
              title="Doble clic para volver al 100%"
              aria-label="Volumen general de la pista total"
              className="stemnauta-slider flex-1"
            />
            <span className="w-12 text-right font-mono text-xs font-extrabold tabular-nums text-foreground">
              {masterMuted ? "MUTE" : `${Math.round(masterVolume * 100)}%`}
            </span>
            {(masterMuted || Math.abs(masterVolume - 1.0) >= 0.01) && (
              <button
                type="button"
                onClick={() => {
                  if (masterMuted) onToggleMasterMute();
                  onMasterVolumeChange(1.0);
                }}
                title="Restablecer volumen general al 100%"
                className="inline-flex items-center gap-1 rounded-lg border border-border bg-secondary/70 px-2 py-1 text-[11px] font-bold text-foreground transition-colors hover:border-[#FACC15] hover:bg-[#FACC15]/15"
              >
                <RotateCcw className="h-3 w-3 text-[#CA8A04] dark:text-[#FACC15]" />
                100%
              </button>
            )}
          </div>
        </div>
      </Card>

      {/* 6 Channels Grid (Voz, Batería, Bajo, Guitarra, Otros, Click) */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {channels.map((ch) => (
          <MixerChannel
            key={ch.id}
            channel={ch}
            anySolo={anySolo}
            level={levels[ch.id] ?? 0}
            onChange={onChannelChange}
            onToggleMute={onToggleMute}
            onToggleSolo={onToggleSolo}
          />
        ))}
      </div>
    </div>
  );
}
