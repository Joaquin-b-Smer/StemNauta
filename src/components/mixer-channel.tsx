import {
  Drum,
  Guitar,
  Layers,
  Mic,
  Music2,
  Timer,
  Volume2,
  VolumeX,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { useLanguage } from "@/context/language-context";
import { cn } from "@/lib/utils";
import type { MixerChannelState, TrackId } from "@/types/stemnauta";

interface MixerChannelProps {
  channel: MixerChannelState;
  anySolo: boolean;
  level: number;
  onChange: (id: TrackId, patch: Partial<MixerChannelState>) => void;
  onToggleMute: (id: TrackId) => void;
  onToggleSolo: (id: TrackId) => void;
}

function TrackIcon({ id, className }: { id: TrackId; className?: string }) {
  switch (id) {
    case "vocals":
      return <Mic className={className} />;
    case "drums":
      return <Drum className={className} />;
    case "bass":
      return <Music2 className={className} />;
    case "guitar":
      return <Guitar className={className} />;
    case "click":
      return <Timer className={className} />;
    default:
      return <Layers className={className} />;
  }
}

export function MixerChannel({
  channel,
  anySolo,
  level,
  onChange,
  onToggleMute,
  onToggleSolo,
}: MixerChannelProps) {
  const { t } = useLanguage();
  const isAudible = anySolo ? channel.solo : !channel.muted;
  const volPct = Math.round(channel.volume * 100);
  const panRounded = Math.round(channel.pan);

  const trackMeta = t.mixer.tracks[channel.id];
  const displayLabel = trackMeta?.label ?? channel.label;
  const displaySubtitle = trackMeta?.subtitle ?? channel.subtitle;

  const panLabel =
    panRounded === 0
      ? t.mixer.panCenter
      : panRounded < 0
        ? `Pan: ${Math.abs(panRounded)}% ${t.mixer.panLeft}`
        : `Pan: ${panRounded}% ${t.mixer.panRight}`;

  const panFillLeft = panRounded < 0 ? 50 + panRounded / 2 : 50;
  const panFillWidth = Math.abs(panRounded) / 2;

  return (
    <Card
      className={cn(
        "flex flex-col justify-between p-4 transition-all duration-150",
        channel.solo
          ? "border-[#FACC15] ring-1 ring-[#FACC15]/40 shadow-lg shadow-[#FACC15]/10"
          : channel.is_click
            ? "border-emerald-500/35 bg-card"
            : "border-border hover:border-[#FACC15]/45",
        !isAudible && "opacity-65"
      )}
    >
      {/* Channel Header: Icon + Name + Mute & Solo */}
      <div>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div
              className={cn(
                "flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ring-1 transition-colors",
                channel.is_click
                  ? "bg-emerald-500/15 text-emerald-600 ring-emerald-500/30 dark:text-emerald-400"
                  : isAudible
                    ? "bg-[#FACC15]/15 text-[#CA8A04] ring-[#FACC15]/30 dark:text-[#FACC15]"
                    : "bg-secondary text-muted-foreground ring-border"
              )}
            >
              <TrackIcon id={channel.id} className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-extrabold tracking-tight text-foreground">
                {displayLabel}
              </h3>
              <span className="text-[10px] font-medium text-muted-foreground">
                {displaySubtitle}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onToggleMute(channel.id)}
              title={`${t.mixer.channelMuteTitle} ${displayLabel}`}
              aria-pressed={channel.muted}
              className={cn(
                "flex h-8 w-8 items-center justify-center rounded-lg border text-xs font-extrabold transition-all",
                channel.muted
                  ? "border-red-500 bg-red-500 text-white shadow-sm shadow-red-500/30"
                  : "border-border bg-secondary/70 text-muted-foreground hover:border-red-500/50 hover:text-foreground"
              )}
            >
              M
            </button>
            <button
              type="button"
              onClick={() => onToggleSolo(channel.id)}
              title={`${t.mixer.channelSoloTitle} ${displayLabel}`}
              aria-pressed={channel.solo}
              className={cn(
                "flex h-8 w-8 items-center justify-center rounded-lg border text-xs font-extrabold transition-all",
                channel.solo
                  ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/30"
                  : "border-border bg-secondary/70 text-muted-foreground hover:border-[#FACC15]/60 hover:text-foreground"
              )}
            >
              S
            </button>
          </div>
        </div>

        {/* Live Signal Level Meter */}
        <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-secondary">
          <div
            className={cn(
              "h-full rounded-full transition-all duration-75",
              channel.is_click
                ? "bg-emerald-500"
                : level > 0.85
                  ? "bg-amber-400"
                  : "bg-[#FACC15]"
            )}
            style={{ width: `${isAudible ? Math.round(level * 100) : 0}%` }}
          />
        </div>
      </div>

      {/* Volume Fader */}
      <div className="mt-4 space-y-1.5 rounded-xl border border-border/70 bg-background/60 p-3">
        <div className="flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-1.5 font-semibold text-muted-foreground">
            {isAudible && volPct > 0 ? (
              <Volume2 className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
            ) : (
              <VolumeX className="h-3.5 w-3.5 text-muted-foreground" />
            )}
            {t.mixer.channelVolume}
          </span>
          <button
            type="button"
            onClick={() => onChange(channel.id, { volume: 1.0 })}
            title={t.mixer.channelResetVolTitle}
            className="font-mono text-xs font-bold tabular-nums text-foreground hover:text-[#FACC15]"
          >
            {volPct}%
          </button>
        </div>

        <input
          type="range"
          min={0}
          max={125}
          step={1}
          value={volPct}
          onChange={(e) =>
            onChange(channel.id, { volume: Number(e.target.value) / 100 })
          }
          onDoubleClick={() => onChange(channel.id, { volume: 1.0 })}
          aria-label={`${t.mixer.channelVolume} ${displayLabel}`}
          className="stemnauta-slider w-full"
        />
      </div>

      {/* Stereo Pan Control (-100 L to +100 R) */}
      <div className="mt-3 space-y-2 rounded-xl border border-border/70 bg-background/60 p-3">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-foreground">{panLabel}</span>
          <span className="font-mono text-[10px] font-semibold text-muted-foreground">
            L • C • R
          </span>
        </div>

        <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-secondary">
          <div className="absolute left-1/2 top-0 h-full w-px -translate-x-1/2 bg-muted-foreground/60" />
          {panRounded !== 0 && (
            <div
              className="absolute top-0 h-full rounded-full bg-[#FACC15]"
              style={{
                left: `${panFillLeft}%`,
                width: `${panFillWidth}%`,
              }}
            />
          )}
        </div>

        <input
          type="range"
          min={-100}
          max={100}
          step={1}
          value={panRounded}
          onChange={(e) => onChange(channel.id, { pan: Number(e.target.value) })}
          onDoubleClick={() => onChange(channel.id, { pan: 0 })}
          aria-label={`Pan ${displayLabel}`}
          className="stemnauta-slider w-full"
        />

        <div className="grid grid-cols-3 gap-1 pt-0.5">
          <button
            type="button"
            onClick={() => onChange(channel.id, { pan: -100 })}
            className={cn(
              "rounded-lg border px-1.5 py-1 text-[10px] font-bold transition-colors",
              panRounded === -100
                ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A]"
                : "border-border bg-card text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
            )}
          >
            {t.mixer.panOnlyLeft}
          </button>
          <button
            type="button"
            onClick={() => onChange(channel.id, { pan: 0 })}
            className={cn(
              "rounded-lg border px-1.5 py-1 text-[10px] font-bold transition-colors",
              panRounded === 0
                ? "border-[#FACC15] bg-[#FACC15]/20 text-[#CA8A04] dark:text-[#FACC15]"
                : "border-border bg-card text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
            )}
          >
            {t.mixer.panCenterBtn}
          </button>
          <button
            type="button"
            onClick={() => onChange(channel.id, { pan: 100 })}
            className={cn(
              "rounded-lg border px-1.5 py-1 text-[10px] font-bold transition-colors",
              panRounded === 100
                ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A]"
                : "border-border bg-card text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
            )}
          >
            {t.mixer.panOnlyRight}
          </button>
        </div>
      </div>
    </Card>
  );
}
