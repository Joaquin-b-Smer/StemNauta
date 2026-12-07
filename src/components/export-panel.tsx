import {
  CheckCircle2,
  Download,
  FileAudio,
  FolderArchive,
  Gauge,
  Headphones,
  Loader2,
  Sparkles,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { useLanguage } from "@/context/language-context";
import { cn, formatSpeedLabel } from "@/lib/utils";
import type {
  ClickAccent,
  ClickSound,
  ExportFormat,
  MixerChannelState,
  TimeSignature,
} from "@/types/stemnauta";

interface ExportPanelProps {
  format: ExportFormat;
  onFormatChange: (fmt: ExportFormat) => void;
  playbackSpeed: number;
  exportSpeedMode: "current" | "normal";
  onExportSpeedModeChange: (mode: "current" | "normal") => void;
  channels: MixerChannelState[];
  clickSound: ClickSound;
  timeSignature: TimeSignature;
  clickAccent: ClickAccent;
  exportingKind: "mix" | "stems" | null;
  lastExportMessage: string | null;
  exportError: string | null;
  onExportStems: () => void;
  onExportMix: () => void;
}

export function ExportPanel({
  format,
  onFormatChange,
  playbackSpeed,
  exportSpeedMode,
  onExportSpeedModeChange,
  channels,
  clickSound,
  timeSignature,
  clickAccent,
  exportingKind,
  lastExportMessage,
  exportError,
  onExportStems,
  onExportMix,
}: ExportPanelProps) {
  const { t } = useLanguage();
  const anySolo = channels.some((c) => c.solo);
  const trackName = (c: MixerChannelState) =>
    t.mixer.tracks[c.id]?.label ?? c.label;
  const audibleLabels = channels
    .filter((c) => (anySolo ? c.solo : !c.muted))
    .map(trackName);

  const pannedChannels = channels.filter((c) => Math.round(c.pan) !== 0);
  const effectiveExportSpeed =
    exportSpeedMode === "current" ? playbackSpeed : 1.0;
  const speedTag = formatSpeedLabel(effectiveExportSpeed);
  const currentSpeedTag = formatSpeedLabel(playbackSpeed);
  const isSpeedExport = Math.abs(effectiveExportSpeed - 1.0) >= 0.005;

  const soundLabel = t.mixer.clickSounds[clickSound].label;
  const accentLabel = t.mixer.clickAccents[clickAccent].label;

  return (
    <Card className="p-4 sm:p-6">
      <div className="flex flex-col justify-between gap-4 border-b border-border/70 pb-5 md:flex-row md:items-center">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-lg font-extrabold tracking-tight text-foreground">
              {t.exportPanel.title}
            </h3>
            <Badge variant="local" className="text-[11px]">
              <Headphones className="h-3 w-3" />
              {t.exportPanel.badgeStereo}
            </Badge>
            <Badge variant="beta" className="text-[11px]">
              <Sparkles className="h-3 w-3" />
              {t.exportPanel.badgeNorm}
            </Badge>
          </div>
          <p className="mt-1 text-xs text-muted-foreground">
            {t.exportPanel.desc}
          </p>
        </div>

        {/* Format Selector: WAV vs MP3 */}
        <div className="grid grid-cols-2 gap-2 sm:w-auto">
          <button
            type="button"
            onClick={() => onFormatChange("wav")}
            className={cn(
              "rounded-xl border px-3.5 py-2 text-left transition-all",
              format === "wav"
                ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                : "border-border bg-background text-foreground hover:border-[#FACC15]/60"
            )}
          >
            <div className="text-xs font-extrabold">{t.exportPanel.wavTitle}</div>
            <div
              className={cn(
                "text-[10px] font-medium",
                format === "wav" ? "text-[#0A0A0A]/80" : "text-muted-foreground"
              )}
            >
              {t.exportPanel.wavDesc}
            </div>
          </button>

          <button
            type="button"
            onClick={() => onFormatChange("mp3")}
            className={cn(
              "rounded-xl border px-3.5 py-2 text-left transition-all",
              format === "mp3"
                ? "border-[#FACC15] bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                : "border-border bg-background text-foreground hover:border-[#FACC15]/60"
            )}
          >
            <div className="text-xs font-extrabold">{t.exportPanel.mp3Title}</div>
            <div
              className={cn(
                "text-[10px] font-medium",
                format === "mp3" ? "text-[#0A0A0A]/80" : "text-muted-foreground"
              )}
            >
              {t.exportPanel.mp3Desc}
            </div>
          </button>
        </div>
      </div>

      {/* Export Speed Choice: Current Speed vs Normal 1x */}
      <div className="mt-4 flex flex-col justify-between gap-3 rounded-2xl border border-border bg-background/70 p-3.5 sm:flex-row sm:items-center">
        <div className="flex min-w-0 items-center gap-2 text-xs">
          <Gauge className="h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
          <div className="min-w-0">
            <span className="font-extrabold text-foreground">
              {t.exportPanel.speedTitle}
            </span>
            <p className="break-words text-[11px] text-muted-foreground">
              {isSpeedExport
                ? `${t.exportPanel.speedModifiedBefore} ${speedTag} ${t.exportPanel.speedModifiedMid}${speedTag}_mix.${format}`
                : t.exportPanel.speedNormalDesc}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => onExportSpeedModeChange("current")}
            className={cn(
              "rounded-xl border px-3 py-1.5 text-left text-xs font-bold transition-all",
              exportSpeedMode === "current"
                ? "border-[#FACC15] bg-[#FACC15]/20 text-foreground"
                : "border-border bg-card text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
            )}
          >
            {t.exportPanel.speedCurrentBtn} ({currentSpeedTag})
          </button>

          <button
            type="button"
            onClick={() => onExportSpeedModeChange("normal")}
            className={cn(
              "rounded-xl border px-3 py-1.5 text-left text-xs font-bold transition-all",
              exportSpeedMode === "normal"
                ? "border-[#FACC15] bg-[#FACC15]/20 text-foreground"
                : "border-border bg-card text-muted-foreground hover:border-[#FACC15]/50 hover:text-foreground"
            )}
          >
            {t.exportPanel.speedNormalBtn}
          </button>
        </div>
      </div>

      {/* Two Download Options side-by-side */}
      <div className="mt-5 grid gap-4 md:grid-cols-2">
        {/* Option A: Individual Stems ZIP */}
        <div className="flex flex-col justify-between rounded-2xl border border-border bg-background/60 p-5">
          <div>
            <div className="flex items-center gap-2.5">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] ring-1 ring-[#FACC15]/30 dark:text-[#FACC15]">
                <FolderArchive className="h-5 w-5" />
              </div>
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
                  {t.exportPanel.optionA}
                </span>
                <h4 className="text-base font-extrabold text-foreground">
                  {t.exportPanel.optionATitle}
                </h4>
              </div>
            </div>

            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
              {t.exportPanel.optionADesc1}{" "}
              <strong className="text-foreground">.ZIP</strong>{" "}
              {t.exportPanel.optionADesc2}{" "}
              <strong className="text-foreground uppercase">
                {format} {t.exportPanel.optionADesc3}
              </strong>
              {t.exportPanel.optionADesc4} ({soundLabel}, {timeSignature},{" "}
              {accentLabel}).
            </p>
          </div>

          <Button
            type="button"
            variant="secondary"
            size="lg"
            disabled={exportingKind !== null}
            onClick={onExportStems}
            className="mt-5 w-full border-[#FACC15]/40 hover:border-[#FACC15] hover:bg-[#FACC15]/10"
          >
            {exportingKind === "stems" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            {exportingKind === "stems"
              ? `${t.exportPanel.optionABtnBusy} (${format.toUpperCase()})...`
              : `${t.exportPanel.optionABtnIdle} (${format.toUpperCase()})`}
          </Button>
        </div>

        {/* Option B: Current Mix Single File */}
        <div className="flex flex-col justify-between rounded-2xl border border-[#FACC15]/40 bg-[#FACC15]/[0.05] p-5">
          <div>
            <div className="flex items-center gap-2.5">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#FACC15] text-[#0A0A0A] shadow-sm shadow-[#FACC15]/25">
                <FileAudio className="h-5 w-5" />
              </div>
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#CA8A04] dark:text-[#FACC15]">
                  {t.exportPanel.optionB}
                </span>
                <h4 className="text-base font-extrabold text-foreground">
                  {t.exportPanel.optionBTitle} ({format.toUpperCase()})
                </h4>
              </div>
            </div>

            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
              {t.exportPanel.optionBDesc1}{" "}
              <strong className="text-foreground">
                {t.exportPanel.optionBDescStrong}
              </strong>{" "}
              {t.exportPanel.optionBDesc2} {timeSignature} • {accentLabel}
              {t.exportPanel.optionBDesc3}
            </p>

            <div className="mt-3 flex flex-wrap gap-1.5 text-[11px]">
              <span className="rounded-md bg-secondary px-2 py-0.5 font-medium text-foreground">
                {t.exportPanel.activeTracksLabel}{" "}
                {audibleLabels.length > 0
                  ? audibleLabels.join(", ")
                  : t.exportPanel.noActiveTracks}
              </span>
              {pannedChannels.length > 0 && (
                <span className="rounded-md bg-[#FACC15]/15 px-2 py-0.5 font-medium text-[#CA8A04] dark:text-[#FACC15]">
                  {t.exportPanel.panActiveIn}{" "}
                  {pannedChannels.map(trackName).join(", ")}
                </span>
              )}
            </div>
          </div>

          <Button
            type="button"
            size="lg"
            disabled={exportingKind !== null || audibleLabels.length === 0}
            onClick={onExportMix}
            className="mt-5 w-full"
          >
            {exportingKind === "mix" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            {exportingKind === "mix"
              ? `${t.exportPanel.optionBBtnBusy} (${format.toUpperCase()})...`
              : `${t.exportPanel.optionBBtnIdle} (${format.toUpperCase()})`}
          </Button>
        </div>
      </div>

      {lastExportMessage && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs font-medium text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{lastExportMessage}</span>
        </div>
      )}

      {exportError && (
        <div className="mt-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs font-medium text-red-500">
          {exportError}
        </div>
      )}
    </Card>
  );
}
