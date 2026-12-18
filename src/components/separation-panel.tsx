import {
  Clock,
  Cpu,
  Download,
  Loader2,
  ShieldCheck,
  X,
  Zap,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SupportInlineHint } from "@/components/support-prompt";
import { useLanguage } from "@/context/language-context";
import { formatEta } from "@/lib/utils";
import type { DeviceInfo } from "@/types/stemnauta";
import type { SeparationProgressEvent } from "@/lib/separateInBrowser";

interface SeparationPanelProps {
  filename: string;
  progress: SeparationProgressEvent;
  device: DeviceInfo | null;
  onCancel: () => void;
}

export function SeparationPanel({
  filename,
  progress,
  device,
  onCancel,
}: SeparationPanelProps) {
  const { language, t } = useLanguage();
  const pct = Math.max(1, Math.min(100, Math.round(progress.percent)));
  const isPhase1 = progress.phase === "downloading" || progress.downloadingModel;
  const isGpu =
    progress.backend === "webgpu" ||
    (progress.backend === undefined && Boolean(device?.is_gpu));

  const threadWord =
    (progress.cpuThreads ?? 1) === 1
      ? t.hero.threadSingular
      : t.hero.threadPlural;

  const engineLabel = isGpu
    ? progress.adapterName && progress.adapterName !== "GPU WebGPU"
      ? `GPU WebGPU (${progress.adapterName}) + CPU`
      : "GPU WebGPU + CPU"
    : progress.cpuThreads
      ? `CPU (${progress.cpuThreads} ${threadWord})`
      : device?.label ?? "CPU";

  const modelBadgeText =
    progress.modelProfile === "webgpu-fp32"
      ? "1. Demucs 6s WebGPU FP32"
      : progress.modelProfile === "wasm"
        ? "1. Demucs 6s CPU WASM"
        : "1. Demucs 6s WebGPU FP16";
  const modelApproxMb = progress.modelApproxMb ?? 109;

  return (
    <Card className="mx-auto max-w-3xl animate-fade-up p-4 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex min-w-0 flex-1 items-center gap-3.5">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] ring-1 ring-[#FACC15]/30 dark:text-[#FACC15]">
            {isPhase1 ? (
              <Download className="h-6 w-6 animate-bounce" />
            ) : (
              <Loader2 className="h-6 w-6 animate-spin" />
            )}
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-extrabold tracking-tight text-foreground sm:text-lg">
                {isPhase1
                  ? `${t.separation.downloadingTitle} ${pct}%`
                  : `${t.separation.separatingTitle} ${pct}%`}
              </h2>
              <Badge variant="beta" className="text-[11px]">
                {t.separation.badgeStems}
              </Badge>
            </div>
            <p className="mt-0.5 break-words text-xs text-muted-foreground">
              {t.separation.fileLabel}{" "}
              <strong className="break-all text-foreground">{filename}</strong> •{" "}
              <span>
                {isPhase1 ? t.separation.phase1Desc : t.separation.phase2Desc}
              </span>
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant={isGpu ? "beta" : "outline"} className="py-1 text-xs">
            {isGpu ? (
              <Zap className="h-3.5 w-3.5" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            <span className="max-w-[200px] truncate">{engineLabel}</span>
          </Badge>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onCancel}
            className="h-8 border-red-500/35 text-xs font-bold text-red-500 hover:border-red-500 hover:bg-red-500/10"
          >
            <X className="h-3.5 w-3.5" />
            {t.separation.cancelBtn}
          </Button>
        </div>
      </div>

      {/* Hardware pipeline banner */}
      <div
        className={`mt-5 flex items-center gap-2.5 rounded-xl border px-4 py-2.5 text-xs font-semibold ${
          isGpu
            ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
            : "border-[#FACC15]/35 bg-[#FACC15]/10 text-foreground"
        }`}
      >
        {isGpu ? (
          <Zap className="h-4 w-4 shrink-0 text-[#FACC15]" />
        ) : (
          <Cpu className="h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
        )}
        <span>
          {isGpu
            ? progress.turboActive
              ? `${t.separation.turboBannerBefore}${progress.adapterName ?? "WebGPU"}${t.separation.turboBannerMid}${progress.cpuThreads ?? 4} ${t.separation.turboBannerAfter}`
              : `${t.separation.gpuBannerBefore}${progress.adapterName ?? "WebGPU"}${t.separation.gpuBannerAfter}`
            : `${t.separation.cpuBannerBefore}${progress.cpuThreads ?? 1} ${threadWord} ${t.separation.cpuBannerAfter}`}
        </span>
      </div>

      {/* Two-phase indicator pills */}
      <div className="mt-4 grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            isPhase1
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
          }`}
        >
          {modelBadgeText}{" "}
          {isPhase1 ? t.separation.step1Downloading : t.separation.step1Ready}
        </div>
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            !isPhase1
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : "border-border bg-secondary/40 text-muted-foreground"
          }`}
        >
          {t.separation.step2Label}{" "}
          {!isPhase1 ? `(${pct}%)` : t.separation.step2Waiting}
        </div>
      </div>

      {/* Progress Bar */}
      <div className="mt-5 space-y-2.5">
        <div className="flex items-start justify-between gap-3 text-xs font-semibold">
          <span className="leading-relaxed text-foreground">{progress.message}</span>
          <span className="shrink-0 tabular-nums text-[#CA8A04] dark:text-[#FACC15]">
            {pct}%
          </span>
        </div>

        <div className="h-3 w-full overflow-hidden rounded-full border border-border bg-secondary">
          <div
            className="h-full rounded-full bg-[#FACC15] transition-all duration-300 ease-out"
            style={{ width: `${Math.max(3, pct)}%` }}
          />
        </div>

        {progress.detail && (
          <div className="rounded-lg border border-border/80 bg-secondary/50 px-3 py-1.5 text-[11px] font-medium tabular-nums text-muted-foreground">
            {progress.detail}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <Clock className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
            {t.separation.etaLabel}{" "}
            <strong className="text-foreground">
              {formatEta(progress.etaSeconds)}
            </strong>
          </span>

          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700 dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            {t.separation.privacyNote}
          </span>
        </div>

        <SupportInlineHint
          lang={language}
          appName="StemNauta"
          className="pt-2 w-full"
          messageEs="Separando tus 5 pistas gratis y sin subir tu canción. Si te sirve,"
          messageEn="Splitting your 5 stems locally for free. If it helps,"
        />
      </div>

      {isPhase1 && (
        <div className="mt-5 rounded-xl border border-[#FACC15]/30 bg-[#FACC15]/10 px-4 py-3 text-xs leading-relaxed text-foreground/90">
          <strong>
            {t.separation.cacheNoteStrongBefore}
            {modelApproxMb} {t.separation.cacheNoteStrongAfter}
          </strong>{" "}
          {t.separation.cacheNoteMid}{" "}
          <strong>{t.separation.cacheNoteOffline}</strong>.
        </div>
      )}
    </Card>
  );
}
