import {
  Clock,
  Cpu,
  Download,
  Layers,
  Loader2,
  PauseCircle,
  ShieldCheck,
  X,
  Zap,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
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
  const pct = Math.max(1, Math.min(100, Math.round(progress.percent)));
  const isPhase1 = progress.phase === "downloading" || progress.downloadingModel;
  const isPaused = Boolean(progress.paused);
  const isGpu =
    progress.backend === "webgpu" ||
    (progress.backend === undefined && Boolean(device?.is_gpu));

  const adapterLabel = progress.adapterName?.trim() || null;

  const engineBadgeText = isGpu
    ? adapterLabel
      ? `WebGPU detectado - Usando tu GPU (${adapterLabel})`
      : "WebGPU detectado - Usando tu GPU"
    : "Modo Compatible (CPU) - Más lento";

  const phaseLabel = isPaused
    ? "Pausa automática • Reanudando solo"
    : isPhase1
      ? "Fase 1 de 2 • Descargando modelo de IA FP16"
      : isGpu
        ? "Fase 2 de 2 • WebGPU (GPU FP16) • Calidad Media"
        : "Fase 2 de 2 • Modo Compatible (CPU) • Calidad Media";

  return (
    <Card className="mx-auto max-w-3xl animate-fade-up p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] ring-1 ring-[#FACC15]/30 dark:text-[#FACC15]">
            {isPaused ? (
              <PauseCircle className="h-6 w-6 animate-pulse" />
            ) : isPhase1 ? (
              <Download className="h-6 w-6 animate-bounce" />
            ) : (
              <Loader2 className="h-6 w-6 animate-spin" />
            )}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-extrabold tracking-tight text-foreground">
                {isPaused
                  ? `Pausado un momento... ${pct}%`
                  : isPhase1
                    ? `Descargando modelo de IA... ${pct}%`
                    : isGpu
                      ? `Separando con tu GPU (WebGPU)... ${pct}%`
                      : `Modo Compatible (CPU) - Más lento... ${pct}%`}
              </h2>
              <Badge variant="beta" className="text-[11px]">
                5 pistas • Calidad Media
              </Badge>
            </div>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Archivo: <strong className="text-foreground">{filename}</strong> •{" "}
              <span>{phaseLabel}</span>
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant="outline" className="py-1 text-xs">
            {isGpu ? (
              <Zap className="h-3.5 w-3.5 text-[#FACC15]" />
            ) : (
              <Cpu className="h-3.5 w-3.5" />
            )}
            {engineBadgeText}
          </Badge>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onCancel}
            className="h-8 border-red-500/35 text-xs font-bold text-red-500 hover:border-red-500 hover:bg-red-500/10"
          >
            <X className="h-3.5 w-3.5" />
            Cancelar
          </Button>
        </div>
      </div>

      {/* Top GPU Detected Banner or CPU Fallback Notice */}
      {isGpu ? (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs font-semibold text-emerald-700 dark:text-emerald-300">
          <Zap className="h-4 w-4 shrink-0 text-[#FACC15]" />
          <span>
            WebGPU detectado - Usando tu GPU
            {adapterLabel ? ` (${adapterLabel})` : ""}
          </span>
        </div>
      ) : (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-border bg-secondary/60 px-4 py-2.5 text-xs font-semibold text-foreground/90">
          <Cpu className="h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
          <span>
            {progress.backendNotice ??
              "Tu PC no tiene WebGPU, usando Modo Compatible"}
          </span>
        </div>
      )}

      {/* Always-visible Engine, Fallback Notice & Real Error Banner */}
      <div
        className={`mt-4 flex items-start gap-2.5 rounded-xl border px-4 py-3 text-xs leading-relaxed ${
          isPaused
            ? "border-amber-500/45 bg-amber-500/15 text-foreground"
            : "border-[#FACC15]/35 bg-[#FACC15]/10 text-foreground"
        }`}
      >
        {isPaused ? (
          <PauseCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
        ) : (
          <Layers className="mt-0.5 h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
        )}
        <div className="min-w-0 flex-1 space-y-1">
          <div>
            {isPaused ? (
              <strong>{progress.message}</strong>
            ) : isGpu ? (
              <>
                <strong>WebGPU (FP16) • Calidad Media:</strong> procesando las 5 pistas de a
                una por vez en 22050Hz (con upsample final a 44100Hz). Si se pausa, continúa
                solo. No cierres esta pestaña.
              </>
            ) : (
              <>
                <strong>
                  {progress.backendNotice ??
                    "Modo Compatible (CPU) - Más lento"}
                </strong>
                {" — "}procesando las 5 pistas de a una por vez en Calidad Media (22050Hz →
                WAV 44100Hz). No cierres esta pestaña.
              </>
            )}
          </div>
          {progress.errorDetail && (
            <div className="break-words rounded-md bg-black/15 px-2.5 py-1.5 font-mono text-[11px] text-foreground/90 dark:bg-black/35">
              Error real de sesión: {progress.errorDetail}
            </div>
          )}
        </div>
      </div>

      {/* Two-phase indicator pills */}
      <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            isPhase1
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
          }`}
        >
          1. Modelo Demucs FP16 {isPhase1 ? "Descargando..." : "Listo"}
        </div>
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            !isPhase1
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : "border-border bg-secondary/40 text-muted-foreground"
          }`}
        >
          2. Separación 5 pistas {!isPhase1 ? `(${pct}%)` : "En espera"}
        </div>
      </div>

      {/* Monotonic Progress Bar (never resets to 0) */}
      <div className="mt-5 space-y-2.5">
        <div className="flex items-start justify-between gap-3 text-xs font-semibold">
          <span className="leading-relaxed tabular-nums text-foreground">
            {progress.message}
          </span>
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

        {progress.chunkDetail && (
          <div className="rounded-lg border border-border/80 bg-secondary/50 px-3 py-1.5 text-[11px] font-medium tabular-nums text-muted-foreground">
            {progress.chunkDetail}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <Clock className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
            Tiempo estimado restante:{" "}
            <strong className="text-foreground">
              {isPaused ? "Reanudando automáticamente..." : formatEta(progress.etaSeconds)}
            </strong>
          </span>

          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700 dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            Tu audio nunca sale de tu dispositivo. Se procesa en tu computadora.
          </span>
        </div>
      </div>

      {isPhase1 && (
        <div className="mt-5 rounded-xl border border-[#FACC15]/30 bg-[#FACC15]/10 px-4 py-3 text-xs leading-relaxed text-foreground/90">
          <strong>Descarga única inicial (~130 MB):</strong> el modelo Demucs FP16 se guarda
          automáticamente en el caché de tu navegador (IndexedDB). Las próximas separaciones
          no volverán a descargarlo y funcionarán <strong>100% offline</strong>.
        </div>
      )}
    </Card>
  );
}
