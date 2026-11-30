import {
  Clock,
  Cloud,
  FileArchive,
  Loader2,
  Server,
  UploadCloud,
  X,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { BackendProgressEvent } from "@/lib/backend-api";

interface SeparationPanelProps {
  filename: string;
  progress: BackendProgressEvent;
  onCancel: () => void;
}

function formatClock(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function SeparationPanel({
  filename,
  progress,
  onCancel,
}: SeparationPanelProps) {
  const pct = Math.max(3, Math.min(100, Math.round(progress.percent)));
  const isWaking = progress.wakingServer || progress.phase === "waking";
  const isUploading = progress.phase === "uploading";
  const isSeparating = progress.phase === "separating";
  const isUnpacking = progress.phase === "unpacking";

  return (
    <Card className="mx-auto max-w-3xl animate-fade-up p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] ring-1 ring-[#FACC15]/30 dark:text-[#FACC15]">
            {isWaking ? (
              <Server className="h-6 w-6 animate-pulse" />
            ) : isUploading ? (
              <UploadCloud className="h-6 w-6 animate-bounce" />
            ) : isUnpacking ? (
              <FileArchive className="h-6 w-6 animate-pulse" />
            ) : (
              <Loader2 className="h-6 w-6 animate-spin" />
            )}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-extrabold tracking-tight text-foreground">
                {progress.headline}
              </h2>
              <Badge variant="beta" className="text-[11px]">
                Demucs htdemucs • 4 WAV
              </Badge>
            </div>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Archivo: <strong className="text-foreground">{filename}</strong> •{" "}
              <span>Backend Demucs en Render</span>
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Badge variant="outline" className="py-1 text-xs">
            <Cloud className="h-3.5 w-3.5 text-[#FACC15]" />
            Render API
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

      {/* Render cold-start notice */}
      {isWaking && progress.wakingServer && (
        <div className="mt-5 flex items-start gap-2.5 rounded-xl border border-[#FACC15]/45 bg-[#FACC15]/15 px-4 py-3 text-xs leading-relaxed text-foreground">
          <Server className="mt-0.5 h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15]" />
          <span>
            <strong>
              Despertando servidor en Render (~30-50 seg la primera vez, no cierres).
            </strong>{" "}
            En cuanto responda, comenzará automáticamente la separación con Demucs.
          </span>
        </div>
      )}

      {/* Stage pills */}
      <div className="mt-5 grid grid-cols-3 gap-2 text-xs">
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            isWaking || isUploading
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
          }`}
        >
          1. Subiendo audio
        </div>
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            isSeparating
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : isUnpacking || progress.phase === "done"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                : "border-border bg-secondary/40 text-muted-foreground"
          }`}
        >
          2. Demucs (4 pistas)
        </div>
        <div
          className={`rounded-xl border px-3 py-2 font-semibold ${
            isUnpacking
              ? "border-[#FACC15] bg-[#FACC15]/12 text-foreground"
              : progress.phase === "done"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                : "border-border bg-secondary/40 text-muted-foreground"
          }`}
        >
          3. Listo (ZIP + WAV)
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
            className="h-full rounded-full bg-[#FACC15] transition-all duration-500 ease-out"
            style={{ width: `${pct}%` }}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <Clock className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
            Tiempo transcurrido:{" "}
            <strong className="tabular-nums text-foreground">
              {formatClock(progress.elapsedSeconds)}
            </strong>
          </span>

          <span className="text-muted-foreground">
            Procesando con Demucs oficial en el servidor • Sin exigir tu CPU ni GPU.
          </span>
        </div>
      </div>
    </Card>
  );
}
