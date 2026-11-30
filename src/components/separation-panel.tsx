import { Clock, Cpu, Download, Loader2, ShieldCheck, Zap } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { formatEta } from "@/lib/utils";
import type { JobStatus } from "@/types/stemnauta";

interface SeparationPanelProps {
  job: JobStatus;
}

export function SeparationPanel({ job }: SeparationPanelProps) {
  const pct = Math.max(0, Math.min(100, Math.round(job.progress)));
  const isGpu = job.device?.is_gpu ?? false;

  return (
    <Card className="mx-auto max-w-3xl animate-fade-up p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-[#FACC15]/15 text-[#CA8A04] ring-1 ring-[#FACC15]/30 dark:text-[#FACC15]">
            {job.downloading_model ? (
              <Download className="h-6 w-6 animate-bounce" />
            ) : (
              <Loader2 className="h-6 w-6 animate-spin" />
            )}
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-extrabold tracking-tight text-foreground">
                {job.downloading_model
                  ? "Descargando modelo Demucs por única vez"
                  : "Separando canción en 5 pistas localmente"}
              </h2>
              <Badge variant="beta" className="text-[11px]">
                5 pistas + Click
              </Badge>
            </div>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Archivo: <strong className="text-foreground">{job.filename}</strong>
            </p>
          </div>
        </div>

        {job.device && (
          <Badge variant={isGpu ? "beta" : "outline"} className="py-1 text-xs">
            {isGpu ? <Zap className="h-3.5 w-3.5" /> : <Cpu className="h-3.5 w-3.5" />}
            {job.device.label}
          </Badge>
        )}
      </div>

      {/* Progress Bar */}
      <div className="mt-6 space-y-2.5">
        <div className="flex items-center justify-between text-xs font-semibold">
          <span className="text-foreground">{job.message}</span>
          <span className="tabular-nums text-[#CA8A04] dark:text-[#FACC15]">{pct}%</span>
        </div>

        <div className="h-3 w-full overflow-hidden rounded-full border border-border bg-secondary">
          <div
            className="h-full rounded-full bg-[#FACC15] transition-all duration-300 ease-out"
            style={{ width: `${Math.max(3, pct)}%` }}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <Clock className="h-3.5 w-3.5 text-[#CA8A04] dark:text-[#FACC15]" />
            Tiempo estimado restante:{" "}
            <strong className="text-foreground">{formatEta(job.eta_seconds)}</strong>
          </span>

          <span className="inline-flex items-center gap-1.5 text-emerald-700 dark:text-emerald-400">
            <ShieldCheck className="h-3.5 w-3.5" />
            Tu música nunca sale de tu equipo
          </span>
        </div>
      </div>

      {job.downloading_model && (
        <div className="mt-5 rounded-xl border border-[#FACC15]/30 bg-[#FACC15]/10 px-4 py-3 text-xs leading-relaxed text-foreground/90">
          <strong>Descarga única inicial:</strong> el modelo Demucs (~175 MB) se guarda
          localmente en tu equipo. Las próximas separaciones funcionarán{" "}
          <strong>100% offline</strong> sin volver a descargar nada.
        </div>
      )}
    </Card>
  );
}
