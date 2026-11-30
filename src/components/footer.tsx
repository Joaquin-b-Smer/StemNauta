import { AudioWaveform, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  APP_RELEASE_DATE,
  APP_VERSION,
  APP_VERSION_STATUS,
} from "@/config/version";

export function Footer() {
  return (
    <footer className="mt-16 border-t border-border bg-card/60">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FACC15] text-[#0A0A0A]">
                <AudioWaveform className="h-4 w-4 stroke-[2.4]" />
              </span>
              <span className="text-base font-extrabold tracking-tight">
                Stem<span className="text-[#EAB308] dark:text-[#FACC15]">Nauta</span>{" "}
                <span className="text-xs font-semibold text-muted-foreground">
                  by JoApps • Familia JoApps
                </span>
              </span>
            </div>

            <div className="flex max-w-2xl items-start gap-2 text-xs leading-relaxed text-muted-foreground">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" />
              <p>
                <strong className="text-foreground">
                  Tu música nunca sale de tu equipo.
                </strong>{" "}
                Separación en 5 pistas con Demucs usando tu GPU (WebGPU) + CPU en el
                navegador, detección dinámica de tempo y compás, velocidad de práctica sin
                cambiar el tono y exportación WAV/MP3 estéreo 100% local.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="local" className="py-1 text-xs">
              <ShieldCheck className="h-3.5 w-3.5" />
              Procesamiento 100% Local
            </Badge>
            <Badge variant="beta" className="py-1 text-xs">
              GPU WebGPU + CPU • 5 Pistas + Click
            </Badge>
          </div>
        </div>

        <div className="mt-6 flex flex-col items-start justify-between gap-2 border-t border-border/70 pt-5 text-xs text-muted-foreground sm:flex-row sm:items-center">
          <p>
            © {new Date().getFullYear()} <strong className="text-foreground">JoApps</strong>{" "}
            — Una aplicación web de la familia JoApps (como PDFNauta).
          </p>
          <p className="inline-flex flex-wrap items-center gap-1.5 font-medium text-foreground/85">
            <span>StemNauta</span>
            <Badge variant="local" className="text-[11px]">
              {APP_VERSION}
            </Badge>
            <span>
              - {APP_VERSION_STATUS} • {APP_RELEASE_DATE}
            </span>
          </p>
        </div>
      </div>
    </footer>
  );
}
