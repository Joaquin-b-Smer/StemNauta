import type {
  ClickAccent,
  ClickSound,
  ExportFormat,
  HealthResponse,
  JobStatus,
  MetronomeData,
  MetronomeMode,
  MixerChannelState,
  TimeSignature,
  TrackId,
} from "@/types/stemnauta";

declare global {
  interface Window {
    stemNautaDesktop?: {
      backendUrl: string;
      platform: string;
      version: string;
      openExternal: (url: string) => void;
    };
  }
}

export function getApiBase(): string {
  if (typeof window !== "undefined" && window.stemNautaDesktop?.backendUrl) {
    return window.stemNautaDesktop.backendUrl;
  }
  if (typeof window !== "undefined" && window.location.protocol === "file:") {
    return "http://127.0.0.1:8765";
  }
  return "";
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${getApiBase()}/api/health`);
  if (!res.ok) {
    throw new Error("El motor local de StemNauta todavía está iniciando...");
  }
  return res.json();
}

export async function startSeparationJob(
  file: File
): Promise<{ job_id: string; status: string }> {
  const form = new FormData();
  form.append("file", file);

  const res = await fetch(`${getApiBase()}/api/separate`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo iniciar la separación de pistas.");
  }
  return res.json();
}

export async function fetchJobStatus(jobId: string): Promise<JobStatus> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}`);
  if (!res.ok) {
    throw new Error("No se pudo obtener el estado del procesamiento.");
  }
  return res.json();
}

export async function preparePlaybackSpeed(
  jobId: string,
  speed: number
): Promise<{ speed: number; ready: boolean }> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/speed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ speed }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo ajustar la velocidad del audio.");
  }
  return res.json();
}

export function getTrackAudioUrl(
  jobId: string,
  trackId: TrackId,
  clickSound: ClickSound = "palito",
  timeSignature: TimeSignature = "4/4",
  clickAccent: ClickAccent = "accented",
  metronomeMode: MetronomeMode = "standard",
  revision?: number,
  speed = 1.0
): string {
  const base = getApiBase();
  const spd = Math.round(speed * 20) / 20;
  if (trackId === "click") {
    const params = new URLSearchParams({
      sound: clickSound,
      meter: timeSignature,
      accent: clickAccent,
      mode: metronomeMode,
      speed: spd.toFixed(2),
    });
    if (revision !== undefined) {
      params.set("v", String(revision));
    }
    return `${base}/api/jobs/${jobId}/audio/click?${params.toString()}`;
  }
  if (Math.abs(spd - 1.0) >= 0.005) {
    return `${base}/api/jobs/${jobId}/audio/${trackId}?speed=${spd.toFixed(2)}`;
  }
  return `${base}/api/jobs/${jobId}/audio/${trackId}`;
}

export async function switchMetronomeMode(
  jobId: string,
  mode: "standard" | "vintage"
): Promise<MetronomeData> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/metronome/mode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo recalcular el metrónomo.");
  }
  const data = await res.json();
  return data.metronome;
}

export async function applyManualTap(
  jobId: string,
  taps: number[],
  liveTimeline: boolean,
  timeSignature: TimeSignature
): Promise<MetronomeData> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/metronome/tap`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      taps,
      live_timeline: liveTimeline,
      time_signature: timeSignature,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo aplicar el TAP manual.");
  }
  const data = await res.json();
  return data.metronome;
}

export async function applyZoneBpmEdits(
  jobId: string,
  baseMode: "standard" | "vintage" | "tap",
  zones: Array<{ id: string; start: number; end: number; bpm: number }>
): Promise<MetronomeData> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/metronome/zones`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      base_mode: baseMode,
      zones,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo actualizar el BPM de la zona.");
  }
  const data = await res.json();
  return data.metronome;
}

export async function resetMetronomeAuto(jobId: string): Promise<MetronomeData> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/metronome/reset`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "No se pudo restablecer la detección automática.");
  }
  const data = await res.json();
  return data.metronome;
}

export async function deleteJob(jobId: string): Promise<void> {
  await fetch(`${getApiBase()}/api/jobs/${jobId}`, { method: "DELETE" }).catch(() => {});
}

function parseDownloadFilename(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const utf8Match = header.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match?.[1]) {
    try {
      return decodeURIComponent(utf8Match[1]);
    } catch {
      return utf8Match[1];
    }
  }
  const simpleMatch = header.match(/filename="?([^";]+)"?/i);
  if (simpleMatch?.[1]) return simpleMatch[1];
  return fallback;
}

export async function downloadExport(
  jobId: string,
  kind: "mix" | "stems",
  format: ExportFormat,
  clickSound: ClickSound,
  timeSignature: TimeSignature,
  clickAccent: ClickAccent,
  metronomeMode: MetronomeMode,
  speed: number,
  channels: MixerChannelState[],
  fallbackName: string
): Promise<string> {
  const res = await fetch(`${getApiBase()}/api/jobs/${jobId}/export/${kind}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      format,
      click_sound: clickSound,
      time_signature: timeSignature,
      click_accent: clickAccent,
      metronome_mode: metronomeMode,
      speed,
      channels: channels.map((c) => ({
        id: c.id,
        volume: c.volume,
        pan: c.pan,
        muted: c.muted,
        solo: c.solo,
      })),
    }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw new Error(err?.detail || "Error al generar la exportación de audio.");
  }

  const blob = await res.blob();
  const filename = parseDownloadFilename(
    res.headers.get("Content-Disposition"),
    fallbackName
  );

  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
  return filename;
}
