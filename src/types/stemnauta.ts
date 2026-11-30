export type ClickSound = "palito" | "campana" | "shaker";
export type ClickAccent = "accented" | "flat" | "downbeat_only";
export type MetronomeMode = "standard" | "vintage" | "tap" | "custom";
export type TimeSignature = "4/4" | "3/4" | "6/8";
export type ExportFormat = "wav" | "mp3";

export type TrackId = "vocals" | "drums" | "bass" | "guitar" | "other" | "click";

export interface DeviceInfo {
  device: "webgpu" | "cuda" | "mps" | "cpu";
  label: string;
  is_gpu: boolean;
  elapsed_seconds?: number;
}

export interface ModelStatusEntry {
  name: string;
  cached: boolean;
  approx_mb: number;
  stems: string[];
}

export interface ModelsStatus {
  cache_dir: string;
  model: ModelStatusEntry;
}

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  offline_local: boolean;
  stems_count: number;
  device: DeviceInfo;
  models: ModelsStatus;
}

export interface BeatPoint {
  index: number;
  time: number;
  beat_in_bar: number;
  is_downbeat: boolean;
  bpm: number;
}

export interface TempoChange {
  id?: string;
  time: number;
  start?: number;
  end?: number;
  from_bpm: number;
  to_bpm: number;
  bpm?: number;
  delta: number;
  reason?: string;
}

export interface TempoZoneItem {
  id: string;
  start: number;
  end: number;
  bpm: number;
  fromBpm?: number;
  reason?: string;
  edited: boolean;
}

export interface MetronomeData {
  avg_bpm: number;
  min_bpm: number;
  max_bpm: number;
  has_tempo_changes: boolean;
  tempo_changes: TempoChange[];
  detected_time_signature: TimeSignature;
  bar_phases: Record<TimeSignature, number>;
  beats: BeatPoint[];
  duration: number;
  num_samples?: number;
  mode?: MetronomeMode;
  vintage_mode?: boolean;
  tap_count?: number;
  edited_zones?: Array<{ id: string; start: number; end: number; bpm: number }>;
}

export interface TrackMeta {
  id: TrackId;
  label: string;
  subtitle?: string;
  export_name: string;
  is_click: boolean;
}

export interface JobStatus {
  job_id: string;
  filename: string;
  status: "queued" | "processing" | "completed" | "error";
  stage: string;
  message: string;
  progress: number;
  eta_seconds: number | null;
  downloading_model: boolean;
  duration: number;
  waveform: number[];
  tracks: TrackMeta[];
  metronome: MetronomeData | null;
  device: DeviceInfo | null;
  elapsed_seconds?: number;
  error: string | null;
}

export interface MixerChannelState {
  id: TrackId;
  label: string;
  subtitle?: string;
  export_name: string;
  is_click: boolean;
  volume: number; // 0..1.25 (1.0 = 100%)
  pan: number; // -100..+100 (0 = Centro)
  muted: boolean;
  solo: boolean;
}

export type MixerPreset = "karaoke" | "drums" | "bass" | "guitar" | "full";

declare global {
  interface Window {
    stemNautaDesktop?: {
      platform: string;
      version: string;
      openExternal: (url: string) => void;
    };
  }
}
