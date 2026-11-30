/**
 * Sample-accurate multi-track Web Audio API mixer engine for StemNauta.
 * - Plays all 5 separated stems + dynamic click track in strict phase lock.
 * - Supports global pitch-preserving practice speed (0.5x .. 2.0x) using cached
 *   FFmpeg WSOLA time-stretched stereo stems + scaled crisp click synthesis.
 * - Exposes canonical 1x `songTime` so waveform, sections, beat dots, and loops
 *   stay 100% aligned at every speed!
 */

import type {
  ClickAccent,
  ClickSound,
  MetronomeMode,
  MixerChannelState,
  TimeSignature,
  TrackId,
} from "@/types/stemnauta";
import { getTrackAudioUrl, preparePlaybackSpeed } from "@/lib/api";

interface ChannelAudioNodes {
  gain: GainNode;
  panner: StereoPannerNode;
  analyser: AnalyserNode;
  dataArray: Uint8Array<ArrayBuffer>;
}

function speedKey(speed: number): string {
  return (Math.round(speed * 20) / 20).toFixed(2);
}

function makeClickKey(
  sound: ClickSound,
  meter: TimeSignature,
  accent: ClickAccent,
  mode: MetronomeMode,
  revision: number,
  speed: number
): string {
  return `s${speedKey(speed)}__${mode}_r${revision}__${sound}__${meter}__${accent}`;
}

export class StemAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;

  private activeJobId: string | null = null;
  private stemIds: TrackId[] = [];
  // Cached stereo AudioBuffers keyed by speedKey -> TrackId -> AudioBuffer
  private stemBuffersBySpeed = new Map<string, Map<TrackId, AudioBuffer>>();
  private clickBuffers = new Map<string, AudioBuffer>();
  private channelNodes = new Map<TrackId, ChannelAudioNodes>();
  private activeSources = new Map<TrackId, AudioBufferSourceNode>();

  private currentSpeed = 1.0;
  private speedSeq = 0;
  private currentClickKey = makeClickKey("palito", "4/4", "accented", "standard", 0, 1.0);
  private lastChannels: MixerChannelState[] = [];
  private originalDuration = 0; // Canonical 1x song duration in seconds
  private isPlaying = false;
  private startContextTime = 0;
  private pauseSongOffset = 0; // Canonical 1x song time in seconds
  private loopRegion: { start: number; end: number } | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: 44100 });
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1.0;

      this.limiter = this.ctx.createDynamicsCompressor();
      this.limiter.threshold.value = -1.5;
      this.limiter.knee.value = 3;
      this.limiter.ratio.value = 12;
      this.limiter.attack.value = 0.002;
      this.limiter.release.value = 0.08;

      this.masterGain.connect(this.limiter);
      this.limiter.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  private async fetchAndDecode(url: string): Promise<AudioBuffer> {
    const ctx = this.ensureContext();
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`No se pudo cargar el audio (${res.status})`);
    const ab = await res.arrayBuffer();
    return await ctx.decodeAudioData(ab);
  }

  async loadJobTracks(
    jobId: string,
    channels: MixerChannelState[],
    clickSound: ClickSound,
    timeSignature: TimeSignature,
    clickAccent: ClickAccent,
    metronomeMode: MetronomeMode = "standard",
    revision = 0,
    onLoadProgress?: (loaded: number, total: number) => void
  ): Promise<number> {
    this.stop();
    this.clearBuffers();
    this.loopRegion = null;
    this.currentSpeed = 1.0;

    const ctx = this.ensureContext();
    this.activeJobId = jobId;
    this.currentClickKey = makeClickKey(
      clickSound,
      timeSignature,
      clickAccent,
      metronomeMode,
      revision,
      1.0
    );
    this.lastChannels = channels;

    const stemIds = channels.filter((c) => c.id !== "click").map((c) => c.id);
    this.stemIds = stemIds;
    const totalFiles = stemIds.length + 1;
    let loaded = 0;

    const baseMap = new Map<TrackId, AudioBuffer>();
    await Promise.all([
      ...stemIds.map(async (id) => {
        const buf = await this.fetchAndDecode(
          getTrackAudioUrl(jobId, id, clickSound, timeSignature, clickAccent, metronomeMode, revision, 1.0)
        );
        baseMap.set(id, buf);
        loaded += 1;
        onLoadProgress?.(loaded, totalFiles);
      }),
      (async () => {
        const buf = await this.fetchAndDecode(
          getTrackAudioUrl(
            jobId,
            "click",
            clickSound,
            timeSignature,
            clickAccent,
            metronomeMode,
            revision,
            1.0
          )
        );
        this.clickBuffers.set(this.currentClickKey, buf);
        loaded += 1;
        onLoadProgress?.(loaded, totalFiles);
      })(),
    ]);

    this.stemBuffersBySpeed.set(speedKey(1.0), baseMap);

    this.channelNodes.clear();
    for (const ch of channels) {
      const gain = ctx.createGain();
      const panner = ctx.createStereoPanner();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.75;

      gain.connect(panner);
      panner.connect(analyser);
      analyser.connect(this.masterGain!);

      this.channelNodes.set(ch.id, {
        gain,
        panner,
        analyser,
        dataArray: new Uint8Array(analyser.frequencyBinCount),
      });
    }

    let maxDur = 0;
    for (const buf of baseMap.values()) {
      if (buf.duration > maxDur) maxDur = buf.duration;
    }
    this.originalDuration = maxDur;
    this.pauseSongOffset = 0;

    this.applyMixerState(channels);
    return this.originalDuration;
  }

  /**
   * Switch global pitch-preserving practice speed (0.5x .. 2.0x) seamlessly,
   * keeping canonical song position & playing state intact!
   */
  async setPlaybackSpeed(
    speed: number,
    sound: ClickSound,
    timeSignature: TimeSignature,
    accent: ClickAccent,
    metronomeMode: MetronomeMode,
    revision = 0
  ): Promise<void> {
    if (!this.activeJobId) return;
    const targetSpeed = Math.max(0.5, Math.min(2.0, Math.round(speed * 20) / 20));
    const sKey = speedKey(targetSpeed);
    const cKey = makeClickKey(
      sound,
      timeSignature,
      accent,
      metronomeMode,
      revision,
      targetSpeed
    );

    const mySeq = ++this.speedSeq;

    // 1) Prepare pitch-preserved stems on local backend if not already cached in memory
    if (!this.stemBuffersBySpeed.has(sKey)) {
      if (Math.abs(targetSpeed - 1.0) >= 0.005) {
        await preparePlaybackSpeed(this.activeJobId, targetSpeed);
      }
      if (mySeq !== this.speedSeq) return;

      const mapForSpeed = new Map<TrackId, AudioBuffer>();
      await Promise.all(
        this.stemIds.map(async (id) => {
          const url = getTrackAudioUrl(
            this.activeJobId!,
            id,
            sound,
            timeSignature,
            accent,
            metronomeMode,
            revision,
            targetSpeed
          );
          const buf = await this.fetchAndDecode(url);
          mapForSpeed.set(id, buf);
        })
      );
      if (mySeq !== this.speedSeq) return;
      this.stemBuffersBySpeed.set(sKey, mapForSpeed);
    }

    // 2) Ensure scaled crisp click buffer is ready
    if (!this.clickBuffers.has(cKey)) {
      const clickUrl = getTrackAudioUrl(
        this.activeJobId,
        "click",
        sound,
        timeSignature,
        accent,
        metronomeMode,
        revision,
        targetSpeed
      );
      const clickBuf = await this.fetchAndDecode(clickUrl);
      if (mySeq !== this.speedSeq) return;
      this.clickBuffers.set(cKey, clickBuf);
    }

    // 3) Commit new speed seamlessly preserving exact canonical song position!
    const wasPlaying = this.isPlaying;
    const currentSongPos = this.getCurrentTime();
    this.currentSpeed = targetSpeed;
    this.currentClickKey = cKey;
    this.pauseSongOffset = currentSongPos;

    if (wasPlaying) {
      await this.play(currentSongPos);
    }
  }

  setLoopRegion(region: { start: number; end: number } | null): void {
    if (!region || region.end - region.start < 0.2) {
      this.loopRegion = null;
      return;
    }
    this.loopRegion = {
      start: Math.max(0, Math.min(this.originalDuration, region.start)),
      end: Math.max(0, Math.min(this.originalDuration, region.end)),
    };
  }

  getLoopRegion(): { start: number; end: number } | null {
    return this.loopRegion;
  }

  applyMixerState(channels: MixerChannelState[]): void {
    this.lastChannels = channels;
    const ctx = this.ctx;
    if (!ctx) return;

    const anySolo = channels.some((c) => c.solo);
    const now = ctx.currentTime;

    for (const ch of channels) {
      const nodes = this.channelNodes.get(ch.id);
      if (!nodes) continue;

      const audible = anySolo ? ch.solo : !ch.muted;
      const targetGain = audible ? Math.max(0, Math.min(1.5, ch.volume)) : 0;
      const targetPan = Math.max(-1, Math.min(1, ch.pan / 100));

      nodes.gain.gain.setTargetAtTime(targetGain, now, 0.012);
      nodes.panner.pan.setTargetAtTime(targetPan, now, 0.012);
    }
  }

  async setClickConfig(
    sound: ClickSound,
    timeSignature: TimeSignature,
    accent: ClickAccent,
    metronomeMode: MetronomeMode,
    revision = 0,
    speed?: number
  ): Promise<void> {
    const spd = speed !== undefined ? speed : this.currentSpeed;
    const key = makeClickKey(sound, timeSignature, accent, metronomeMode, revision, spd);
    if (this.currentClickKey === key && this.clickBuffers.has(key)) return;
    this.currentClickKey = key;

    if (!this.clickBuffers.has(key) && this.activeJobId) {
      const url = getTrackAudioUrl(
        this.activeJobId,
        "click",
        sound,
        timeSignature,
        accent,
        metronomeMode,
        revision,
        spd
      );
      const buf = await this.fetchAndDecode(url);
      this.clickBuffers.set(key, buf);
    }

    if (this.currentClickKey !== key) return;

    if (this.isPlaying && this.ctx) {
      const currentSongPos = this.getCurrentTime();
      const bufferOffset = currentSongPos / this.currentSpeed;
      const oldClick = this.activeSources.get("click");
      if (oldClick) {
        try {
          oldClick.stop();
          oldClick.disconnect();
        } catch {
          // ignore
        }
        this.activeSources.delete("click");
      }

      const clickBuf = this.clickBuffers.get(key);
      const clickNode = this.channelNodes.get("click");
      if (clickBuf && clickNode && bufferOffset < clickBuf.duration) {
        const src = this.ctx.createBufferSource();
        src.buffer = clickBuf;
        src.connect(clickNode.gain);
        src.start(0, bufferOffset);
        this.activeSources.set("click", src);
      }
    }
  }

  async play(fromSongSeconds?: number): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const songOffset =
      fromSongSeconds !== undefined
        ? Math.max(0, Math.min(this.originalDuration, fromSongSeconds))
        : this.pauseSongOffset >= this.originalDuration - 0.05
          ? 0
          : this.pauseSongOffset;

    const bufferOffset = songOffset / this.currentSpeed;
    const activeStemMap =
      this.stemBuffersBySpeed.get(speedKey(this.currentSpeed)) ??
      this.stemBuffersBySpeed.get(speedKey(1.0));

    this.stopSourcesOnly();

    const startAt = ctx.currentTime + 0.025;
    this.startContextTime = startAt - bufferOffset;
    this.pauseSongOffset = songOffset;
    this.isPlaying = true;

    for (const [trackId, nodes] of this.channelNodes.entries()) {
      const buf =
        trackId === "click"
          ? this.clickBuffers.get(this.currentClickKey)
          : activeStemMap?.get(trackId);

      if (!buf || bufferOffset >= buf.duration) continue;

      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(nodes.gain);
      src.start(startAt, bufferOffset);
      this.activeSources.set(trackId, src);
    }

    this.applyMixerState(this.lastChannels);
  }

  pause(): void {
    if (!this.isPlaying) return;
    this.pauseSongOffset = this.getCurrentTime();
    this.stopSourcesOnly();
    this.isPlaying = false;
  }

  stop(): void {
    this.stopSourcesOnly();
    this.isPlaying = false;
    this.pauseSongOffset = 0;
  }

  seek(songSeconds: number): void {
    const clamped = Math.max(0, Math.min(this.originalDuration, songSeconds));
    this.pauseSongOffset = clamped;
    if (this.isPlaying) {
      void this.play(clamped);
    }
  }

  /** Returns canonical 1x song timeline position (seconds) regardless of speed. */
  getCurrentTime(): number {
    if (!this.isPlaying || !this.ctx) {
      return this.pauseSongOffset;
    }
    const bufferElapsed = Math.max(0, this.ctx.currentTime - this.startContextTime);
    const songElapsed = bufferElapsed * this.currentSpeed;

    if (
      this.loopRegion &&
      this.loopRegion.end > this.loopRegion.start + 0.2 &&
      songElapsed >= this.loopRegion.end
    ) {
      const loopStart = this.loopRegion.start;
      void this.play(loopStart);
      return loopStart;
    }

    if (songElapsed >= this.originalDuration) {
      this.stopSourcesOnly();
      this.isPlaying = false;
      this.pauseSongOffset = this.originalDuration;
      return this.originalDuration;
    }
    return songElapsed;
  }

  getPlaying(): boolean {
    return this.isPlaying;
  }

  getDuration(): number {
    return this.originalDuration;
  }

  getChannelLevels(): Record<string, number> {
    const levels: Record<string, number> = {};
    if (!this.isPlaying) {
      for (const id of this.channelNodes.keys()) {
        levels[id] = 0;
      }
      return levels;
    }
    for (const [id, nodes] of this.channelNodes.entries()) {
      nodes.analyser.getByteTimeDomainData(nodes.dataArray);
      let sumSq = 0;
      for (let i = 0; i < nodes.dataArray.length; i++) {
        const v = (nodes.dataArray[i] - 128) / 128;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / nodes.dataArray.length);
      levels[id] = Math.min(1, rms * 2.6);
    }
    return levels;
  }

  private stopSourcesOnly(): void {
    for (const src of this.activeSources.values()) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore
      }
    }
    this.activeSources.clear();
  }

  private clearBuffers(): void {
    this.stemBuffersBySpeed.clear();
    this.clickBuffers.clear();
    for (const nodes of this.channelNodes.values()) {
      try {
        nodes.gain.disconnect();
        nodes.panner.disconnect();
        nodes.analyser.disconnect();
      } catch {
        // ignore
      }
    }
    this.channelNodes.clear();
  }

  dispose(): void {
    this.stop();
    this.clearBuffers();
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
