/**
 * 100% Client-Side Multi-Track Web Audio API Mixer Engine for StemNauta.
 * - Loads separated stems & synthesized click tracks directly from in-memory
 *   StereoAudio Float32Arrays (ZERO backend HTTP fetches).
 * - Uses native StereoPannerNode (matching browser-export W3C pan math 1:1).
 * - Supports global pitch-preserving practice speed (0.5x .. 2.0x) via cached
 *   stereo WSOLA time-stretching + live click hot-swap with canonical 1x timeline!
 */

import type { MixerChannelState, TrackId } from "@/types/stemnauta";
import {
  timeStretchStereoPreservePitch,
  type StereoAudio,
} from "@/lib/pitch-stretch";

interface ChannelAudioNodes {
  gain: GainNode;
  panner: StereoPannerNode;
  analyser: AnalyserNode;
  dataArray: Uint8Array<ArrayBuffer>;
}

function speedKey(speed: number): string {
  return (Math.round(speed * 20) / 20).toFixed(2);
}

export class StemAudioEngine {
  private ctx: AudioContext | null = null;
  private musicBusGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;

  private baseStems: Partial<Record<Exclude<TrackId, "click">, StereoAudio>> | null = null;
  private stemBuffersBySpeed = new Map<string, Map<TrackId, AudioBuffer>>();
  private currentClickBuffer: AudioBuffer | null = null;
  private channelNodes = new Map<TrackId, ChannelAudioNodes>();
  private activeSources = new Map<TrackId, AudioBufferSourceNode>();

  private currentSpeed = 1.0;
  private masterVolume = 1.0;
  private lastChannels: MixerChannelState[] = [];
  private originalDuration = 0;
  private isPlaying = false;
  private startContextTime = 0;
  private pauseSongOffset = 0;
  private loopRegion: { start: number; end: number } | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: 44100 });
      this.musicBusGain = this.ctx.createGain();
      this.musicBusGain.gain.value = this.masterVolume;

      this.limiter = this.ctx.createDynamicsCompressor();
      this.limiter.threshold.value = -1.5;
      this.limiter.knee.value = 3;
      this.limiter.ratio.value = 12;
      this.limiter.attack.value = 0.002;
      this.limiter.release.value = 0.08;

      this.musicBusGain.connect(this.limiter);
      this.limiter.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  private stereoToAudioBuffer(audio: StereoAudio): AudioBuffer {
    const ctx = this.ensureContext();
    const buf = ctx.createBuffer(2, Math.max(1, audio.left.length), audio.sampleRate);
    buf.getChannelData(0).set(audio.left);
    buf.getChannelData(1).set(audio.right);
    return buf;
  }

  loadInMemoryTracks(
    stems: Partial<Record<Exclude<TrackId, "click">, StereoAudio>>,
    clickAudio: StereoAudio,
    channels: MixerChannelState[]
  ): number {
    this.stop();
    this.clearBuffers();
    this.loopRegion = null;
    this.currentSpeed = 1.0;
    this.baseStems = stems;
    this.lastChannels = channels;

    const ctx = this.ensureContext();
    const baseMap = new Map<TrackId, AudioBuffer>();
    let maxDur = 0;

    for (const id of ["vocals", "drums", "bass", "guitar", "other"] as const) {
      const stemAudio = stems[id];
      if (!stemAudio) continue;
      const buf = this.stereoToAudioBuffer(stemAudio);
      baseMap.set(id, buf);
      if (buf.duration > maxDur) maxDur = buf.duration;
    }

    this.stemBuffersBySpeed.set(speedKey(1.0), baseMap);
    this.currentClickBuffer = this.stereoToAudioBuffer(clickAudio);

    this.channelNodes.clear();
    const anySolo = channels.some((c) => c.solo);
    for (const ch of channels) {
      const gain = ctx.createGain();
      const audible = anySolo ? ch.solo : !ch.muted;
      gain.gain.value = audible ? Math.max(0, Math.min(1.5, ch.volume)) : 0;
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, ch.pan / 100));
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.75;

      gain.connect(panner);
      panner.connect(analyser);
      // Click metronome bypasses musicBusGain so "Volumen general (Pista total)" never affects it
      if (ch.id === "click") {
        analyser.connect(this.limiter!);
      } else {
        analyser.connect(this.musicBusGain!);
      }

      this.channelNodes.set(ch.id, {
        gain,
        panner,
        analyser,
        dataArray: new Uint8Array(analyser.frequencyBinCount),
      });
    }

    this.originalDuration = maxDur;
    this.pauseSongOffset = 0;
    this.applyMixerState(channels);
    return this.originalDuration;
  }

  /** Instantly hot-swap the click AudioBuffer in real time (even mid-playback). */
  setClickTrackAudio(clickAudio: StereoAudio): void {
    const newBuf = this.stereoToAudioBuffer(clickAudio);
    this.currentClickBuffer = newBuf;

    if (this.isPlaying && this.ctx) {
      const songPos = this.getCurrentTime();
      const bufferOffset = songPos / this.currentSpeed;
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

      const clickNode = this.channelNodes.get("click");
      if (clickNode && bufferOffset < newBuf.duration) {
        const src = this.ctx.createBufferSource();
        src.buffer = newBuf;
        src.connect(clickNode.gain);
        src.start(0, bufferOffset);
        this.activeSources.set("click", src);
      }
    }
  }

  /**
   * Switch global pitch-preserving practice speed (0.5x .. 2.0x) using browser WSOLA,
   * caching stretched AudioBuffers per speed and preserving exact song position!
   */
  async setPlaybackSpeed(speed: number, clickAudioAtSpeed: StereoAudio): Promise<void> {
    if (!this.baseStems) return;
    const targetSpeed = Math.max(0.5, Math.min(1.5, Math.round(speed * 20) / 20));
    const sKey = speedKey(targetSpeed);

    if (!this.stemBuffersBySpeed.has(sKey)) {
      // Yield one frame so UI renders loading spinner cleanly before WSOLA pass
      await new Promise((r) => setTimeout(r, 15));
      const mapForSpeed = new Map<TrackId, AudioBuffer>();
      for (const id of ["vocals", "drums", "bass", "guitar", "other"] as const) {
        const stemAudio = this.baseStems[id];
        if (!stemAudio) continue;
        const stretched = timeStretchStereoPreservePitch(
          stemAudio,
          targetSpeed
        );
        mapForSpeed.set(id, this.stereoToAudioBuffer(stretched));
        await new Promise((r) => setTimeout(r, 0));
      }
      this.stemBuffersBySpeed.set(sKey, mapForSpeed);
    }

    const wasPlaying = this.isPlaying;
    const currentSongPos = this.getCurrentTime();
    this.currentSpeed = targetSpeed;
    this.currentClickBuffer = this.stereoToAudioBuffer(clickAudioAtSpeed);
    this.pauseSongOffset = currentSongPos;

    if (wasPlaying) {
      await this.play(currentSongPos);
    }
  }

  getStretchedSampleCount(speed: number): number | undefined {
    const map = this.stemBuffersBySpeed.get(speedKey(speed));
    const vocals = map?.get("vocals");
    return vocals ? vocals.length : undefined;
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

  /** Controls overall volume of the 5 musical stems ONLY (metronome Click is unaffected). */
  setMasterVolume(volume: number): void {
    const clamped = Math.max(0, Math.min(1.5, volume));
    this.masterVolume = clamped;
    if (this.ctx && this.musicBusGain) {
      this.musicBusGain.gain.setTargetAtTime(clamped, this.ctx.currentTime, 0.012);
    }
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
          ? this.currentClickBuffer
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
      for (const id of this.channelNodes.keys()) levels[id] = 0;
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
    this.currentClickBuffer = null;
    this.baseStems = null;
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
