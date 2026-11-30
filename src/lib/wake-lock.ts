/**
 * Screen Wake Lock helper (`navigator.wakeLock`) so the user's PC does not
 * sleep during long sequential stem separation. Automatically re-acquires
 * the lock if the tab returns to foreground while active.
 */

interface WakeLockSentinelLike {
  released: boolean;
  release(): Promise<void>;
}

interface NavigatorWithWakeLock {
  wakeLock?: {
    request(type: "screen"): Promise<WakeLockSentinelLike>;
  };
}

export interface ActiveWakeLockHandle {
  release: () => Promise<void>;
}

export async function acquireScreenWakeLock(): Promise<ActiveWakeLockHandle> {
  let active = true;
  let sentinel: WakeLockSentinelLike | null = null;

  const requestLock = async () => {
    if (!active || typeof navigator === "undefined") return;
    const nav = navigator as unknown as NavigatorWithWakeLock;
    if (!nav.wakeLock || typeof nav.wakeLock.request !== "function") return;
    try {
      sentinel = await nav.wakeLock.request("screen");
    } catch {
      // Browser denied or tab not visible yet — silently ignore
    }
  };

  const onVisibilityChange = () => {
    if (
      active &&
      typeof document !== "undefined" &&
      document.visibilityState === "visible" &&
      (!sentinel || sentinel.released)
    ) {
      void requestLock();
    }
  };

  await requestLock();

  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibilityChange);
  }

  return {
    release: async () => {
      active = false;
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      if (sentinel && !sentinel.released) {
        try {
          await sentinel.release();
        } catch {
          // ignore
        }
      }
      sentinel = null;
    },
  };
}
