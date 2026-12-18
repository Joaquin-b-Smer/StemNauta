import { useEffect, useRef, useState } from "react";
import { ChevronDown, Coffee, ExternalLink, Heart, X } from "lucide-react";

export const CAFECITO_URL = "https://cafecito.app/joapps";
export const PAYPAL_URL = "https://www.paypal.com/paypalme/Appsjoapps/1USD";

const STORAGE_KEY = "joapps_support_prompt_v1";
const EVENT_NAME = "joapps:support-trigger";
const DAY_MS = 24 * 60 * 60 * 1000;

const AR_TZ_RE =
  /^America\/(Argentina\/|Buenos_Aires|Catamarca|Cordoba|Jujuy|Mendoza|Rosario|Salta|San_Juan|San_Luis|Tucuman|Ushuaia|La_Rioja|Rio_Gallegos)/i;

let shownThisSession = false;

type SupportProvider = "cafecito" | "paypal";
type SupportLang = "es" | "en";

interface SupportOption {
  id: SupportProvider;
  name: string;
  sub: string;
  href: string;
}

export function isArgentinaUser(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "";
    if (AR_TZ_RE.test(tz)) return true;
  } catch {
    // ignore
  }
  try {
    const langs = Array.isArray(navigator.languages)
      ? navigator.languages
      : [navigator.language];
    if (langs.some((l) => typeof l === "string" && /^es-AR\b/i.test(l))) {
      return true;
    }
  } catch {
    // ignore
  }
  return false;
}

function getOrderedOptions(isAR: boolean, lang: SupportLang): SupportOption[] {
  const cafecito: SupportOption = {
    id: "cafecito",
    name: "Cafecito",
    sub: "Argentina",
    href: CAFECITO_URL,
  };
  const paypal: SupportOption = {
    id: "paypal",
    name: "PayPal",
    sub: lang === "en" ? "International · $1 USD" : "Exterior · $1 USD",
    href: PAYPAL_URL,
  };
  return isAR ? [cafecito, paypal] : [paypal, cafecito];
}

function trackSupportEvent(
  appName: string,
  eventName: "support_prompt_shown" | "support_prompt_click",
  placement: string,
  provider: SupportProvider
): void {
  try {
    const w = window as unknown as { gtag?: (...args: unknown[]) => void };
    if (typeof w.gtag === "function") {
      w.gtag("event", eventName, { app_name: appName, placement, provider });
    }
  } catch {
    // ignore
  }
}

function isInCooldown(dismissDays: number, clickDays: number): boolean {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return false;
    const data = JSON.parse(raw) as { dismissedAt?: number; clickedAt?: number };
    const now = Date.now();
    if (data.clickedAt && now - data.clickedAt < clickDays * DAY_MS) return true;
    if (data.dismissedAt && now - data.dismissedAt < dismissDays * DAY_MS) return true;
  } catch {
    // ignore
  }
  return false;
}

function saveCooldown(field: "dismissedAt" | "clickedAt"): void {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const data = raw ? (JSON.parse(raw) as Record<string, number>) : {};
    data[field] = Date.now();
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    // ignore
  }
}

export function triggerSupportPrompt(delayMs = 1800): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent(EVENT_NAME, { detail: { delayMs } }));
}

export function SupportPill({
  lang,
  appName,
  placement = "header_pill",
  variant = "header",
  menuDirection = "down",
  menuAlign = "right",
  className = "",
  onAfterClick,
}: {
  lang: SupportLang;
  appName: string;
  placement?: string;
  variant?: "header" | "mobile";
  menuDirection?: "down" | "up";
  menuAlign?: "right" | "center" | "left";
  className?: string;
  onAfterClick?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [isAR, setIsAR] = useState(true);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setIsAR(isArgentinaUser());
  }, []);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (ev: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const label = lang === "en" ? "Donate" : "Donar";
  const ariaLabel = lang === "en" ? "Donate to JoApps" : "Donar a JoApps";
  const options = getOrderedOptions(isAR, lang);

  if (variant === "mobile") {
    return (
      <div ref={wrapRef} className={`flex w-full flex-col ${className}`.trim()}>
        <button
          type="button"
          aria-label={ariaLabel}
          aria-expanded={open}
          aria-haspopup="menu"
          onClick={() => setOpen((v) => !v)}
          className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl border border-[#FACC15]/45 bg-[#FACC15]/12 px-3.5 py-2.5 text-xs font-bold text-[#A16207] transition hover:bg-[#FACC15] hover:text-zinc-950 dark:text-[#FACC15] dark:hover:text-zinc-950"
        >
          <Heart className="h-3.5 w-3.5 shrink-0" strokeWidth={2.4} />
          <span>{label}</span>
          <ChevronDown
            className={`h-3.5 w-3.5 shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
            strokeWidth={2.4}
          />
        </button>

        {open && (
          <div
            role="menu"
            className="mt-1.5 flex flex-col gap-1 rounded-xl border border-zinc-200 bg-white p-1.5 dark:border-zinc-800 dark:bg-zinc-900"
          >
            {options.map((opt) => (
              <a
                key={opt.id}
                role="menuitem"
                href={opt.href}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => {
                  saveCooldown("clickedAt");
                  trackSupportEvent(appName, "support_prompt_click", placement, opt.id);
                  setOpen(false);
                  onAfterClick?.();
                }}
                className="flex items-center justify-between gap-2 rounded-lg px-3 py-2 text-left text-zinc-900 transition hover:bg-[#FACC15]/15 hover:text-[#A16207] dark:text-zinc-100 dark:hover:text-[#FACC15]"
              >
                <span className="flex flex-col leading-tight">
                  <span className="text-xs font-extrabold">{opt.name}</span>
                  <span className="mt-0.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                    {opt.sub}
                  </span>
                </span>
                <ExternalLink className="h-3.5 w-3.5 shrink-0 opacity-70" strokeWidth={2.2} />
              </a>
            ))}
          </div>
        )}
      </div>
    );
  }

  const displayClass = /\bhidden\b/.test(className) ? "" : "inline-flex";
  const alignClass =
    menuAlign === "center"
      ? "left-1/2 -translate-x-1/2"
      : menuAlign === "left"
        ? "left-0"
        : "right-0";

  return (
    <div ref={wrapRef} className={`relative ${displayClass} ${className}`.trim()}>
      <button
        type="button"
        aria-label={ariaLabel}
        aria-expanded={open}
        aria-haspopup="menu"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[#FACC15]/45 bg-[#FACC15]/12 px-2.5 py-1 text-xs font-bold whitespace-nowrap text-[#A16207] transition hover:bg-[#FACC15] hover:text-zinc-950 dark:text-[#FACC15] dark:hover:text-zinc-950"
      >
        <Heart className="h-3.5 w-3.5 shrink-0" strokeWidth={2.4} />
        <span>{label}</span>
        <ChevronDown
          className={`h-3 w-3 shrink-0 transition-transform ${open ? "rotate-180" : ""}`}
          strokeWidth={2.4}
        />
      </button>

      {open && (
        <div
          role="menu"
          className={`absolute ${alignClass} z-[80] flex min-w-[215px] flex-col gap-1 rounded-xl border border-zinc-200 bg-white p-1.5 shadow-xl shadow-black/25 dark:border-zinc-800 dark:bg-zinc-950 dark:shadow-black/60 ${
            menuDirection === "up" ? "bottom-[calc(100%+8px)]" : "top-[calc(100%+8px)]"
          }`}
        >
          {options.map((opt) => (
            <a
              key={opt.id}
              role="menuitem"
              href={opt.href}
              target="_blank"
              rel="noopener noreferrer"
              onClick={() => {
                saveCooldown("clickedAt");
                trackSupportEvent(appName, "support_prompt_click", placement, opt.id);
                setOpen(false);
                onAfterClick?.();
              }}
              className="flex items-center justify-between gap-2.5 rounded-lg px-2.5 py-2 text-left text-zinc-900 transition hover:bg-[#FACC15]/15 hover:text-[#A16207] dark:text-zinc-100 dark:hover:text-[#FACC15]"
            >
              <span className="flex flex-col leading-tight">
                <span className="text-xs font-extrabold">{opt.name}</span>
                <span className="mt-0.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                  {opt.sub}
                </span>
              </span>
              <ExternalLink className="h-3.5 w-3.5 shrink-0 opacity-70" strokeWidth={2.2} />
            </a>
          ))}
        </div>
      )}
    </div>
  );
}

export function SupportInlineHint({
  lang,
  appName,
  messageEs,
  messageEn,
  forceDark = false,
  className = "",
}: {
  lang: SupportLang;
  appName: string;
  messageEs?: string;
  messageEn?: string;
  forceDark?: boolean;
  className?: string;
}) {
  const [isAR, setIsAR] = useState(true);

  useEffect(() => {
    setIsAR(isArgentinaUser());
  }, []);

  const options = getOrderedOptions(isAR, lang);
  const text =
    lang === "en"
      ? messageEn || "Running 100% free with no sign-up. If it helps,"
      : messageEs || "Procesando gratis y sin registro. Si te sirve,";
  const prefix = lang === "en" ? "donate via" : "doná por";
  const conj = lang === "en" ? "or" : "o";
  const linkClass = `font-bold underline underline-offset-2 transition ${
    forceDark
      ? "text-[#FACC15] hover:text-amber-300"
      : "text-[#A16207] hover:text-zinc-950 dark:text-[#FACC15] dark:hover:text-amber-300"
  }`;

  return (
    <p
      className={`inline-flex flex-wrap items-center justify-center gap-1 text-center text-[11px] leading-snug ${
        forceDark ? "text-zinc-300" : "text-zinc-600 dark:text-zinc-400"
      } ${className}`.trim()}
    >
      <Heart
        className={`h-3 w-3 shrink-0 ${
          forceDark ? "text-[#FACC15]" : "text-[#CA8A04] dark:text-[#FACC15]"
        }`}
      />
      <span>
        {text} {prefix}
      </span>
      <a
        href={options[0].href}
        target="_blank"
        rel="noopener noreferrer"
        onClick={() => {
          saveCooldown("clickedAt");
          trackSupportEvent(appName, "support_prompt_click", "processing", options[0].id);
        }}
        className={linkClass}
      >
        {options[0].id === "paypal" ? "PayPal ($1 USD)" : "Cafecito"}
      </a>
      <span>{conj}</span>
      <a
        href={options[1].href}
        target="_blank"
        rel="noopener noreferrer"
        onClick={() => {
          saveCooldown("clickedAt");
          trackSupportEvent(appName, "support_prompt_click", "processing", options[1].id);
        }}
        className={linkClass}
      >
        {options[1].id === "paypal" ? "PayPal ($1 USD)" : "Cafecito"}
      </a>
      <span>.</span>
    </p>
  );
}

export function SupportToast({
  lang,
  appName,
  titleEs,
  titleEn,
  bodyEs,
  bodyEn,
  dismissDays = 7,
  clickDays = 60,
  bottomClass = "bottom-4",
}: {
  lang: SupportLang;
  appName: string;
  titleEs?: string;
  titleEn?: string;
  bodyEs?: string;
  bodyEn?: string;
  dismissDays?: number;
  clickDays?: number;
  bottomClass?: string;
}) {
  const [visible, setVisible] = useState(false);
  const [isAR, setIsAR] = useState(true);

  useEffect(() => {
    setIsAR(isArgentinaUser());
    let timerId: number | null = null;

    const onTrigger = (ev: Event) => {
      if (shownThisSession || isInCooldown(dismissDays, clickDays)) return;
      const custom = ev as CustomEvent<{ delayMs?: number }>;
      const delay = typeof custom.detail?.delayMs === "number" ? custom.detail.delayMs : 1800;
      if (timerId !== null) window.clearTimeout(timerId);
      timerId = window.setTimeout(() => {
        if (shownThisSession || isInCooldown(dismissDays, clickDays)) return;
        shownThisSession = true;
        const ar = isArgentinaUser();
        setIsAR(ar);
        setVisible(true);
        trackSupportEvent(appName, "support_prompt_shown", "post_action", ar ? "cafecito" : "paypal");
      }, delay);
    };

    window.addEventListener(EVENT_NAME, onTrigger);
    return () => {
      window.removeEventListener(EVENT_NAME, onTrigger);
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [appName, dismissDays, clickDays]);

  if (!visible) return null;

  const options = getOrderedOptions(isAR, lang);
  const title =
    lang === "en" ? titleEn || "All done! Did it help?" : titleEs || "¡Listo! ¿Te sirvió?";
  const body =
    lang === "en"
      ? bodyEn ||
        `${appName} by JoApps stays 100% free and signup-free thanks to your donations.`
      : bodyEs ||
        `${appName} by JoApps sigue siendo 100% gratis y sin registro gracias a tus donaciones.`;

  const handleDismiss = () => {
    saveCooldown("dismissedAt");
    setVisible(false);
  };

  const handleClick = (provider: SupportProvider) => {
    saveCooldown("clickedAt");
    trackSupportEvent(appName, "support_prompt_click", "post_action", provider);
    setVisible(false);
  };

  return (
    <aside
      role="dialog"
      aria-label={title}
      className={`fixed right-4 ${bottomClass} z-[60] w-[calc(100vw-2rem)] max-w-[340px] rounded-2xl border border-[#FACC15]/45 bg-white p-4 text-zinc-900 shadow-2xl shadow-black/40 transition-all dark:bg-zinc-950 dark:text-zinc-100`}
    >
      <button
        type="button"
        onClick={handleDismiss}
        aria-label={lang === "en" ? "Close" : "Cerrar"}
        className="absolute top-2.5 right-2.5 inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg text-zinc-400 transition hover:bg-zinc-100 hover:text-zinc-900 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
      >
        <X className="h-4 w-4" />
      </button>

      <div className="flex items-start gap-3 pr-6">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#FACC15]/40 bg-[#FACC15]/15 text-[#A16207] dark:text-[#FACC15]">
          <Coffee className="h-4 w-4" strokeWidth={2.3} />
        </span>
        <div>
          <p className="text-sm font-extrabold leading-snug">{title}</p>
          <p className="mt-1 text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">{body}</p>
        </div>
      </div>

      <div className="mt-3.5 flex flex-col gap-1.5">
        {options.map((opt, idx) => (
          <a
            key={opt.id}
            href={opt.href}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => handleClick(opt.id)}
            className={
              idx === 0
                ? "inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-[#FACC15] px-3.5 py-2.5 text-xs font-extrabold text-zinc-950 transition hover:bg-[#EAB308]"
                : "inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-zinc-200 bg-zinc-50 px-3.5 py-2 text-xs font-bold text-zinc-800 transition hover:border-[#FACC15]/50 hover:bg-[#FACC15]/10 hover:text-[#A16207] dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:text-[#FACC15]"
            }
          >
            <span>
              {opt.name} · {opt.sub}
            </span>
            <ExternalLink className="h-3.5 w-3.5" strokeWidth={2.4} />
          </a>
        ))}
      </div>
    </aside>
  );
}
