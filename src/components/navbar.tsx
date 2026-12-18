import * as React from "react";
import {
  AudioWaveform,
  Cpu,
  Moon,
  ShieldCheck,
  Sun,
  X,
  Zap,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { LanguageToggle } from "@/components/language-toggle";
import { SupportPill } from "@/components/support-prompt";
import { useLanguage } from "@/context/language-context";
import { APP_VERSION } from "@/config/version";
import type { DeviceInfo } from "@/types/stemnauta";

interface NavbarProps {
  isDark: boolean;
  onToggleTheme: () => void;
  device: DeviceInfo | null;
  onResetHome?: () => void;
}

export function Navbar({
  isDark,
  onToggleTheme,
  device,
  onResetHome,
}: NavbarProps) {
  const { language, t } = useLanguage();
  const joappsUrl = language === "en" ? "https://joapps.com.ar/en" : "https://joapps.com.ar";
  const logoSrc =
    typeof window !== "undefined" && window.location.protocol === "file:"
      ? "./joapps-logo.png"
      : "/joapps-logo.png";

  const handleJoAppsClick = (e: React.MouseEvent<HTMLAnchorElement>) => {
    if (window.stemNautaDesktop?.openExternal) {
      e.preventDefault();
      window.stemNautaDesktop.openExternal(joappsUrl);
    }
  };

  return (
    <header className="sticky top-0 z-40 w-full border-b border-border/80 bg-background/85 backdrop-blur-md">
      <div className="mx-auto grid min-h-14 max-w-7xl grid-cols-[auto_1fr_auto] items-center gap-1.5 px-2.5 py-2 sm:min-h-16 sm:gap-4 sm:px-6 md:grid-cols-[1fr_auto_1fr] lg:px-8">
        {/* Left: Clickable JoApps PNG logo -> joapps.com.ar (exact PDFNauta header) */}
        <div className="justify-self-start">
          <a
            href={joappsUrl}
            target="_blank"
            rel="noreferrer"
            onClick={handleJoAppsClick}
            title={t.navbar.backToJoApps}
            aria-label={t.navbar.backToJoApps}
            className="group relative inline-flex shrink-0 items-center rounded-lg bg-zinc-950 px-1.5 py-1 transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#FACC15] dark:bg-transparent dark:p-0 sm:px-2"
          >
            <img
              src={logoSrc}
              alt="JoApps"
              className="h-5 w-auto max-w-[76px] object-contain sm:h-8 sm:max-w-none md:h-9"
            />
            <span className="pointer-events-none absolute left-0 top-full z-50 mt-2 hidden whitespace-nowrap rounded-lg border border-border bg-card px-2.5 py-1 text-[11px] font-semibold text-foreground opacity-0 shadow-lg transition-opacity duration-150 group-hover:opacity-100 md:block">
              {t.navbar.backToJoApps}
            </span>
          </a>
        </div>

        {/* Center: StemNauta logo + V1.0 + by JoApps + subtitle */}
        <button
          type="button"
          onClick={onResetHome}
          className="group flex min-w-0 items-center justify-center gap-1.5 justify-self-center text-center focus:outline-none sm:gap-3"
        >
          <div className="relative flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#FACC15] text-[#0A0A0A] shadow-md shadow-[#FACC15]/20 transition-transform duration-200 group-hover:scale-105 sm:h-10 sm:w-10 sm:rounded-xl">
            <AudioWaveform className="h-3.5 w-3.5 stroke-[2.4] sm:h-5 sm:w-5" />
          </div>
          <div className="flex min-w-0 flex-col items-center leading-none">
            <div className="flex flex-wrap items-center justify-center gap-1 sm:gap-1.5">
              <span className="text-sm font-extrabold tracking-tight text-foreground sm:text-xl">
                Stem<span className="text-[#EAB308] dark:text-[#FACC15]">Nauta</span>
              </span>
              <Badge
                variant="local"
                className="hidden px-2 py-0.5 text-[10px] sm:inline-flex sm:px-2.5 sm:text-[11px]"
              >
                {APP_VERSION}
              </Badge>
              <span className="hidden text-xs font-semibold text-muted-foreground sm:inline">
                by <span className="text-foreground">JoApps</span>
              </span>
            </div>
            <span className="mt-0.5 text-[10px] font-semibold text-muted-foreground sm:hidden">
              by <span className="text-foreground">JoApps</span>
            </span>
            <span className="mt-0.5 hidden text-[11px] text-muted-foreground sm:block">
              {t.navbar.tagline}
            </span>
          </div>
        </button>

        {/* Right: GPU/CPU Device + Offline badge + ES/EN Language Toggle + Theme Toggle (exact PDFNauta/JoApps order) */}
        <div className="flex shrink-0 items-center gap-1.5 justify-self-end sm:gap-2 lg:gap-2.5">
          {device && (
            <Badge
              variant={device.is_gpu ? "beta" : "outline"}
              className="hidden whitespace-nowrap py-1 text-xs 2xl:inline-flex"
              title={`${t.navbar.engineTitlePrefix}: ${device.label}`}
            >
              {device.is_gpu ? (
                <Zap className="h-3.5 w-3.5 shrink-0" />
              ) : (
                <Cpu className="h-3.5 w-3.5 shrink-0" />
              )}
              <span className="max-w-[165px] truncate">{device.label}</span>
            </Badge>
          )}

          <Badge variant="local" className="hidden whitespace-nowrap py-1 text-xs xl:inline-flex">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
            <span>{t.navbar.localBadge}</span>
          </Badge>

          <SupportPill
            lang={language}
            appName="StemNauta"
            className="hidden lg:inline-flex"
          />

          <LanguageToggle />

          <Button
            type="button"
            variant="outline"
            size="icon"
            onClick={onToggleTheme}
            aria-label={isDark ? t.navbar.switchToLight : t.navbar.switchToDark}
            title={isDark ? t.navbar.switchToLight : t.navbar.switchToDark}
            className="h-8 w-8 rounded-xl border-border/90 sm:h-9 sm:w-9"
          >
            {isDark ? (
              <Sun className="h-4 w-4 text-[#FACC15]" />
            ) : (
              <Moon className="h-4 w-4 text-zinc-700" />
            )}
          </Button>
        </div>
      </div>

      {/* Slim mobile/tablet bar with Donate */}
      <div className="flex items-center justify-between gap-2 border-t border-border/70 px-3 py-1.5 sm:px-6 lg:hidden">
        <span className="truncate text-[11px] font-medium text-muted-foreground">
          {language === "en" ? "100% free · No sign-up" : "100% gratis · Sin registro"}
        </span>
        <SupportPill lang={language} appName="StemNauta" placement="mobile_header_pill" />
      </div>
    </header>
  );
}

export function LocalPrivacyBanner() {
  const { t } = useLanguage();
  const [dismissed, setDismissed] = React.useState(false);

  if (dismissed) return null;

  return (
    <div className="border-b border-[#FACC15]/20 bg-[#FACC15]/[0.07] dark:bg-[#FACC15]/[0.05]">
      <div className="mx-auto flex max-w-7xl items-start justify-between gap-3 px-4 py-2.5 text-xs text-foreground/90 sm:items-center sm:px-6 lg:px-8">
        <div className="flex items-start gap-2.5 sm:items-center">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[#CA8A04] dark:text-[#FACC15] sm:mt-0" />
          <p className="leading-relaxed">
            <strong className="font-semibold text-foreground">
              {t.navbar.bannerStrong}
            </strong>{" "}
            {t.navbar.bannerMiddle}{" "}
            <span className="font-medium text-emerald-700 dark:text-emerald-400">
              {t.navbar.bannerHighlight}
            </span>{" "}
            {t.navbar.bannerAfter}
          </p>
        </div>
        <button
          type="button"
          onClick={() => setDismissed(true)}
          aria-label={t.navbar.dismissBanner}
          className="rounded-lg p-1 text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
