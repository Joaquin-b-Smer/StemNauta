import * as React from "react";
import {
  AudioWaveform,
  Compass,
  ExternalLink,
  FileText,
  Globe,
  Home,
  Instagram,
  Mic,
  ShieldCheck,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { SupportPill } from "@/components/support-prompt";
import { useLanguage } from "@/context/language-context";
import {
  APP_RELEASE_DATE,
  APP_VERSION,
  APP_VERSION_STATUS,
} from "@/config/version";

export function Footer() {
  const { language, t } = useLanguage();
  const langSuffix = language === "en" ? "/en" : "";

  const ecosystemTitle =
    language === "en"
      ? "More free tools in the JoApps ecosystem"
      : "Más herramientas gratuitas del ecosistema JoApps";

  const sisterApps =
    language === "en"
      ? [
          {
            href: `https://joapps.com.ar${langSuffix}`,
            name: "JoApps",
            desc: "Central hub of 100% free digital tools",
            Icon: Globe,
          },
          {
            href: `https://pdfnauta.joapps.com.ar${langSuffix}`,
            name: "PDFNauta",
            desc: "Local PDF suite: PDF to Word, Excel, compress, merge & sign",
            Icon: FileText,
          },
          {
            href: `https://convernauta.joapps.com.ar${langSuffix}`,
            name: "ConverNauta",
            desc: "100% local image, video & audio converter in your browser",
            Icon: Compass,
          },
          {
            href: `https://voznauta.joapps.com.ar${langSuffix}`,
            name: "VozNauta",
            desc: "100% local Whisper AI speech-to-text & subtitles in browser",
            Icon: Mic,
          },
          {
            href: `https://modinauta.joapps.com.ar${langSuffix}`,
            name: "ModiNauta",
            desc: "Free AI room & space makeover with Before/After & budget",
            Icon: Home,
          },
          {
            href: "https://verinauta.joapps.com.ar/",
            name: "VeriNauta",
            desc: "100% local Instagram follower analyzer & giveaway picker",
            Icon: Instagram,
          },
        ]
      : [
          {
            href: `https://joapps.com.ar${langSuffix}`,
            name: "JoApps",
            desc: "Portal central de herramientas digitales 100% gratuitas",
            Icon: Globe,
          },
          {
            href: `https://pdfnauta.joapps.com.ar${langSuffix}`,
            name: "PDFNauta",
            desc: "Suite PDF local: PDF a Word, Excel, comprimir, unir y firmar",
            Icon: FileText,
          },
          {
            href: `https://convernauta.joapps.com.ar${langSuffix}`,
            name: "ConverNauta",
            desc: "Conversor 100% local de imágenes, video y audio en tu navegador",
            Icon: Compass,
          },
          {
            href: `https://voznauta.joapps.com.ar${langSuffix}`,
            name: "VozNauta",
            desc: "Transcriptor de voz a texto 100% local con Whisper IA",
            Icon: Mic,
          },
          {
            href: `https://modinauta.joapps.com.ar${langSuffix}`,
            name: "ModiNauta",
            desc: "Rediseño de espacios con IA gratis, Antes/Después y presupuesto",
            Icon: Home,
          },
          {
            href: "https://verinauta.joapps.com.ar/",
            name: "VeriNauta",
            desc: "Analizador de seguidores de Instagram 100% local, sin contraseñas",
            Icon: Instagram,
          },
        ];

  const handleExternal = (
    e: React.MouseEvent<HTMLAnchorElement>,
    href: string
  ) => {
    if (window.stemNautaDesktop?.openExternal) {
      e.preventDefault();
      window.stemNautaDesktop.openExternal(href);
    }
  };

  return (
    <footer className="mt-16 border-t border-border bg-card/60">
      <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="space-y-2.5">
            <div className="flex items-center gap-2.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FACC15] text-[#0A0A0A]">
                <AudioWaveform className="h-4 w-4 stroke-[2.4]" />
              </span>
              <span className="text-base font-extrabold tracking-tight">
                Stem<span className="text-[#EAB308] dark:text-[#FACC15]">Nauta</span>{" "}
                <span className="text-xs font-semibold text-muted-foreground">
                  by JoApps
                </span>
              </span>
            </div>

            <div className="flex max-w-2xl items-start gap-2 text-xs leading-relaxed text-muted-foreground">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" />
              <p>
                <strong className="text-foreground">
                  {t.footer.privacyStrong}
                </strong>{" "}
                {t.footer.privacyText}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="local" className="py-1 text-xs">
              <ShieldCheck className="h-3.5 w-3.5" />
              {t.footer.badgeLocal}
            </Badge>
            <Badge variant="beta" className="py-1 text-xs">
              {t.footer.badgeEngine}
            </Badge>
            <SupportPill
              lang={language}
              appName="StemNauta"
              placement="footer_pill"
              menuDirection="up"
            />
          </div>
        </div>

        {/* Cross-Ecosystem Interlinking */}
        <div className="mt-8 border-t border-border/70 pt-6">
          <p className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
            {ecosystemTitle}
          </p>
          <nav
            aria-label={ecosystemTitle}
            className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3"
          >
            {sisterApps.map(({ href, name, desc, Icon }) => (
              <a
                key={name}
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                onClick={(e) => handleExternal(e, href)}
                className="group flex items-start gap-3 rounded-xl border border-border bg-background/70 p-3.5 transition-all hover:border-[#FACC15]/60 hover:bg-card"
              >
                <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#FACC15]/12 text-[#CA8A04] ring-1 ring-[#FACC15]/25 transition-colors group-hover:bg-[#FACC15] group-hover:text-[#0A0A0A] dark:text-[#FACC15]">
                  <Icon className="h-4 w-4" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-center justify-between gap-2 text-xs font-bold text-foreground group-hover:text-[#CA8A04] dark:group-hover:text-[#FACC15]">
                    {name}
                    <ExternalLink className="h-3 w-3 shrink-0 opacity-60" />
                  </span>
                  <span className="mt-0.5 block text-[11px] leading-snug text-muted-foreground">
                    {desc}
                  </span>
                </span>
              </a>
            ))}
          </nav>
        </div>

        <div className="mt-6 flex flex-col items-start justify-between gap-2 border-t border-border/70 pt-5 text-xs text-muted-foreground sm:flex-row sm:items-center">
          <p>
            © {new Date().getFullYear()}{" "}
            <a
              href={`https://joapps.com.ar${langSuffix}`}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) =>
                handleExternal(e, `https://joapps.com.ar${langSuffix}`)
              }
              className="font-semibold text-foreground hover:text-[#CA8A04] dark:hover:text-[#FACC15]"
            >
              JoApps
            </a>{" "}
            — {t.footer.freeTag}
          </p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <a
              href={language === "en" ? "https://joapps.com.ar/en/privacy" : "https://joapps.com.ar/privacidad"}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) =>
                handleExternal(
                  e,
                  language === "en"
                    ? "https://joapps.com.ar/en/privacy"
                    : "https://joapps.com.ar/privacidad"
                )
              }
              className="transition-colors hover:text-[#CA8A04] dark:hover:text-[#FACC15]"
            >
              {language === "en" ? "Privacy" : "Privacidad"}
            </a>
            <a
              href={language === "en" ? "https://joapps.com.ar/en/terms" : "https://joapps.com.ar/terminos"}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) =>
                handleExternal(
                  e,
                  language === "en"
                    ? "https://joapps.com.ar/en/terms"
                    : "https://joapps.com.ar/terminos"
                )
              }
              className="transition-colors hover:text-[#CA8A04] dark:hover:text-[#FACC15]"
            >
              {language === "en" ? "Terms" : "Términos"}
            </a>
            <a
              href={`https://joapps.com.ar${langSuffix}#contacto`}
              target="_blank"
              rel="noopener noreferrer"
              onClick={(e) =>
                handleExternal(e, `https://joapps.com.ar${langSuffix}#contacto`)
              }
              className="transition-colors hover:text-[#CA8A04] dark:hover:text-[#FACC15]"
            >
              {language === "en" ? "Contact" : "Contacto"}
            </a>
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
      </div>
    </footer>
  );
}
