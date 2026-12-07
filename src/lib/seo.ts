import rawConfig from "@/data/seo-routes.json";
import type { Language } from "@/context/language-context";

export interface FaqEntry {
  q: string;
  a: string;
}

export interface LocalizedRouteCopy {
  shortLabel: string;
  pill: string;
  title: string;
  description: string;
  h1Before: string;
  h1Highlight: string;
  h1After: string;
  subtitle: string;
  faqs: FaqEntry[];
}

export interface SeoRouteDef {
  id: string;
  esPath: string;
  enPath: string;
  es: LocalizedRouteCopy;
  en: LocalizedRouteCopy;
}

export const SITE_URL: string = rawConfig.siteUrl;
export const SEO_ROUTES: SeoRouteDef[] = rawConfig.routes as SeoRouteDef[];

function normalizePath(pathname: string): string {
  if (!pathname || pathname === "/") return "/";
  const cleaned = pathname.replace(/\/+$/, "");
  return cleaned.startsWith("/") ? cleaned : `/${cleaned}`;
}

export function isWebHttpRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    (window.location.protocol === "http:" || window.location.protocol === "https:")
  );
}

export function resolveRouteFromPath(pathname: string): {
  route: SeoRouteDef;
  lang: Language | null;
} {
  if (!isWebHttpRuntime()) {
    return { route: SEO_ROUTES[0], lang: null };
  }
  const norm = normalizePath(pathname).toLowerCase();
  for (const r of SEO_ROUTES) {
    if (normalizePath(r.esPath).toLowerCase() === norm) {
      return { route: r, lang: r.id === "home" ? null : "es" };
    }
    if (normalizePath(r.enPath).toLowerCase() === norm) {
      return { route: r, lang: "en" };
    }
  }
  return { route: SEO_ROUTES[0], lang: norm.startsWith("/en") ? "en" : null };
}

export function getRoutePath(route: SeoRouteDef, lang: Language): string {
  return lang === "en" ? route.enPath : route.esPath;
}

function upsertMeta(attr: "name" | "property", key: string, content: string) {
  let el = document.head.querySelector(`meta[${attr}="${key}"]`);
  if (!el) {
    el = document.createElement("meta");
    el.setAttribute(attr, key);
    document.head.appendChild(el);
  }
  el.setAttribute("content", content);
}

function upsertLink(rel: string, href: string, hreflang?: string) {
  const selector = hreflang
    ? `link[rel="${rel}"][hreflang="${hreflang}"]`
    : `link[rel="${rel}"]:not([hreflang])`;
  let el = document.head.querySelector(selector);
  if (!el) {
    el = document.createElement("link");
    el.setAttribute("rel", rel);
    if (hreflang) el.setAttribute("hreflang", hreflang);
    document.head.appendChild(el);
  }
  el.setAttribute("href", href);
}

export function applyRouteSeoToHead(route: SeoRouteDef, lang: Language): void {
  if (typeof document === "undefined") return;
  const copy = route[lang];
  const canonicalPath = getRoutePath(route, lang);
  const canonicalUrl = `${SITE_URL}${canonicalPath === "/" ? "" : canonicalPath}`;
  const esUrl = `${SITE_URL}${route.esPath === "/" ? "" : route.esPath}`;
  const enUrl = `${SITE_URL}${route.enPath}`;
  const ogImage = `${SITE_URL}/og-cover.png`;

  document.title = copy.title;
  document.documentElement.lang = lang;

  upsertMeta("name", "description", copy.description);
  upsertMeta("property", "og:type", "website");
  upsertMeta("property", "og:site_name", "StemNauta by JoApps");
  upsertMeta("property", "og:title", copy.title);
  upsertMeta("property", "og:description", copy.description);
  upsertMeta("property", "og:url", canonicalUrl);
  upsertMeta("property", "og:image", ogImage);
  upsertMeta("property", "og:locale", lang === "es" ? "es_AR" : "en_US");

  upsertMeta("name", "twitter:card", "summary_large_image");
  upsertMeta("name", "twitter:title", copy.title);
  upsertMeta("name", "twitter:description", copy.description);
  upsertMeta("name", "twitter:image", ogImage);

  upsertLink("canonical", canonicalUrl);
  upsertLink("alternate", esUrl, "es");
  upsertLink("alternate", enUrl, "en");
  upsertLink("alternate", esUrl, "x-default");

  const jsonLd = [
    {
      "@context": "https://schema.org",
      "@type": "WebApplication",
      name: "StemNauta by JoApps",
      url: canonicalUrl,
      description: copy.description,
      applicationCategory: "MultimediaApplication",
      operatingSystem: "Any (Web Browser)",
      inLanguage: lang,
      offers: {
        "@type": "Offer",
        price: "0",
        priceCurrency: "USD",
      },
      publisher: {
        "@type": "Organization",
        name: "JoApps",
        url: "https://joapps.com.ar",
      },
    },
    ...(copy.faqs.length > 0
      ? [
          {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            mainEntity: copy.faqs.map((faq) => ({
              "@type": "Question",
              name: faq.q,
              acceptedAnswer: {
                "@type": "Answer",
                text: faq.a,
              },
            })),
          },
        ]
      : []),
  ];

  let script = document.getElementById("stemnauta-jsonld");
  if (!script) {
    script = document.createElement("script");
    script.id = "stemnauta-jsonld";
    script.setAttribute("type", "application/ld+json");
    document.head.appendChild(script);
  }
  script.textContent = JSON.stringify(jsonLd);
}
