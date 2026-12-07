import * as React from "react";
import { ChevronDown, HelpCircle, Link2 } from "lucide-react";
import { useLanguage } from "@/context/language-context";
import { getRoutePath, SEO_ROUTES, type SeoRouteDef } from "@/lib/seo";

export function SeoFaqSection() {
  const { language, activeRoute, navigateToRoute } = useLanguage();
  const [openIndex, setOpenIndex] = React.useState<number | null>(0);

  const homeRoute = SEO_ROUTES[0];
  const routeFaqs = activeRoute[language].faqs;
  const combinedFaqs =
    activeRoute.id === "home"
      ? routeFaqs
      : [...routeFaqs, ...homeRoute[language].faqs.slice(0, 2)];

  const featureLinks = SEO_ROUTES.filter((r) => r.id !== "home");

  const sectionTitle =
    language === "en"
      ? "Popular StemNauta workflows (direct access)"
      : "Funciones musicales más buscadas (acceso directo)";
  const sectionSub =
    language === "en"
      ? "Explore dedicated 100% local AI workflows for vocals, drums, guitar, bass, BPM detection, and speed control."
      : "Explorá cada función 100% local de StemNauta para voz, batería, guitarra, bajo, detector de BPM y velocidad.";
  const faqHeading =
    language === "en" ? "Frequently asked questions" : "Preguntas frecuentes";

  const handleLinkClick = (
    e: React.MouseEvent<HTMLAnchorElement>,
    route: SeoRouteDef
  ) => {
    if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
      e.preventDefault();
      navigateToRoute(route, language);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  return (
    <section className="mx-auto max-w-7xl px-4 pt-12 sm:px-6 lg:px-8">
      {/* Internal SEO Link Matrix */}
      <div className="rounded-2xl border border-border bg-card/60 p-5 sm:p-6">
        <div className="flex items-center gap-2">
          <Link2 className="h-4 w-4 text-[#CA8A04] dark:text-[#FACC15]" />
          <h2 className="text-sm font-extrabold tracking-tight text-foreground sm:text-base">
            {sectionTitle}
          </h2>
        </div>
        <p className="mt-1 text-xs text-muted-foreground">{sectionSub}</p>

        <nav aria-label={sectionTitle} className="mt-4 flex flex-wrap gap-2">
          {featureLinks.map((route) => {
            const href = getRoutePath(route, language);
            const isCurrent = route.id === activeRoute.id;
            return (
              <a
                key={route.id}
                href={href}
                onClick={(e) => handleLinkClick(e, route)}
                className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition-all ${
                  isCurrent
                    ? "bg-[#FACC15] font-bold text-[#0A0A0A] shadow-sm shadow-[#FACC15]/20"
                    : "border border-border bg-background text-muted-foreground hover:border-[#FACC15]/60 hover:text-foreground"
                }`}
              >
                {route[language].shortLabel}
              </a>
            );
          })}
        </nav>
      </div>

      {/* Interactive FAQ Accordion */}
      {combinedFaqs.length > 0 && (
        <div className="mt-10">
          <div className="flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#FACC15]/12 text-[#CA8A04] ring-1 ring-[#FACC15]/25 dark:text-[#FACC15]">
              <HelpCircle className="h-4 w-4" />
            </span>
            <h2 className="text-lg font-extrabold tracking-tight text-foreground sm:text-xl">
              {faqHeading}
            </h2>
          </div>

          <div className="mt-5 grid gap-3 md:grid-cols-2">
            {combinedFaqs.map((faq, idx) => {
              const isOpen = openIndex === idx;
              return (
                <div
                  key={`${activeRoute.id}-${idx}`}
                  className="rounded-2xl border border-border bg-card transition-colors hover:border-[#FACC15]/45"
                >
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    onClick={() => setOpenIndex(isOpen ? null : idx)}
                    className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left"
                  >
                    <span className="text-sm font-bold text-foreground">
                      {faq.q}
                    </span>
                    <ChevronDown
                      className={`h-4 w-4 shrink-0 text-[#CA8A04] transition-transform duration-200 dark:text-[#FACC15] ${
                        isOpen ? "rotate-180" : ""
                      }`}
                    />
                  </button>
                  {isOpen && (
                    <div className="border-t border-border/60 px-5 pb-4 pt-3 text-xs leading-relaxed text-muted-foreground sm:text-sm">
                      {faq.a}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
