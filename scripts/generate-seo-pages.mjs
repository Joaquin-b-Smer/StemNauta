import fs from 'node:fs';
import path from 'node:path';

const distDir = path.resolve('dist');
const configPath = path.resolve('src/data/seo-routes.json');
const templatePath = path.join(distDir, 'index.html');

if (!fs.existsSync(templatePath)) {
  console.error('dist/index.html not found. Run vite build first.');
  process.exit(1);
}

const { siteUrl, routes } = JSON.parse(fs.readFileSync(configPath, 'utf-8'));
const baseHtml = fs.readFileSync(templatePath, 'utf-8');
const today = new Date().toISOString().slice(0, 10);

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fullUrl(routePath) {
  return routePath === '/' ? siteUrl : `${siteUrl}${routePath}`;
}

function buildHeadTags(route, lang) {
  const copy = route[lang];
  const canonicalUrl = fullUrl(lang === 'en' ? route.enPath : route.esPath);
  const esUrl = fullUrl(route.esPath);
  const enUrl = fullUrl(route.enPath);
  const ogImage = `${siteUrl}/og-cover.png`;

  const jsonLd = [
    {
      '@context': 'https://schema.org',
      '@type': 'WebApplication',
      name: 'StemNauta by JoApps',
      url: canonicalUrl,
      description: copy.description,
      applicationCategory: 'MultimediaApplication',
      operatingSystem: 'Any (Web Browser)',
      inLanguage: lang,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
      publisher: { '@type': 'Organization', name: 'JoApps', url: 'https://joapps.com.ar' },
    },
    ...(copy.faqs && copy.faqs.length > 0
      ? [
          {
            '@context': 'https://schema.org',
            '@type': 'FAQPage',
            mainEntity: copy.faqs.map((faq) => ({
              '@type': 'Question',
              name: faq.q,
              acceptedAnswer: { '@type': 'Answer', text: faq.a },
            })),
          },
        ]
      : []),
  ];

  return [
    `<title>${escapeHtml(copy.title)}</title>`,
    `<meta name="description" content="${escapeHtml(copy.description)}" />`,
    `<meta name="theme-color" content="#0A0A0A" />`,
    `<meta name="robots" content="index, follow" />`,
    `<link rel="canonical" href="${escapeHtml(canonicalUrl)}" />`,
    `<link rel="alternate" hreflang="es" href="${escapeHtml(esUrl)}" />`,
    `<link rel="alternate" hreflang="en" href="${escapeHtml(enUrl)}" />`,
    `<link rel="alternate" hreflang="x-default" href="${escapeHtml(esUrl)}" />`,
    `<meta property="og:type" content="website" />`,
    `<meta property="og:site_name" content="StemNauta by JoApps" />`,
    `<meta property="og:title" content="${escapeHtml(copy.title)}" />`,
    `<meta property="og:description" content="${escapeHtml(copy.description)}" />`,
    `<meta property="og:url" content="${escapeHtml(canonicalUrl)}" />`,
    `<meta property="og:image" content="${escapeHtml(ogImage)}" />`,
    `<meta property="og:locale" content="${lang === 'es' ? 'es_AR' : 'en_US'}" />`,
    `<meta name="twitter:card" content="summary_large_image" />`,
    `<meta name="twitter:title" content="${escapeHtml(copy.title)}" />`,
    `<meta name="twitter:description" content="${escapeHtml(copy.description)}" />`,
    `<meta name="twitter:image" content="${escapeHtml(ogImage)}" />`,
    `<script id="stemnauta-jsonld" type="application/ld+json">${JSON.stringify(jsonLd)}</script>`,
  ].join('\n    ');
}

function buildNoscriptFallback(route, lang) {
  const copy = route[lang];
  const heading = `${copy.h1Before}${copy.h1Highlight}${copy.h1After}`;
  const faqsHtml = (copy.faqs || [])
    .map((f) => `<h3>${escapeHtml(f.q)}</h3><p>${escapeHtml(f.a)}</p>`)
    .join('');
  const linksHtml = routes
    .filter((r) => r.id !== 'home')
    .map((r) => {
      const href = lang === 'en' ? r.enPath : r.esPath;
      return `<a href="${escapeHtml(href)}">${escapeHtml(r[lang].shortLabel)}</a>`;
    })
    .join(' · ');
  const suffix = lang === 'en' ? '/en' : '';
  const ecosystemLinks = `<p style="margin-top:20px">JoApps Ecosystem: <a href="https://joapps.com.ar${suffix}">JoApps</a> · <a href="https://pdfnauta.joapps.com.ar${suffix}">PDFNauta</a> · <a href="https://convernauta.joapps.com.ar${suffix}">ConverNauta</a> · <a href="https://voznauta.joapps.com.ar${suffix}">VozNauta</a> · <a href="https://modinauta.joapps.com.ar${suffix}">ModiNauta</a> · <a href="https://verinauta.joapps.com.ar/">VeriNauta</a></p>`;

  return `<noscript><main style="max-width:860px;margin:40px auto;padding:20px;font-family:system-ui,sans-serif;color:#fff;background:#0a0a0a;"><h1>${escapeHtml(heading)}</h1><p>${escapeHtml(copy.subtitle)}</p>${faqsHtml}<nav style="margin-top:24px">${linksHtml}</nav>${ecosystemLinks}</main></noscript>`;
}

function renderHtmlForRoute(route, lang) {
  let html = baseHtml.replace(/<html lang="[^"]*"/, `<html lang="${lang}"`);

  html = html.replace(/<title>[\s\S]*?<\/title>\s*/g, '');
  html = html.replace(
    /<meta\s+(?:name|property)="(?:description|theme-color|robots|og:[^"]+|twitter:[^"]+)"[^>]*>\s*/g,
    ''
  );
  html = html.replace(/<link\s+rel="(?:canonical|alternate)"[^>]*>\s*/g, '');
  html = html.replace(/<script id="stemnauta-jsonld"[\s\S]*?<\/script>\s*/g, '');

  const injectedHead = buildHeadTags(route, lang);
  html = html.replace('<link rel="icon"', `${injectedHead}\n    <link rel="icon"`);

  const noscript = buildNoscriptFallback(route, lang);
  html = html.replace('<div id="root"></div>', `<div id="root"></div>\n    ${noscript}`);

  return html;
}

let generatedCount = 0;
const sitemapEntries = [];

for (const route of routes) {
  for (const lang of ['es', 'en']) {
    const routePath = lang === 'en' ? route.enPath : route.esPath;
    const html = renderHtmlForRoute(route, lang);

    const outPath =
      routePath === '/'
        ? path.join(distDir, 'index.html')
        : path.join(distDir, routePath.replace(/^\//, ''), 'index.html');

    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, html, 'utf-8');
    generatedCount += 1;

    const loc = fullUrl(routePath);
    const esUrl = fullUrl(route.esPath);
    const enUrl = fullUrl(route.enPath);
    const priority = route.id === 'home' ? '1.0' : '0.85';

    sitemapEntries.push(
      `  <url>\n` +
        `    <loc>${escapeHtml(loc)}</loc>\n` +
        `    <lastmod>${today}</lastmod>\n` +
        `    <changefreq>weekly</changefreq>\n` +
        `    <priority>${priority}</priority>\n` +
        `    <xhtml:link rel="alternate" hreflang="es" href="${escapeHtml(esUrl)}" />\n` +
        `    <xhtml:link rel="alternate" hreflang="en" href="${escapeHtml(enUrl)}" />\n` +
        `    <xhtml:link rel="alternate" hreflang="x-default" href="${escapeHtml(esUrl)}" />\n` +
        `  </url>`
    );
  }
}

const sitemapXml =
  `<?xml version="1.0" encoding="UTF-8"?>\n` +
  `<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">\n` +
  `${sitemapEntries.join('\n')}\n` +
  `</urlset>\n`;

fs.writeFileSync(path.join(distDir, 'sitemap.xml'), sitemapXml, 'utf-8');

const publicDir = path.resolve('public');
if (fs.existsSync(publicDir)) {
  fs.writeFileSync(path.join(publicDir, 'sitemap.xml'), sitemapXml, 'utf-8');
}

console.log(`Generated ${generatedCount} static SEO pages + sitemap.xml in dist/`);
