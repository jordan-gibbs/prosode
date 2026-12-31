/**
 * Lightweight First-Touch UTM & Referer Attribution for Prosode.
 *
 * - Captures `utm_source`, `utm_medium`, `utm_campaign`, `utm_content`, `utm_term`,
 *   ad click IDs (`rdt_cid`, `twclid`, `gclid`), and external `Referer` on first page landing.
 * - Stores a compact base64url JSON cookie (`prosode_attr`, 30-day TTL, SameSite=Lax, Path=/).
 * - Strictly first-touch: NEVER overwrites an existing valid `prosode_attr` cookie.
 * - Persists onto D1 `users` on both Clerk web signup (`/app`) and Browser OAuth 2.1 MCP signup.
 */

export const ATTR_COOKIE_NAME = "prosode_attr";
export const ATTR_COOKIE_MAX_AGE_SEC = 60 * 60 * 24 * 30; // 30 days

const STATIC_EXT_RE =
  /\.(?:js|mjs|css|png|jpe?g|gif|webp|avif|svg|ico|woff2?|ttf|eot|map|xml|txt|json|pdf|zip|mp4|webm)$/i;

const INTERNAL_REFERER_HOSTS = new Set([
  "prosode.dev",
  "www.prosode.dev",
  "localhost",
  "127.0.0.1",
  // OAuth / SSO identity providers that redirect back into Clerk or /oauth/authorize
  "accounts.google.com",
  "accounts.youtube.com",
  "appleid.apple.com",
  "id.apple.com",
  "github.com",
  "login.microsoftonline.com",
  "login.live.com",
  "auth0.com",
]);

const LOCALE_PATH_RE = /^\/(fr|de|ja|es)(?:\/|$)/i;

function extractLandingLocale(pathname) {
  const m = LOCALE_PATH_RE.exec(String(pathname || ""));
  return m ? m[1].toLowerCase() : null;
}

function extractPrimaryAcceptLanguage(request) {
  const raw = request?.headers?.get?.("Accept-Language") || request?.headers?.get?.("accept-language") || "";
  if (!raw) return null;
  const first = raw.split(",")[0]?.split(";")[0]?.trim() || "";
  return cleanField(first, 32);
}

function cleanField(val, maxLen = 128) {
  if (val == null) return null;
  const s = String(val).trim();
  if (!s) return null;
  return s.slice(0, maxLen);
}

function isInternalHost(hostname) {
  const h = String(hostname || "").toLowerCase();
  if (!h) return true;
  if (INTERNAL_REFERER_HOSTS.has(h)) return true;
  if (h.endsWith(".prosode.dev") || h.startsWith("prosode-staging.")) return true;
  if (h.endsWith(".clerk.accounts.dev") || h.endsWith(".clerk.com") || h.startsWith("clerk.")) {
    return true;
  }
  return false;
}

function sanitizeExternalReferer(rawReferer, currentOriginHost = "") {
  const s = cleanField(rawReferer, 512);
  if (!s) return null;
  try {
    const parsed = new URL(s);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    const host = parsed.hostname.toLowerCase();
    if (isInternalHost(host) || (currentOriginHost && host === currentOriginHost.toLowerCase())) {
      return null;
    }
    // Strip query string/hash from referer to keep it clean and avoid leaking third-party tokens
    const cleanPath = parsed.pathname && parsed.pathname !== "/" ? parsed.pathname.slice(0, 160) : "";
    return `${parsed.origin}${cleanPath}`.slice(0, 512);
  } catch {
    return null;
  }
}

function toBase64Url(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 1) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function fromBase64Url(b64url) {
  const padded = String(b64url || "")
    .replace(/-/g, "+")
    .replace(/_/g, "/")
    .padEnd(Math.ceil(String(b64url || "").length / 4) * 4, "=");
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new TextDecoder().decode(bytes);
}

function hasCampaignSignal(attr) {
  if (!attr || typeof attr !== "object") return false;
  return Boolean(
    attr.utm_source ||
      attr.utm_medium ||
      attr.utm_campaign ||
      attr.utm_content ||
      attr.utm_term ||
      attr.rdt_cid ||
      attr.twclid ||
      attr.gclid
  );
}

function normalizeAttributionObj(raw) {
  if (!raw || typeof raw !== "object") return null;
  const rawRef = cleanField(raw.first_referer, 512);
  const cleanRef = rawRef ? sanitizeExternalReferer(rawRef, "") : null;
  const landingPath = cleanField(raw.landing_path, 256);
  const landingLocale = cleanField(raw.landing_locale, 8) || extractLandingLocale(landingPath);
  const out = {
    utm_source: cleanField(raw.utm_source, 128),
    utm_medium: cleanField(raw.utm_medium, 128),
    utm_campaign: cleanField(raw.utm_campaign, 128),
    utm_content: cleanField(raw.utm_content, 128),
    utm_term: cleanField(raw.utm_term, 128),
    first_referer: cleanRef,
    rdt_cid: cleanField(raw.rdt_cid, 128),
    twclid: cleanField(raw.twclid, 128),
    gclid: cleanField(raw.gclid, 128),
    landing_path: landingPath,
    landing_locale: landingLocale,
    accept_lang: cleanField(raw.accept_lang, 32),
    landed_at: cleanField(raw.landed_at, 40),
  };
  const hasSignal = Boolean(hasCampaignSignal(out) || out.first_referer || out.landing_locale);
  return hasSignal ? out : null;
}

export function getCookieValue(request, name) {
  const cookieHeader = request?.headers?.get?.("Cookie") || request?.headers?.get?.("cookie") || "";
  if (!cookieHeader) return null;
  const parts = cookieHeader.split(";");
  for (const part of parts) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const k = part.slice(0, eq).trim();
    if (k === name) {
      return part.slice(eq + 1).trim();
    }
  }
  return null;
}

export function parseAttributionCookie(request) {
  const rawVal = getCookieValue(request, ATTR_COOKIE_NAME);
  if (!rawVal || rawVal.length > 2400) return null;
  try {
    const jsonStr = fromBase64Url(rawVal);
    return normalizeAttributionObj(JSON.parse(jsonStr));
  } catch {
    return null;
  }
}

export function parseAttributionHeader(request) {
  const rawVal =
    request?.headers?.get?.("X-Prosode-Attr") || request?.headers?.get?.("x-prosode-attr") || "";
  if (!rawVal || rawVal.length > 2400) return null;
  try {
    const jsonStr = fromBase64Url(rawVal.trim());
    return normalizeAttributionObj(JSON.parse(jsonStr));
  } catch {
    return null;
  }
}

export function extractIncomingAttribution(request) {
  if (!request?.url) return null;
  let url;
  try {
    url = new URL(request.url);
  } catch {
    return null;
  }
  const sp = url.searchParams;
  const referer = sanitizeExternalReferer(request.headers?.get?.("Referer"), url.hostname);
  const pathname = url.pathname || "/";
  const isOAuthHop = pathname.startsWith("/oauth/");
  const raw = {
    utm_source: sp.get("utm_source"),
    utm_medium: sp.get("utm_medium"),
    utm_campaign: sp.get("utm_campaign"),
    utm_content: sp.get("utm_content"),
    utm_term: sp.get("utm_term"),
    first_referer: isOAuthHop ? null : referer,
    rdt_cid: sp.get("rdt_cid"),
    twclid: sp.get("twclid"),
    gclid: sp.get("gclid"),
    landing_path: isOAuthHop ? null : pathname,
    landing_locale: extractLandingLocale(pathname),
    accept_lang: extractPrimaryAcceptLanguage(request),
    landed_at: new Date().toISOString(),
  };
  return normalizeAttributionObj(raw);
}

export function resolveRequestAttribution(request) {
  const fromCookie = parseAttributionCookie(request);
  const fromHeader = parseAttributionHeader(request);
  const fromIncoming = extractIncomingAttribution(request);

  // Prefer the strongest real marketing signal (cookie > client localStorage header > incoming URL/referer)
  const candidates = [fromCookie, fromHeader, fromIncoming].filter(Boolean);
  let chosen = candidates.find((c) => hasCampaignSignal(c)) || candidates[0] || null;
  const acceptLang = extractPrimaryAcceptLanguage(request);

  if (chosen) {
    // Enrich missing locale/referer from secondary fallback sources without overwriting first-touch campaign
    const merged = { ...chosen };
    for (const alt of candidates) {
      if (!merged.landing_locale && alt.landing_locale) merged.landing_locale = alt.landing_locale;
      if (!merged.landing_path && alt.landing_path) merged.landing_path = alt.landing_path;
      if (!merged.first_referer && alt.first_referer) merged.first_referer = alt.first_referer;
    }
    if (!merged.accept_lang && acceptLang) merged.accept_lang = acceptLang;
    return merged;
  }

  // Diagnostic fallback for cross-device OAuth signups (e.g. mobile ad -> desktop agent):
  // never fakes utm_source/first_referer, just records browser Accept-Language in attribution_json.
  if (acceptLang) {
    return {
      utm_source: null,
      utm_medium: null,
      utm_campaign: null,
      utm_content: null,
      utm_term: null,
      first_referer: null,
      rdt_cid: null,
      twclid: null,
      gclid: null,
      landing_path: null,
      landing_locale: null,
      accept_lang: acceptLang,
      landed_at: null,
    };
  }
  return null;
}

export function buildAttributionSetCookieHeader(attr, url) {
  const compact = {};
  for (const [k, v] of Object.entries(attr || {})) {
    if (v != null && v !== "") compact[k] = v;
  }
  const encoded = toBase64Url(JSON.stringify(compact));
  const secure = url && url.protocol === "https:" ? "; Secure" : "";
  const host = String(url?.hostname || "").toLowerCase();
  const domainAttr =
    host === "prosode.dev" || host.endsWith(".prosode.dev") ? "; Domain=.prosode.dev" : "";
  return `${ATTR_COOKIE_NAME}=${encoded}; Path=/${domainAttr}; Max-Age=${ATTR_COOKIE_MAX_AGE_SEC}; SameSite=Lax${secure}`;
}

export function shouldAttachAttributionCookie(request, url) {
  const method = String(request?.method || "GET").toUpperCase();
  if (method !== "GET") return false;
  const p = url?.pathname || "/";
  if (
    p.startsWith("/api/") ||
    p.startsWith("/v1/") ||
    p.startsWith("/webhooks/") ||
    p.startsWith("/.well-known/")
  ) {
    return false;
  }
  if (p.startsWith("/oauth/")) {
    // Only attach on /oauth/* if explicit UTM or ad click-id query parameters are present
    const sp = url?.searchParams;
    const hasExplicitUtm = Boolean(
      sp && (sp.get("utm_source") || sp.get("utm_campaign") || sp.get("rdt_cid") || sp.get("twclid") || sp.get("gclid"))
    );
    if (!hasExplicitUtm) return false;
  }
  if (STATIC_EXT_RE.test(p)) return false;
  return true;
}

export function maybeAttachFirstTouchCookie(request, response) {
  if (!request || !response) return response;
  // Don't attach cookie on cross-host canonical redirects (www.prosode.dev -> prosode.dev preserves query params)
  if (response.status >= 300 && response.status < 400) return response;
  let url;
  try {
    url = new URL(request.url);
  } catch {
    return response;
  }
  if (!shouldAttachAttributionCookie(request, url)) return response;
  const existing = parseAttributionCookie(request);
  const incoming = extractIncomingAttribution(request);
  if (!incoming) return response;

  // Strictly first-touch when a valid campaign or external-referer cookie already exists.
  // Only upgrade a weak cookie (e.g. landing_locale-only without utm_source) if incoming carries real UTMs.
  if (existing) {
    const canUpgradeWeakLocaleCookie =
      !hasCampaignSignal(existing) && !existing.first_referer && hasCampaignSignal(incoming);
    if (!canUpgradeWeakLocaleCookie) return response;
  }

  const headers = new Headers(response.headers);
  headers.append("Set-Cookie", buildAttributionSetCookieHeader(incoming, url));
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export function serializeAttributionJson(attr) {
  if (!attr) return null;
  const compact = {};
  for (const [k, v] of Object.entries(attr)) {
    if (v != null && v !== "") compact[k] = v;
  }
  const str = JSON.stringify(compact);
  return str.length <= 2048 ? str : str.slice(0, 2048);
}
