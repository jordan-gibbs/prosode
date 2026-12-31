/**
 * Prosode Zero-Dependency Webapp i18n Layer (/app, /{lang}/app, /oauth/authorize).
 *
 * Locale detection priority:
 *   1. URL path prefix: /fr/app, /de/app, /ja/app, /es/app
 *   2. Query parameter: ?lang=fr|de|ja|es|en
 *   3. localStorage.getItem("prosode_lang")
 *   4. Fallback: "en"
 */
(function () {
  "use strict";

  var SUPPORTED = ["en", "fr", "de", "ja", "es"];
  var LABELS = { en: "EN", fr: "FR", de: "DE", ja: "JA", es: "ES" };
  var DICT_URL = "/assets/i18n-dict.json";

  var dictCache = null;
  var listeners = [];
  var activeLang = "en";

  function normalizeLang(raw) {
    if (!raw) return null;
    var code = String(raw).trim().toLowerCase().slice(0, 2);
    return SUPPORTED.indexOf(code) >= 0 ? code : null;
  }

  function detectLocale() {
    var pathMatch = /^\/(fr|de|ja|es)(?:\/|$)/i.exec(window.location.pathname || "");
    if (pathMatch) {
      var fromPath = normalizeLang(pathMatch[1]);
      if (fromPath) {
        try {
          localStorage.setItem("prosode_lang", fromPath);
        } catch (_e) {}
        return fromPath;
      }
    }

    try {
      var params = new URLSearchParams(window.location.search || "");
      var fromQuery = normalizeLang(params.get("lang"));
      if (fromQuery) {
        try {
          localStorage.setItem("prosode_lang", fromQuery);
        } catch (_e) {}
        return fromQuery;
      }
    } catch (_e) {}

    try {
      var fromStorage = normalizeLang(localStorage.getItem("prosode_lang"));
      if (fromStorage) return fromStorage;
    } catch (_e) {}

    return "en";
  }

  function ensureJapaneseFonts() {
    if (!document.getElementById("prosodeNotoJpFont")) {
      var link = document.createElement("link");
      link.id = "prosodeNotoJpFont";
      link.rel = "stylesheet";
      link.href =
        "https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;600&display=swap";
      document.head.appendChild(link);
    }
    if (!document.getElementById("prosodeJaTypography")) {
      var style = document.createElement("style");
      style.id = "prosodeJaTypography";
      style.textContent =
        'html[lang="ja"] {' +
        "  --font-display: 'Instrument Sans', 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif;" +
        "  --font-sans: 'IBM Plex Sans', 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif;" +
        "  --t1-lh: 1.24; --t1-ls: -0.015em; --t4-lh: 1.72;" +
        "}";
      document.head.appendChild(style);
    }
  }

  function ensureSwitcherStyles() {
    if (document.getElementById("prosodeI18nSwitcherCss")) return;
    var style = document.createElement("style");
    style.id = "prosodeI18nSwitcherCss";
    style.textContent =
      ".prosode-lang-bar {" +
      "  display: inline-flex; align-items: center; gap: 2px; flex-wrap: wrap;" +
      "  font-family: var(--t5-font, 'IBM Plex Mono', monospace);" +
      "  font-size: 12px; line-height: 1.4; color: var(--ink-muted, #575A54);" +
      "}" +
      ".prosode-lang-btn {" +
      "  border: none; background: transparent; padding: 2px 5px; border-radius: 4px;" +
      "  font-family: inherit; font-size: 12px; font-weight: 400; line-height: 1.4;" +
      "  color: var(--ink-muted, #575A54); cursor: pointer;" +
      "}" +
      ".prosode-lang-btn:hover { color: var(--ink, #111210); background: var(--surface-subtle, #F1F1EE); }" +
      ".prosode-lang-btn[aria-pressed='true'] {" +
      "  color: var(--accent, #0E6245); background: var(--accent-soft, #E7F3EE);" +
      "}" +
      ".prosode-lang-sep { color: var(--border-strong, #C9C5BB); user-select: none; }";
    document.head.appendChild(style);
  }

  function t(key, fallback, vars) {
    var table = (dictCache && dictCache[activeLang]) || null;
    var enTable = (dictCache && dictCache.en) || null;
    var val =
      (table && Object.prototype.hasOwnProperty.call(table, key) ? table[key] : null) ||
      (enTable && Object.prototype.hasOwnProperty.call(enTable, key) ? enTable[key] : null) ||
      (fallback != null ? fallback : key);
    if (vars && typeof vars === "object") {
      Object.keys(vars).forEach(function (k) {
        val = val.split("{" + k + "}").join(String(vars[k]));
      });
    }
    return val;
  }

  function getHomePath(lang) {
    var code = normalizeLang(lang || activeLang) || "en";
    return code === "en" ? "/" : "/" + code;
  }

  function getAppPath(lang) {
    var code = normalizeLang(lang || activeLang) || "en";
    return code === "en" ? "/app" : "/" + code + "/app";
  }

  function applyTemplateElement(el) {
    var tplKey = el.getAttribute("data-i18n-tpl");
    var slotId = el.getAttribute("data-i18n-slot-id");
    var token = el.getAttribute("data-i18n-slot-token") || "{client}";
    if (!tplKey || !slotId) return;
    var slotEl = document.getElementById(slotId);
    if (!slotEl) return;
    var tpl = t(tplKey, "");
    if (!tpl) return;
    var idx = tpl.indexOf(token);
    if (idx < 0) return;
    var before = tpl.slice(0, idx);
    var after = tpl.slice(idx + token.length);
    el.textContent = "";
    if (before) el.appendChild(document.createTextNode(before));
    el.appendChild(slotEl);
    if (after) el.appendChild(document.createTextNode(after));
  }

  function apply(root) {
    var scope = root || document;
    document.documentElement.lang = activeLang;
    if (activeLang === "ja") {
      ensureJapaneseFonts();
    }

    var pageTitleKey = document.body && document.body.getAttribute("data-i18n-title");
    if (pageTitleKey) {
      var nextTitle = t(pageTitleKey, document.title);
      if (nextTitle) document.title = nextTitle;
    }

    scope.querySelectorAll("[data-i18n]").forEach(function (el) {
      var key = el.getAttribute("data-i18n");
      if (!key) return;
      var translated = t(key, el.textContent);
      if (translated) el.textContent = translated;
    });

    scope.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
      var key = el.getAttribute("data-i18n-placeholder");
      if (!key) return;
      var translated = t(key, el.getAttribute("placeholder") || "");
      if (translated) el.setAttribute("placeholder", translated);
    });

    scope.querySelectorAll("[data-i18n-aria]").forEach(function (el) {
      var key = el.getAttribute("data-i18n-aria");
      if (!key) return;
      var translated = t(key, el.getAttribute("aria-label") || "");
      if (translated) el.setAttribute("aria-label", translated);
    });

    scope.querySelectorAll("[data-i18n-tpl]").forEach(function (el) {
      applyTemplateElement(el);
    });

    scope.querySelectorAll("[data-i18n-href-home]").forEach(function (el) {
      el.setAttribute("href", getHomePath(activeLang));
    });

    scope.querySelectorAll("[data-i18n-href-app]").forEach(function (el) {
      el.setAttribute("href", getAppPath(activeLang));
    });

    updateSwitchers();
  }

  function updateSwitchers() {
    document.querySelectorAll(".prosode-lang-btn[data-lang-code]").forEach(function (btn) {
      var isCur = btn.getAttribute("data-lang-code") === activeLang;
      btn.setAttribute("aria-pressed", isCur ? "true" : "false");
    });
  }

  function mountSwitchers() {
    ensureSwitcherStyles();
    document.querySelectorAll("[data-i18n-switcher]").forEach(function (host) {
      if (host.getAttribute("data-switcher-mounted") === "1") return;
      host.setAttribute("data-switcher-mounted", "1");
      var nav = document.createElement("div");
      nav.className = "prosode-lang-bar";
      nav.setAttribute("role", "group");
      nav.setAttribute("aria-label", "Language");

      SUPPORTED.forEach(function (code, idx) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "prosode-lang-btn";
        btn.setAttribute("data-lang-code", code);
        btn.setAttribute("aria-pressed", code === activeLang ? "true" : "false");
        btn.textContent = LABELS[code];
        btn.addEventListener("click", function () {
          setLocale(code);
        });
        nav.appendChild(btn);
        if (idx < SUPPORTED.length - 1) {
          var sep = document.createElement("span");
          sep.className = "prosode-lang-sep";
          sep.setAttribute("aria-hidden", "true");
          sep.textContent = "/";
          nav.appendChild(sep);
        }
      });

      host.appendChild(nav);
    });
  }

  function setLocale(nextRaw) {
    var next = normalizeLang(nextRaw);
    if (!next) return;
    try {
      localStorage.setItem("prosode_lang", next);
    } catch (_e) {}

    var path = window.location.pathname || "/";
    var isWorkspaceApp = /^\/(?:(?:fr|de|ja|es)\/)?app\/?$/i.test(path);
    if (isWorkspaceApp) {
      var targetPath = getAppPath(next);
      var url = new URL(window.location.href);
      url.pathname = targetPath;
      url.searchParams.delete("lang");
      if (url.pathname !== path || window.location.search.indexOf("lang=") >= 0) {
        window.location.href = url.toString();
        return;
      }
    }

    activeLang = next;
    apply(document);
    listeners.forEach(function (fn) {
      try {
        fn(activeLang);
      } catch (_e) {}
    });
  }

  function onChange(fn) {
    if (typeof fn === "function") {
      listeners.push(fn);
      if (dictCache) {
        try {
          fn(activeLang);
        } catch (_e) {}
      }
    }
  }

  activeLang = detectLocale();
  document.documentElement.lang = activeLang;
  if (activeLang === "ja") {
    ensureJapaneseFonts();
  }

  var readyPromise = fetch(DICT_URL)
    .then(function (r) {
      return r.ok ? r.json() : {};
    })
    .catch(function () {
      return {};
    })
    .then(function (data) {
      dictCache = data || {};
      var runInit = function () {
        mountSwitchers();
        apply(document);
        listeners.forEach(function (fn) {
          try {
            fn(activeLang);
          } catch (_e) {}
        });
      };
      if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", runInit, { once: true });
      } else {
        runInit();
      }
      return activeLang;
    });

  function readCookie(name) {
    try {
      var parts = (document.cookie || "").split(";");
      for (var i = 0; i < parts.length; i += 1) {
        var eq = parts[i].indexOf("=");
        if (eq > 0 && parts[i].slice(0, eq).trim() === name) {
          return parts[i].slice(eq + 1).trim();
        }
      }
    } catch (_e) {}
    return "";
  }

  function syncFirstTouchAttribution() {
    var existing = "";
    try {
      existing = localStorage.getItem("prosode_attr") || "";
    } catch (_e) {}
    var fromCookie = readCookie("prosode_attr");
    if (fromCookie) {
      try {
        if (!existing) localStorage.setItem("prosode_attr", fromCookie);
      } catch (_e) {}
      return fromCookie;
    }
    if (existing) return existing;
    var savedLang = activeLang;
    if (savedLang && savedLang !== "en") {
      try {
        var payload = JSON.stringify({ landing_locale: savedLang, landing_path: "/" + savedLang });
        return btoa(payload).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      } catch (_e) {}
    }
    return "";
  }

  syncFirstTouchAttribution();

  window.ProsodeI18n = {
    get lang() {
      return activeLang;
    },
    supported: SUPPORTED.slice(),
    ready: readyPromise,
    t: t,
    apply: apply,
    setLocale: setLocale,
    getHomePath: getHomePath,
    getAppPath: getAppPath,
    onChange: onChange,
    getAttributionHeader: syncFirstTouchAttribution,
  };
})();
