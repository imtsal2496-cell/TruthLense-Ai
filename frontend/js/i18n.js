/**
 * TruthLens Internationalization Manager (EN, UR, HI, AR) with automatic RTL switching.
 */
const RTL_CODES = new Set(["ur", "ar", "fa", "he"]);
let currentLang = localStorage.getItem("truthlens_lang") || "en";
let dict = {};

export function getCurrentLanguage() {
  return currentLang;
}

export function t(key, fallback = "") {
  return dict[key] || fallback || key;
}

export async function loadLanguage(langCode) {
  const code = ["en", "ur", "hi", "ar"].includes(langCode) ? langCode : "en";
  currentLang = code;
  localStorage.setItem("truthlens_lang", code);

  try {
    const res = await fetch(`./i18n/${code}.json`);
    if (res.ok) {
      dict = await res.json();
    }
  } catch {
    /* keep existing dictionary if offline */
  }

  const isRtl = RTL_CODES.has(code);
  document.documentElement.lang = code;
  document.documentElement.dir = isRtl ? "rtl" : "ltr";

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) {
      el.textContent = dict[key];
    }
  });

  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    if (dict[key]) {
      el.setAttribute("placeholder", dict[key]);
    }
  });

  return { code, isRtl };
}
