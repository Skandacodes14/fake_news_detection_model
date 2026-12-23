// ============================================================================
// app.js — VeriFact Frontend Controller
// Handles:
//   - Boot sequence (Intro -> Entry Screen or restored session)
//   - Full-page Login / Create Account (#entry-screen) AND Guest Modal (#auth-dialog)
//   - Local browser accounts & per-user verification history (localStorage)
//   - Dark/Light theme toggle synced across all screens via CSS tokens
//   - Mobile navigation drawer, Privacy/Contact/Account dialogs
//   - FastAPI backend integration (GET /health and POST /verify)
//   - Evidence report rendering with safe DOM APIs (no innerHTML injection)
// ============================================================================

// Update this URL if your FastAPI backend runs on a different host or port.
const API_BASE = "http://127.0.0.1:8000";
const DEFAULT_MAX_SOURCES = 10; // Backend VerifyRequest accepts 1..20

// Supabase Auth configuration (Project URL without /rest/v1/ + public anon key)
const SUPABASE_URL = "https://qbrecvpomzmdknkkrnuq.supabase.co";
const SUPABASE_ANON_KEY =
  "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InFicmVjdnBvbXptZGtua2tybnVxIiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTc4MTg4MjYsImV4cCI6MjExMzM5NDgyNn0.MG4JGUMV7HU6dOkgrid9KP6huh4ppZIJGqYNs2jdGgg";
const supabaseClient =
  window.supabase && typeof window.supabase.createClient === "function"
    ? window.supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY)
    : null;

function mapSupabaseUser(sbUser) {
  if (!sbUser) return null;
  const meta = sbUser.user_metadata || {};
  const email = sbUser.email || "";
  const rawName =
    meta.username ||
    meta.full_name ||
    meta.name ||
    (email ? email.split("@")[0] : "member");
  const safeUsername =
    String(rawName)
      .trim()
      .replace(/\s+/g, "_")
      .replace(/[^a-zA-Z0-9_.-]/g, "")
      .slice(0, 24) || "member";
  return {
    username: safeUsername,
    displayName: meta.full_name || meta.name || safeUsername,
    email,
    createdAt: sbUser.created_at || new Date().toISOString(),
    provider: (sbUser.app_metadata && sbUser.app_metadata.provider) || "supabase",
  };
}

const STORAGE_KEYS = {
  theme: "verifact-theme",
  users: "verifact-users",
  historyPrefix: "verifact-history:",
  sessionMode: "verifact-session-mode",
  sessionUser: "verifact-session-user",
};

// Shorthand helper for document.getElementById
const $ = (id) => document.getElementById(id);

// Helper to create DOM elements safely using textContent (prevents XSS)
function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

// Re-triggers the subtle fade/lift entrance animation on view switches
function triggerViewReveal(el) {
  if (!el) return;
  el.classList.remove("view-reveal");
  void el.offsetWidth;
  el.classList.add("view-reveal");
}

// Format a 0..1 float score as a percentage string (e.g., 0.87 -> "87%")
function formatPct(value) {
  if (value === null || value === undefined || value === "" || typeof value === "boolean") {
    return "N/A";
  }
  const num = Number(value);
  if (!Number.isFinite(num)) return "N/A";
  const clamped = Math.max(0, Math.min(1, num));
  return Math.round(clamped * 100) + "%";
}

// Format ISO timestamp for verification history cards
function formatDateTime(isoString) {
  try {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Unknown date";
    return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  } catch (e) {
    return "Unknown date";
  }
}

// Format article publication date while avoiding UTC off-by-one shifts on YYYY-MM-DD
function formatArticleDate(rawDate) {
  if (!rawDate) return "";
  const str = String(rawDate).trim();
  if (!str) return "";
  const bareMatch = /^(\d{4})-(\d{2})-(\d{2})$/.exec(str);
  try {
    const date = bareMatch
      ? new Date(Number(bareMatch[1]), Number(bareMatch[2]) - 1, Number(bareMatch[3]))
      : new Date(str);
    if (Number.isNaN(date.getTime())) return str;
    return date.toLocaleDateString(undefined, { dateStyle: "medium" });
  } catch (e) {
    return str;
  }
}

function formatMemberDate(isoString) {
  try {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Today";
    return date.toLocaleDateString(undefined, { dateStyle: "medium" });
  } catch (e) {
    return "Today";
  }
}

// Map backend verdict strings to [display label, CSS tone class]
const VERDICT_MAP = {
  "supported": ["Supported", "ok"],
  "supported by available evidence": ["Supported", "ok"],
  "contradicted": ["Contradicted", "bad"],
  "contradicted by available evidence": ["Contradicted", "bad"],
  "conflicting evidence": ["Conflicting Evidence", "mix"],
  "mixed evidence": ["Conflicting Evidence", "mix"],
  "insufficient evidence": ["Insufficient Evidence", "low"],
};

const STANCE_LABELS = {
  entailment: "Supports claim",
  contradiction: "Contradicts claim",
  neutral: "Neutral context",
};

function resolveAssessment(verdict) {
  const key = String(verdict || "").trim().toLowerCase();
  return VERDICT_MAP[key] || ["Insufficient Evidence", "low"];
}

function normalizeStance(rawStance) {
  const key = String(rawStance || "neutral").trim().toLowerCase();
  if (key === "entailment" || key === "contradiction") return key;
  return "neutral";
}

// ----------------------------------------------------------------------------
// Storage Helpers (wrapped in try/catch so file:/// or strict privacy still works)
// ----------------------------------------------------------------------------
function readJsonStorage(storage, key, fallback) {
  try {
    const raw = storage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (e) {
    return fallback;
  }
}

function writeJsonStorage(storage, key, value) {
  try {
    storage.setItem(key, JSON.stringify(value));
    return true;
  } catch (e) {
    return false;
  }
}

function safeSetSession(key, value) {
  try {
    if (value === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, value);
  } catch (e) {
    /* sessionStorage unavailable */
  }
}

function safeGetSession(key) {
  try {
    return sessionStorage.getItem(key);
  } catch (e) {
    return null;
  }
}

// Hashes passwords with Web Crypto SHA-256 when available (http://localhost / https://)
// and falls back to a deterministic JS hash when opened via file://.
async function hashPassword(password, salt) {
  const input = salt + "::" + password;
  if (window.crypto && window.crypto.subtle && typeof TextEncoder !== "undefined") {
    try {
      const bytes = new TextEncoder().encode(input);
      const digest = await window.crypto.subtle.digest("SHA-256", bytes);
      const hex = Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
      return "sha256:" + hex;
    } catch (e) {
      /* fall through to deterministic fallback */
    }
  }
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b);
  }
  return "fb:" + (h1 >>> 0).toString(16) + "-" + (h2 >>> 0).toString(16);
}

// ----------------------------------------------------------------------------
// Runtime State
// ----------------------------------------------------------------------------
let currentUser = null;          // null = Guest, object = signed-in user
let activeAppView = "verifier";  // "verifier" | "history"
let activeHistoryFilter = "all"; // "all" | "ok" | "bad" | "mix" | "low"
let backendReady = false;
let backendCheckedOnce = false;
let backendReason = "Start the FastAPI backend to verify news URLs and claims.";
let clearConfirmTimer = null;

// ----------------------------------------------------------------------------
// Theme Toggle (controls data-theme="light" | "dark" on <html>)
// ----------------------------------------------------------------------------
const themeButtons = document.querySelectorAll("[data-theme-toggle]");

function syncThemeButtons() {
  const isDark = document.documentElement.dataset.theme === "dark";
  themeButtons.forEach((btn) => {
    btn.setAttribute("aria-pressed", String(isDark));
    btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
  });
}

themeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(STORAGE_KEYS.theme, next);
    } catch (e) {
      /* ignore storage restrictions */
    }
    syncThemeButtons();
  });
});

syncThemeButtons();

// ----------------------------------------------------------------------------
// Modal Dialog Helpers
// ----------------------------------------------------------------------------
function openDialog(dialogId) {
  const dialog = $(dialogId);
  if (!dialog) return;
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
}

function closeDialog(dialog) {
  if (!dialog) return;
  if (typeof dialog.close === "function") {
    if (dialog.open) dialog.close();
  } else {
    dialog.removeAttribute("open");
  }
}

function closeAllDialogs() {
  document.querySelectorAll("dialog.modal").forEach((d) => closeDialog(d));
}

document.querySelectorAll("[data-dialog]").forEach((trigger) => {
  trigger.addEventListener("click", () => openDialog(trigger.getAttribute("data-dialog")));
});

document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
  btn.addEventListener("click", () => closeDialog(btn.closest("dialog")));
});

// Close modal when clicking the dim backdrop outside .modal-card
document.querySelectorAll("dialog.modal").forEach((dialog) => {
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) closeDialog(dialog);
  });
});

// ----------------------------------------------------------------------------
// Password Show / Hide Buttons
// ----------------------------------------------------------------------------
function resetPasswordToggles(scopeEl) {
  const root = scopeEl || document;
  root.querySelectorAll(".toggle-pw").forEach((btn) => {
    const input = $(btn.getAttribute("data-toggle-pw"));
    if (input) input.type = "password";
    btn.textContent = "Show";
    btn.setAttribute("aria-label", "Show password");
  });
}

document.querySelectorAll(".toggle-pw").forEach((btn) => {
  btn.addEventListener("click", () => {
    const input = $(btn.getAttribute("data-toggle-pw"));
    if (!input) return;
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    btn.textContent = show ? "Hide" : "Show";
    btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
  });
});

// ----------------------------------------------------------------------------
// Local Users & Verification History
// ----------------------------------------------------------------------------
function getUsersMap() {
  return readJsonStorage(localStorage, STORAGE_KEYS.users, {});
}

function saveUsersMap(users) {
  return writeJsonStorage(localStorage, STORAGE_KEYS.users, users);
}

function getUserHistory(username) {
  if (!username) return [];
  return readJsonStorage(localStorage, STORAGE_KEYS.historyPrefix + username.toLowerCase(), []);
}

function saveUserHistory(username, entries) {
  if (!username) return false;
  return writeJsonStorage(localStorage, STORAGE_KEYS.historyPrefix + username.toLowerCase(), entries);
}

function recordVerificationHistory(inputType, submittedInput, result) {
  if (!currentUser) return;
  const entries = getUserHistory(currentUser.username);
  entries.unshift({
    id: Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 7),
    timestamp: new Date().toISOString(),
    inputType,
    submittedInput,
    result,
  });
  if (entries.length > 100) entries.length = 100; // Cap saved list at 100 items
  saveUserHistory(currentUser.username, entries);
  updateAccountChrome();
}

function getInitials(user) {
  const source = (user.displayName || user.username || "VF").trim();
  const parts = source.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return source.slice(0, 2).toUpperCase();
}

// ----------------------------------------------------------------------------
// Reusable Auth Controller (wires BOTH #entry-screen and #auth-dialog)
// ----------------------------------------------------------------------------
function setupAuthController(config) {
  const loginTab = $(config.loginTabId);
  const registerTab = $(config.registerTabId);
  const loginForm = $(config.loginFormId);
  const registerForm = $(config.registerFormId);
  const loginFeedback = $(config.loginFeedbackId);
  const registerFeedback = $(config.registerFeedbackId);
  const loginUsername = $(config.loginUsernameId);
  const loginPassword = $(config.loginPasswordId);
  const regUsername = $(config.regUsernameId);
  const regName = $(config.regNameId);
  const regEmail = $(config.regEmailId);
  const regPassword = $(config.regPasswordId);

  const tabs = [
    { mode: "login", btn: loginTab, form: loginForm, focusEl: loginUsername },
    { mode: "register", btn: registerTab, form: registerForm, focusEl: regUsername },
  ];

  let activeMode = "login";

  function clearFeedback() {
    if (loginFeedback) loginFeedback.textContent = "";
    if (registerFeedback) registerFeedback.textContent = "";
  }

  function selectTab(mode) {
    activeMode = mode === "register" ? "register" : "login";
    tabs.forEach(({ mode: m, btn, form }) => {
      const selected = m === activeMode;
      if (btn) {
        btn.setAttribute("aria-selected", String(selected));
        btn.tabIndex = selected ? 0 : -1;
      }
      if (form) form.hidden = !selected;
    });
    clearFeedback();
    if (loginForm) resetPasswordToggles(loginForm);
    if (registerForm) resetPasswordToggles(registerForm);
  }

  function reset() {
    if (loginForm) loginForm.reset();
    if (registerForm) registerForm.reset();
    clearFeedback();
    if (loginForm) resetPasswordToggles(loginForm);
    if (registerForm) resetPasswordToggles(registerForm);
  }

  function focusActive() {
    const entry = tabs.find((t) => t.mode === activeMode);
    if (entry && entry.focusEl) entry.focusEl.focus();
  }

  // Click and keyboard Left/Right switching between Login / Create Account tabs
  tabs.forEach((tab, idx) => {
    if (!tab.btn) return;
    tab.btn.addEventListener("click", () => selectTab(tab.mode));
    tab.btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const next = tabs[(idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      selectTab(next.mode);
      if (next.btn) next.btn.focus();
    });
  });

  // Handle Login submit
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (loginFeedback) loginFeedback.textContent = "";

      const usernameInput = loginUsername ? loginUsername.value.trim() : "";
      const passwordInput = loginPassword ? loginPassword.value : "";

      if (!usernameInput || !passwordInput) {
        if (loginFeedback) {
          loginFeedback.textContent = "Please enter both your email address and password.";
        }
        return;
      }

      if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(usernameInput)) {
        if (loginFeedback) {
          loginFeedback.textContent = "Please enter a valid email address.";
        }
        if (loginUsername) loginUsername.focus();
        return;
      }

      if (!supabaseClient) {
        if (loginFeedback) {
          loginFeedback.textContent = "Authentication service is unavailable. Please refresh and try again.";
        }
        return;
      }

      const { data, error } = await supabaseClient.auth.signInWithPassword({
        email: usernameInput,
        password: passwordInput,
      });
      if (error) {
        if (loginFeedback) loginFeedback.textContent = error.message;
        return;
      }
      if (data && data.user) {
        reset();
        if (typeof config.onSuccess === "function") {
          config.onSuccess(mapSupabaseUser(data.user));
        }
        return;
      }
    });
  }

  // Handle Registration submit
  if (registerForm) {
    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (registerFeedback) registerFeedback.textContent = "";

      const username = regUsername ? regUsername.value.trim() : "";
      const displayName = regName ? regName.value.trim() : "";
      const email = regEmail ? regEmail.value.trim() : "";
      const password = regPassword ? regPassword.value : "";

      if (!/^[a-zA-Z0-9_.-]{3,24}$/.test(username)) {
        if (registerFeedback) {
          registerFeedback.textContent =
            "Username must be 3–24 characters using letters, numbers, underscores, dots, or hyphens.";
        }
        if (regUsername) regUsername.focus();
        return;
      }

      if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
        if (registerFeedback) {
          registerFeedback.textContent = "Please enter a valid email address.";
        }
        if (regEmail) regEmail.focus();
        return;
      }

      if (password.length < 6) {
        if (registerFeedback) {
          registerFeedback.textContent = "Password must be at least 6 characters long.";
        }
        if (regPassword) regPassword.focus();
        return;
      }

      if (email && supabaseClient) {
        const { data, error } = await supabaseClient.auth.signUp({
          email,
          password,
          options: {
            data: {
              username,
              full_name: displayName || username,
            },
          },
        });
        if (error) {
          if (registerFeedback) registerFeedback.textContent = error.message;
          return;
        }
        if (data && data.user && !data.session) {
          if (registerFeedback) {
            registerFeedback.textContent =
              "Account created! Please check your email to confirm, then log in.";
          }
          return;
        }
        if (data && data.user && data.session) {
          reset();
          if (typeof config.onSuccess === "function") {
            config.onSuccess(mapSupabaseUser(data.user));
          }
          return;
        }
      }

      const key = username.toLowerCase();
      const users = getUsersMap();
      if (users[key]) {
        if (registerFeedback) {
          registerFeedback.textContent =
            "That username already exists. Please sign in or choose a different username.";
        }
        if (regUsername) regUsername.focus();
        return;
      }

      const passwordHash = await hashPassword(password, key);
      const newUser = {
        username,
        displayName: displayName || username,
        email,
        createdAt: new Date().toISOString(),
        passwordHash,
      };

      users[key] = newUser;
      if (!saveUsersMap(users)) {
        if (registerFeedback) {
          registerFeedback.textContent = "Unable to save account in browser storage.";
        }
        return;
      }

      reset();
      if (typeof config.onSuccess === "function") config.onSuccess(newUser);
    });
  }

  return { selectTab, reset, focusActive };
}

// Instance 1: Full-page Login / Create Account screen (#entry-screen)
const entryAuth = setupAuthController({
  loginTabId: "entry-tab-login",
  registerTabId: "entry-tab-register",
  loginFormId: "entry-login-form",
  registerFormId: "entry-register-form",
  loginFeedbackId: "entry-login-feedback",
  registerFeedbackId: "entry-register-feedback",
  loginUsernameId: "entry-login-username",
  loginPasswordId: "entry-login-password",
  regUsernameId: "entry-reg-username",
  regNameId: "entry-reg-name",
  regEmailId: "entry-reg-email",
  regPasswordId: "entry-reg-password",
  onSuccess: (user) => enterWorkspace(user, { preserveView: false }),
});

// Instance 2: Guest popup modal (#auth-dialog) opened from Header while browsing as Guest
const modalAuth = setupAuthController({
  loginTabId: "auth-tab-login",
  registerTabId: "auth-tab-register",
  loginFormId: "auth-login-form",
  registerFormId: "auth-register-form",
  loginFeedbackId: "login-feedback",
  registerFeedbackId: "register-feedback",
  loginUsernameId: "login-username",
  loginPasswordId: "login-password",
  regUsernameId: "reg-username",
  regNameId: "reg-name",
  regEmailId: "reg-email",
  regPasswordId: "reg-password",
  onSuccess: (user) => {
    closeDialog($("auth-dialog"));
    // Keep any currently open report on screen when upgrading from Guest to Member
    enterWorkspace(user, { preserveView: true });
  },
});

if ($("auth-dialog")) {
  $("auth-dialog").addEventListener("close", () => modalAuth.reset());
}

function openAuthModal(defaultTab) {
  modalAuth.selectTab(defaultTab || "login");
  openDialog("auth-dialog");
  modalAuth.focusActive();
}

function openEntryScreen(defaultTab, shouldFocus) {
  closeMobileNav();
  closeAllDialogs();
  entryAuth.selectTab(defaultTab || "login");
  if ($("app-shell")) $("app-shell").hidden = true;
  if ($("entry-screen")) $("entry-screen").hidden = false;
  window.scrollTo({ top: 0, behavior: "auto" });
  if (shouldFocus) entryAuth.focusActive();
}

// ----------------------------------------------------------------------------
// Header Account State & View Routing
// ----------------------------------------------------------------------------
function updateAccountChrome() {
  const navHistoryBtn = $("nav-history-btn");
  const historyBadge = $("history-count-badge");
  const loginBtn = $("login-btn");
  const avatar = $("account-avatar");
  const loginIcon = $("login-icon");
  const loginLabel = $("login-btn-label");

  if (!loginBtn || !avatar || !loginIcon || !loginLabel) return;

  if (currentUser) {
    const count = getUserHistory(currentUser.username).length;
    if (navHistoryBtn) navHistoryBtn.hidden = false;
    if (historyBadge) historyBadge.textContent = String(count);

    avatar.textContent = getInitials(currentUser);
    avatar.hidden = false;
    loginIcon.style.display = "none";
    loginLabel.textContent = currentUser.username;
    loginBtn.setAttribute("aria-label", "Account info for " + currentUser.username);
  } else {
    if (navHistoryBtn) {
      navHistoryBtn.hidden = true;
      navHistoryBtn.classList.remove("is-active");
    }
    avatar.hidden = true;
    loginIcon.style.display = "";
    loginLabel.textContent = "Login";
    loginBtn.setAttribute("aria-label", "Login or create account");
  }
}

function enterWorkspace(userOrNull, options) {
  const preserveView = Boolean(options && options.preserveView);
  const comingFromEntry = $("entry-screen") && !$("entry-screen").hidden;

  currentUser = userOrNull;
  if (userOrNull) {
    safeSetSession(STORAGE_KEYS.sessionMode, "auth");
    safeSetSession(STORAGE_KEYS.sessionUser, userOrNull.username.toLowerCase());
  } else {
    safeSetSession(STORAGE_KEYS.sessionMode, "guest");
    safeSetSession(STORAGE_KEYS.sessionUser, null);
  }

  if ($("entry-screen")) $("entry-screen").hidden = true;
  if ($("app-shell")) $("app-shell").hidden = false;
  updateAccountChrome();

  if (!preserveView) {
    switchAppView("verifier");
    if (comingFromEntry) {
      triggerViewReveal($("verifier-view"));
    }
  }

  if (!backendCheckedOnce || !backendReady) {
    backendCheckedOnce = true;
    checkBackend();
  }
}

function resetHistoryFiltersUI() {
  activeHistoryFilter = "all";
  if ($("history-search")) $("history-search").value = "";
  document.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.classList.toggle("is-active", btn.getAttribute("data-filter") === "all");
  });
}

function returnToEntryScreen() {
  currentUser = null;
  backendCheckedOnce = false;
  safeSetSession(STORAGE_KEYS.sessionMode, null);
  safeSetSession(STORAGE_KEYS.sessionUser, null);

  closeMobileNav();
  closeAllDialogs();
  resetClearButtonState();
  resetHistoryFiltersUI();

  if ($("url-input")) $("url-input").value = "";
  if ($("claim-input")) $("claim-input").value = "";
  updateCharCount();
  selectTab("url");

  if ($("results")) $("results").hidden = true;
  if ($("results-body")) $("results-body").replaceChildren();
  clearMessages();
  entryAuth.reset();
  modalAuth.reset();
  updateAccountChrome();

  openEntryScreen("login", true);
}

function switchAppView(viewName, scrollTarget) {
  if (viewName === "history" && !currentUser) {
    openAuthModal("login");
    return;
  }

  activeAppView = viewName === "history" ? "history" : "verifier";
  const showHistory = activeAppView === "history";

  if ($("verifier-view")) $("verifier-view").hidden = showHistory;
  if ($("history-view")) $("history-view").hidden = !showHistory;
  if ($("nav-history-btn")) $("nav-history-btn").classList.toggle("is-active", showHistory);
  closeMobileNav();

  if (showHistory) {
    renderHistoryPage();
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else if (scrollTarget) {
    const targetEl = document.querySelector(scrollTarget);
    if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

// Guest entry button on #entry-screen
if ($("entry-guest-btn")) {
  $("entry-guest-btn").addEventListener("click", () => {
    enterWorkspace(null, { preserveView: false });
  });
}

// Header Login / Account button
if ($("login-btn")) {
  $("login-btn").addEventListener("click", () => {
    if (currentUser) {
      renderAccountDialog();
      openDialog("account-dialog");
    } else {
      openAuthModal("login");
    }
  });
}

// Replay intro button handler (works from entry screen, header, and footer)
function replayIntroSequence() {
  closeMobileNav();
  closeAllDialogs();
  if (window.VeriFactIntro && typeof window.VeriFactIntro.play === "function") {
    window.VeriFactIntro.play({ onComplete: () => {} });
  }
}

document.querySelectorAll("[data-replay-intro]").forEach((btn) => {
  btn.addEventListener("click", replayIntroSequence);
});

// Keep header, footer, and brand logo links synced with active view
document.querySelectorAll('[data-view="verifier"]').forEach((link) => {
  link.addEventListener("click", (e) => {
    const href = link.getAttribute("href");
    if (activeAppView !== "verifier") {
      e.preventDefault();
      switchAppView("verifier", href);
    } else {
      closeMobileNav();
    }
  });
});

if ($("nav-history-btn")) {
  $("nav-history-btn").addEventListener("click", () => switchAppView("history"));
}
if ($("back-to-verifier-btn")) {
  $("back-to-verifier-btn").addEventListener("click", () => switchAppView("verifier", "#home"));
}
if ($("history-account-btn")) {
  $("history-account-btn").addEventListener("click", () => {
    renderAccountDialog();
    openDialog("account-dialog");
  });
}

// ----------------------------------------------------------------------------
// Account Profile Dialog
// ----------------------------------------------------------------------------
function renderAccountDialog() {
  if (!currentUser) return;
  const box = $("account-profile-box");
  if (!box) return;
  box.replaceChildren();

  const history = getUserHistory(currentUser.username);
  const headerCard = createEl("div", "account-header-card");
  headerCard.append(createEl("div", "account-avatar-lg", getInitials(currentUser)));

  const infoCol = createEl("div");
  infoCol.append(
    createEl("h4", "", currentUser.displayName || currentUser.username),
    createEl("p", "", "@" + currentUser.username)
  );
  headerCard.append(infoCol);

  const list = createEl("dl", "account-details-list");
  const rows = [
    ["Username", "@" + currentUser.username],
    ["Email", currentUser.email || "Not provided"],
    ["Account Type", "Local Researcher Account"],
    ["Member Since", formatMemberDate(currentUser.createdAt)],
    ["Saved Verifications", String(history.length)],
  ];

  rows.forEach(([label, val]) => {
    const row = createEl("div", "account-detail-row");
    row.append(createEl("dt", "", label), createEl("dd", "", val));
    list.append(row);
  });

  box.append(headerCard, list);
}

if ($("account-open-history")) {
  $("account-open-history").addEventListener("click", () => {
    closeDialog($("account-dialog"));
    switchAppView("history");
  });
}

if ($("account-logout-btn")) {
  $("account-logout-btn").addEventListener("click", async () => {
    if (supabaseClient) {
      try {
        await supabaseClient.auth.signOut();
      } catch (err) {
        /* ignore signOut network errors and still return to entry screen */
      }
    }
    closeDialog($("account-dialog"));
    returnToEntryScreen();
  });
}

// ----------------------------------------------------------------------------
// History Page Rendering & Filters
// ----------------------------------------------------------------------------
function resetClearButtonState() {
  const clearBtn = $("clear-history-btn");
  if (!clearBtn) return;
  clearBtn.dataset.armed = "false";
  clearBtn.textContent = "Clear History";
  if (clearConfirmTimer) {
    clearTimeout(clearConfirmTimer);
    clearConfirmTimer = null;
  }
}

function renderHistoryPage() {
  if (!currentUser) return;
  const allEntries = getUserHistory(currentUser.username);
  const summaryBar = $("history-summary-bar");
  const listEl = $("history-list");
  const clearBtn = $("clear-history-btn");
  if (!summaryBar || !listEl || !clearBtn) return;

  clearBtn.hidden = allEntries.length === 0;
  resetClearButtonState();

  const counts = { ok: 0, bad: 0, mix: 0, low: 0 };
  allEntries.forEach((item) => {
    const [, tone] = resolveAssessment(item.result && item.result.verdict);
    if (counts[tone] !== undefined) counts[tone]++;
  });

  summaryBar.replaceChildren();
  [
    ["Signed In As", "@" + currentUser.username],
    ["Total Verified", String(allEntries.length)],
    ["Supported", String(counts.ok)],
    ["Contradicted", String(counts.bad)],
    ["Conflicting / Insufficient", String(counts.mix + counts.low)],
  ].forEach(([label, value]) => {
    const stat = createEl("div", "summary-stat");
    stat.append(createEl("small", "", label), createEl("strong", "", value));
    summaryBar.append(stat);
  });

  const query = ($("history-search") ? $("history-search").value : "").trim().toLowerCase();
  const filtered = allEntries.filter((entry) => {
    const [, tone] = resolveAssessment(entry.result && entry.result.verdict);
    if (activeHistoryFilter !== "all" && tone !== activeHistoryFilter) return false;
    if (!query) return true;
    const haystack = [
      entry.submittedInput,
      entry.result && entry.result.claim,
      entry.result && entry.result.central_claim,
      entry.result && entry.result.summary,
    ]
      .join(" ")
      .toLowerCase();
    return haystack.includes(query);
  });

  listEl.replaceChildren();

  if (!allEntries.length) {
    const empty = createEl("div", "panel history-empty");
    empty.append(
      createEl("h3", "", "No verification history yet"),
      createEl(
        "p",
        "",
        "When you verify a news URL or text claim while signed in and the backend returns an evidence report, it is saved here automatically."
      )
    );
    const goBtn = createEl("button", "btn-verify", "Verify Your First Claim");
    goBtn.type = "button";
    goBtn.addEventListener("click", () => switchAppView("verifier", "#home"));
    empty.append(goBtn);
    listEl.append(empty);
    return;
  }

  if (!filtered.length) {
    const noMatch = createEl("div", "panel history-empty");
    noMatch.append(
      createEl("h3", "", "No matching history entries"),
      createEl("p", "", "Try clearing your search query or switching the verdict filter.")
    );
    listEl.append(noMatch);
    return;
  }

  filtered.forEach((entry) => {
    const res = entry.result || {};
    const [label, tone] = resolveAssessment(res.verdict);
    const sourcesCount = Array.isArray(res.sources) ? res.sources.length : 0;

    const card = createEl("article", "history-card " + tone);
    const head = createEl("div", "history-card-head");
    const badges = createEl("div", "history-badges");
    badges.append(
      createEl("span", "meta-pill", (entry.inputType || "text").toUpperCase()),
      createEl("span", "history-verdict-pill", label),
      createEl("span", "meta-pill", "Confidence " + formatPct(res.confidence)),
      createEl("span", "meta-pill", sourcesCount + " source" + (sourcesCount === 1 ? "" : "s"))
    );
    head.append(badges, createEl("span", "history-date", formatDateTime(entry.timestamp)));

    const submitted = createEl("p", "history-claim", entry.submittedInput);
    const central = createEl(
      "p",
      "history-central",
      "Normalized claim: " + (res.claim || res.central_claim || entry.submittedInput)
    );

    const actions = createEl("div", "history-card-actions");
    const viewBtn = createEl("button", "read-article-btn", "View Full Report");
    viewBtn.type = "button";
    viewBtn.addEventListener("click", () => {
      clearMessages();
      switchAppView("verifier");
      renderResults(res, entry.submittedInput);
    });

    const reverifyBtn = createEl("button", "btn-secondary", "Re-verify");
    reverifyBtn.type = "button";
    reverifyBtn.addEventListener("click", () => {
      switchAppView("verifier", "#home");
      const targetTab = entry.inputType === "url" ? "url" : "text";
      selectTab(targetTab);
      if (targetTab === "url" && urlInput) {
        urlInput.value = entry.submittedInput;
        urlInput.focus();
      } else if (claimInput) {
        claimInput.value = entry.submittedInput;
        updateCharCount();
        claimInput.focus();
      }
    });

    const delBtn = createEl("button", "btn-danger-outline", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => {
      const updated = getUserHistory(currentUser.username).filter((item) => item.id !== entry.id);
      saveUserHistory(currentUser.username, updated);
      updateAccountChrome();
      renderHistoryPage();
    });

    actions.append(viewBtn, reverifyBtn, delBtn);
    card.append(head, submitted, central, actions);
    listEl.append(card);
  });
}

if ($("history-search")) {
  $("history-search").addEventListener("input", () => renderHistoryPage());
}

document.querySelectorAll(".filter-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    activeHistoryFilter = pill.getAttribute("data-filter") || "all";
    document.querySelectorAll(".filter-pill").forEach((btn) => {
      btn.classList.toggle("is-active", btn === pill);
    });
    renderHistoryPage();
  });
});

if ($("clear-history-btn")) {
  $("clear-history-btn").addEventListener("click", () => {
    if (!currentUser) return;
    const clearBtn = $("clear-history-btn");
    if (clearBtn.dataset.armed !== "true") {
      clearBtn.dataset.armed = "true";
      clearBtn.textContent = "Click again to confirm";
      clearConfirmTimer = setTimeout(resetClearButtonState, 4000);
      return;
    }
    saveUserHistory(currentUser.username, []);
    updateAccountChrome();
    renderHistoryPage();
  });
}

// ----------------------------------------------------------------------------
// Mobile Navigation Menu
// ----------------------------------------------------------------------------
const menuToggle = $("menu-toggle");
const primaryNav = $("primary-nav");

function closeMobileNav() {
  if (!primaryNav || !menuToggle) return;
  primaryNav.classList.remove("is-open");
  menuToggle.setAttribute("aria-expanded", "false");
  menuToggle.setAttribute("aria-label", "Open navigation menu");
}

if (menuToggle && primaryNav) {
  menuToggle.addEventListener("click", () => {
    const open = primaryNav.classList.toggle("is-open");
    menuToggle.setAttribute("aria-expanded", String(open));
    menuToggle.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
  });
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && primaryNav && primaryNav.classList.contains("is-open")) {
    closeMobileNav();
    if (menuToggle) menuToggle.focus();
  }
});

// ----------------------------------------------------------------------------
// Verification Input Tabs (URL vs Text)
// ----------------------------------------------------------------------------
const TABS = ["url", "text"];
let activeTab = "url";

function clearMessages() {
  if ($("form-feedback")) $("form-feedback").textContent = "";
  if ($("url-input")) $("url-input").removeAttribute("aria-invalid");
  if ($("claim-input")) $("claim-input").removeAttribute("aria-invalid");
  const errBox = $("verify-error");
  if (errBox) {
    errBox.hidden = true;
    errBox.replaceChildren();
  }
}

function selectTab(name) {
  if (!TABS.includes(name)) return;
  activeTab = name;
  TABS.forEach((tab) => {
    const selected = tab === name;
    const btn = $("tab-" + tab);
    const panel = $("panel-" + tab);
    if (btn) {
      btn.setAttribute("aria-selected", String(selected));
      btn.tabIndex = selected ? 0 : -1;
    }
    if (panel) panel.hidden = !selected;
  });
  clearMessages();
}

TABS.forEach((tab, index) => {
  const btn = $("tab-" + tab);
  if (!btn) return;
  btn.addEventListener("click", () => selectTab(tab));
  btn.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const nextTab = TABS[(index + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
    selectTab(nextTab);
    if ($("tab-" + nextTab)) $("tab-" + nextTab).focus();
  });
});

// ----------------------------------------------------------------------------
// Text Input Counter & Sample Claims
// ----------------------------------------------------------------------------
const claimInput = $("claim-input");
const urlInput = $("url-input");
const charCount = $("char-count");

function updateCharCount() {
  if (!claimInput || !charCount) return;
  const rawLen = claimInput.value.length;
  const trimmedLen = claimInput.value.replace(/\s+/g, " ").trim().length;
  charCount.textContent =
    trimmedLen < 5
      ? rawLen + " / 2000 characters (minimum 5 non-space)"
      : rawLen + " / 2000 characters";
}

if (claimInput) {
  claimInput.addEventListener("input", () => {
    updateCharCount();
    if ($("form-feedback") && $("form-feedback").textContent) clearMessages();
  });
}

if (urlInput) {
  urlInput.addEventListener("input", () => {
    if ($("form-feedback") && $("form-feedback").textContent) clearMessages();
  });
}

document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const sampleText = chip.getAttribute("data-sample") || "";
    selectTab("text");
    if (claimInput) {
      claimInput.value = sampleText;
      updateCharCount();
      clearMessages();
      claimInput.focus();
    }
  });
});

// ----------------------------------------------------------------------------
// FastAPI Backend Health Check (GET /health)
// ----------------------------------------------------------------------------
function setBackendBanner(isOnline, message) {
  backendReady = isOnline;
  backendReason = message || "";
  const banner = $("backend-status");
  const textEl = $("status-text");
  const retryBtn = $("retry-backend");
  if (!banner || !textEl || !retryBtn) return;

  banner.className = "status-banner " + (isOnline ? "is-online" : "is-offline");
  textEl.textContent = isOnline
    ? "Connected to the VeriFact verification backend."
    : "Verification service unavailable: " + backendReason;
  retryBtn.hidden = isOnline;
}

async function checkBackend() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3500);
  try {
    const response = await fetch(API_BASE + "/health", { signal: controller.signal });
    const data = await response.json();
    if (response.ok && data && data.pipeline_ready) {
      setBackendBanner(true, "");
      const banner = $("backend-status");
      if (banner && data.version) {
        banner.title = "API v" + data.version + " · Cache entries: " + (data.cache_size ?? 0);
      }
      return true;
    }
    setBackendBanner(false, "the server responded, but the pipeline is not ready yet.");
    return false;
  } catch (err) {
    setBackendBanner(
      false,
      "unable to reach " + API_BASE + ". Start the FastAPI server to run live checks."
    );
    return false;
  } finally {
    clearTimeout(timer);
  }
}

if ($("retry-backend")) {
  $("retry-backend").addEventListener("click", () => {
    if ($("status-text")) {
      $("status-text").textContent = "Checking connection to the VeriFact backend…";
    }
    checkBackend();
  });
}

// ----------------------------------------------------------------------------
// Backend Verification Request (POST /verify)
// ----------------------------------------------------------------------------
async function requestVerification(payloadText) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(API_BASE + "/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        claim: payloadText,
        max_sources: DEFAULT_MAX_SOURCES,
        use_cache: true,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      let detail = "The server returned HTTP status " + response.status + ".";
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
        else if (Array.isArray(body.detail) && body.detail[0] && body.detail[0].msg) {
          detail = body.detail[0].msg;
        }
      } catch (e) {
        /* keep default error text */
      }
      throw new Error(detail);
    }

    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

// ----------------------------------------------------------------------------
// Results Dashboard Builder
// ----------------------------------------------------------------------------
function buildArticleCard(source) {
  const stance = normalizeStance(source.stance);
  const card = createEl("article", "article-card " + stance);
  card.append(createEl("h4", "", source.title || "Untitled article"));

  const meta = createEl("p", "article-meta");
  const publisherText = source.publisher || "Unknown publisher";
  const formattedDate = formatArticleDate(source.published_at);
  meta.append(createEl("span", "", publisherText + (formattedDate ? " • " + formattedDate : "")));
  meta.append(createEl("span", "article-chip stance-chip", STANCE_LABELS[stance]));

  const relevancePct = formatPct(source.similarity_score);
  if (relevancePct !== "N/A") {
    meta.append(createEl("span", "article-chip", "Relevance " + relevancePct));
  }

  const stanceConfPct = formatPct(source.stance_confidence);
  if (stanceConfPct !== "N/A") {
    meta.append(createEl("span", "article-chip", "Model estimate " + stanceConfPct));
  }

  const reliabilityPct = formatPct(source.reliability);
  if (reliabilityPct !== "N/A") {
    meta.append(createEl("span", "article-chip", "Source reliability " + reliabilityPct));
  }

  card.append(
    meta,
    createEl("p", "article-snippet", source.snippet || "No summary excerpt was returned for this article.")
  );

  // Only allow safe http/https URLs on anchor tags
  if (typeof source.url === "string" && /^https?:\/\//i.test(source.url.trim())) {
    const link = createEl("a", "read-article-btn", "Read Original Article");
    link.href = source.url.trim();
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    card.append(link);
  } else {
    card.append(createEl("span", "read-article-btn is-unavailable", "Original link unavailable"));
  }

  return card;
}

function buildArticleGroup(heading, items, emptyMessage) {
  const wrapper = createEl("div", "article-group");
  wrapper.append(createEl("h3", "article-group-title", heading + " (" + items.length + ")"));
  if (!items.length) {
    wrapper.append(createEl("p", "empty-group", emptyMessage));
  } else {
    items.forEach((item) => wrapper.append(buildArticleCard(item)));
  }
  return wrapper;
}

function setResultsTab(tabName) {
  const evidenceTab = $("tab-evidence-report");
  const geminiTab = $("tab-gemini-result");
  const evidenceBody = $("results-body");
  const geminiBody = $("gemini-results-body");
  if (!evidenceTab || !geminiTab || !evidenceBody || !geminiBody) return;

  const showGemini = tabName === "gemini";
  evidenceTab.classList.toggle("is-active", !showGemini);
  geminiTab.classList.toggle("is-active", showGemini);
  evidenceTab.setAttribute("aria-selected", String(!showGemini));
  geminiTab.setAttribute("aria-selected", String(showGemini));
  evidenceBody.hidden = showGemini;
  geminiBody.hidden = !showGemini;
}

if ($("tab-evidence-report")) {
  $("tab-evidence-report").addEventListener("click", () => setResultsTab("evidence"));
}
if ($("tab-gemini-result")) {
  $("tab-gemini-result").addEventListener("click", () => setResultsTab("gemini"));
}

function renderResults(data, submittedInput, options = {}) {
  const resultsSection = $("results");
  const resultsBody = $("results-body");
  const geminiBody = $("gemini-results-body");
  const liveStatus = $("results-live-status");
  if (!resultsSection || !resultsBody) return;

  resultsBody.replaceChildren();
  if (geminiBody) geminiBody.replaceChildren();
  setResultsTab("evidence");
  const [assessmentLabel, assessmentTone] = resolveAssessment(data.verdict);

  // Submitted vs Normalized claim summary
  const claimsPanel = createEl("div", "panel claims-grid");
  const submittedBlock = createEl("div");
  submittedBlock.append(createEl("p", "claim-label", "Submitted Claim"), createEl("p", "claim-value", submittedInput));
  const centralBlock = createEl("div");
  centralBlock.append(
    createEl("p", "claim-label", "Normalized Claim"),
    createEl("p", "claim-value", data.claim || data.central_claim || submittedInput)
  );
  claimsPanel.append(submittedBlock, centralBlock);

  // Overall assessment banner
  const assessmentPanel = createEl("div", "panel assessment-card " + assessmentTone);
  const scoreBox = createEl("div", "assessment-score");
  scoreBox.append(createEl("strong", "", formatPct(data.confidence)), createEl("small", "", "confidence"));

  const assessmentCopy = createEl("div", "assessment-copy");
  assessmentCopy.append(
    createEl("h3", "", assessmentLabel),
    createEl("p", "", data.summary || "Review the retrieved publisher reports below to assess the claim.")
  );

  const metaRow = createEl("div", "assessment-meta");
  const sources = Array.isArray(data.sources) ? data.sources : [];
  metaRow.append(createEl("span", "meta-pill", sources.length + " retrieved source" + (sources.length === 1 ? "" : "s")));
  if (typeof data.latency_ms === "number" && Number.isFinite(data.latency_ms)) {
    metaRow.append(createEl("span", "meta-pill", (data.latency_ms / 1000).toFixed(2) + "s"));
  }
  if (data.cached) {
    metaRow.append(createEl("span", "meta-pill", "Cached result"));
  }
  assessmentCopy.append(metaRow);
  assessmentPanel.append(scoreBox, assessmentCopy);

  // Optional Gemini LLM summary block
  const llmText = typeof data.llm_analysis === "string" ? data.llm_analysis.trim() : "";
  let llmPanel = null;
  if (llmText) {
    llmPanel = createEl("div", "panel llm-card");
    const llmHeader = createEl("div", "llm-header");
    llmHeader.append(
      createEl("span", "llm-badge", "Gemini AI Summary"),
      createEl("span", "llm-sub", "LLM interpretation of retrieved evidence")
    );
    llmPanel.append(llmHeader, createEl("p", "llm-text", llmText));
  }

  const disclaimer = createEl(
    "p",
    "results-disclaimer",
    "Transparency notice: Support and contradiction labels are Natural Language Inference model estimates, not automated REAL/FAKE rulings. Always inspect the linked original articles directly."
  );

  // Group retrieved articles by stance
  const byStance = (target) => sources.filter((src) => normalizeStance(src.stance) === target);
  const columns = createEl("div", "stance-columns");
  columns.append(
    buildArticleGroup("Supporting Articles", byStance("entailment"), "No supporting articles were identified for this claim."),
    buildArticleGroup("Contradicting Articles", byStance("contradiction"), "No contradicting articles were identified for this claim.")
  );

  const relatedGroup = buildArticleGroup(
    "Related Reporting",
    byStance("neutral"),
    "No additional neutral or contextual reporting was returned."
  );

  if (llmPanel) {
    resultsBody.append(claimsPanel, assessmentPanel, llmPanel, disclaimer, columns, relatedGroup);
  } else {
    resultsBody.append(claimsPanel, assessmentPanel, disclaimer, columns, relatedGroup);
  }

  // Dedicated Gemini Result tab panel
  if (geminiBody) {
    const geminiWindow = createEl("div", "panel gemini-window");
    const winHeader = createEl("div", "llm-header");
    winHeader.append(
      createEl("span", "llm-badge", "Gemini AI Summary"),
      createEl("span", "llm-sub", "Model: gemini-3.5-flash-lite")
    );
    const winClaim = createEl("p", "claim-label", "Analyzed Claim");
    const winClaimVal = createEl("p", "claim-value", data.claim || submittedInput);
    const winBody = createEl(
      "p",
      "llm-text",
      llmText ||
        "No Gemini summary was returned for this request. Make sure GEMINI_API_KEY is set in backend/.env and the backend server was restarted."
    );
    const winMeta = createEl("div", "assessment-meta");
    winMeta.append(
      createEl("span", "meta-pill", "NLI Verdict: " + assessmentLabel),
      createEl("span", "meta-pill", "Confidence: " + formatPct(data.confidence)),
      createEl("span", "meta-pill", sources.length + " source" + (sources.length === 1 ? "" : "s"))
    );
    geminiWindow.append(winHeader, winClaim, winClaimVal, winBody, winMeta);
    geminiBody.append(geminiWindow);
  }

  resultsSection.hidden = false;
  if (liveStatus) {
    liveStatus.textContent =
      "Verification complete. Assessment: " + assessmentLabel + ". Found " + sources.length + " sources.";
  }
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

  if (options.showInsufficientPopup && assessmentTone === "low") {
    const pipelineReasonEl = $("insufficient-pipeline-reason");
    const geminiWrapEl = $("insufficient-gemini-wrap");
    const geminiReasonEl = $("insufficient-gemini-reason");
    if (pipelineReasonEl) {
      pipelineReasonEl.textContent =
        data.summary ||
        "Retrieved evidence was too weak, missing, or neutral to confirm or refute this claim.";
    }
    if (geminiWrapEl && geminiReasonEl) {
      if (llmText) {
        geminiReasonEl.textContent = llmText;
        geminiWrapEl.hidden = false;
      } else {
        geminiReasonEl.textContent = "";
        geminiWrapEl.hidden = true;
      }
    }
    openDialog("insufficient-dialog");
  }
}

// ----------------------------------------------------------------------------
// Verification Form Validation & Submission
// ----------------------------------------------------------------------------
function showFieldError(inputEl, message) {
  if (!inputEl) return;
  inputEl.setAttribute("aria-invalid", "true");
  if ($("form-feedback")) $("form-feedback").textContent = message;
  inputEl.focus();
}

function showUnavailableError(title, detail) {
  const errBox = $("verify-error");
  if (!errBox) return;
  errBox.replaceChildren();
  errBox.append(createEl("h3", "", title), createEl("p", "", detail));
  errBox.hidden = false;
}

function isValidHttpUrl(rawValue) {
  try {
    const parsed = new URL(rawValue);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;
    return Boolean(parsed.hostname && (parsed.hostname.includes(".") || parsed.hostname === "localhost"));
  } catch (e) {
    return false;
  }
}

function setLoadingState(loading) {
  [$("verify-btn-url"), $("verify-btn-text")].forEach((btn) => {
    if (!btn) return;
    btn.disabled = loading;
    btn.classList.toggle("loading", loading);
    const label = btn.querySelector(".btn-label");
    if (label) label.textContent = loading ? "Verifying…" : "Verify";
  });
  if ($("verify-loading")) $("verify-loading").hidden = !loading;
}

if ($("verify-form")) {
  $("verify-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    clearMessages();

    const submittedInputType = activeTab;
    let submittedText = "";

    if (submittedInputType === "url") {
      submittedText = urlInput ? urlInput.value.trim() : "";
      if (!isValidHttpUrl(submittedText)) {
        showFieldError(urlInput, "Please enter a valid news article URL starting with http:// or https://.");
        return;
      }
    } else {
      submittedText = claimInput ? claimInput.value.trim().replace(/\s+/g, " ") : "";
      if (submittedText.length < 5) {
        showFieldError(claimInput, "Please enter at least 5 characters of a headline, rumour, or article text.");
        return;
      }
    }

    if ($("results")) $("results").hidden = true;
    setLoadingState(true);

    try {
      if (!backendReady) {
        const onlineNow = await checkBackend();
        if (!onlineNow) {
          showUnavailableError(
            "Verification Service Unavailable",
            "The VeriFact backend at " +
              API_BASE +
              " is not currently reachable. Start your FastAPI server and try again—no fabricated results will be shown."
          );
          return;
        }
      }

      const result = await requestVerification(submittedText);
      setBackendBanner(true, "");
      recordVerificationHistory(submittedInputType, submittedText, result);
      renderResults(result, submittedText, { showInsufficientPopup: true });
    } catch (err) {
      const isTimeout = err && err.name === "AbortError";
      const isNetwork = err instanceof TypeError;
      if (isNetwork) {
        setBackendBanner(false, "lost connection to " + API_BASE + ".");
      }
      const detail = isTimeout
        ? "The verification request timed out. Please try a shorter claim or confirm your backend is responsive."
        : isNetwork
        ? "Could not reach " + API_BASE + ". Confirm your FastAPI server is running and CORS allows this origin."
        : (err && err.message) || "An unexpected error occurred while verifying this claim.";
      showUnavailableError("Could Not Complete Verification", detail);
    } finally {
      setLoadingState(false);
    }
  });
}

// ----------------------------------------------------------------------------
// App Boot Sequence: Prepare initial screen -> Play Intro -> Focus Login
// ----------------------------------------------------------------------------
async function resolveInitialView() {
  if (supabaseClient) {
    try {
      const { data } = await supabaseClient.auth.getSession();
      if (data && data.session && data.session.user) {
        enterWorkspace(mapSupabaseUser(data.session.user), { preserveView: false });
        return;
      }
    } catch (err) {
      /* fall through to local session check */
    }
  }

  const mode = safeGetSession(STORAGE_KEYS.sessionMode);
  const savedUsername = safeGetSession(STORAGE_KEYS.sessionUser);
  if (mode === "auth" && savedUsername) {
    const users = getUsersMap();
    if (users[savedUsername]) {
      enterWorkspace(users[savedUsername], { preserveView: false });
      return;
    }
  }
  if (mode === "guest") {
    enterWorkspace(null, { preserveView: false });
    return;
  }
  openEntryScreen("login", false);
}

function initApp() {
  updateCharCount();
  resolveInitialView();

  if (supabaseClient) {
    supabaseClient.auth.onAuthStateChange((event, session) => {
      if (event === "SIGNED_IN" && session && session.user) {
        closeDialog($("auth-dialog"));
        enterWorkspace(mapSupabaseUser(session.user), { preserveView: Boolean(currentUser) });
      }
    });
  }

  const onIntroComplete = () => {
    if ($("entry-screen") && !$("entry-screen").hidden) {
      entryAuth.focusActive();
    }
  };

  if (window.VeriFactIntro && typeof window.VeriFactIntro.play === "function") {
    window.VeriFactIntro.play({ onComplete: onIntroComplete });
  } else {
    // Failsafe if intro.js failed to load: never trap the user behind the overlay
    const introEl = $("vf-intro");
    if (introEl) introEl.hidden = true;
    document.body.classList.remove("intro-active");
    onIntroComplete();
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initApp);
} else {
  initApp();
}
