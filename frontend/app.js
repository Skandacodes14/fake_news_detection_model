// VeriFact frontend — Entry Gate, Local Accounts, Verification History,
// and FastAPI NLP backend integration (GET /health, POST /verify).
const API_BASE = "http://127.0.0.1:8000";

const STORAGE_KEYS = {
  theme: "verifact-theme",
  users: "verifact-users",
  historyPrefix: "verifact-history:",
  sessionMode: "verifact-session-mode",
  sessionUser: "verifact-session-user",
};

const $ = (id) => document.getElementById(id);

function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function formatPct(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "N/A";
  const clamped = Math.max(0, Math.min(1, num));
  return Math.round(clamped * 100) + "%";
}

function formatDateTime(isoString) {
  try {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) return "Unknown date";
    return date.toLocaleString(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    });
  } catch (e) {
    return "Unknown date";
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

const VERDICT_MAP = {
  "supported": ["Supported by available evidence", "ok"],
  "supported by available evidence": ["Supported by available evidence", "ok"],
  "contradicted": ["Contradicted by available evidence", "bad"],
  "contradicted by available evidence": ["Contradicted by available evidence", "bad"],
  "conflicting evidence": ["Mixed evidence", "mix"],
  "mixed evidence": ["Mixed evidence", "mix"],
  "insufficient evidence": ["Insufficient evidence", "low"],
};

function resolveAssessment(verdict) {
  const key = String(verdict || "").trim().toLowerCase();
  return VERDICT_MAP[key] || ["Insufficient evidence", "low"];
}

/* ---------- Storage Helpers ---------- */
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
    /* sessionStorage blocked */
  }
}

function safeGetSession(key) {
  try {
    return sessionStorage.getItem(key);
  } catch (e) {
    return null;
  }
}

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
      /* fall through to deterministic JS fallback */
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

/* ---------- Application State ---------- */
let currentUser = null; // null = Guest, object = signed-in user record
let activeAppView = "verifier"; // "verifier" | "history"
let activeHistoryFilter = "all";
let backendReady = false;
let backendCheckedOnce = false;
let backendReason = "Start the FastAPI backend to verify news URLs and claims.";
let clearConfirmTimer = null;

/* ---------- Theme Toggle (Synced Across Entry & Header) ---------- */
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
      /* localStorage blocked; runtime theme still applies */
    }
    syncThemeButtons();
  });
});

syncThemeButtons();

/* ---------- Modals ---------- */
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

document.querySelectorAll("[data-dialog]").forEach((trigger) => {
  trigger.addEventListener("click", () => openDialog(trigger.getAttribute("data-dialog")));
});

document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
  btn.addEventListener("click", () => closeDialog(btn.closest("dialog")));
});

document.querySelectorAll("dialog.modal").forEach((dialog) => {
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) closeDialog(dialog);
  });
});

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

/* ---------- Auth Modal Tabs ---------- */
const AUTH_TABS = ["login", "register"];

function selectAuthTab(mode) {
  AUTH_TABS.forEach((tab) => {
    const selected = tab === mode;
    const tabBtn = $("auth-tab-" + tab);
    tabBtn.setAttribute("aria-selected", String(selected));
    tabBtn.tabIndex = selected ? 0 : -1;
    $("auth-" + tab + "-form").hidden = !selected;
  });
  $("login-feedback").textContent = "";
  $("register-feedback").textContent = "";
}

AUTH_TABS.forEach((tab, idx) => {
  const btn = $("auth-tab-" + tab);
  btn.addEventListener("click", () => selectAuthTab(tab));
  btn.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const next = AUTH_TABS[(idx + (e.key === "ArrowRight" ? 1 : AUTH_TABS.length - 1)) % AUTH_TABS.length];
    selectAuthTab(next);
    $("auth-tab-" + next).focus();
  });
});

function openAuthModal(defaultTab) {
  selectAuthTab(defaultTab || "login");
  const guestFallback = $("auth-guest-fallback");
  if (guestFallback) {
    guestFallback.hidden = !$("app-shell").hidden;
  }
  openDialog("auth-dialog");
  const focusTarget = defaultTab === "register" ? $("reg-username") : $("login-username");
  if (focusTarget) focusTarget.focus();
}

/* ---------- User & History Persistence ---------- */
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
  const entry = {
    id: Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 7),
    timestamp: new Date().toISOString(),
    inputType,
    submittedInput,
    result,
  };
  entries.unshift(entry);
  if (entries.length > 100) entries.length = 100;
  saveUserHistory(currentUser.username, entries);
  updateAccountChrome();
}

function getInitials(user) {
  const source = (user.displayName || user.username || "VF").trim();
  const parts = source.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return source.slice(0, 2).toUpperCase();
}

function updateAccountChrome() {
  const navHistoryBtn = $("nav-history-btn");
  const historyBadge = $("history-count-badge");
  const loginBtn = $("login-btn");
  const avatar = $("account-avatar");
  const loginIcon = $("login-icon");
  const loginLabel = $("login-btn-label");

  if (currentUser) {
    const count = getUserHistory(currentUser.username).length;
    navHistoryBtn.hidden = false;
    historyBadge.textContent = String(count);

    avatar.textContent = getInitials(currentUser);
    avatar.hidden = false;
    loginIcon.style.display = "none";
    loginLabel.textContent = currentUser.username;
    loginBtn.setAttribute("aria-label", "Account info for " + currentUser.username);
  } else {
    navHistoryBtn.hidden = true;
    navHistoryBtn.classList.remove("is-active");
    avatar.hidden = true;
    loginIcon.style.display = "";
    loginLabel.textContent = "Login";
    loginBtn.setAttribute("aria-label", "Login or create account");
  }
}

/* ---------- Entry Screen & View Routing ---------- */
function enterWorkspace(userOrNull) {
  currentUser = userOrNull;
  if (userOrNull) {
    safeSetSession(STORAGE_KEYS.sessionMode, "auth");
    safeSetSession(STORAGE_KEYS.sessionUser, userOrNull.username.toLowerCase());
  } else {
    safeSetSession(STORAGE_KEYS.sessionMode, "guest");
    safeSetSession(STORAGE_KEYS.sessionUser, null);
  }

  $("entry-screen").hidden = true;
  $("app-shell").hidden = false;
  updateAccountChrome();
  switchAppView("verifier");

  if (!backendCheckedOnce) {
    backendCheckedOnce = true;
    checkBackend();
  }
}

function returnToEntryScreen() {
  currentUser = null;
  safeSetSession(STORAGE_KEYS.sessionMode, null);
  safeSetSession(STORAGE_KEYS.sessionUser, null);
  closeMobileNav();
  $("results").hidden = true;
  $("results-body").replaceChildren();
  clearMessages();
  $("app-shell").hidden = true;
  $("entry-screen").hidden = false;
  updateAccountChrome();
  window.scrollTo({ top: 0, behavior: "auto" });
}

function switchAppView(viewName, scrollTarget) {
  if (viewName === "history" && !currentUser) {
    openAuthModal("login");
    return;
  }

  activeAppView = viewName === "history" ? "history" : "verifier";
  const showHistory = activeAppView === "history";

  $("verifier-view").hidden = showHistory;
  $("history-view").hidden = !showHistory;
  $("nav-history-btn").classList.toggle("is-active", showHistory);
  closeMobileNav();

  if (showHistory) {
    renderHistoryPage();
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else if (scrollTarget) {
    const targetEl = document.querySelector(scrollTarget);
    if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* Entry Buttons */
$("entry-login-btn").addEventListener("click", () => openAuthModal("login"));
$("entry-guest-btn").addEventListener("click", () => enterWorkspace(null));
$("auth-guest-fallback").addEventListener("click", () => {
  closeDialog($("auth-dialog"));
  enterWorkspace(null);
});

/* Header Login / Account Info Button */
$("login-btn").addEventListener("click", () => {
  if (currentUser) {
    renderAccountDialog();
    openDialog("account-dialog");
  } else {
    openAuthModal("login");
  }
});

/* Navigation Links & History Navigation */
document.querySelectorAll('a[data-view="verifier"]').forEach((link) => {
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

$("nav-history-btn").addEventListener("click", () => switchAppView("history"));
$("back-to-verifier-btn").addEventListener("click", () => switchAppView("verifier", "#home"));
$("history-account-btn").addEventListener("click", () => {
  renderAccountDialog();
  openDialog("account-dialog");
});

/* ---------- Auth Forms (Login & Create Account) ---------- */
$("auth-login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const feedback = $("login-feedback");
  feedback.textContent = "";

  const usernameInput = $("login-username").value.trim();
  const passwordInput = $("login-password").value;

  if (!usernameInput || !passwordInput) {
    feedback.textContent = "Please enter both your username and password.";
    return;
  }

  const users = getUsersMap();
  const record = users[usernameInput.toLowerCase()];
  if (!record) {
    feedback.textContent = "No account found with that username. Switch to Create Account to register.";
    return;
  }

  const candidateHash = await hashPassword(passwordInput, record.username.toLowerCase());
  if (candidateHash !== record.passwordHash) {
    feedback.textContent = "Incorrect password. Please try again.";
    $("login-password").focus();
    return;
  }

  $("auth-login-form").reset();
  closeDialog($("auth-dialog"));
  enterWorkspace(record);
});

$("auth-register-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const feedback = $("register-feedback");
  feedback.textContent = "";

  const username = $("reg-username").value.trim();
  const displayName = $("reg-name").value.trim();
  const email = $("reg-email").value.trim();
  const password = $("reg-password").value;

  if (!/^[a-zA-Z0-9_.-]{3,24}$/.test(username)) {
    feedback.textContent = "Username must be 3–24 characters using letters, numbers, underscores, dots, or hyphens.";
    $("reg-username").focus();
    return;
  }

  if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    feedback.textContent = "Please enter a valid email address or leave the email field blank.";
    $("reg-email").focus();
    return;
  }

  if (password.length < 6) {
    feedback.textContent = "Password must be at least 6 characters long.";
    $("reg-password").focus();
    return;
  }

  const key = username.toLowerCase();
  const users = getUsersMap();
  if (users[key]) {
    feedback.textContent = "That username already exists. Please sign in or choose a different username.";
    $("reg-username").focus();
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
    feedback.textContent = "Unable to save account in browser storage.";
    return;
  }

  $("auth-register-form").reset();
  closeDialog($("auth-dialog"));
  enterWorkspace(newUser);
});

/* ---------- Account Info Modal ---------- */
function renderAccountDialog() {
  if (!currentUser) return;
  const box = $("account-profile-box");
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

$("account-open-history").addEventListener("click", () => {
  closeDialog($("account-dialog"));
  switchAppView("history");
});

$("account-logout-btn").addEventListener("click", () => {
  closeDialog($("account-dialog"));
  returnToEntryScreen();
});

/* ---------- History Page Rendering & Controls ---------- */
function resetClearButtonState() {
  const clearBtn = $("clear-history-btn");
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

  clearBtn.hidden = allEntries.length === 0;
  resetClearButtonState();

  // Summary breakdown
  const counts = { ok: 0, bad: 0, mix: 0, low: 0 };
  allEntries.forEach((item) => {
    const [, tone] = resolveAssessment(item.result && item.result.verdict);
    if (counts[tone] !== undefined) counts[tone]++;
  });

  summaryBar.replaceChildren();
  const stats = [
    ["Signed In As", "@" + currentUser.username],
    ["Total Verified", String(allEntries.length)],
    ["Supported", String(counts.ok)],
    ["Contradicted", String(counts.bad)],
    ["Mixed / Insufficient", String(counts.mix + counts.low)],
  ];
  stats.forEach(([label, value]) => {
    const stat = createEl("div", "summary-stat");
    stat.append(createEl("small", "", label), createEl("strong", "", value));
    summaryBar.append(stat);
  });

  // Apply search + verdict filter
  const query = ($("history-search").value || "").trim().toLowerCase();
  const filtered = allEntries.filter((entry) => {
    const [, tone] = resolveAssessment(entry.result && entry.result.verdict);
    if (activeHistoryFilter !== "all" && tone !== activeHistoryFilter) return false;
    if (!query) return true;
    const haystack = [
      entry.submittedInput,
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
      "Central claim: " + (res.central_claim || res.claim || entry.submittedInput)
    );

    const actions = createEl("div", "history-card-actions");

    const viewBtn = createEl("button", "read-article-btn", "View Full Report");
    viewBtn.type = "button";
    viewBtn.addEventListener("click", () => {
      switchAppView("verifier");
      renderResults(res, entry.submittedInput);
    });

    const reverifyBtn = createEl("button", "btn-secondary", "Re-verify");
    reverifyBtn.type = "button";
    reverifyBtn.addEventListener("click", () => {
      switchAppView("verifier", "#home");
      const targetTab = entry.inputType === "url" ? "url" : "text";
      selectTab(targetTab);
      if (targetTab === "url") {
        urlInput.value = entry.submittedInput;
        urlInput.focus();
      } else {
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

$("history-search").addEventListener("input", () => renderHistoryPage());

document.querySelectorAll(".filter-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    activeHistoryFilter = pill.getAttribute("data-filter") || "all";
    document.querySelectorAll(".filter-pill").forEach((btn) => {
      btn.classList.toggle("is-active", btn === pill);
    });
    renderHistoryPage();
  });
});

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

/* ---------- Mobile Navigation ---------- */
const menuToggle = $("menu-toggle");
const primaryNav = $("primary-nav");

function closeMobileNav() {
  primaryNav.classList.remove("is-open");
  menuToggle.setAttribute("aria-expanded", "false");
  menuToggle.setAttribute("aria-label", "Open navigation menu");
}

menuToggle.addEventListener("click", () => {
  const open = primaryNav.classList.toggle("is-open");
  menuToggle.setAttribute("aria-expanded", String(open));
  menuToggle.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && primaryNav.classList.contains("is-open")) {
    closeMobileNav();
    menuToggle.focus();
  }
});

/* ---------- Input Tabs (URL and Text Only) ---------- */
const TABS = ["url", "text"];
let activeTab = "url";

function clearMessages() {
  $("form-feedback").textContent = "";
  $("url-input").removeAttribute("aria-invalid");
  $("claim-input").removeAttribute("aria-invalid");
  const errBox = $("verify-error");
  errBox.hidden = true;
  errBox.replaceChildren();
}

function selectTab(name) {
  if (!TABS.includes(name)) return;
  activeTab = name;
  TABS.forEach((tab) => {
    const selected = tab === name;
    const btn = $("tab-" + tab);
    btn.setAttribute("aria-selected", String(selected));
    btn.tabIndex = selected ? 0 : -1;
    $("panel-" + tab).hidden = !selected;
  });
  clearMessages();
}

TABS.forEach((tab, index) => {
  const btn = $("tab-" + tab);
  btn.addEventListener("click", () => selectTab(tab));
  btn.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const nextIndex = (index + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length;
    const nextTab = TABS[nextIndex];
    selectTab(nextTab);
    $("tab-" + nextTab).focus();
  });
});

/* ---------- Text Input Counter & Samples ---------- */
const claimInput = $("claim-input");
const urlInput = $("url-input");
const charCount = $("char-count");

function updateCharCount() {
  const len = claimInput.value.trim().length;
  charCount.textContent = len + " / 2000 characters (minimum 5)";
}

claimInput.addEventListener("input", () => {
  updateCharCount();
  if ($("form-feedback").textContent) clearMessages();
});

urlInput.addEventListener("input", () => {
  if ($("form-feedback").textContent) clearMessages();
});

document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const sampleText = chip.getAttribute("data-sample") || "";
    claimInput.value = sampleText;
    updateCharCount();
    clearMessages();
    claimInput.focus();
  });
});

/* ---------- Backend Health Check ---------- */
function setBackendBanner(isOnline, message) {
  backendReady = isOnline;
  backendReason = message || "";
  const banner = $("backend-status");
  const textEl = $("status-text");
  const retryBtn = $("retry-backend");

  banner.className = "status-banner " + (isOnline ? "is-online" : "is-offline");
  textEl.textContent = isOnline
    ? "Connected to the VeriFact NLP verification backend."
    : "Verification service currently unavailable: " + backendReason;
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
      return true;
    }
    setBackendBanner(false, "the server responded, but the NLP pipeline is not ready yet.");
    return false;
  } catch (err) {
    setBackendBanner(false, "unable to reach the backend at " + API_BASE + ". Start the FastAPI server to run live verification.");
    return false;
  } finally {
    clearTimeout(timer);
  }
}

$("retry-backend").addEventListener("click", () => {
  $("status-text").textContent = "Checking connection to the VeriFact NLP backend…";
  checkBackend();
});

/* ---------- Backend Verification Request ---------- */
async function requestVerification(payloadText) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(API_BASE + "/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        claim: payloadText,
        max_sources: 10,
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
        /* keep default message */
      }
      throw new Error(detail);
    }

    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

/* ---------- Results Dashboard Rendering ---------- */
function buildArticleCard(source) {
  const stance = String(source.stance || "neutral").toLowerCase();
  const card = createEl("article", "article-card " + stance);

  card.append(createEl("h4", "", source.title || "Untitled article"));

  const meta = createEl("p", "article-meta");
  const publisherText = source.publisher || "Unknown publisher";
  const dateText = source.published_at ? " • " + source.published_at : "";
  meta.append(createEl("span", "", publisherText + dateText));

  if (source.similarity_score !== undefined && source.similarity_score !== null) {
    meta.append(createEl("span", "article-chip", "Relevance " + formatPct(source.similarity_score)));
  }
  if (source.stance_confidence !== undefined && source.stance_confidence !== null) {
    meta.append(createEl("span", "article-chip", "Model estimate " + formatPct(source.stance_confidence)));
  }

  const description = createEl(
    "p",
    "article-snippet",
    source.snippet || "No summary excerpt was returned for this article."
  );

  card.append(meta, description);

  if (typeof source.url === "string" && /^https?:\/\//i.test(source.url.trim())) {
    const link = createEl("a", "read-article-btn", "Read Original Article");
    link.href = source.url.trim();
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    card.append(link);
  } else {
    const unavailable = createEl("span", "read-article-btn is-unavailable", "Original link unavailable");
    card.append(unavailable);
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

function renderResults(data, submittedInput) {
  const resultsSection = $("results");
  const resultsBody = $("results-body");
  const liveStatus = $("results-live-status");
  resultsBody.replaceChildren();

  const [assessmentLabel, assessmentTone] = resolveAssessment(data.verdict);

  // A & B: Submitted Claim + Extracted Central Claim
  const claimsPanel = createEl("div", "panel claims-grid");

  const submittedBlock = createEl("div");
  submittedBlock.append(
    createEl("p", "claim-label", "Submitted Claim"),
    createEl("p", "claim-value", submittedInput)
  );

  const centralBlock = createEl("div");
  centralBlock.append(
    createEl("p", "claim-label", "Central Claim"),
    createEl("p", "claim-value", data.central_claim || data.claim || submittedInput)
  );

  claimsPanel.append(submittedBlock, centralBlock);

  // C: Evidence Assessment
  const assessmentPanel = createEl("div", "panel assessment-card " + assessmentTone);
  const scoreBox = createEl("div", "assessment-score");
  scoreBox.append(
    createEl("strong", "", formatPct(data.confidence)),
    createEl("small", "", "model confidence")
  );

  const assessmentCopy = createEl("div", "assessment-copy");
  assessmentCopy.append(
    createEl("h3", "", assessmentLabel),
    createEl("p", "", data.summary || "Review the retrieved publisher reports below to assess the claim.")
  );

  const metaRow = createEl("div", "assessment-meta");
  const sources = Array.isArray(data.sources) ? data.sources : [];
  metaRow.append(createEl("span", "meta-pill", sources.length + " retrieved source" + (sources.length === 1 ? "" : "s")));
  if (typeof data.latency_ms === "number") {
    metaRow.append(createEl("span", "meta-pill", "Processed in " + (data.latency_ms / 1000).toFixed(2) + "s"));
  }
  if (data.cached) {
    metaRow.append(createEl("span", "meta-pill", "Cached result"));
  }
  assessmentCopy.append(metaRow);
  assessmentPanel.append(scoreBox, assessmentCopy);

  const disclaimer = createEl(
    "p",
    "results-disclaimer",
    "Transparency notice: Support and contradiction labels are Natural Language Inference model estimates, not automated REAL/FAKE rulings. Always inspect the linked original articles directly."
  );

  // D, E, F: Supporting, Contradicting, Related Reporting
  const filterByStance = (target) =>
    sources.filter((src) => String(src.stance || "neutral").toLowerCase() === target);

  const columns = createEl("div", "stance-columns");
  columns.append(
    buildArticleGroup(
      "Supporting Articles",
      filterByStance("entailment"),
      "No supporting articles were identified for this claim."
    ),
    buildArticleGroup(
      "Contradicting Articles",
      filterByStance("contradiction"),
      "No contradicting articles were identified for this claim."
    )
  );

  const relatedGroup = buildArticleGroup(
    "Related Reporting",
    filterByStance("neutral"),
    "No additional neutral or contextual reporting was returned."
  );

  resultsBody.append(claimsPanel, assessmentPanel, disclaimer, columns, relatedGroup);
  resultsSection.hidden = false;
  liveStatus.textContent = "Verification complete. Assessment: " + assessmentLabel + ". Found " + sources.length + " sources.";
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------- Form Validation & Submission ---------- */
function showFieldError(inputEl, message) {
  inputEl.setAttribute("aria-invalid", "true");
  $("form-feedback").textContent = message;
  inputEl.focus();
}

function showUnavailableError(title, detail) {
  const errBox = $("verify-error");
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
  const buttons = [$("verify-btn-url"), $("verify-btn-text")];
  buttons.forEach((btn) => {
    btn.disabled = loading;
    btn.classList.toggle("loading", loading);
    btn.querySelector(".btn-label").textContent = loading ? "Verifying…" : "Verify";
  });
  $("verify-loading").hidden = !loading;
}

$("verify-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearMessages();

  let submittedText = "";
  if (activeTab === "url") {
    submittedText = urlInput.value.trim();
    if (!isValidHttpUrl(submittedText)) {
      showFieldError(urlInput, "Please enter a valid news article URL starting with http:// or https://.");
      return;
    }
  } else {
    submittedText = claimInput.value.trim().replace(/\s+/g, " ");
    if (submittedText.length < 5) {
      showFieldError(claimInput, "Please enter at least 5 characters of a headline, rumour, or article text.");
      return;
    }
  }

  $("results").hidden = true;
  setLoadingState(true);

  try {
    if (!backendReady) {
      const onlineNow = await checkBackend();
      if (!onlineNow) {
        showUnavailableError(
          "Verification Service Unavailable",
          "The VeriFact NLP backend at " + API_BASE + " is not currently reachable. Start the FastAPI server (uvicorn) and try again—no fabricated results will be shown."
        );
        return;
      }
    }

    const result = await requestVerification(submittedText);
    setBackendBanner(true, "");
    recordVerificationHistory(activeTab, submittedText, result);
    renderResults(result, submittedText);
  } catch (err) {
    const isTimeout = err && err.name === "AbortError";
    const isNetwork = err instanceof TypeError;
    if (isNetwork) {
      setBackendBanner(false, "lost connection to the backend at " + API_BASE + ".");
    }
    const detail = isTimeout
      ? "The verification request timed out. Please try a shorter claim or verify that the News API and NLP models are responsive."
      : isNetwork
      ? "Could not reach the backend at " + API_BASE + ". Confirm the FastAPI server is running and CORS is configured for this origin."
      : err.message || "An unexpected error occurred while verifying this claim.";
    showUnavailableError("Could Not Complete Verification", detail);
  } finally {
    setLoadingState(false);
  }
});

/* ---------- Boot Session ---------- */
(function initSession() {
  const mode = safeGetSession(STORAGE_KEYS.sessionMode);
  const savedUsername = safeGetSession(STORAGE_KEYS.sessionUser);
  if (mode === "auth" && savedUsername) {
    const users = getUsersMap();
    if (users[savedUsername]) {
      enterWorkspace(users[savedUsername]);
      return;
    }
  }
  if (mode === "guest") {
    enterWorkspace(null);
    return;
  }
  $("entry-screen").hidden = false;
  $("app-shell").hidden = true;
})();
