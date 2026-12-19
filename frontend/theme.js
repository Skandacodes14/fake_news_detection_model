// ============================================================================
// theme.js — Pre-paint theme loader
// Runs synchronously inside <head> BEFORE the page renders so users with
// dark mode saved in localStorage never see a brief white flash on reload.
// ============================================================================
(function () {
  var savedTheme = "light"; // Default theme when nothing is saved yet
  try {
    var stored = localStorage.getItem("verifact-theme");
    if (stored === "light" || stored === "dark") {
      savedTheme = stored;
    }
  } catch (err) {
    // Ignore storage errors (e.g., strict privacy mode or blocked storage)
  }
  document.documentElement.dataset.theme = savedTheme;
})();
