// Runs in <head> so the saved theme is applied before the page paints.
(function () {
  var t = "light";
  try {
    var saved = localStorage.getItem("verifact-theme");
    if (saved === "light" || saved === "dark") t = saved;
  } catch (e) {}
  document.documentElement.dataset.theme = t;
})();
