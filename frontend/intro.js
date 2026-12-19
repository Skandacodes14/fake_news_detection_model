// ============================================================================
// intro.js — VeriFact Opening Animation Controller
// Public API exposed on window.VeriFactIntro:
//   - play({ onComplete })  Starts the animation and calls onComplete on exit
//   - skip()                Immediately fades out the overlay
//   - replay()              Replays cleanly without shifting app focus
//
// Features:
//   - Pure visual sequence (no status words or debug chips shown on screen)
//   - Auto-starts after 400ms as a failsafe if app.js is delayed or fails
//   - Respects prefers-reduced-motion (shows clean VF lockup briefly)
//   - Uses tracked timers so rapid Skip -> Replay never hides early
// ============================================================================
(function () {
  "use strict";

  // Decorative headline cards drifting around the central article
  var SURROUNDING_CARDS = [
    { pub: "WIRE DESK", title: "Nationwide fuel tax adjustment rumored ahead of Monday", kind: "news" },
    { pub: "@civic_pulse", title: "Forwarded msg: all metro lines halted overnight?", kind: "social" },
    { pub: "HEALTH BEAT", title: "WHO updates guidance on seasonal flu immunization", kind: "news" },
    { pub: "ALERT FEED", title: "Viral clip claims bank holidays doubled in January", kind: "alert" },
    { pub: "@local_updates", title: "Thread compares water reservoir figures across districts", kind: "social" },
    { pub: "SCIENCE DAILY", title: "Pilot grid battery achieves 14-hour storage cycle", kind: "news" },
    { pub: "TRANSIT LOG", title: "Express rail schedule revised for winter fog corridor", kind: "news" },
    { pub: "@campus_watch", title: "Screenshot alleges exam timetable changed overnight", kind: "social" },
    { pub: "MARKET BRIEF", title: "Central bank maintains benchmark policy rate at review", kind: "news" },
    { pub: "FACT ALERT", title: "Outdated storm photo recirculates after coastal rain", kind: "alert" },
    { pub: "GLOBAL PRESS", title: "Telecom agency reviews satellite spectrum allocation", kind: "news" },
    { pub: "@econ_notes", title: "Chart shows grocery inflation easing vs last quarter", kind: "social" },
    { pub: "CIVIC DESK", title: "Solar rooftop subsidy portal extends deadline window", kind: "news" },
    { pub: "MORNING POST", title: "University consortium publishes open climate dataset", kind: "news" },
    { pub: "@tech_roundup", title: "Post claims smartphone charging ban on regional flights", kind: "social" },
    { pub: "PUBLIC RECORD", title: "Municipal report details bridge safety audit results", kind: "news" },
    { pub: "ALERT FEED", title: "Chain message warns of fake passport fee hike", kind: "alert" },
    { pub: "METRO NEWS", title: "Air quality sensors expanded to twelve suburban zones", kind: "news" }
  ];

  // Fractional viewport slots [xFrac, yFrac, zDepthPx, rotateDeg]
  var CARD_SLOTS = [
    [-0.36, -0.34, -40, -5],
    [0.37, -0.32, 20, 4],
    [-0.41, 0.02, 10, -3],
    [0.41, 0.04, -20, 3],
    [-0.34, 0.34, -10, 5],
    [0.35, 0.33, 30, -4],
    [-0.18, -0.40, -110, 2],
    [0.19, -0.39, -90, -2],
    [-0.19, 0.40, -80, -3],
    [0.20, 0.39, -120, 3],
    [-0.47, -0.20, -160, 4],
    [0.47, -0.18, -140, -4],
    [-0.47, 0.21, -150, -5],
    [0.46, 0.20, -170, 5],
    [-0.04, -0.43, -210, 1],
    [0.05, 0.43, -220, -1],
    [-0.29, -0.17, -230, -2],
    [0.29, 0.16, -240, 2]
  ];

  // Sample newspaper card shown at center and magnified inside the glass lens
  var FOCAL_HTML =
    '<div class="vf-focal-mast"><strong>THE DAILY CHRONICLE</strong></div>' +
    '<h2 class="vf-focal-headline">' +
      '<span class="vf-hl is-primary">Government announced a nationwide fuel price cut</span> starting next week.' +
    '</h2>' +
    '<p class="vf-focal-body">' +
      'Energy ministry briefings note ' +
      '<span class="vf-hl is-positive">officials reviewed pricing policy</span>, while treasury records ' +
      '<span class="vf-hl is-negative">show no nationwide cut order issued</span> as of today.' +
    '</p>';

  // Tracked runtime state
  var overlay = null;
  var timers = [];
  var onCompleteCallback = null;
  var isRunning = false;
  var hasBeenStarted = false;
  var keyHandlerBound = false;

  // Cancel all scheduled animation timeouts
  function clearTimers() {
    for (var i = 0; i < timers.length; i++) {
      clearTimeout(timers[i]);
    }
    timers = [];
  }

  // Wrapper around setTimeout so every timer can be canceled cleanly on Skip or Replay
  function schedule(fn, delayMs) {
    var id = setTimeout(fn, delayMs);
    timers.push(id);
    return id;
  }

  // Grab DOM references used by the animation
  function getRefs() {
    return {
      overlay: document.getElementById("vf-intro"),
      stage: document.getElementById("vf-intro-stage"),
      focal: document.getElementById("vf-intro-focal"),
      lensRig: document.getElementById("vf-intro-lens"),
      lensClone: document.getElementById("vf-intro-lens-clone"),
      particles: document.getElementById("vf-intro-particles"),
      skipBtn: document.getElementById("vf-intro-skip")
    };
  }

  function setVisualState(stateName) {
    if (overlay) {
      overlay.dataset.state = stateName;
    }
  }

  // Build surrounding cards, central article, lens clone, and converging dots
  function buildScene(refs) {
    var w = window.innerWidth;
    var h = window.innerHeight;
    var isNarrow = w < 640;

    // Populate central article and its magnified copy inside the lens
    refs.focal.innerHTML = FOCAL_HTML;
    refs.lensClone.innerHTML = FOCAL_HTML;

    // Remove previous cards if replaying
    var oldCards = refs.stage.querySelectorAll(".vf-card");
    for (var r = 0; r < oldCards.length; r++) {
      oldCards[r].remove();
    }

    // Create decorative news/social/alert cards using safe textContent
    var cardEls = SURROUNDING_CARDS.map(function (card, i) {
      var slot = CARD_SLOTS[i % CARD_SLOTS.length];
      var tx = Math.round(slot[0] * w * (isNarrow ? 0.92 : 1));
      var ty = Math.round(slot[1] * h * (isNarrow ? 0.95 : 1));
      var tz = slot[2];
      var rot = slot[3];

      var el = document.createElement("article");
      el.className = "vf-card kind-" + card.kind;
      el.style.setProperty("--tx", tx + "px");
      el.style.setProperty("--ty", ty + "px");
      el.style.setProperty("--tz", tz + "px");
      el.style.setProperty("--rot", rot + "deg");
      el.style.setProperty("--sc", isNarrow ? "0.78" : "0.96");
      el.style.setProperty("--card-opacity", tz < -140 ? "0.52" : "0.86");
      el.dataset.tx = String(tx);
      el.dataset.ty = String(ty);

      var head = document.createElement("div");
      head.className = "vf-card-head";
      var pubSpan = document.createElement("span");
      pubSpan.textContent = card.pub;
      var dotSpan = document.createElement("span");
      dotSpan.className = "vf-card-dot";
      head.appendChild(pubSpan);
      head.appendChild(dotSpan);

      var title = document.createElement("p");
      title.className = "vf-card-title";
      title.textContent = card.title;

      var lines = document.createElement("div");
      lines.className = "vf-card-lines";
      lines.appendChild(document.createElement("span"));
      lines.appendChild(document.createElement("span"));

      el.appendChild(head);
      el.appendChild(title);
      el.appendChild(lines);

      refs.stage.appendChild(el);
      return el;
    });

    // Build 16 dots arranged in a ring that drift inward during brand reveal
    refs.particles.replaceChildren();
    var radius = Math.min(w, h) * 0.34;
    for (var i = 0; i < 16; i++) {
      var angle = (i / 16) * Math.PI * 2;
      var dist = radius * (0.72 + (i % 3) * 0.14);
      var dot = document.createElement("span");
      dot.className = "vf-particle";
      dot.style.setProperty("--px", Math.round(Math.cos(angle) * dist) + "px");
      dot.style.setProperty("--py", Math.round(Math.sin(angle) * dist) + "px");
      refs.particles.appendChild(dot);
    }

    // Reset lens starting position
    refs.lensRig.classList.remove("is-visible");
    refs.lensRig.style.setProperty("--lx", "260px");
    refs.lensRig.style.setProperty("--ly", "140px");
    refs.lensRig.style.setProperty("--ls", "0.78");

    // Mark overlay ready so the populated focal card fades in (never an empty box)
    refs.overlay.classList.add("is-ready");

    // Force style reflow so transitions fire reliably on replay
    void refs.overlay.offsetWidth;

    return cardEls;
  }

  // Smoothly fade out the intro and reveal the app behind it
  function finishIntro() {
    if (!isRunning) return;
    isRunning = false;
    clearTimers();

    var refs = getRefs();
    if (!refs.overlay) {
      document.body.classList.remove("intro-active");
      if (typeof onCompleteCallback === "function") onCompleteCallback();
      return;
    }

    refs.overlay.classList.add("is-exiting");
    document.body.classList.remove("intro-active");

    if (typeof onCompleteCallback === "function") {
      onCompleteCallback();
    }

    // Tracked via schedule() so a rapid replay cancels hiding the new run
    schedule(function () {
      refs.overlay.hidden = true;
      refs.overlay.classList.remove("is-exiting");
      refs.overlay.dataset.state = "idle";
    }, 560);
  }

  // Allow pressing Escape to skip the intro at any moment
  function onKeyDown(e) {
    if (e.key === "Escape" && isRunning) {
      e.preventDefault();
      finishIntro();
    }
  }

  function bindControls() {
    var refs = getRefs();
    if (refs.skipBtn && !refs.skipBtn.dataset.bound) {
      refs.skipBtn.dataset.bound = "true";
      refs.skipBtn.addEventListener("click", function () {
        finishIntro();
      });
    }
    if (!keyHandlerBound) {
      keyHandlerBound = true;
      document.addEventListener("keydown", onKeyDown);
    }
  }

  // Main entry point called by app.js (or failsafe timer)
  function play(options) {
    hasBeenStarted = true;
    var refs = getRefs();
    onCompleteCallback = options && typeof options.onComplete === "function"
      ? options.onComplete
      : null;

    if (!refs.overlay) {
      document.body.classList.remove("intro-active");
      if (typeof onCompleteCallback === "function") onCompleteCallback();
      return;
    }

    clearTimers();
    bindControls();

    overlay = refs.overlay;
    overlay.hidden = false;
    overlay.classList.remove("is-exiting");
    document.body.classList.add("intro-active");
    isRunning = true;

    // Respect OS reduced-motion setting: show clean VF mark briefly then reveal app
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      overlay.classList.add("is-ready");
      setVisualState("brand");
      schedule(finishIntro, 1100);
      return;
    }

    var cardEls = buildScene(refs);
    var firstCard = cardEls[1];
    var secondCard = cardEls[3];

    // 1) Surrounding cards drift in around the central article (0.0s -> 1.95s)
    setVisualState("cards");
    cardEls.forEach(function (el, idx) {
      schedule(function () {
        el.classList.add("is-in");
      }, 70 + idx * 50);
    });

    // 2) Magnifying lens sweeps over two cards, then centers (1.95s -> 3.35s)
    schedule(function () {
      setVisualState("sweep");
      refs.lensRig.classList.add("is-visible");

      var x1 = Math.round(Number(firstCard.dataset.tx) * 0.78);
      var y1 = Math.round(Number(firstCard.dataset.ty) * 0.72);
      refs.lensRig.style.setProperty("--lx", x1 + "px");
      refs.lensRig.style.setProperty("--ly", y1 + "px");
      refs.lensRig.style.setProperty("--ls", "0.78");
      firstCard.classList.add("is-highlighted");

      schedule(function () {
        firstCard.classList.remove("is-highlighted");
        var x2 = Math.round(Number(secondCard.dataset.tx) * 0.78);
        var y2 = Math.round(Number(secondCard.dataset.ty) * 0.72);
        refs.lensRig.style.setProperty("--lx", x2 + "px");
        refs.lensRig.style.setProperty("--ly", y2 + "px");
        secondCard.classList.add("is-highlighted-alert");

        schedule(function () {
          secondCard.classList.remove("is-highlighted-alert");
          refs.lensRig.style.setProperty("--lx", "0px");
          refs.lensRig.style.setProperty("--ly", "0px");
          refs.lensRig.style.setProperty("--ls", "1");
        }, 520);
      }, 520);
    }, 1950);

    // 3) Key phrases highlight inside the magnified glass lens (3.35s -> 4.85s)
    schedule(function () {
      setVisualState("magnify");
      var highlights = refs.lensClone.querySelectorAll(".vf-hl");
      highlights.forEach(function (mark, idx) {
        schedule(function () {
          mark.classList.add("is-lit");
        }, 200 + idx * 240);
      });
    }, 3350);

    // 4) Reveal the clean VF monogram and VERIFACT wordmark (4.85s -> 6.35s)
    schedule(function () {
      setVisualState("brand");
    }, 4850);

    // 5) Fade cleanly into the app
    schedule(finishIntro, 6350);
  }

  function replay() {
    play({ onComplete: function () {} });
  }

  // Expose public API for app.js
  window.VeriFactIntro = {
    play: play,
    skip: finishIntro,
    replay: replay
  };

  // Failsafe: bind Skip button immediately and auto-start if app.js fails to invoke play()
  function attachFailsafe() {
    bindControls();
    setTimeout(function () {
      if (!hasBeenStarted) {
        play({
          onComplete: function () {
            var entry = document.getElementById("entry-screen");
            if (entry) entry.hidden = false;
          }
        });
      }
    }, 400);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attachFailsafe);
  } else {
    attachFailsafe();
  }
})();
