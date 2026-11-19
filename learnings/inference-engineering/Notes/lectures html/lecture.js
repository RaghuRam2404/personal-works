(function () {
  "use strict";
  var body = document.body;
  var tocBtn = document.querySelector(".toc-btn");
  var scrim = document.querySelector(".scrim");
  var toc = document.getElementById("toc");
  var current = document.querySelector(".topbar-current");
  var bar = document.querySelector(".progress-bar");
  var toTop = document.querySelector(".to-top");
  var wide = window.matchMedia("(min-width: 1180px)");

  /* ---------- contents drawer (phone / tablet) */
  function setToc(open) {
    body.classList.toggle("toc-open", open);
    if (tocBtn) tocBtn.setAttribute("aria-expanded", String(open));
    if (scrim) scrim.hidden = !open;
  }
  if (tocBtn) tocBtn.addEventListener("click", function () { setToc(!body.classList.contains("toc-open")); });
  if (scrim) scrim.addEventListener("click", function () { setToc(false); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") setToc(false); });
  if (toc) toc.addEventListener("click", function (e) {
    if (e.target.closest("a") && !wide.matches) setToc(false);
  });

  /* ---------- scroll spy + progress */
  var parts = Array.prototype.slice.call(document.querySelectorAll("section.part"));
  var subs = Array.prototype.slice.call(document.querySelectorAll("section.part h3[id]"));
  var tocParts = {};
  document.querySelectorAll(".toc-part > a").forEach(function (a) { tocParts[a.getAttribute("href").slice(1)] = a.parentNode; });
  var tocSubs = {};
  document.querySelectorAll(".toc-sub a").forEach(function (a) { tocSubs[a.getAttribute("href").slice(1)] = a; });
  var activePart = null, activeSub = null, ticking = false;

  function lastAbove(list, y) {
    var found = null;
    for (var i = 0; i < list.length; i++) { if (list[i].getBoundingClientRect().top <= y) found = list[i]; else break; }
    return found;
  }
  function update() {
    ticking = false;
    var doc = document.documentElement;
    var max = doc.scrollHeight - window.innerHeight;
    if (bar) bar.style.width = (max > 0 ? Math.min(100, (window.scrollY / max) * 100) : 0) + "%";
    if (toTop) toTop.hidden = window.scrollY < 800;

    var y = 120;
    var part = lastAbove(parts, y);
    var pid = part ? part.id : null;
    if (pid !== activePart) {
      if (activePart && tocParts[activePart]) tocParts[activePart].classList.remove("active");
      if (pid && tocParts[pid]) {
        tocParts[pid].classList.add("active");
        if (wide.matches) {
          var li = tocParts[pid], box = toc.getBoundingClientRect(), r = li.getBoundingClientRect();
          if (r.top < box.top || r.bottom > box.bottom) toc.scrollTop += r.top - box.top - 80;
        }
      }
      activePart = pid;
      if (current) {
        var h2 = part ? part.querySelector(".part-head h2") : null;
        var k = part ? part.querySelector(".part-kicker") : null;
        current.textContent = h2 ? (k ? k.textContent + " · " : "") + h2.textContent : "";
      }
    }
    var sub = lastAbove(subs, y);
    if (sub && part && !part.contains(sub)) sub = null;
    var sid = sub ? sub.id : null;
    if (sid !== activeSub) {
      if (activeSub && tocSubs[activeSub]) tocSubs[activeSub].classList.remove("active");
      if (sid && tocSubs[sid]) tocSubs[sid].classList.add("active");
      activeSub = sid;
    }
  }
  window.addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  window.addEventListener("resize", update);
  update();
  if (toTop) toTop.addEventListener("click", function () { window.scrollTo({ top: 0 }); });

  /* ---------- Q&A: show / hide all in a refresher */
  function syncRevealButton(box) {
    var btn = box.querySelector(".reveal-all");
    if (!btn) return;
    var all = box.querySelectorAll("details.qa"), open = box.querySelectorAll("details.qa[open]");
    btn.textContent = open.length === all.length ? "Hide all" : "Show all";
  }
  document.querySelectorAll(".refresher").forEach(function (box) {
    var btn = box.querySelector(".reveal-all");
    btn.addEventListener("click", function () {
      var all = box.querySelectorAll("details.qa");
      var openAll = box.querySelectorAll("details.qa[open]").length !== all.length;
      all.forEach(function (d) { d.open = openAll; });
      syncRevealButton(box);
    });
    box.addEventListener("toggle", function () { syncRevealButton(box); }, true);
  });

  /* ---------- copy buttons */
  document.querySelectorAll(".code-block").forEach(function (block) {
    var btn = block.querySelector(".copy-btn");
    var code = block.querySelector("pre code");
    if (!btn || !code) return;
    btn.addEventListener("click", function () {
      var text = code.innerText;
      var done = function () {
        btn.textContent = "Copied"; btn.classList.add("done");
        setTimeout(function () { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1400);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else { fallback(); }
      function fallback() {
        var ta = document.createElement("textarea");
        ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (e) { btn.textContent = "Select & copy"; }
        document.body.removeChild(ta);
      }
    });
  });

  /* ---------- math (KaTeX from CDN; raw TeX stays readable if offline) */
  function renderMath() {
    var nodes = document.querySelectorAll(".math");
    if (!window.katex) { nodes.forEach(function (n) { n.classList.add("raw"); }); return; }
    nodes.forEach(function (n) {
      try {
        window.katex.render(n.textContent, n, { displayMode: n.dataset.display === "1", throwOnError: false, strict: "ignore" });
      } catch (e) { n.classList.add("raw"); }
    });
  }
  if (window.katex) renderMath();
  else window.addEventListener("load", renderMath);

  /* ---------- print: open every answer */
  window.addEventListener("beforeprint", function () {
    document.querySelectorAll("details.qa").forEach(function (d) { d.dataset.wasOpen = d.open ? "1" : ""; d.open = true; });
  });
  window.addEventListener("afterprint", function () {
    document.querySelectorAll("details.qa").forEach(function (d) { d.open = d.dataset.wasOpen === "1"; });
  });
})();
