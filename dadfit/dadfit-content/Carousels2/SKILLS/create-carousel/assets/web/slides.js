/* DadFit slide renderer. One code path for the preview page and the PNG export.
 *
 * renderSlide(host, data, slideIndex, opts) -> Promise<{warnings: string[]}>
 *   data = { folder, script, manifest }   (from /api/carousel/<folder>)
 *   opts = { mode: "ig" | "x", xIndex: 1..4 }
 *
 * Inline markup in any text field:
 *   *italic*   -> serif italic payoff (Green Ink in headlines)
 *   **bold**   -> bold
 *   ~~text~~   -> struck through, Graphite
 *   [text]     -> green highlighter box (Ink text)
 */
(function () {
  const CANVAS_W = 1080, CANVAS_H = 1350;

  function esc(s) {
    return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function md(s) {
    return esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.+?)\*/g, "<em>$1</em>")
      .replace(/~~(.+?)~~/g, "<s>$1</s>")
      .replace(/\[(.+?)\]/g, '<span class="box">$1</span>');
  }
  const el = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  };
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  const arr = (x) => (x == null ? [] : Array.isArray(x) ? x : [x]);

  function defaultBg(layout) {
    return ["rehook", "breath"].includes(layout) ? "deep" : "paper";
  }

  function selectedVariant(data, sid) {
    const e = (data.manifest && data.manifest.slides || {})[sid];
    if (!e || !e.variants || !e.variants.length) return null;
    return e.variants[Math.min(e.selected || 0, e.variants.length - 1)];
  }

  // ---------- layouts: each returns the text block element(s) ----------
  const L = {};

  L.cover = (s, ctx) => {
    const t = el("div", "text" + (s.align === "center" ? " center" : ""));
    if (s.setup) t.appendChild(el("div", "setup", md(s.setup)));
    const h = el("div", "cover-h");
    if (s.size) h.style.fontSize = s.size + "px";
    arr(s.lines).forEach((line) => {
      const ln = el("span", "line" + (/\[.+\]/.test(line) ? " has-box" : ""), md(line));
      h.appendChild(ln);
    });
    t.appendChild(h);
    if (s.promise) t.appendChild(el("div", "promise", md(s.promise)));
    t.appendChild(el("div", "byline", esc(s.byline || "BY RAGHU AT DADFIT")));
    ctx.textLimit = 760;
    ctx.fit = { el: h, min: 104, step: 4 };
    // textAt "bottom": the sketch fills the top and the text block sits at the bottom, ending at y=1200
    // (inside the centre square, brand kit §11). The fit above still caps the text block at 600 px.
    if (s.textAt === "bottom") ctx.anchorBottom = 1200;
    return t;
  };

  L.rehook = (s) => {
    const t = el("div", "text rehook");
    t.style.top = (s.top || 200) + "px";
    if (s.kicker) t.appendChild(kicker(s.kicker));
    t.appendChild(el("div", "rehook-h", md(s.headline)));
    const c = el("div", "copy");
    arr(s.body).forEach((p) => c.appendChild(el("p", null, md(p))));
    t.appendChild(c);
    if (s.closer) t.appendChild(el("div", "closer", md(s.closer)));
    return t;
  };

  L.body = (s, ctx) => {
    const t = el("div", "text");
    if (s.kicker) t.appendChild(kicker(s.kicker));
    t.appendChild(el("div", "serif-h", md(s.headline)));
    t.appendChild(el("div", "rule"));
    const c = el("div", "copy");
    arr(s.body).forEach((p) => c.appendChild(el("p", null, md(p))));
    t.appendChild(c);
    if (s.closer) t.appendChild(el("div", "closer", md(s.closer)));
    ctx.footer = true;
    return t;
  };

  L.breath = (s, ctx) => {
    const w = el("div", "breath-wrap");
    w.appendChild(el("div", "breath-t", md(s.text)));
    if (s.sub) w.appendChild(el("div", "breath-sub", md(s.sub)));
    ctx.footer = true;
    return w;
  };

  L.contrast = (s, ctx) => {
    const t = el("div", "text");
    if (s.kicker) t.appendChild(kicker(s.kicker));
    if (s.headline) {
      t.appendChild(el("div", "serif-h", md(s.headline)));
      t.appendChild(el("div", "rule"));
    }
    const card = el("div", "card");
    if (s.pairs) {
      s.pairs.forEach((p) => {
        const row = el("div", "pair");
        row.appendChild(el("div", "bad", `<span class="mark-x">✕</span><span class="t">${md(p.bad)}</span>`));
        row.appendChild(el("div", "good", `<span class="mark-ok">✓</span><span>${md(p.good)}</span>`));
        card.appendChild(row);
      });
    } else {
      const cols = el("div", "cols");
      const bad = el("div", "col bad");
      bad.appendChild(el("div", "col-label bad", `<span class="mark-x">✕</span>${esc((s.bad || {}).label || "MYTH")}`));
      arr((s.bad || {}).items).forEach((i) => bad.appendChild(el("p", null, md(i))));
      const good = el("div", "col good");
      good.appendChild(el("div", "col-label", `<span class="mark-ok">✓</span>${esc((s.good || {}).label || "TRUTH")}`));
      arr((s.good || {}).items).forEach((i) => good.appendChild(el("p", null, md(i))));
      cols.append(bad, good);
      card.appendChild(cols);
    }
    t.appendChild(card);
    if (s.closer) {
      const c = el("div", "closer", md(s.closer));
      c.style.marginTop = "34px";
      t.appendChild(c);
    }
    ctx.footer = true;
    return t;
  };

  L.stat = (s, ctx) => {
    const t = el("div", "text");
    if (s.kicker) t.appendChild(kicker(s.kicker));
    if (s.headline) {
      t.appendChild(el("div", "serif-h", md(s.headline)));
      t.appendChild(el("div", "rule"));
    }
    const n = el("div", "stat-num" + (s.after ? " after" : ""),
      `<span class="n">${esc(s.number)}${s.circle !== false ? roughCircle() : ""}</span>` + (s.unit ? `<span class="unit">${esc(s.unit)}</span>` : ""));
    t.appendChild(n);
    if (s.line) t.appendChild(el("div", "stat-line", md(s.line)));
    if (s.closer) t.appendChild(el("div", "closer", md(s.closer)));
    if (s.source) t.appendChild(el("div", "source", "Source: " + md(s.source)));
    ctx.footer = true;
    return t;
  };

  L.recap = (s, ctx) => {
    const t = el("div", "text");
    if (s.kicker) t.appendChild(kicker(s.kicker));
    if (s.headline) {
      t.appendChild(el("div", "serif-h", md(s.headline)));
      t.appendChild(el("div", "rule"));
    }
    const card = el("div", "card");
    const style = s.style || "checklist";
    const items = arr(s.items);
    if (style === "chain") {
      const ch = el("div", "chain");
      items.forEach((it, i) => {
        const last = i === items.length - 1;
        ch.appendChild(el("span", null, last && !/\[/.test(it) ? `<span class="box">${esc(it)}</span>` : md(it)));
        if (!last) ch.appendChild(el("span", "arrow", "→"));
      });
      card.appendChild(ch);
    } else if (style === "table") {
      const tb = el("table", "tbl");
      const tbl = s.table || {};
      if (tbl.cols) tb.appendChild(el("tr", null, tbl.cols.map((c) => `<th>${esc(c)}</th>`).join("")));
      arr(tbl.rows).forEach((r) => tb.appendChild(el("tr", null, r.map((c) => `<td>${md(c)}</td>`).join(""))));
      card.appendChild(tb);
    } else {
      items.forEach((it, i) => {
        const last = i === items.length - 1;
        card.appendChild(el("div", "check" + (last ? " last" : ""), `<span class="mark-ok">✓</span><span>${md(it)}</span>`));
      });
    }
    t.appendChild(card);
    if (s.closer) {
      const c = el("div", "closer", md(s.closer));
      c.style.marginTop = "34px";
      t.appendChild(c);
    }
    ctx.footer = true;
    return t;
  };

  // Real before/after photos (brand kit §8.6). Photos are imported with
  //   generate_images.py <c> --import photo.jpg --slides <id>-before --photo
  // and referenced here by that id. Both are fitted to the same box height, bottom-aligned.
  L.beforeafter = (s, ctx) => {
    const t = el("div", "text");
    if (s.kicker) t.appendChild(kicker(s.kicker));
    if (s.headline) {
      t.appendChild(el("div", "serif-h", md(s.headline)));
      t.appendChild(el("div", "rule"));
    }
    // One shared scale: both people are fitted to the same height so they read at the
    // same size; column widths follow each pose. Fits the 920px text width.
    const row = el("div", "ba-row");
    const rowW = 920, gap = 48, maxH = s.photoHeight || 580;
    const sides = ["before", "after"].map((side) => {
      const d = s[side] || {};
      const v = selectedVariant(ctx.data, d.photo);
      const bb = v ? v.bbox : [0, 0, 3, 4];
      return { side, d, v, bw: bb[2] - bb[0], bh: bb[3] - bb[1], bb };
    });
    const aspect = sides.reduce((a, x) => a + (x.bw / x.bh) * (x.d.scale || 1), 0);
    const H = Math.min(maxH, (rowW - gap) / aspect);
    row.style.gap = gap + "px";
    sides.forEach(({ side, d, v, bw, bh, bb }) => {
      const sc = (H / bh) * (d.scale || 1);
      const w = Math.round(bw * sc), h = Math.round(bh * sc);
      const col = el("div", "ba-col " + side);
      const box = el("div", "ba-photo");
      Object.assign(box.style, { width: w + "px", height: Math.round(H) + "px" });
      if (v) {
        const im = new Image();
        im.src = `/posts/${encodeURIComponent(ctx.data.folder)}/images/final/${encodeURIComponent(v.file)}`;
        Object.assign(im.style, { width: v.size[0] * sc + "px", left: -bb[0] * sc + "px", top: H - bb[3] * sc + "px" });
        box.appendChild(im);
        ctx.pending.push(im.decode().catch(() => {}));
      } else {
        box.classList.add("ba-missing");
        box.style.width = (rowW - gap) / 2 + "px";
        box.innerHTML = `<div><b>PHOTO</b>${esc(d.photo || "")}</div>`;
      }
      col.appendChild(box);
      col.appendChild(el("div", "ba-label " + side, side === "after" ? `<span class="box">${esc(d.label || "")}</span>` : esc(d.label || "")));
      row.appendChild(col);
    });
    t.appendChild(row);
    if (s.line) t.appendChild(el("div", "stat-line", md(s.line)));
    if (s.closer) t.appendChild(el("div", "closer", md(s.closer)));
    ctx.footer = true;
    return t;
  };

  L.bridge = (s, ctx) => {
    const t = el("div", "text");
    t.style.top = (s.top || 220) + "px";
    if (s.kicker) t.appendChild(kicker(s.kicker));
    t.appendChild(el("div", "bridge-h", md(s.headline)));
    if (s.body) {
      const c = el("div", "copy");
      c.style.marginTop = "34px";
      arr(s.body).forEach((p) => c.appendChild(el("p", null, md(p))));
      t.appendChild(c);
    }
    if (s.closer) t.appendChild(el("div", "closer", md(s.closer)));
    ctx.footer = true;
    return t;
  };

  L.cta = (s, ctx) => {
    const x = ctx.mode === "x" ? s.x || {} : {};
    const t = el("div", "text");
    t.appendChild(el("div", "qual", md(x.qualifier || s.qualifier)));
    t.appendChild(el("div", "action", md(x.action || s.action || "COMMENT THE WORD")));
    const kw = x.keyword !== undefined ? x.keyword : s.keyword;
    if (kw) t.appendChild(el("div", "keyword", `<span class="box">"${esc(kw)}"</span>`));
    const pr = x.promise || s.promise;
    if (pr) t.appendChild(el("div", "cta-promise", md(pr)));
    ctx.logo = true;
    return t;
  };

  function kicker(k) {
    return el("div", "kicker", esc(k));
  }

  function roughCircle() {
    return `<svg class="circle" viewBox="0 0 100 100" preserveAspectRatio="none">
      <path d="M52 6 C 80 5, 97 22, 96 49 C 95 78, 74 95, 47 94 C 20 93, 4 74, 5 49 C 6 25, 24 8, 55 9 C 66 10, 74 13, 80 17"
        fill="none" stroke="#34C363" stroke-width="2.2" stroke-linecap="round" vector-effect="non-scaling-stroke"
        style="stroke-width:7px"/></svg>`;
  }

  // ---------- image placement ----------
  function placeArt(slideEl, s, data, region, ctx) {
    const img = s.image || {};
    const v = selectedVariant(data, s.id);
    const scaleK = img.scale || 1;
    if (!v) {
      if (!img.prompt) return null;
      const ph = el("div", "placeholder", `<div><b>SKETCH, SLIDE ${esc(s.id)}</b>${esc(img.prompt).slice(0, 220)}…</div>`);
      const top = ctx.overlap ? region.textBottom + 40 : region.top;
      const h = Math.max(120, region.bottom - top);
      Object.assign(ph.style, { left: "140px", width: "800px", top: top + "px", height: h + "px" });
      slideEl.appendChild(ph);
      return Promise.resolve();
    }
    const [iw, ih] = v.size;
    const [x0, y0, x1, y1] = v.bbox;
    const bw = x1 - x0, bh = y1 - y0;
    const availH = Math.max(80, region.bottom - region.top);
    let sc = (Math.min(availH, region.maxH || availH) / bh) * scaleK;
    if (bw * sc > (img.maxW || 1000)) sc = (img.maxW || 1000) / bw;
    const cx = CANVAS_W / 2 + (img.x || 0);
    const left = cx - (x0 + bw / 2) * sc;
    const top = region.bottom - y1 * sc + (img.y || 0);
    const wrap = el("div", "art" + (ctx.overlap ? " over" : ""));
    Object.assign(wrap.style, { left: left + "px", top: top + "px", width: iw * sc + "px", height: ih * sc + "px" });
    const base = `/posts/${encodeURIComponent(data.folder)}/images/final/`;
    if (ctx.overlap) {
      const fill = el("div", "fill");
      const bg = getComputedStyle(slideEl).backgroundColor;
      fill.style.background = bg;
      const mu = `url("${base}${encodeURIComponent(v.mask)}")`;
      fill.style.webkitMaskImage = mu;
      fill.style.maskImage = mu;
      wrap.appendChild(fill);
    }
    const im = new Image();
    im.src = base + encodeURIComponent(v.file);
    wrap.appendChild(im);
    slideEl.appendChild(wrap);
    ctx.artTop = top + y0 * sc;
    return im.decode().catch(() => {});
  }

  // ---------- main ----------
  async function renderSlide(host, data, idx, opts = {}) {
    const script = data.script;
    const slides = script.slides;
    const s = slides[idx];
    const mode = opts.mode || "ig";
    const warnings = [];
    const ctx = { mode, data, pending: [], footer: false, logo: false, textLimit: 1230, overlap: false };

    const slideEl = el("div", `slide layout-${s.layout} bg-${s.bg || defaultBg(s.layout)}`);
    host.innerHTML = "";
    host.appendChild(slideEl);

    // page counter only, top-right (no issue number or type label on the slide: decided 2026-12-12)
    const count = mode === "x" ? `${opts.xIndex || 1} / 4` : `${pad(idx + 1)} / ${pad(slides.length)}`;
    const meta = el("div", "meta", `<span></span><span class="count">${count}</span>`);
    slideEl.appendChild(meta);
    if (script.progress && mode !== "x") {
      const pb = el("div", "progress");
      pb.style.width = ((idx + 1) / slides.length) * 100 + "%";
      slideEl.appendChild(pb);
    }

    const build = L[s.layout];
    if (!build) {
      slideEl.appendChild(el("div", "text", `Unknown layout "${esc(s.layout)}"`));
      return { warnings: [`slide ${s.id}: unknown layout ${s.layout}`] };
    }
    const textEl = build(s, ctx);
    const imagePos = (s.image && s.image.position) || "bottom";
    slideEl.appendChild(textEl);
    if (ctx.footer) slideEl.appendChild(el("div", "footer", "dadfit.in"));
    if (ctx.logo) {
      // CTA sign-off: the site wordmark recoloured for paper (DAD in Ink, FIT in green), no tile
      const lt = el("div", "logo-mark", '<img src="/assets/web/logo-ink.svg" alt="DadFit">');
      slideEl.appendChild(lt);
    }

    await document.fonts.ready;

    // cover: shrink the headline until the text block ends by y≈760 (brand kit §5.1)
    if (ctx.fit) {
      let fs = parseFloat(getComputedStyle(ctx.fit.el).fontSize);
      while (textEl.offsetTop + textEl.offsetHeight > ctx.textLimit && fs > ctx.fit.min) {
        fs -= ctx.fit.step;
        ctx.fit.el.style.fontSize = fs + "px";
      }
    }
    if (ctx.anchorBottom) {
      textEl.style.top = ctx.anchorBottom - textEl.offsetHeight + "px";
      slideEl.classList.add("text-bottom");
    }

    const hasArt = s.image && (s.image.prompt || selectedVariant(data, s.id));
    let pending = Promise.resolve();
    if (hasArt) {
      const splat = new Image();
      splat.className = "splat";
      splat.src = "/assets/web/splatter.png";
      slideEl.insertBefore(splat, slideEl.firstChild);
      pending = splat.decode().catch(() => {});

      const bottomLimit = ctx.logo ? 1250 : ctx.footer ? 1230 : 1270;
      let region;
      if (ctx.anchorBottom) {
        region = { top: 150, bottom: textEl.offsetTop - 30, maxH: s.image.maxH || 640 };
      } else if (imagePos === "top") {
        const h = s.image.height || 500;
        region = { top: 140, bottom: 140 + h };
        textEl.style.top = 140 + h + 40 + "px";
      } else {
        const textBottom = textEl.offsetTop + textEl.offsetHeight;
        let top = textBottom + (s.layout === "cover" ? 24 : 40);
        if (s.layout === "cover" && s.image.overlapPx) {
          // overlap trick (§5.1): the subject's silhouette rises over the text by overlapPx and is
          // drawn opaque on top of it. Use only when the subject's top is narrow; check visually.
          top = textBottom - s.image.overlapPx;
          ctx.overlap = true;
        }
        region = { top, bottom: bottomLimit, textBottom, maxH: s.image.maxH || (s.layout === "cover" ? 640 : 560) };
      }
      if (region.bottom - region.top < 260) warnings.push(`slide ${s.id}: only ${Math.round(region.bottom - region.top)}px left for the sketch — cut text or drop the image`);
      pending = Promise.all([pending, placeArt(slideEl, s, data, region, ctx)]);
    }

    await pending;
    await Promise.all(ctx.pending);

    // QA measurements (brand kit §3, §11)
    const sb = slideEl.getBoundingClientRect();
    const scale = sb.width / CANVAS_W || 1;
    const kids = textEl.children.length ? [...textEl.children] : [textEl];
    const textBottom = Math.max(...kids.map((k) => (k.getBoundingClientRect().bottom - sb.top) / scale));
    if (s.layout === "cover" && !ctx.anchorBottom && textBottom > 770) warnings.push(`cover text ends at y=${Math.round(textBottom)} (limit ≈760): shorten the hook or drop the promise line`);
    if (textBottom > 1235) warnings.push(`slide ${s.id}: text runs to y=${Math.round(textBottom)}, past the footer`);
    const boxes = textEl.querySelectorAll(".box").length;
    if (s.layout === "cover" && boxes !== 1) warnings.push(`cover has ${boxes} green boxes (needs exactly 1)`);
    return { warnings, el: slideEl };
  }

  function altText(script, idx, mode) {
    const s = script.slides[idx];
    const strip = (t) => String(t || "").replace(/\*\*|\*|~~|\[|\]/g, "");
    const parts = [];
    const push = (x) => arr(x).forEach((y) => y && parts.push(strip(y)));
    if (s.layout === "cover") { push(s.setup); push(arr(s.lines).join(" ")); push(s.promise); }
    else if (s.layout === "cta") {
      const x = mode === "x" ? s.x || {} : {};
      push(x.qualifier || s.qualifier); push(x.action || s.action || "COMMENT THE WORD");
      const kw = x.keyword !== undefined ? x.keyword : s.keyword; if (kw) push(`"${kw}"`); push(x.promise || s.promise);
    } else if (s.layout === "contrast") {
      push(s.kicker); push(s.headline);
      if (s.pairs) s.pairs.forEach((p) => push(`Not: ${strip(p.bad)}. Instead: ${strip(p.good)}.`));
      else { push(`${(s.bad || {}).label || "Myth"}: ${arr((s.bad || {}).items).map(strip).join("; ")}`); push(`${(s.good || {}).label || "Truth"}: ${arr((s.good || {}).items).map(strip).join("; ")}`); }
      push(s.closer);
    } else if (s.layout === "recap") {
      push(s.kicker); push(s.headline);
      if (s.style === "table" && s.table) arr(s.table.rows).forEach((r) => push(r.map(strip).join(", ")));
      else push(arr(s.items).join(s.style === "chain" ? ", then " : "; "));
      push(s.closer);
    } else if (s.layout === "stat") { push(s.kicker); push(s.headline); push(`${s.number}${s.unit ? " " + s.unit : ""}`); push(s.line); push(s.closer); }
    else if (s.layout === "breath") { push(s.text); push(s.sub); }
    else if (s.layout === "beforeafter") {
      push(s.kicker); push(s.headline);
      push(s.line); push(s.closer);
      push(s.alt ? `Photos: ${s.alt}` : `Photos: ${(s.before || {}).label || "before"} and ${(s.after || {}).label || "after"}`);
    }
    else { push(s.kicker); push(s.headline); push(s.body); push(s.closer); }
    let out = parts.join(". ").replace(/\.\.+/g, ".").replace(/([?!:…])\./g, "$1");
    if (s.image && s.image.alt) out += ` Illustration: ${s.image.alt}`;
    return out;
  }

  window.DadFit = { renderSlide, altText, md, esc, selectedVariant };
})();
