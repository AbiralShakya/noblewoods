// Very Large Scale Rooflines — Interactive Inline SVG Figures
// Every <figure class="fig" data-fig="name"> mounts into its .fig-stage container.
// Uses the monograph's semantic color tokens (--c-hbm, --c-bus, --c-sram, --c-mxu,
// --c-vpu, --c-bg, --c-pos, --c-neg) consistently across SVGs and KaTeX readouts.

(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var C = {
    hbm: "var(--c-hbm)",
    bus: "var(--c-bus)",
    sram: "var(--c-sram)",
    mxu: "var(--c-mxu)",
    vpu: "var(--c-vpu)",
    bg: "var(--c-bg)",
    pos: "var(--c-pos)",
    neg: "var(--c-neg)",
    ink: "var(--ink)",
    muted: "var(--ink-muted)",
    faint: "var(--ink-faint)",
    rule: "var(--rule)",
    warm: "var(--c-warm)",
    paper: "var(--bg)"
  };

  function appendAny(node, child) {
    if (child == null) return;
    if (Array.isArray(child)) {
      for (var i = 0; i < child.length; i++) appendAny(node, child[i]);
    } else {
      node.append(child);
    }
  }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === "className") node.className = attrs[k];
        else if (k === "textContent") node.textContent = attrs[k];
        else if (k === "style" && typeof attrs[k] === "string") node.setAttribute("style", attrs[k]);
        else if (k.indexOf("on") === 0 && typeof attrs[k] === "function") node[k] = attrs[k];
        else node.setAttribute(k, attrs[k]);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      appendAny(node, arguments[i]);
    }
    return node;
  }

  function svg(tag, attrs, txt) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, attrs[k]);
      });
    }
    if (txt != null) node.textContent = txt;
    return node;
  }

  function eqBox(htmlEq, subText) {
    var wrap = el("div", { className: "fig-readout" });
    var m = el("div", { className: "r-eq" });
    m.innerHTML = htmlEq;
    wrap.appendChild(m);
    if (subText) {
      wrap.appendChild(el("div", { className: "r-muted", style: "margin-top:4px;font-size:12.5px", textContent: subText }));
    }
    return wrap;
  }

  function cSpan(cls, html) {
    return "<span class=\"" + cls + "\" style=\"font-weight:600\">" + html + "</span>";
  }

  function slider(label, min, max, step, val, fmt, onChange) {
    var out = el("output", { textContent: fmt(val) });
    var inp = el("input", { type: "range", min: min, max: max, step: step, value: val, "aria-label": label });
    inp.oninput = function () {
      var v = parseFloat(inp.value);
      out.textContent = fmt(v);
      onChange(v);
    };
    return el("label", { className: "fig-slider" }, el("span", { textContent: label }), inp, out);
  }

  function seg(label, opts, value, onChange) {
    var grp = el("div", { className: "fig-seg", role: "group", "aria-label": label });
    opts.forEach(function (pair) {
      var v = pair[0], txt = pair[1];
      var b = el("button", { type: "button", textContent: txt });
      b.setAttribute("aria-pressed", String(v === value));
      b.onclick = function () {
        grp.querySelectorAll("button").forEach(function (x) {
          x.setAttribute("aria-pressed", String(x === b));
        });
        onChange(v);
      };
      grp.appendChild(b);
    });
    return grp;
  }

  function legend(items) {
    return el("div", { className: "fig-legend" }, items.map(function (it) {
      var sw = el("i", { className: it[2] ? "dot" : "" });
      sw.style.background = it[1];
      return el("span", {}, sw, it[0]);
    }));
  }

  function hbars(rows, maxVal, fmt) {
    var d = el("div", { className: "fig-bars" });
    rows.forEach(function (r) {
      var name = r[0], val = r[1], col = r[2] || C.sram;
      var fill = el("span", { className: "b-fill" });
      fill.style.width = Math.max(0.5, (100 * val) / maxVal) + "%";
      fill.style.background = col;
      d.append(
        el("span", { className: "b-lbl", textContent: name }),
        el("div", { className: "b-track" }, fill),
        el("span", { className: "b-val", textContent: fmt(val) })
      );
    });
    return d;
  }

  function niceMax(m) {
    if (m <= 0) return 1;
    var p = Math.pow(10, Math.floor(Math.log10(m)));
    var r = m / p;
    var f = r <= 1 ? 1 : r <= 2 ? 2 : r <= 2.5 ? 2.5 : r <= 5 ? 5 : 10;
    return f * p;
  }

  function mount(host, buildControls, renderBody) {
    var body = el("div");
    function redraw() {
      body.innerHTML = "";
      var kids = renderBody();
      kids.forEach(function (k) { if (k) body.appendChild(k); });
      if (window.VLSR && window.VLSR.scheduleSidenotes) window.VLSR.scheduleSidenotes();
    }
    var ctrls = buildControls(redraw);
    if (ctrls && ctrls.length) {
      var bar = el("div", { className: "fig-controls" });
      ctrls.forEach(function (c) { if (c) bar.appendChild(c); });
      host.appendChild(bar);
    }
    host.appendChild(body);
    redraw();
  }

  function fmtInt(v) { return Math.round(v).toLocaleString(); }
  function fmtPct(v) { return Math.round(v) + "%"; }

  var FIGS = {};

  // =========================================================================
  // 1. TOY MACHINE CYCLE STEPPER
  // =========================================================================
  FIGS.toy = function (host) {
    var B = 1, cyc = 2, timer = null;
    function totalCyc() { return Math.max(4, 2 * B); }

    mount(host, function (go) {
      var playBtn = el("button", { type: "button", className: "fig-btn", textContent: "Play" });
      function stop() {
        if (timer) clearInterval(timer);
        timer = null;
        playBtn.textContent = "Play";
      }
      playBtn.onclick = function () {
        if (timer) return stop();
        if (cyc >= totalCyc()) cyc = 0;
        playBtn.textContent = "Pause";
        timer = setInterval(function () {
          cyc = Math.min(totalCyc(), cyc + 1);
          go();
          if (cyc >= totalCyc()) stop();
        }, 650);
      };
      var stepBtn = el("button", {
        type: "button", className: "fig-btn", textContent: "Next cycle",
        onclick: function () { stop(); cyc = cyc >= totalCyc() ? 0 : cyc + 1; go(); }
      });
      return [
        slider("Users B", 1, 8, 1, B, fmtInt, function (v) { B = v; cyc = Math.min(cyc, totalCyc()); go(); }),
        playBtn,
        stepBtn
      ];
    }, function () {
      var n = totalCyc();
      var W = 680, H = 286;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Toy chip moving 16 weights from memory to 8 multipliers" });

      var got = Math.round((16 * cyc) / n);
      var prev = Math.round((16 * Math.max(0, cyc - 1)) / n);
      var activeMult = (16 * B) / n;
      var mbu = (16 / n) / 4;
      var mfu = activeMult / 8;

      // Left: 4x4 weight matrix in memory
      s.appendChild(svg("text", { x: 102, y: 18, "text-anchor": "middle", "font-weight": "600", fill: C.hbm }, "Memory (4 B/cycle)"));
      for (var i = 0; i < 16; i++) {
        var r = Math.floor(i / 4), c = i % 4;
        var fill = i < prev ? "color-mix(in srgb, var(--c-hbm) 20%, transparent)" : i < got ? C.hbm : "transparent";
        var stroke = i < got ? C.hbm : C.faint;
        s.appendChild(svg("rect", {
          x: 44 + c * 29, y: 30 + r * 29, width: 24, height: 24, rx: 3,
          fill: fill, stroke: stroke, "stroke-width": 1.1
        }));
      }
      s.appendChild(svg("text", { x: 102, y: 162, "text-anchor": "middle", class: "muted" }, "16 weights (1 B each)"));

      // Arrow across boundary
      s.appendChild(svg("line", { x1: 176, y1: 86, x2: 394, y2: 86, class: "arrow-line" }));
      s.appendChild(svg("text", { x: 285, y: 74, "text-anchor": "middle", class: "muted" },
        cyc ? ("cycle " + cyc + " of " + n + ": " + (got - prev) + " weight" + (got - prev === 1 ? "" : "s") + " arrive") : "idle before cycle 1"));
      s.appendChild(svg("text", { x: 285, y: 106, "text-anchor": "middle", class: "muted" },
        "each byte used " + B + "×"));

      // Right: 8 multipliers
      s.appendChild(svg("text", { x: 518, y: 18, "text-anchor": "middle", "font-weight": "600", fill: C.mxu }, "8 Multipliers"));
      for (var j = 0; j < 8; j++) {
        var mr = Math.floor(j / 4), mc = j % 4;
        var busy = cyc > 0 && j < activeMult;
        s.appendChild(svg("rect", {
          x: 440 + mc * 40, y: 46 + mr * 42, width: 32, height: 32, rx: 3.5,
          fill: busy ? C.mxu : "transparent",
          stroke: busy ? C.mxu : C.faint, "stroke-width": 1.1
        }));
        if (busy) {
          s.appendChild(svg("text", { x: 456 + mc * 40, y: 66 + mr * 42, "text-anchor": "middle", fill: "#fff", "font-size": "11" }, "×"));
        }
      }
      s.appendChild(svg("text", { x: 518, y: 162, "text-anchor": "middle", class: "muted" },
        cyc ? (activeMult + " of 8 active") : "0 of 8 active"));

      // Bottom: per-cycle utilization strips
      var x0 = 112, cw = Math.min(58, (W - x0 - 24) / n);
      [
        ["Memory", mbu, C.hbm, 188],
        ["Multipliers", mfu, C.mxu, 224]
      ].forEach(function (row) {
        s.appendChild(svg("text", { x: x0 - 12, y: row[3] + 17, "text-anchor": "end", class: "muted" }, row[0]));
        for (var t = 0; t < n; t++) {
          var bx = x0 + t * cw;
          s.appendChild(svg("rect", { x: bx, y: row[3], width: cw - 4, height: 24, rx: 2.5, fill: "none", stroke: C.rule }));
          s.appendChild(svg("rect", {
            x: bx, y: row[3] + 24 * (1 - row[1]), width: cw - 4, height: 24 * row[1], rx: 2,
            fill: row[2], opacity: t < cyc ? 0.92 : 0.2
          }));
        }
      });
      for (var t = 0; t < n; t++) {
        s.appendChild(svg("text", { x: x0 + t * cw + (cw - 4) / 2, y: 266, "text-anchor": "middle", class: "muted" }, String(t + 1)));
      }
      s.appendChild(svg("text", { x: x0 + (n * cw) / 2, y: 282, "text-anchor": "middle", class: "muted" }, "cycle"));

      var eq = cSpan("c-hbm", "<i>t</i><sub>mem</sub> = 16 / 4 = 4")
        + " &nbsp;&nbsp;·&nbsp;&nbsp; " + cSpan("c-mxu", "<i>t</i><sub>comp</sub> = 16 · " + B + " / 8 = " + (2 * B))
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>t</i> = max(4, " + (2 * B) + ") = <strong>" + n + " cycles</strong>";
      var sub = "MBU = " + fmtPct(100 * mbu) + "   ·   MFU = " + fmtPct(100 * mfu) + "   ·   " + (n / B).toFixed(2) + " cycles per user";
      return [s, eqBox(eq, sub)];
    });
  };

  // =========================================================================
  // 2. ROOFLINE CONSTRUCTOR
  // =========================================================================
  FIGS.roofline = function (host) {
    var B = 1, beta = 4, pi = 8;
    var redrawRef = null;
    var ctrlRefs = {};

    function rfSlider(key, labelHtml, ariaLabel, tone, min, max, step, val, fmt, onChange) {
      var out = el("output", { className: "rf-ctrl-val", textContent: fmt(val) });
      var inp = el("input", {
        type: "range", className: "rf-range",
        min: min, max: max, step: step, value: val, "aria-label": ariaLabel
      });
      function paintTrack(v) {
        var pct = ((v - min) / (max - min)) * 100;
        inp.style.background = "linear-gradient(to right, var(--rf-accent) 0%, var(--rf-accent) " + pct + "%, var(--rule-strong) " + pct + "%, var(--rule-strong) 100%)";
      }
      paintTrack(val);
      inp.oninput = function () {
        var v = parseFloat(inp.value);
        out.textContent = fmt(v);
        paintTrack(v);
        onChange(v);
      };
      ctrlRefs[key] = function (v) {
        inp.value = v;
        out.textContent = fmt(v);
        paintTrack(v);
      };
      var lbl = el("span", { className: "rf-ctrl-lbl" });
      lbl.innerHTML = labelHtml;
      var head = el("div", { className: "rf-ctrl-head" }, lbl, out);
      return el("label", { className: "rf-ctrl" + (tone ? " " + tone : "") }, head, inp);
    }

    function setB(v) {
      B = v;
      if (ctrlRefs.B) ctrlRefs.B(v);
      if (redrawRef) redrawRef();
    }

    function resetDefaults() {
      B = 1; beta = 4; pi = 8;
      if (ctrlRefs.B) ctrlRefs.B(B);
      if (ctrlRefs.beta) ctrlRefs.beta(beta);
      if (ctrlRefs.pi) ctrlRefs.pi(pi);
      if (redrawRef) redrawRef();
    }

    mount(host, function (go) {
      redrawRef = go;
      return [
        rfSlider("B", "Users <i>B</i>", "Users B", "", 1, 8, 1, B, fmtInt, function (v) { B = v; go(); }),
        rfSlider("beta", "Memory <i>β</i>", "Memory bandwidth beta", "is-hbm", 1, 8, 1, beta, function (v) { return v + " B/cyc"; }, function (v) { beta = v; go(); }),
        rfSlider("pi", "Compute <i>π</i>", "Peak compute rate pi", "is-mxu", 2, 16, 2, pi, function (v) { return v + " MAC/cyc"; }, function (v) { pi = v; go(); })
      ];
    }, function () {
      var W = 680, H = 304, L = 56, R = 24, T = 30, D = 48;
      var xMax = 8.5, yMax = 16.8;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Toy chip roofline" });
      var px = function (v) { return L + (v / xMax) * (W - L - R); };
      var py = function (v) { return H - D - (v / yMax) * (H - T - D); };
      var ridge = pi / beta;
      var rate = Math.min(beta * B, pi);
      var mbu = rate / (beta * B);
      var mfu = rate / pi;
      var xRidge = Math.min(xMax, ridge);
      var yRidge = Math.min(pi, beta * xRidge);
      var isMem = beta * B < pi;
      var isComp = beta * B > pi;
      var activeCol = isMem ? C.hbm : isComp ? C.mxu : C.ink;

      // Top header: y-axis title (left) and compact inline key (right)
      s.appendChild(svg("text", { x: L, y: 15, class: "muted", "font-weight": "500" }, "Throughput (MACs / cycle)"));
      var keyY = 11;
      s.appendChild(svg("line", { x1: W - R - 282, y1: keyY, x2: W - R - 266, y2: keyY, stroke: C.hbm, "stroke-width": 2.4, "stroke-linecap": "round" }));
      s.appendChild(svg("text", { x: W - R - 261, y: keyY + 4, class: "muted" }, "Memory β·I"));
      s.appendChild(svg("line", { x1: W - R - 182, y1: keyY, x2: W - R - 166, y2: keyY, stroke: C.mxu, "stroke-width": 2.4, "stroke-linecap": "round" }));
      s.appendChild(svg("text", { x: W - R - 161, y: keyY + 4, class: "muted" }, "Compute π"));
      s.appendChild(svg("polygon", {
        points: (W - R - 82) + "," + (keyY - 4) + " " + (W - R - 78) + "," + keyY + " " + (W - R - 82) + "," + (keyY + 4) + " " + (W - R - 86) + "," + keyY,
        fill: C.paper, stroke: C.ink, "stroke-width": 1.6
      }));
      s.appendChild(svg("text", { x: W - R - 72, y: keyY + 4, class: "muted" }, "Ridge I*"));

      // Subtle shaded regimes under the roofline
      s.appendChild(svg("polygon", {
        points: px(0) + "," + py(0) + " " + px(xRidge) + "," + py(yRidge) + " " + px(xRidge) + "," + py(0),
        fill: C.hbm, "fill-opacity": 0.075
      }));
      if (ridge < xMax) {
        s.appendChild(svg("polygon", {
          points: px(ridge) + "," + py(pi) + " " + px(xMax) + "," + py(pi) + " " + px(xMax) + "," + py(0) + " " + px(ridge) + "," + py(0),
          fill: C.mxu, "fill-opacity": 0.065
        }));
      }

      // Horizontal grid lines & y-axis ticks
      for (var y = 0; y <= 16; y += 4) {
        s.appendChild(svg("line", { x1: L, y1: py(y), x2: W - R, y2: py(y), class: y === 0 ? "axis-line" : "grid-line" }));
        var isActiveY = Math.abs(rate - y) < 0.01;
        s.appendChild(svg("text", {
          x: L - 10, y: py(y) + 4, "text-anchor": "end",
          class: isActiveY ? "" : "muted",
          fill: isActiveY ? activeCol : C.muted,
          "font-weight": isActiveY ? "600" : "400"
        }, String(y)));
      }
      // Y-axis spine
      s.appendChild(svg("line", { x1: L, y1: py(16), x2: L, y2: py(0), class: "axis-line" }));

      // Extra y-axis tick label when active rate falls between major ticks
      if (rate % 4 !== 0) {
        s.appendChild(svg("line", { x1: L - 4, y1: py(rate), x2: L, y2: py(rate), stroke: activeCol, "stroke-width": 1.4 }));
        s.appendChild(svg("text", {
          x: L - 10, y: py(rate) + 4, "text-anchor": "end",
          fill: activeCol, "font-size": "11", "font-weight": "600"
        }, String(rate)));
      }

      // X-axis ticks & labels (1..8 clickable)
      for (var x = 0; x <= 8; x++) {
        var tickX = px(x);
        var isActiveX = x === B;
        s.appendChild(svg("line", {
          x1: tickX, y1: py(0), x2: tickX, y2: py(0) + (isActiveX ? 6 : 4),
          stroke: isActiveX ? activeCol : C.rule, "stroke-width": isActiveX ? 1.6 : 1
        }));
        var xLbl = svg("text", {
          x: tickX, y: H - 25, "text-anchor": "middle",
          class: isActiveX ? "" : "muted",
          fill: isActiveX ? activeCol : C.muted,
          "font-weight": isActiveX ? "700" : "400"
        }, String(x));
        if (x >= 1) {
          xLbl.style.cursor = "pointer";
          (function (bv) { xLbl.onclick = function () { setB(bv); }; })(x);
        }
        s.appendChild(xLbl);
      }
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 5, "text-anchor": "middle", class: "muted" }, "Arithmetic intensity I (MACs per byte = users B)"));

      // Faint envelope extension guides showing min(β·I, π)
      s.appendChild(svg("line", {
        x1: px(0), y1: py(pi), x2: px(xRidge), y2: py(pi),
        stroke: C.mxu, "stroke-width": 1.1, "stroke-dasharray": "3 4", "stroke-opacity": 0.32
      }));
      if (ridge < xMax && pi < yMax) {
        var extX = Math.min(xMax, yMax / beta);
        s.appendChild(svg("line", {
          x1: px(ridge), y1: py(pi), x2: px(extX), y2: py(beta * extX),
          stroke: C.hbm, "stroke-width": 1.1, "stroke-dasharray": "3 4", "stroke-opacity": 0.32
        }));
      }

      // Active operating point crosshairs
      s.appendChild(svg("line", {
        x1: L, y1: py(rate), x2: px(B), y2: py(rate),
        stroke: activeCol, "stroke-width": 1, "stroke-dasharray": "3 3", "stroke-opacity": 0.48
      }));
      if (Math.abs(B - ridge) > 0.05) {
        s.appendChild(svg("line", {
          x1: px(B), y1: py(rate), x2: px(B), y2: py(0),
          stroke: activeCol, "stroke-width": 1, "stroke-dasharray": "3 3", "stroke-opacity": 0.48
        }));
      }

      // Ridge vertical guide & label
      if (ridge <= xMax) {
        s.appendChild(svg("line", { x1: px(ridge), y1: py(pi), x2: px(ridge), y2: py(0), class: "dashed-line" }));
        var ridgeRight = ridge <= 6.2;
        s.appendChild(svg("text", {
          x: px(ridge) + (ridgeRight ? 7 : -7), y: py(0) - 9,
          "text-anchor": ridgeRight ? "start" : "end",
          class: "muted", "font-weight": "500"
        }, "I* = " + (+ridge.toFixed(2))));
      } else {
        s.appendChild(svg("text", {
          x: W - R - 4, y: py(0) - 9, "text-anchor": "end",
          class: "muted", "font-weight": "500"
        }, "ridge I* = " + (+ridge.toFixed(2)) + " →"));
      }

      // Sloped memory ramp & flat compute ceiling
      s.appendChild(svg("line", {
        x1: px(0), y1: py(0), x2: px(xRidge), y2: py(yRidge),
        stroke: C.hbm, "stroke-width": 2.75, "stroke-linecap": "round"
      }));
      if (ridge < xMax) {
        s.appendChild(svg("line", {
          x1: px(ridge), y1: py(pi), x2: px(xMax), y2: py(pi),
          stroke: C.mxu, "stroke-width": 2.75, "stroke-linecap": "round"
        }));
        // Ridge diamond marker
        var rx = px(ridge), ry = py(pi);
        s.appendChild(svg("polygon", {
          points: rx + "," + (ry - 5) + " " + (rx + 5) + "," + ry + " " + rx + "," + (ry + 5) + " " + (rx - 5) + "," + ry,
          fill: C.paper, stroke: C.ink, "stroke-width": 1.8
        }));
      }

      // Interactive operating points B = 1..8
      for (var b = 1; b <= 8; b++) {
        var r = Math.min(beta * b, pi);
        var active = b === B;
        var col = beta * b < pi ? C.hbm : beta * b > pi ? C.mxu : C.ink;
        var cx = px(b), cy = py(r);
        var g = svg("g", { class: "rf-pt", role: "button", tabindex: "0", "aria-label": "Set users B to " + b });
        g.appendChild(svg("circle", { cx: cx, cy: cy, r: 13, fill: "transparent" }));
        if (active) {
          g.appendChild(svg("circle", { cx: cx, cy: cy, r: 10.5, fill: col, opacity: 0.16 }));
          g.appendChild(svg("circle", {
            cx: cx, cy: cy, r: 5.5, class: "rf-dot",
            fill: col, stroke: C.paper, "stroke-width": 2
          }));
        } else {
          g.appendChild(svg("circle", { cx: cx, cy: cy, r: 8, class: "rf-hover-ring", fill: col, opacity: 0 }));
          g.appendChild(svg("circle", {
            cx: cx, cy: cy, r: 3.6, class: "rf-dot",
            fill: C.paper, stroke: col, "stroke-width": 1.8, opacity: 0.78
          }));
        }
        (function (bv) {
          g.onclick = function () { setB(bv); };
          g.onkeydown = function (ev) {
            if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); setB(bv); }
          };
        })(b);
        s.appendChild(g);
      }

      // Clean floating callout pill for active operating point
      var calloutTxt = rate + " MAC/cyc";
      var pillW = calloutTxt.length * 6.5 + 14;
      var pillH = 20;
      var pillCx = Math.max(L + pillW / 2 + 4, Math.min(W - R - pillW / 2 - 4, px(B)));
      var placeBelow = rate >= 14.5;
      var pillY = placeBelow ? py(rate) + 12 : py(rate) - pillH - 11;
      s.appendChild(svg("rect", {
        x: pillCx - pillW / 2, y: pillY, width: pillW, height: pillH, rx: 4,
        fill: C.paper, stroke: activeCol, "stroke-width": 1.1, "fill-opacity": 0.94
      }));
      s.appendChild(svg("text", {
        x: pillCx, y: pillY + 13.5, "text-anchor": "middle",
        fill: activeCol, "font-size": "11", "font-weight": "600"
      }, calloutTxt));

      // Structured readout strip
      var readout = el("div", { className: "rf-readout" });
      var eqEl = el("div", { className: "rf-eq" });
      eqEl.innerHTML = "rate(<i>B</i> = " + B + ") = min("
        + cSpan("c-hbm", beta + " · " + B) + ", " + cSpan("c-mxu", pi)
        + ") = <strong>" + rate + " MAC/cycle</strong>";

      var regimeCls = isMem ? "is-hbm" : isComp ? "is-mxu" : "is-ridge";
      var regimeTxt = isMem ? "Memory-bound" : isComp ? "Compute-bound" : "Balanced (ridge)";
      var meta = el("div", { className: "rf-meta" },
        el("span", { className: "rf-pill " + regimeCls, textContent: regimeTxt }),
        el("span", {}, "Ridge ", el("strong", { textContent: "I* = " + (+ridge.toFixed(2)) })),
        el("span", {}, "MBU ", el("strong", { textContent: fmtPct(100 * mbu) })),
        el("span", {}, "MFU ", el("strong", { textContent: fmtPct(100 * mfu) }))
      );
      if (B !== 1 || beta !== 4 || pi !== 8) {
        meta.appendChild(el("button", {
          type: "button", className: "rf-reset", textContent: "Reset toy chip",
          onclick: resetDefaults
        }));
      }
      readout.append(eqEl, meta);

      return [s, readout];
    });
  };

  // =========================================================================
  // 3. BOUNDARY CHAIN SCHEMATIC (with state slices b1..b5, interactive click)
  // =========================================================================
  FIGS["boundary-chain"] = function (host) {
    var nodes = [
      { id: "hbm", label: "HBM4", sub: "2 stacks", col: C.hbm, bw: "4.10 TB/s", e: "2.62 pJ/bit", share: "21.0 pJ/B (device)", ev: "assumption (scaled from HBM3E currents)", slice: "b₁" },
      { id: "pkg", label: "Interposer", sub: "4 mm RDL", col: C.hbm, bw: "4.10 TB/s", e: "0.25 pJ/bit", share: "2.0 pJ/B (bare lane; PHY unpaid)", ev: "characterized (FasterCap + ngspice)", slice: "b₂" },
      { id: "bus", label: "On-die bus", sub: "7.25 mm M8/M10", col: C.bus, bw: "1.13 TB/s", e: "0.48 pJ/bit", share: "3.8 pJ/B (27,168 repeated wires)", ev: "characterized / derived (ngspice)", slice: "b₃" },
      { id: "sram", label: "Local SRAM", sub: "2 MiB", col: C.sram, bw: "0.34 TB/s", e: "0.22 pJ/bit", share: "1.8 pJ/B (0.121 cell + 0.099 wire)", ev: "characterized (OpenRAM FreePDK45)", slice: "b₄" },
      { id: "mxu", label: "Matrix array", sub: "8 × (64×64)", col: C.mxu, bw: "10.88 TOP/s", e: "2.3 pJ/MAC", share: "2.3 pJ per INT8 multiply-add", ev: "characterized (OpenROAD NanGate45)", slice: "b₅" }
    ];
    var sel = 2;
    var redrawRef = null;

    mount(host, function (go) { redrawRef = go; return []; }, function () {
      var W = 700, H = 196;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Path of a weight across five chip boundaries" });
      var bw = 108, gap = 32, x0 = 14, y0 = 48;

      nodes.forEach(function (n, i) {
        var x = x0 + i * (bw + gap);
        var active = i === sel;
        s.appendChild(svg("line", { x1: x + bw / 2, y1: 18, x2: x + bw / 2, y2: 146, class: "dashed-line", opacity: active ? 0.9 : 0.35 }));
        s.appendChild(svg("text", { x: x + bw / 2, y: 14, "text-anchor": "middle", class: "serif", fill: active ? n.col : C.faint, "font-style": "italic" }, n.slice));

        var g = svg("g", { style: "cursor:pointer" });
        g.appendChild(svg("rect", {
          x: x, y: y0, width: bw, height: 64, rx: 5,
          fill: active ? ("color-mix(in srgb, " + n.col + " 14%, var(--bg))") : C.paper,
          stroke: n.col, "stroke-width": active ? 2.1 : 1.2
        }));
        g.appendChild(svg("text", { x: x + bw / 2, y: y0 + 27, "text-anchor": "middle", "font-weight": "600", fill: n.col }, n.label));
        g.appendChild(svg("text", { x: x + bw / 2, y: y0 + 46, "text-anchor": "middle", class: "muted" }, n.sub));
        g.addEventListener("click", function () { sel = i; if (redrawRef) redrawRef(); });
        s.appendChild(g);

        s.appendChild(svg("text", { x: x + bw / 2, y: 136, "text-anchor": "middle", "font-weight": active ? "600" : "400" }, n.bw));
        s.appendChild(svg("text", { x: x + bw / 2, y: 154, "text-anchor": "middle", class: "muted" }, n.e));

        if (i < nodes.length - 1) {
          s.appendChild(svg("line", { x1: x + bw + 4, y1: y0 + 32, x2: x + bw + gap - 5, y2: y0 + 32, class: "arrow-line" }));
        }
      });

      s.appendChild(svg("path", { d: "M16 174 H540", stroke: C.rule, "stroke-width": 1.2, fill: "none" }));
      s.appendChild(svg("text", { x: 278, y: 190, "text-anchor": "middle", class: "muted" }, "Delivering 1 byte across HBM + attachment + controller + bus ≈ 34 pJ"));
      s.appendChild(svg("text", { x: 632, y: 190, "text-anchor": "middle", fill: C.mxu, "font-size": "11.5" }, "Using it ≈ 2.3 pJ"));

      var cur = nodes[sel];
      var readout = el("div", { className: "fig-readout" });
      readout.innerHTML =
        "<strong style=\"color:" + cur.col + "\">" + cur.label + " (" + cur.slice + ")</strong> &mdash; " +
        cur.bw + ", " + cur.e + " &nbsp;·&nbsp; " + cur.share +
        "<div class=\"r-muted\" style=\"margin-top:3px;font-size:12px\">Evidence: " + cur.ev + " &nbsp;(click any boundary to inspect)</div>";
      return [s, readout];
    });
  };

  // =========================================================================
  // 4. RC WIRE DIFFUSION & REPEATER EXPLORER (exact PDE Fourier series)
  // =========================================================================
  FIGS["rc-diffusion"] = function (host) {
    // r = 187.5 ohm/mm, c_gnd+coup(M=1) = 157 fF/mm => rc = 29.44 ps/mm^2
    // Opposite-switching neighbors (M=2) raise effective coupling capacitance ~1.48x in M8
    var R_MM = 187.5, C_QUIET = 157e-3;
    var L = 7.25, m = 1, miller = 1, frac = 0.55, timer = null;

    function rcEff() { return R_MM * C_QUIET * (miller === 2 ? 1.48 : 1.0); }
    function tHalf() { return 0.38 * rcEff() * L * L / m; }
    function stepResp(z, q) {
      if (q <= 0) return 0;
      var v = 1;
      for (var k = 0; k < 55; k++) {
        var n = ((2 * k + 1) * Math.PI) / 2;
        var d = Math.exp(-n * n * q);
        if (d < 1e-8) break;
        v -= (2 / n) * Math.sin(n * z) * d;
      }
      return Math.max(0, Math.min(1, v));
    }

    mount(host, function (go) {
      var playBtn = el("button", { type: "button", className: "fig-btn", textContent: "Play" });
      function stop() { if (timer) clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
      playBtn.onclick = function () {
        if (timer) return stop();
        frac = 0;
        playBtn.textContent = "Pause";
        timer = setInterval(function () {
          frac = Math.min(1.25, frac + 0.018);
          go();
          if (frac >= 1.25) stop();
        }, 38);
      };
      var snapBtn = el("button", {
        type: "button", className: "fig-btn", textContent: "At 50% far end",
        onclick: function () { stop(); frac = 1.0; go(); }
      });
      return [
        slider("Length L", 1, 14, 0.25, L, function (v) { return v.toFixed(2) + " mm"; }, function (v) { L = v; go(); }),
        slider("Repeaters", 0, 7, 1, 0, fmtInt, function (v) { m = v + 1; go(); }),
        seg("Neighbors", [[1, "Quiet (M=1)"], [2, "Opposite (M=2)"]], miller, function (v) { miller = v; go(); }),
        playBtn,
        snapBtn
      ];
    }, function () {
      var W = 680, H = 250, A = 54, R = 16, T = 16, D = 76;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Voltage diffusion profile along an RC metal wire" });
      var px = function (x) { return A + (x / L) * (W - A - R); };
      var py = function (y) { return H - D - y * (H - T - D); };
      var tot = tHalf(), one = tot / m, segL = L / m, now = frac * tot, tau = rcEff() * segL * segL;

      [0, 0.5, 1].forEach(function (y) {
        s.appendChild(svg("line", { x1: A, y1: py(y), x2: W - R, y2: py(y), class: y === 0.5 ? "dashed-line" : (y === 0 ? "axis-line" : "grid-line") }));
        s.appendChild(svg("text", { x: A - 8, y: py(y) + 4, "text-anchor": "end", class: "muted" }, y === 0.5 ? "0.55 V" : y ? "1.1 V" : "0 V"));
      });

      for (var j = 0; j < m; j++) {
        var q = (now - j * one) / tau;
        var pts = [];
        for (var i = 0; i <= 48; i++) {
          var v = stepResp(i / 48, q);
          pts.push([px(j * segL + (segL * i) / 48), v]);
        }
        var dStr = "M" + pts.map(function (p) { return p[0].toFixed(1) + " " + py(p[1]).toFixed(1); }).join("L");
        s.appendChild(svg("path", { d: dStr, fill: "none", stroke: C.bus, "stroke-width": 2.2 }));

        // Wire physical heat strip underneath
        for (var i = 0; i < 48; i++) {
          var avg = 0.5 * (pts[i][1] + pts[i + 1][1]);
          s.appendChild(svg("rect", {
            x: pts[i][0], y: H - 56, width: pts[i + 1][0] - pts[i][0] + 0.8, height: 11,
            fill: "color-mix(in srgb, var(--c-bus) " + Math.round(10 + 84 * avg) + "%, var(--bg-subtle))"
          }));
        }
        if (j > 0) {
          var rx = px(j * segL);
          s.appendChild(svg("path", { d: "M" + (rx - 7) + " " + (H - 60) + "v19l14 -9.5z", fill: C.mxu }));
        }
      }

      [0, L / 2, L].forEach(function (x, idx) {
        s.appendChild(svg("text", { x: px(x), y: H - 24, "text-anchor": idx === 2 ? "end" : "middle", class: "muted" }, (+x.toFixed(2)) + (idx === 2 ? " mm" : "")));
      });
      s.appendChild(svg("text", { x: (A + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "muted" }, "distance along the M8 wire"));
      s.appendChild(svg("text", { x: A, y: 12, class: "muted" }, "Voltage at t = " + fmtInt(now) + " ps"));

      var wireCls = tot > 670 ? "c-neg" : "c-bus";
      var eq = (m === 1
        ? cSpan(wireCls, "<i>t</i><sub>wire</sub> = 0.38 · <i>r c</i><sub>eff</sub> <i>L</i><sup>2</sup> = " + fmtInt(tot) + " ps")
        : cSpan(wireCls, "<i>t</i><sub>wire</sub> = " + m + " · 0.38 · <i>r c</i><sub>eff</sub> (<i>L</i>/" + m + ")<sup>2</sup> = " + fmtInt(tot) + " ps"))
        + " &nbsp;&nbsp;(budget: 670 ps typical)";
      var note = m === 1
        ? ("Unrepeated wire: doubling L to " + (2 * L).toFixed(1) + " mm quadruples delay to " + fmtInt(4 * tot) + " ps.")
        : ("Cutting into " + m + " segments divides bare RC delay by " + m + " (unrepeated: " + fmtInt(m * tot) + " ps; repeater gate delay adds ~" + fmtInt((m - 1) * 45) + " ps).");
      return [s, eqBox(eq, note)];
    });
  };

  // =========================================================================
  // 5. FULL-SWING vs LOW-SWING WIRE ENERGY (ngspice FreePDK45 data)
  // =========================================================================
  FIGS.lowswing = function (host) {
    var X = [1.8125, 3.625, 7.25];
    var LO = {
      "0.2": [[121.0, 46.3], [120.8, 76.3], [120.6, 134.2]],
      "0.3": [[117.4, 62.7], [117.3, 108.3], [118.3, 193.7]],
      "0.4": [[114.7, 78.8], [114.6, 140.1], [117.1, 251.9]]
    };
    var FU = [[10.5, 187.6], [11.9, 399.3], [15.2, 828.0]];
    var L = 7.25, alpha = 0.5, vs = "0.3";

    function interp(tbl, l) {
      var i = l <= X[1] ? 0 : 1;
      var f = (l - X[i]) / (X[i + 1] - X[i]);
      return [tbl[i][0] + f * (tbl[i + 1][0] - tbl[i][0]), tbl[i][1] + f * (tbl[i + 1][1] - tbl[i][1])];
    }
    function energy(tbl, l) { var ab = interp(tbl, l); return ab[0] + alpha * ab[1]; }

    mount(host, function (go) {
      return [
        slider("Wire length L", 1.8125, 7.25, 0.0625, L, function (v) { return v.toFixed(2) + " mm"; }, function (v) { L = v; go(); }),
        slider("Toggle rate α", 0.05, 1.0, 0.05, alpha, function (v) { return fmtPct(100 * v); }, function (v) { alpha = v; go(); }),
        seg("Swing", [["0.2", "0.2 V"], ["0.3", "0.3 V"], ["0.4", "0.4 V"]], vs, function (v) { vs = v; go(); })
      ];
    }, function () {
      var W = 680, H = 250, l0 = 54, R = 16, T = 16, D = 42;
      var M = niceMax(Math.max(energy(FU, 7.25), energy(LO[vs], 7.25)));
      var px = function (v) { return l0 + ((v - 1.8125) / 5.4375) * (W - l0 - R); };
      var py = function (v) { return H - D - (v / M) * (H - T - D); };
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Full-swing vs low-swing energy per bit from ngspice" });

      for (var i = 0; i <= 4; i++) {
        var yv = (M * i) / 4;
        s.appendChild(svg("line", { x1: l0, y1: py(yv), x2: W - R, y2: py(yv), class: i === 0 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: l0 - 8, y: py(yv) + 4, "text-anchor": "end", class: "muted" }, String(Math.round(yv))));
      }
      [2, 3, 4, 5, 6, 7].forEach(function (v) {
        s.appendChild(svg("text", { x: px(v), y: H - 22, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (l0 + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "wire length L (mm)"));
      s.appendChild(svg("text", { x: l0, y: 11, class: "muted" }, "Energy per bit (fJ)"));
      s.appendChild(svg("line", { x1: px(L), y1: T, x2: px(L), y2: H - D, class: "dashed-line" }));

      [[FU, C.bus], [LO[vs], C.sram]].forEach(function (pair) {
        var tbl = pair[0], col = pair[1];
        var d = "M" + X.map(function (x, idx) { return px(x).toFixed(1) + " " + py(tbl[idx][0] + alpha * tbl[idx][1]).toFixed(1); }).join("L");
        s.appendChild(svg("path", { d: d, fill: "none", stroke: col, "stroke-width": 2.3 }));
        X.forEach(function (x, idx) {
          s.appendChild(svg("circle", { cx: px(x), cy: py(tbl[idx][0] + alpha * tbl[idx][1]), r: 3.4, fill: C.paper, stroke: col, "stroke-width": 1.8 }));
        });
        s.appendChild(svg("circle", { cx: px(L), cy: py(energy(tbl, L)), r: 5.8, fill: col }));
      });

      var be = null;
      for (var x = 1.8125; x <= 7.25; x += 0.01) {
        if (energy(LO[vs], x) <= energy(FU, x)) { be = x; break; }
      }
      var eFull = energy(FU, L), abLo = interp(LO[vs], L), eLo = abLo[0] + alpha * abLo[1];
      var eq = cSpan("c-bus", "<i>e</i><sub>full</sub> = " + fmtInt(eFull) + " fJ")
        + " &nbsp;&nbsp;·&nbsp;&nbsp; "
        + cSpan("c-sram", "<i>e</i><sub>low</sub> = " + fmtInt(abLo[0]) + " (comparator) + " + alpha.toFixed(2) + " · " + fmtInt(abLo[1]) + " = " + fmtInt(eLo) + " fJ");
      var sub = (be == null ? "Low swing never breaks even over this range" : be <= 1.82 ? "Low swing wins across the entire range shown" : ("Break-even at L = " + be.toFixed(1) + " mm"))
        + "   ·   " + (eLo < eFull ? ("low swing uses " + (eFull / eLo).toFixed(2) + "× less wire energy") : ("full swing uses " + (eLo / eFull).toFixed(2) + "× less wire energy"));
      return [legend([["Full-swing repeated wire", C.bus], ["Low-swing + StrongARM comparator", C.sram]]), s, eqBox(eq, sub)];
    });
  };

  // =========================================================================
  // 6. SYSTOLIC WAVEFRONT & WEIGHT-LOAD COLLISION ANIMATOR
  // =========================================================================
  FIGS.wavefront = function (host) {
    // 4x4 weight-stationary array, 2-token tile A followed immediately by tile B
    // Activation diagonal of tile A reaches cell (r, c) on cycles t = r + c .. r + c + 1
    var mode = "broadcast"; // "broadcast" or "skewed"
    var cyc = 4, timer = null;
    var MAX_T = 11;

    mount(host, function (go) {
      var playBtn = el("button", { type: "button", className: "fig-btn", textContent: "Play" });
      function stop() { if (timer) clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
      playBtn.onclick = function () {
        if (timer) return stop();
        if (cyc >= MAX_T) cyc = 0;
        playBtn.textContent = "Pause";
        timer = setInterval(function () {
          cyc = Math.min(MAX_T, cyc + 1);
          go();
          if (cyc >= MAX_T) stop();
        }, 700);
      };
      return [
        seg("Loader", [["broadcast", "Broadcast (1 write-enable/row)"], ["skewed", "Skewed (delay triangle)"]], mode, function (v) { mode = v; go(); }),
        slider("Cycle t", 0, MAX_T, 1, cyc, fmtInt, function (v) { stop(); cyc = v; go(); }),
        playBtn
      ];
    }, function () {
      var W = 680, H = 310;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Systolic array activation diagonal and weight-load collision" });

      var N = 4, cell = 42, gap = 8, x0 = 216, y0 = 112;
      var collisions = 0;

      // Top skew triangle when in skewed mode
      if (mode === "skewed") {
        s.appendChild(svg("text", { x: x0 + 96, y: 20, "text-anchor": "middle", class: "muted" }, "Skew delay registers (c cycles in column c)"));
        for (var col = 1; col < N; col++) {
          for (var d = 0; d < col; d++) {
            var rx = x0 + col * (cell + gap) + 9;
            var ry = y0 - 22 - d * 20;
            s.appendChild(svg("rect", {
              x: rx, y: ry, width: 24, height: 14, rx: 2,
              fill: "color-mix(in srgb, var(--c-hbm) 18%, transparent)", stroke: C.hbm, "stroke-width": 1
            }));
          }
        }
      } else {
        // Horizontal broadcast bus bar across all columns
        s.appendChild(svg("text", { x: x0 + 96, y: 36, "text-anchor": "middle", class: "muted" }, "Shared broadcast bus writes row r in all columns at once"));
        s.appendChild(svg("line", { x1: x0 - 16, y1: 68, x2: x0 + N * (cell + gap) - gap + 8, y2: 68, stroke: C.hbm, "stroke-width": 2.2 }));
        for (var col = 0; col < N; col++) {
          var cx = x0 + col * (cell + gap) + cell / 2;
          s.appendChild(svg("line", { x1: cx, y1: 68, x2: cx, y2: y0 - 6, stroke: C.hbm, "stroke-width": 1.2, "marker-end": "url(#arr)" }));
        }
      }

      // Left activation wave arrows
      s.appendChild(svg("text", { x: 88, y: y0 + 78, "text-anchor": "middle", "font-weight": "600", fill: C.mxu }, "Activation"));
      s.appendChild(svg("text", { x: 88, y: y0 + 95, "text-anchor": "middle", class: "muted" }, "diagonal wave"));
      s.appendChild(svg("text", { x: 88, y: y0 + 112, "text-anchor": "middle", class: "muted" }, "(row r delayed by r)"));
      for (var r = 0; r < N; r++) {
        var ay = y0 + r * (cell + gap) + cell / 2;
        s.appendChild(svg("line", { x1: 156, y1: ay, x2: x0 - 8, y2: ay, class: "arrow-line" }));
        s.appendChild(svg("text", { x: 148, y: ay + 4, "text-anchor": "end", class: "muted" }, "r=" + r));
      }

      // Draw 4x4 PEs
      // Tile A needs weight A in cell (r,c) during cycles [r+c, r+c+1] (2 tokens).
      // Next weight B starts loading as soon as col 0 finishes row r (cycle r + 2).
      // In broadcast mode, row r of B overwrites ALL columns at cycle tLoad = r + 2 (so col c gets overwritten while still needing A!).
      // In skewed mode, column c receives row r of B at cycle tLoad = r + c + 2 (immediately after tile A leaves!).
      for (var r = 0; r < N; r++) {
        for (var c = 0; c < N; c++) {
          var x = x0 + c * (cell + gap);
          var y = y0 + r * (cell + gap);
          var aStart = r + c, aEnd = r + c + 1;
          var aActive = cyc >= aStart && cyc <= aEnd;
          var loadAt = mode === "broadcast" ? (r + 2) : (r + c + 2);
          var overwrittenEarly = mode === "broadcast" && (loadAt <= aEnd) && (cyc >= loadAt && cyc <= aEnd);
          var hasB = cyc >= loadAt;
          if (overwrittenEarly) collisions++;

          var fill = C.paper, stroke = C.rule, lbl = "w₁", txtCol = C.muted;
          if (overwrittenEarly) {
            fill = "color-mix(in srgb, var(--c-neg) 22%, var(--bg))";
            stroke = C.neg;
            lbl = "ERR";
            txtCol = C.neg;
          } else if (aActive) {
            fill = "color-mix(in srgb, var(--c-mxu) 22%, var(--bg))";
            stroke = C.mxu;
            lbl = "A·w₁";
            txtCol = C.mxu;
          } else if (hasB) {
            fill = "color-mix(in srgb, var(--c-hbm) 16%, var(--bg))";
            stroke = C.hbm;
            lbl = "w₂";
            txtCol = C.hbm;
          }

          s.appendChild(svg("rect", { x: x, y: y, width: cell, height: cell, rx: 4, fill: fill, stroke: stroke, "stroke-width": (overwrittenEarly || aActive) ? 1.8 : 1.1 }));
          s.appendChild(svg("text", { x: x + cell / 2, y: y + cell / 2 + 4, "text-anchor": "middle", fill: txtCol, "font-weight": (overwrittenEarly || aActive) ? "600" : "400" }, lbl));
        }
      }

      // Right annotation panel
      var rxInfo = 458;
      s.appendChild(svg("text", { x: rxInfo, y: y0 + 26, "font-weight": "600", fill: C.ink }, "At cycle t = " + cyc));
      if (mode === "broadcast") {
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 50, class: "muted" }, "Row r loads across all C columns"));
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 68, class: "muted" }, "at cycle r + 2."));
        if (collisions > 0) {
          s.appendChild(svg("text", { x: rxInfo, y: y0 + 100, fill: C.neg, "font-weight": "600" }, collisions + " cell" + (collisions > 1 ? "s" : "") + " corrupted!"));
          s.appendChild(svg("text", { x: rxInfo, y: y0 + 118, class: "muted" }, "Col c > 0 still multiplies tile A"));
          s.appendChild(svg("text", { x: rxInfo, y: y0 + 136, class: "muted" }, "when new weight w₂ overwrites w₁."));
        } else {
          s.appendChild(svg("text", { x: rxInfo, y: y0 + 100, class: "muted" }, "Step to t = 3–6 to see"));
          s.appendChild(svg("text", { x: rxInfo, y: y0 + 118, class: "muted" }, "w₂ collide with the diagonal wave."));
        }
      } else {
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 50, class: "muted" }, "Column c receives row r at"));
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 68, class: "muted" }, "cycle r + c + 2, right behind A."));
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 100, fill: C.pos, "font-weight": "600" }, "0 collisions at every cycle"));
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 118, class: "muted" }, "Tiles launch back-to-back,"));
        s.appendChild(svg("text", { x: rxInfo, y: y0 + 136, class: "muted" }, "paying flip-flop area for the skew."));
      }

      var eq = mode === "broadcast"
        ? cSpan("c-neg", "Δ<i>t</i><sub>broadcast</sub> ≥ <i>C</i> + <i>h</i>(<i>r</i> − 1) = 64 + 1·31 = 95 cycles (INT8), 125 (BF16)")
        : cSpan("c-pos", "Δ<i>t</i><sub>skewed</sub> = max(<i>M</i>, <i>R</i>/<i>r</i>) = max(<i>M</i>, 8) cycles");
      return [
        legend([["Tile A active (w₁)", C.mxu, true], ["Next weight loaded (w₂)", C.hbm, true], ["Overwrite collision", C.neg, true]]),
        s,
        eqBox(eq, mode === "broadcast" ? "On nw45_vlsr, enforcing broadcast spacing drops Qwen4-35B-A3B from 624 to 94 tok/s." : "On nw45_vlsr_realistic, skew registers cap loading at r = 8 rows/cycle on eight 64×64 arrays (or r = 16 on four 128×64).")
      ];
    });
  };

  // =========================================================================
  // 7. ARRAY HEIGHT & OCCUPANCY EXPLORER
  // =========================================================================
  FIGS["array-shape"] = function (host) {
    var n = 2, r = 8;
    mount(host, function (go) {
      return [
        slider("Tokens per block n", 1, 16, 1, n, fmtInt, function (v) { n = v; go(); }),
        seg("Weight loader", [[8, "8 rows/cyc (64×64 chip)"], [16, "16 rows/cyc (128×64 chip)"]], r, function (v) { r = v; go(); })
      ];
    }, function () {
      var W = 680, H = 248, L = 54, R = 18, T = 16, D = 42;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Array cell utilization against array height R" });
      var px = function (v) { return L + ((v - 16) / 240) * (W - L - R); };
      var py = function (v) { return H - D - (v / 100) * (H - T - D); };
      var util = function (H_rows) {
        return (100 * n) / Math.max(n, H_rows / r, (128 * n) / H_rows);
      };

      for (var y = 0; y <= 100; y += 25) {
        s.appendChild(svg("line", { x1: L, y1: py(y), x2: W - R, y2: py(y), class: y === 0 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: L - 8, y: py(y) + 4, "text-anchor": "end", class: "muted" }, y + "%"));
      }
      [16, 32, 64, 128, 192, 256].forEach(function (v) {
        s.appendChild(svg("text", { x: px(v), y: H - 22, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "array height R (rows)"));
      s.appendChild(svg("text", { x: L, y: 11, class: "muted" }, "Active multipliers (%)"));

      var pts = [];
      for (var row = 16; row <= 256; row += 2) pts.push([px(row), py(util(row))]);
      s.appendChild(svg("path", { d: "M" + pts.map(function (p) { return p[0].toFixed(1) + " " + p[1].toFixed(1); }).join("L"), fill: "none", stroke: C.mxu, "stroke-width": 2.3 }));

      [64, 128].forEach(function (mark) {
        var u = util(mark);
        s.appendChild(svg("line", { x1: px(mark), y1: py(u), x2: px(mark), y2: H - D, class: "dashed-line" }));
        s.appendChild(svg("circle", { cx: px(mark), cy: py(u), r: 5.5, fill: mark === 128 ? C.mxu : C.sram, stroke: C.paper, "stroke-width": 1.6 }));
        s.appendChild(svg("text", { x: px(mark), y: py(u) - 10, "text-anchor": "middle", "font-size": "11.5", "font-weight": "600" }, mark + ": " + fmtPct(u)));
      });

      var eq = "<i>u</i>(<i>R</i>) = <i>n</i> / max(" + cSpan("c-mxu", "<i>n</i>") + ", " + cSpan("c-hbm", "<i>R</i>/" + r) + ", " + cSpan("c-sram", "128<i>n</i>/<i>R</i>") + ")"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>u</i>(64) = <strong>" + fmtPct(util(64)) + "</strong>, &nbsp;<i>u</i>(128) = <strong>" + fmtPct(util(128)) + "</strong>";
      var note = n <= 2
        ? "Expert regime (n = " + n + "): loading R/r dominates tall arrays unless r scales with R."
        : "Dense regime (n = " + n + "): partial-sum SRAM traffic (128n/R) bottlenecks short arrays; R ≥ 128 eliminates it.";
      return [s, eqBox(eq, note)];
    });
  };

  // =========================================================================
  // 8. SHARED WEIGHTS vs PRIVATE KV HISTORY
  // =========================================================================
  FIGS["shared-private"] = function (host) {
    var B = 1, G = 1;
    mount(host, function (go) {
      return [
        slider("Users B", 1, 4, 1, B, fmtInt, function (v) { B = v; go(); }),
        seg("Queries per key G", [[1, "G = 1 (MHA)"], [2, "G = 2"], [4, "G = 4 (GQA)"]], G, function (v) { G = v; go(); })
      ];
    }, function () {
      var W = 680, H = 236;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Shared weights versus private per-user KV cache on the toy roofline" });
      var c = 10;

      // Shared weights block
      s.appendChild(svg("text", { x: 64, y: 18, "text-anchor": "middle", "font-weight": "600", fill: C.mxu }, "Weights"));
      for (var i = 0; i < 16; i++) {
        s.appendChild(svg("rect", { x: 44 + (i % 4) * c, y: 28 + Math.floor(i / 4) * c, width: c - 2, height: c - 2, rx: 1.5, fill: C.mxu }));
      }
      s.appendChild(svg("text", { x: 64, y: 84, "text-anchor": "middle", class: "muted" }, "16 B, read once"));
      s.appendChild(svg("text", { x: 64, y: 100, "text-anchor": "middle", fill: C.mxu, "font-weight": "600" }, "reused " + B + "×"));

      // Private user KV blocks
      s.appendChild(svg("text", { x: 256, y: 18, "text-anchor": "middle", "font-weight": "600", fill: C.hbm }, "Private KV cache (" + B + " user" + (B > 1 ? "s" : "") + ")"));
      for (var u = 0; u < B; u++) {
        var ux = 152 + (u % 2) * 112;
        var uy = 28 + Math.floor(u / 2) * 98;
        for (var k = 0; k < 6; k++) {
          for (var j = 0; j < 8; j++) {
            s.appendChild(svg("rect", {
              x: ux + k * (c + 3), y: uy + j * c, width: c - 2, height: c - 2, rx: 1.5,
              fill: C.hbm, opacity: j < 4 ? 0.95 : 0.42
            }));
          }
        }
      }

      // Mini toy roofline on right
      var L = 434, R = 16, T = 26, D = 42;
      var px = function (v) { return L + (v / 4.5) * (W - L - R); };
      var py = function (v) { return H - D - (v / 10) * (H - T - D); };
      [0, 4, 8].forEach(function (v) {
        s.appendChild(svg("line", { x1: L, y1: py(v), x2: W - R, y2: py(v), class: v === 0 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: L - 7, y: py(v) + 4, "text-anchor": "end", class: "muted" }, String(v)));
      });
      [1, 2, 3, 4].forEach(function (v) {
        s.appendChild(svg("text", { x: px(v), y: H - 24, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "muted" }, "MACs / byte"));
      s.appendChild(svg("text", { x: L, y: 15, class: "muted" }, "MACs / cycle"));
      s.appendChild(svg("path", { d: "M" + px(0) + " " + py(0) + "L" + px(2) + " " + py(8) + "H" + (W - R), fill: "none", stroke: C.ink, "stroke-width": 1.6 }));
      s.appendChild(svg("circle", { cx: px(B), cy: py(Math.min(8, 4 * B)), r: 6.5, fill: C.mxu }));
      s.appendChild(svg("circle", { cx: px(G), cy: py(Math.min(8, 4 * G)), r: B === G ? 3.8 : 6.5, fill: C.hbm, stroke: C.paper, "stroke-width": 1.4 }));

      var eq = cSpan("c-mxu", "<i>I</i><sub>weights</sub> = (16 · " + B + ") / 16 = " + B)
        + " &nbsp;&nbsp;·&nbsp;&nbsp; "
        + cSpan("c-hbm", "<i>I</i><sub>KV</sub> = (48 · " + B + " · " + G + ") / (48 · " + B + ") = " + G);
      var sub = "Adding users lifts weights along the roofline, while private KV history stays pinned at G = " + G + " (MFU = " + fmtPct((100 * Math.min(8, 4 * G)) / 8) + ").";
      return [s, eqBox(eq, sub)];
    });
  };

  // =========================================================================
  // 9. GQA vs MLA HARDWARE-BALANCE CROSSOVER
  // =========================================================================
  FIGS["mla-crossover"] = function (host) {
    var Q = [2048, 1152], F = [8192, 34816];
    var CHIPS = [
      ["nw45", 5.44 / 4.096, 1.33],
      ["A100", 312 / 2.039, 153],
      ["TPU v5e", 197 / 0.82, 240],
      ["H100", 989 / 3.35, 295]
    ];
    var logBal = Math.log10(17);

    mount(host, function (go) {
      var sl = slider("Chip balance π/β", 0, 2.6, 0.01, logBal, function (v) {
        var b = Math.pow(10, v);
        return b < 10 ? b.toFixed(1) : Math.round(b) + "";
      }, function (v) { logBal = v; go(); });

      var presets = seg("Jump to", [
        [Math.log10(1.33), "nw45 (1.3)"],
        [Math.log10(17), "Crossover (17)"],
        [Math.log10(153), "A100 (153)"],
        [Math.log10(295), "H100 (295)"]
      ], logBal, function (v) {
        logBal = v;
        var inp = sl.querySelector("input"), out = sl.querySelector("output");
        inp.value = v;
        var b = Math.pow(10, v);
        out.textContent = b < 10 ? b.toFixed(1) : Math.round(b) + "";
        go();
      });
      return [sl, presets];
    }, function () {
      var b = Math.pow(10, logBal);
      var W = 680, H = 264, L = 52, R = 16, T = 20, D = 44;
      var X1 = 2.6, y0 = Math.log10(0.4), y1 = Math.log10(20);
      var px = function (lx) { return L + (lx / X1) * (W - L - R); };
      var py = function (val) { return H - D - ((Math.log10(val) - y0) / (y1 - y0)) * (H - T - D); };
      var relT = function (idx, bal) { return Math.max(Q[idx], F[idx] / bal) / Q[0]; };

      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "GQA versus MLA time per token of context as a function of chip balance" });

      [0.5, 1, 2, 5, 10, 20].forEach(function (v) {
        s.appendChild(svg("line", { x1: L, y1: py(v), x2: W - R, y2: py(v), class: v === 1 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: L - 8, y: py(v) + 4, "text-anchor": "end", class: "muted" }, v + "×"));
      });
      [1, 3, 10, 30, 100, 300].forEach(function (v) {
        s.appendChild(svg("text", { x: px(Math.log10(v)), y: H - 22, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "chip balance π / β  (FLOP per byte, log scale)"));
      s.appendChild(svg("text", { x: L, y: 12, class: "muted" }, "Relative time per context token (1× = GQA memory floor)"));

      CHIPS.forEach(function (ch, idx) {
        var x = px(Math.log10(ch[1]));
        s.appendChild(svg("line", { x1: x, y1: T + 6, x2: x, y2: H - D, class: "dashed-line" }));
        var anchor = idx === 1 || idx === 2 ? "end" : "start";
        var dx = anchor === "end" ? -5 : 5;
        var dy = idx === 2 ? 28 : 16;
        s.appendChild(svg("text", { x: x + dx, y: T + dy, "text-anchor": anchor, class: "muted" }, ch[0]));
      });

      [[0, C.sram], [1, C.vpu]].forEach(function (pair) {
        var idx = pair[0], col = pair[1], pts = [];
        for (var lx = 0; lx <= X1 + 1e-6; lx += 0.02) {
          pts.push([px(lx), py(Math.min(20, relT(idx, Math.pow(10, lx))))]);
        }
        s.appendChild(svg("path", { d: "M" + pts.map(function (p) { return p[0].toFixed(1) + " " + p[1].toFixed(1); }).join("L"), fill: "none", stroke: col, "stroke-width": 2.4 }));
        s.appendChild(svg("circle", { cx: px(logBal), cy: py(Math.min(20, relT(idx, b))), r: 5.8, fill: col, stroke: C.paper, "stroke-width": 1.6 }));
      });

      var tG = relT(0, b), tM = relT(1, b);
      var bStr = b < 10 ? b.toFixed(1) : Math.round(b);
      var wG = F[0] / b > Q[0] ? "compute" : "memory";
      var wM = F[1] / b > Q[1] ? "compute" : "memory";
      var eq = cSpan("c-sram", "<i>t</i><sub>GQA</sub> ∝ max(2,048, 8,192 / " + bStr + ")")
        + " &nbsp;&nbsp;·&nbsp;&nbsp; "
        + cSpan("c-vpu", "<i>t</i><sub>MLA</sub> ∝ max(1,152, 34,816 / " + bStr + ")");
      var verdict = Math.abs(tG / tM - 1) < 0.025
        ? "Exact tie at the crossover (π/β)* = 17 FLOP/B."
        : ((tG > tM ? "MLA" : "GQA") + " wins by " + Math.max(tG / tM, tM / tG).toFixed(2) + "×  (GQA is " + wG + "-bound; MLA is " + wM + "-bound).");
      return [legend([["Grouped-query attention (GQA)", C.sram], ["Multi-head latent attention (MLA)", C.vpu]]), s, eqBox(eq, verdict)];
    });
  };

  // =========================================================================
  // 10. FOUR TOKEN MIXERS ON TWO CHIPS (Roofline + Vector-Unit Blind Spot)
  // =========================================================================
  FIGS["mixers-roofline"] = function (host) {
    // Qwen3.5-2B scale, BF16: [name, color, matF0, matFS, privB0, privBS, wtB, vec0, vecS]
    var M = [
      ["Grouped attention (GQA)", C.sram, 29360128, 8192, 2048, 2048, 29361152, 19090, 56],
      ["Latent attention (MLA)", C.vpu, 29360128, 34816, 1152, 1152, 29363968, 8786, 112],
      ["Gated DeltaNet", C.mxu, 28925952, 0, 1509376, 0, 28960044, 1339162, 0],
      ["Mamba-2", C.hbm, 29507584, 0, 2400256, 0, 29538008, 1535705, 0]
    ];
    var CHIPS = {
      ours: { peak: 5.44e12, bw: 4.096e12, vec: 0.34e12, name: "nw45_vlsr_realistic" },
      a100: { peak: 312e12, bw: 2.039e12, vec: null, name: "NVIDIA A100" }
    };
    var chipKey = "ours", B = 16, expS = 12;

    mount(host, function (go) {
      return [
        seg("Chip", [["ours", "nw45 (BF16)"], ["a100", "A100 (BF16)"]], chipKey, function (v) { chipKey = v; go(); }),
        slider("Users B", 1, 64, 1, B, fmtInt, function (v) { B = v; go(); }),
        slider("Context S", 10, 17, 1, expS, function (v) { return fmtInt(Math.pow(2, v)); }, function (v) { expS = v; go(); })
      ];
    }, function () {
      var S = Math.pow(2, expS);
      var ch = CHIPS[chipKey];
      var I0 = ch.peak / ch.bw;
      var W = 680, H = 276, L = 56, R = 16, T = 18, D = 42;
      var lx0 = -1, lx1 = 3, ly0 = -1, ly1 = 3;
      var px = function (v) { return L + ((Math.log10(v) - lx0) / (lx1 - lx0)) * (W - L - R); };
      var py = function (v) { return H - D - ((Math.log10(v / 1e12) - ly0) / (ly1 - ly0)) * (H - T - D); };
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Four token mixers on the log-log roofline" });

      for (var p = -1; p <= 3; p++) {
        var val = Math.pow(10, p);
        s.appendChild(svg("line", { x1: L, y1: py(val * 1e12), x2: W - R, y2: py(val * 1e12), class: p === -1 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: L - 8, y: py(val * 1e12) + 4, "text-anchor": "end", class: "muted" }, String(+(val.toPrecision(1)))));
        s.appendChild(svg("text", { x: px(val), y: H - 22, "text-anchor": "middle", class: "muted" }, String(+(val.toPrecision(1)))));
      }
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "FLOP per byte of HBM traffic"));
      s.appendChild(svg("text", { x: L, y: 12, class: "muted" }, "Attainable TFLOP/s"));

      s.appendChild(svg("path", { d: "M" + px(0.1) + " " + py(ch.bw * 0.1) + "L" + px(I0) + " " + py(ch.peak) + "H" + (W - R), fill: "none", stroke: C.ink, "stroke-width": 1.8 }));
      s.appendChild(svg("line", { x1: px(I0), y1: py(ch.peak), x2: px(I0), y2: H - D, class: "dashed-line" }));
      s.appendChild(svg("text", { x: px(I0) + 6, y: H - D - 8, class: "muted" }, "ridge " + (I0 < 10 ? I0.toFixed(1) : Math.round(I0)) + " FLOP/B"));
      s.appendChild(svg("text", { x: W - R, y: py(ch.peak) - 7, "text-anchor": "end", class: "muted" }, (ch.peak / 1e12).toFixed(ch.peak < 2e13 ? 2 : 0) + " TFLOP/s"));

      var rows = M.map(function (m) {
        var F = m[2] + m[3] * S;
        var Q = m[6] + B * (m[4] + m[5] * S);
        var I = (B * F) / Q;
        var y = Math.min(ch.peak, ch.bw * I);
        return {
          name: m[0], col: m[1], I: I, y: y,
          arrUs: (F / ch.peak) * 1e6,
          memUs: (Q / B / ch.bw) * 1e6,
          vecUs: ch.vec ? ((m[7] + m[8] * S) / ch.vec) * 1e6 : null
        };
      });

      rows.forEach(function (r) {
        s.appendChild(svg("circle", { cx: px(r.I), cy: py(r.y), r: 6.2, fill: r.col, stroke: C.paper, "stroke-width": 1.6 }));
      });

      var headers = ["Layer (same parameters)", "FLOP / B", "Arrays", "HBM"].concat(ch.vec ? ["Vector units"] : []);
      var tbl = el("table", { className: "fig-table" },
        el("thead", {}, el("tr", {}, headers.map(function (h) { return el("th", { textContent: h }); }))),
        el("tbody", {}, rows.map(function (r) {
          var vals = [r.arrUs, r.memUs].concat(r.vecUs != null ? [r.vecUs] : []);
          var mx = Math.max.apply(null, vals);
          var sw = el("span", { className: "sw" });
          sw.style.background = r.col;
          var tr = el("tr", {}, el("td", {}, sw, r.name), el("td", { textContent: r.I < 10 ? r.I.toFixed(1) : Math.round(r.I) }));
          vals.forEach(function (v) {
            tr.appendChild(el("td", { textContent: v.toFixed(2) + " µs", className: v === mx ? "is-max" : "" }));
          });
          return tr;
        }))
      );

      return [s, tbl];
    });
  };

  // =========================================================================
  // 11. MOE EXPERT OCCUPANCY & HBM TRAFFIC vs BATCH
  // =========================================================================
  FIGS["moe-batch"] = function (host) {
    var B = 16;
    var D = function (b) { return 256 * (1 - Math.pow(31 / 32, b)); };
    var ex = function (b) { return 40 * 3.145728e-3 * D(b); };
    var tot = function (b) { return 2.324 + ex(b) + 0.168 * b; };

    mount(host, function (go) {
      return [slider("Users B", 1, 64, 1, B, fmtInt, function (v) { B = v; go(); })];
    }, function () {
      var W = 680, H = 240, L = 54, R = 16, T = 16, Dp = 42;
      var M = 2.5;
      var px = function (v) { return L + ((v - 1) / 63) * (W - L - R); };
      var py = function (v) { return H - Dp - (Math.min(v, M) / M) * (H - T - Dp); };
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "HBM traffic per token split into dense weights, experts, and private state" });

      for (var i = 0; i <= 5; i++) {
        var yv = (M * i) / 5;
        s.appendChild(svg("line", { x1: L, y1: py(yv), x2: W - R, y2: py(yv), class: i === 0 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: L - 8, y: py(yv) + 4, "text-anchor": "end", class: "muted" }, yv.toFixed(1)));
      }
      [1, 16, 32, 48, 64].forEach(function (v) {
        s.appendChild(svg("text", { x: px(v), y: H - 22, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "users B"));
      s.appendChild(svg("text", { x: L, y: 11, class: "muted" }, "HBM traffic per token (GB)"));
      s.appendChild(svg("line", { x1: px(B), y1: T, x2: px(B), y2: H - Dp, class: "dashed-line" }));

      var series = [
        [C.mxu, function (b) { return 2.324 / b; }],
        [C.hbm, function (b) { return ex(b) / b; }],
        [C.sram, function () { return 0.168; }]
      ];
      series.forEach(function (sr) {
        var pts = [];
        for (var b = 1; b <= 64; b++) pts.push([px(b), py(sr[1](b))]);
        s.appendChild(svg("path", { d: "M" + pts.map(function (p) { return p[0].toFixed(1) + " " + p[1].toFixed(1); }).join("L"), fill: "none", stroke: sr[0], "stroke-width": 2.2 }));
        s.appendChild(svg("circle", { cx: px(B), cy: py(sr[1](B)), r: 5, fill: sr[0], stroke: C.paper, "stroke-width": 1.4 }));
      });

      var dB = D(B), perEx = (8 * B) / dB, gbTok = tot(B) / B, shareEx = (100 * ex(B)) / tot(B);
      var eq = "<i>D</i>(" + B + ") = 256(1 − (31/32)<sup>" + B + "</sup>) = " + cSpan("c-hbm", dB.toFixed(1) + " experts/layer")
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>Q</i>(" + B + ")/" + B + " = <strong>" + gbTok.toFixed(2) + " GB/tok</strong>";
      var sub = "Each fetched expert serves " + perEx.toFixed(2) + " tokens (vs " + B + " for dense weights)   ·   experts are " + fmtPct(shareEx) + " of HBM traffic.";
      return [legend([["Dense weights", C.mxu], ["Routed experts", C.hbm], ["Private state + KV", C.sram]]), s, eqBox(eq, sub)];
    });
  };

  // =========================================================================
  // 12. MUON OPTIMIZER CROSSOVER
  // =========================================================================
  FIGS.muon = function (host) {
    var m = 2048, T = 4096;
    mount(host, function (go) {
      return [
        slider("Width m", 512, 8192, 256, m, fmtInt, function (v) { m = v; go(); }),
        slider("Tokens / step T", 1024, 65536, 1024, T, fmtInt, function (v) { T = v; go(); })
      ];
    }, function () {
      var n = 4 * m;
      var fMuon = (5 * (4 * m * m * n + 2 * m * m * m)) / 1e9;
      var fPass = (6 * m * n * T) / 1e9;
      var tStar = 3.75 * m;
      var fmtF = function (v) { return v >= 1000 ? (v / 1000).toFixed(2) + " TFLOP" : Math.round(v) + " GFLOP"; };

      var bars = hbars([
        ["Forward + backward", fPass, C.mxu],
        ["Muon (5 Newton-Schulz)", fMuon, C.vpu]
      ], Math.max(fMuon, fPass), fmtF);

      var eq = cSpan("c-vpu", "<i>F</i><sub>Muon</sub>") + " / " + cSpan("c-mxu", "<i>F</i><sub>passes</sub>")
        + " = 3.75<i>m</i> / <i>T</i> = <strong>" + (fMuon / fPass).toFixed(2) + "×</strong>"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>T</i>* = 3.75<i>m</i> = <strong>" + fmtInt(tStar) + " tokens</strong>";
      return [bars, eqBox(eq, "Evaluated on a single m × 4m matrix (" + fmtInt(m) + " × " + fmtInt(n) + ").")];
    });
  };

  // =========================================================================
  // 13. JENSEN / SUBADDITIVITY GAP (∑ max vs max ∑)
  // =========================================================================
  FIGS["jensen-gap"] = function (host) {
    var u1 = 1, u2 = 8;
    mount(host, function (go) {
      return [
        slider("Uses in op 1", 1, 8, 1, u1, fmtInt, function (v) { u1 = v; go(); }),
        slider("Uses in op 2", 1, 16, 1, u2, fmtInt, function (v) { u2 = v; go(); })
      ];
    }, function () {
      var A = [4, 2 * u1], B = [1, u2 / 2];
      var ta = Math.max(A[0], A[1]), tb = Math.max(B[0], B[1]), tSeq = ta + tb;
      var sm = A[0] + B[0], sc = A[1] + B[1], tRoof = Math.max(sm, sc);
      var M = Math.max(tSeq, 9);
      var W = 680, H = 228, x0 = 122, k = (W - x0 - 22) / M;
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Sequential execution versus packed roofline on two operations" });

      function bar(x, y, w, col, op, txt) {
        if (w <= 0) return;
        s.appendChild(svg("rect", { x: x0 + x * k, y: y, width: Math.max(2, w * k - 2), height: 24, rx: 3, fill: col, opacity: op }));
        if (w * k > 20) s.appendChild(svg("text", { x: x0 + (x + w / 2) * k, y: y + 16, "text-anchor": "middle", fill: "#fff", "font-size": "11.5" }, txt));
      }

      // Row group 1: sequential
      s.appendChild(svg("text", { x: x0, y: 15, "font-weight": "600" }, "Actual step: one operation after the other  (∑ max)"));
      s.appendChild(svg("text", { x: x0 - 12, y: 42, "text-anchor": "end", class: "muted" }, "Memory"));
      s.appendChild(svg("text", { x: x0 - 12, y: 72, "text-anchor": "end", class: "muted" }, "Multipliers"));
      bar(0, 26, A[0], C.hbm, 0.95, String(A[0]));
      bar(ta, 26, B[0], C.hbm, 0.55, String(B[0]));
      bar(0, 56, A[1], C.mxu, 0.95, String(A[1]));
      bar(ta, 56, B[1], C.mxu, 0.55, String(B[1]));
      [ta, tSeq].forEach(function (v) {
        s.appendChild(svg("line", { x1: x0 + v * k, y1: 22, x2: x0 + v * k, y2: 88, class: "dashed-line" }));
        s.appendChild(svg("text", { x: x0 + v * k, y: 102, "text-anchor": v > M * 0.92 ? "end" : "middle", class: "muted" }, v + " cyc"));
      });

      // Row group 2: packed roofline
      s.appendChild(svg("text", { x: x0, y: 132, "font-weight": "600" }, "Aggregate roofline: all work pooled first  (max ∑)"));
      s.appendChild(svg("text", { x: x0 - 12, y: 158, "text-anchor": "end", class: "muted" }, "Memory"));
      s.appendChild(svg("text", { x: x0 - 12, y: 188, "text-anchor": "end", class: "muted" }, "Multipliers"));
      bar(0, 142, A[0], C.hbm, 0.95, String(A[0]));
      bar(A[0], 142, B[0], C.hbm, 0.55, String(B[0]));
      bar(0, 172, A[1], C.mxu, 0.95, String(A[1]));
      bar(A[1], 172, B[1], C.mxu, 0.55, String(B[1]));
      s.appendChild(svg("line", { x1: x0 + tRoof * k, y1: 138, x2: x0 + tRoof * k, y2: 204, class: "dashed-line" }));
      s.appendChild(svg("text", { x: x0 + tRoof * k, y: 218, "text-anchor": tRoof > M * 0.92 ? "end" : "middle", class: "muted" }, tRoof + " cyc"));

      var eq = "∑ max <i>t</i><sub><i>i,b</i></sub> = " + ta + " + " + tb + " = <strong>" + tSeq + "</strong>"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; max ∑ <i>t</i><sub><i>i,b</i></sub> = max(" + cSpan("c-hbm", sm) + ", " + cSpan("c-mxu", sc) + ") = <strong>" + tRoof + "</strong>"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; ratio = <strong>" + (tSeq / tRoof).toFixed(2) + "×</strong>";
      return [s, eqBox(eq, "Idle slots left by operation 1 cannot be banked for operation 2.")];
    });
  };

  // =========================================================================
  // 14. PER-OPERATION BINDING SHARE (Qwen4-35B-A3B, batch 1)
  // =========================================================================
  FIGS["bound-bars"] = function (host) {
    var rows = [
      ["Matrix arrays (MXU)", 6.29, C.mxu],
      ["Vector units (VPU)", 1.70, C.vpu],
      ["Local SRAM", 0.42, C.sram],
      ["HBM", 0.001, C.hbm],
      ["On-die bus", 0.0, C.bus]
    ];
    host.appendChild(hbars(rows, 6.6, function (v) { return v.toFixed(2) + " ms (" + Math.round((100 * v) / 8.412) + "%)"; }));
  };

  // =========================================================================
  // 15. TOKEN ENERGY BREAKDOWN (1 vs 16 users, verified live from VLSR)
  // =========================================================================
  FIGS["energy-bars"] = function (host) {
    var D = {
      1: [
        ["Standby and leakage", 273.7, C.bg],
        ["Clocks (MXU + VPU)", 99.8, C.bg],
        ["HBM4 devices", 78.3, C.hbm],
        ["Arithmetic (MXU + VPU)", 26.3, C.mxu],
        ["On-die bus", 15.0, C.bus],
        ["HBM attachment", 6.3, C.hbm],
        ["Local + shared SRAM", 1.3, C.sram],
        ["HBM controllers + grid", 1.6, C.bg]
      ],
      16: [
        ["Standby and leakage", 101.0, C.bg],
        ["Clocks (MXU + VPU)", 30.0, C.bg],
        ["HBM4 devices", 25.5, C.hbm],
        ["Arithmetic (MXU + VPU)", 14.9, C.mxu],
        ["On-die bus", 5.0, C.bus],
        ["HBM attachment", 2.1, C.hbm],
        ["Local + shared SRAM", 1.1, C.sram],
        ["HBM controllers + grid", 0.6, C.bg]
      ]
    };
    var u = 1;
    mount(host, function (go) {
      return [seg("Batch size", [[1, "1 user (502 mJ/tok)"], [16, "16 users (180 mJ/tok)"]], u, function (v) { u = v; go(); })];
    }, function () {
      var rows = D[u];
      var tot = rows.reduce(function (a, r) { return a + r[1]; }, 0);
      return [hbars(rows, u === 1 ? 285 : 110, function (v) { return v.toFixed(1) + " mJ (" + Math.round((100 * v) / tot) + "%)"; })];
    });
  };

  // =========================================================================
  // 16. REALISM LADDER (624 -> 313.5 -> 361 tok/s, Qwen4-35B-A3B batch 16)
  // =========================================================================
  FIGS["realism-ladder"] = function (host) {
    var steps = [
      ["Original nw45_vlsr", 624, 123, "HBM (34%)", "Typical transistors, unchecked 51,232-wire bus, and an impossible broadcast weight loader."],
      ["Loader & bus that fit", 487, 155, "MXU (35%)", "Skewed loader capped at 8 rows/cycle; M8+M10 bus trimmed to 27,168 wires across the 29 mm edge."],
      ["SRAM on array clock", 441, 162, "MXU (31%)", "One SRAM access per port per array cycle, removing the free 500 MHz clock-domain crossing."],
      ["Ramulator HBM4 + glitches", 458, 148, "MXU (33%)", "Cycle-simulated HBM4 replaces closed-form gathers; BF16 drain and SPICE-scaled glitches counted."],
      ["Streamed experts", 581, 134, "MXU (41%)", "Experts stream directly into arrays behind a 256 KiB reorder buffer instead of staging 321 MB on a 19 MB die."],
      ["Slow corner (1.92×)", 303, 184, "MXU (41%)", "All logic clocked at the slow process corner rather than typical transistors."],
      ["Overlapped attention folds", 314, 180, "MXU (43%)", "KV keys tiled to fit local SRAM once; fused-kernel stages run in series (nw45_vlsr_realistic)."],
      ["128 × 64 arrays (redesign)", 361, 167, "MXU (63%)", "Four 128-row arrays halve partial-sum SRAM traffic with the same 32,768 multipliers."]
    ];
    var idx = 0;
    mount(host, function (go) {
      var prev = el("button", { type: "button", className: "fig-btn", textContent: "Previous", onclick: function () { idx = Math.max(0, idx - 1); go(); } });
      var next = el("button", { type: "button", className: "fig-btn", textContent: "Next correction", onclick: function () { idx = Math.min(steps.length - 1, idx + 1); go(); } });
      return [prev, next];
    }, function () {
      var st = steps[idx];
      var note = el("div", { className: "fig-readout", style: "margin-top:0;margin-bottom:14px;text-align:left" });
      note.innerHTML =
        "<strong>" + (idx + 1) + ". " + st[0] + "</strong> &nbsp;·&nbsp; " + st[1] + " tok/s &nbsp;·&nbsp; " + st[2] + " mJ/tok &nbsp;·&nbsp; binds on <strong>" + st[3] + "</strong>" +
        "<div class=\"r-muted\" style=\"margin-top:4px\">" + st[4] + "</div>";
      var bars = hbars(steps.map(function (r, k) {
        return [r[0], r[1], k === idx ? C.bus : (k === steps.length - 1 ? C.mxu : C.bg)];
      }), 650, function (v) { return v + " tok/s"; });
      return [note, bars];
    });
  };

  // =========================================================================
  // 17. EAGER SMALL-KERNEL LAUNCH vs BANDWIDTH
  // =========================================================================
  FIGS["kernel-launch"] = function (host) {
    var T = 4096, d = 1024;
    mount(host, function (go) {
      return [
        slider("Tokens T", 128, 8192, 128, T, fmtInt, function (v) { T = v; go(); }),
        slider("Hidden width d", 256, 4096, 256, d, fmtInt, function (v) { d = v; go(); })
      ];
    }, function () {
      var bytes = 8 * T * d; // fp32 read + write
      var tMem = bytes / 1.6e6; // us at 1.60 TB/s
      var tTot = 2.84 + tMem;
      var bars = hbars([
        ["Kernel launch overhead", 2.84, C.bus],
        ["HBM read + write (fp32)", tMem, C.hbm]
      ], tTot, function (v) { return v.toFixed(1) + " µs (" + fmtPct((100 * v) / tTot) + ")"; });
      var eq = "<i>t</i><sub>kernel</sub> = " + cSpan("c-bus", "2.84 µs") + " + " + cSpan("c-hbm", (bytes / 1e6).toFixed(2) + " MB / 1.60 TB/s")
        + " = <strong>" + tTot.toFixed(1) + " µs</strong>";
      return [bars, eqBox(eq, "Crossover occurs at 4.54 MB (T ≈ " + Math.round(4.544e6 / (8 * d)) + " tokens at width d = " + fmtInt(d) + ").")];
    });
  };

  // =========================================================================
  // 18. MULTI-CHIP TENSOR PARALLELISM CROSSOVER
  // =========================================================================
  FIGS["rack-scaling"] = function (host) {
    var a = 2.7;
    var C0 = 60.84, r = 0.077, L = 72;
    var tChip = function (N) { return C0 * (r + (1 - r) / N); };
    var tNet = function (N) { return (L * a * N) / 1000; };

    mount(host, function (go) {
      var sl = slider("Ring hop latency a", 0.5, 8.0, 0.1, a, function (v) { return v.toFixed(1) + " µs"; }, function (v) { a = v; go(); });
      var presets = seg("Network", [[2.7, "GB200 (2.7 µs)"], [6.8, "A100 (6.8 µs)"]], a, function (v) {
        a = v;
        sl.querySelector("input").value = v;
        sl.querySelector("output").textContent = v.toFixed(1) + " µs";
        go();
      });
      return [sl, presets];
    }, function () {
      var Nstar = 1;
      while (Nstar < 120 && tNet(Nstar) < tChip(Nstar)) Nstar += 0.1;
      var W = 680, H = 246, l0 = 54, R = 16, T = 16, D = 42, Xmax = 48;
      var Ymax = niceMax(Math.max(tChip(1), tNet(Xmax)));
      var px = function (v) { return l0 + ((v - 1) / (Xmax - 1)) * (W - l0 - R); };
      var py = function (v) { return H - D - (Math.min(v, Ymax) / Ymax) * (H - T - D); };
      var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Compute time versus collective latency over N chips" });

      for (var i = 0; i <= 4; i++) {
        var yv = (Ymax * i) / 4;
        s.appendChild(svg("line", { x1: l0, y1: py(yv), x2: W - R, y2: py(yv), class: i === 0 ? "axis-line" : "grid-line" }));
        s.appendChild(svg("text", { x: l0 - 8, y: py(yv) + 4, "text-anchor": "end", class: "muted" }, Math.round(yv)));
      }
      [1, 8, 16, 24, 32, 40, 48].forEach(function (v) {
        s.appendChild(svg("text", { x: px(v), y: H - 22, "text-anchor": "middle", class: "muted" }, String(v)));
      });
      s.appendChild(svg("text", { x: (l0 + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "muted" }, "chips N (tensor parallel, Qwen3-8B, 16 users)"));
      s.appendChild(svg("text", { x: l0, y: 11, class: "muted" }, "Time per step (ms)"));

      [[C.mxu, tChip], [C.bus, tNet]].forEach(function (sr) {
        var pts = [];
        for (var n = 1; n <= Xmax; n += 0.5) pts.push([px(n), py(sr[1](n))]);
        s.appendChild(svg("path", { d: "M" + pts.map(function (p) { return p[0].toFixed(1) + " " + p[1].toFixed(1); }).join("L"), fill: "none", stroke: sr[0], "stroke-width": 2.3 }));
      });
      if (Nstar <= Xmax) {
        s.appendChild(svg("line", { x1: px(Nstar), y1: T, x2: px(Nstar), y2: H - D, class: "dashed-line" }));
        s.appendChild(svg("circle", { cx: px(Nstar), cy: py(tChip(Nstar)), r: 5.5, fill: C.ink, stroke: C.paper, "stroke-width": 1.6 }));
      }
      var pureStar = Math.sqrt(C0 / ((L * a) / 1000));
      var eq = "<i>N</i>*<sub>ideal</sub> = √(<i>C</i> / <i>La</i>) = <strong>" + pureStar.toFixed(1) + "</strong>"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>N</i>* (with <i>r</i> = 7.7%) = <strong>" + Nstar.toFixed(1) + " chips</strong>";
      return [legend([["Per-chip work C(r + (1−r)/N)", C.mxu], ["All-reduce exchanges L·a·N", C.bus]]), s, eqBox(eq, "Total step at crossover: " + (tChip(Nstar) + tNet(Nstar)).toFixed(1) + " ms.")];
    });
  };

  // =========================================================================
  // 19. POWERED LINK PORT SIZING (64-chip EP rack)
  // =========================================================================
  FIGS["port-sizing"] = function (host) {
    var f = 1;
    var tStep = function (x) { return 38.69 + 0.0414 / x; };
    var swCount = function (x) { return Math.ceil(36 * x); };
    var eSwitch = function (x) { return (374 * swCount(x) * tStep(x)) / 1000 / 1024; };

    mount(host, function (go) {
      return [seg("Installed port fraction f", [[1, "Full port"], [0.25, "1/4"], [0.125, "1/8"], [0.0625, "1/16"]], f, function (v) { f = v; go(); })];
    }, function () {
      var eChips = 0.113, eLinks = 0.0256 * f, eSw = eSwitch(f);
      var eTot = eChips + eLinks + eSw;
      var u = (0.06 * 38.73) / tStep(f) / f;
      var bars = hbars([
        ["Switches (" + swCount(f) + " active)", eSw, C.bus],
        ["Chips (64 × nw45)", eChips, C.mxu],
        ["SerDes links", eLinks, C.hbm]
      ], 0.54, function (v) { return v.toFixed(3) + " J/tok"; });
      var eq = "<i>E</i><sub>token</sub> = <strong>" + eTot.toFixed(3) + " J</strong>"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; <i>t</i><sub>step</sub> = " + tStep(f).toFixed(2) + " ms"
        + " &nbsp;&nbsp;·&nbsp;&nbsp; port utilization <i>u</i> = <strong>" + u.toFixed(2) + "%</strong>";
      return [bars, eqBox(eq, "At f = 1/8, step time rises by only 0.7% while token energy falls from 0.647 J to 0.188 J.")];
    });
  };

  // =========================================================================
  // 20. PRE-REGISTERED A100 BLIND TEST EXPLORER (24 predictions)
  // =========================================================================
  FIGS["blind-test"] = function (host) {
    var D = {
      "Llama-3.2-1B · 1 × 4,096 (unseen)": [81.2, 77.3, 159.7, 158.0, 20.7, 19.8, 275.6, 238.9],
      "Llama-3.2-1B · 1 × 2,048 (unseen)": [43.7, 41.4, 84.5, 81.9, 20.6, 19.8, 275.4, 238.9],
      "Llama-3.2-1B · 2 × 4,096 (unseen)": [150.8, 141.2, 294.0, 289.0, 20.6, 19.8, 275.3, 238.9],
      "Qwen3-0.6B · 1 × 2,048": [42.8, 42.1, 84.7, 85.4, 9.9, 9.5, 109.7, 95.8],
      "Qwen3-0.6B · 1 × 8,192": [179.6, 165.4, 370.5, 360.4, 9.9, 9.5, 112.2, 95.8],
      "Qwen3-0.6B · 2 × 4,096": [158.4, 146.1, 319.1, 308.6, 9.9, 9.5, 111.9, 95.8]
    };
    var keys = Object.keys(D);
    var cur = keys[0];

    mount(host, function (go) {
      var sel = el("select", { className: "fig-select", "aria-label": "Measured training point" }, keys.map(function (k) {
        return el("option", { value: k, textContent: k });
      }));
      sel.onchange = function () { cur = sel.value; go(); };
      return [sel];
    }, function () {
      var v = D[cur];
      var mx = Math.max.apply(null, v) * 1.05;
      var names = ["Forward", "Backward", "AdamW", "Muon (5 iters)"];
      var rows = [];
      var summary = [];
      names.forEach(function (nm, i) {
        var meas = v[2 * i], pred = v[2 * i + 1];
        var err = 100 * (pred / meas - 1);
        var ratio = pred / meas;
        var pass = ratio >= 1 / 1.15 && ratio <= 1.15;
        rows.push([nm + " · measured", meas, C.sram]);
        rows.push([nm + " · predicted", pred, pass ? C.pos : C.neg]);
        summary.push(nm.split(" ")[0] + ": " + (err >= 0 ? "+" : "−") + Math.abs(err).toFixed(1) + "%");
      });
      return [
        legend([["Measured (A100)", C.sram], ["Predicted (pass ≤ 1.15×)", C.pos], ["Predicted (miss > 1.15×)", C.neg]]),
        hbars(rows, mx, function (x) { return x.toFixed(1) + " ms"; }),
        el("div", { className: "fig-readout", textContent: summary.join("   ·   ") })
      ];
    });
  };

  // =========================================================================
  // 21. DESIGN LEVER COMPARISON (nw45_vlsr_realistic -> nw45_vlsr2)
  // =========================================================================
  FIGS["design-levers"] = function (host) {
    var D = {
      1: [
        ["nw45_vlsr_realistic (baseline)", 118.9, 502.3, C.bg],
        ["Four 128×64 arrays", 124.4, 492.4, C.sram],
        ["Half weight-load rate (4 rows/cyc)", 70.5, 780.6, C.neg],
        ["1 vector bank / array (not 8)", 76.3, 626.4, C.neg],
        ["nw45_vlsr2 (5× 128×64, 2 MiB SRAM)", 125.9, 515.0, C.mxu]
      ],
      16: [
        ["nw45_vlsr_realistic (baseline)", 313.5, 180.2, C.bg],
        ["Four 128×64 arrays", 361.0, 167.1, C.sram],
        ["Half weight-load rate (4 rows/cyc)", 227.9, 238.7, C.neg],
        ["1 vector bank / array (not 8)", 122.5, 319.2, C.neg],
        ["nw45_vlsr2 (5× 128×64, 2 MiB SRAM)", 435.3, 153.0, C.mxu]
      ]
    };
    var u = 16;
    mount(host, function (go) {
      return [seg("Users", [[1, "1 user"], [16, "16 users"]], u, function (v) { u = v; go(); })];
    }, function () {
      var rows = D[u], baseT = rows[0][1], baseE = rows[0][2];
      var maxT = Math.max.apply(null, rows.map(function (r) { return r[1]; }));
      var maxE = Math.max.apply(null, rows.map(function (r) { return r[2]; }));
      var diff = function (v, b) {
        if (v === b) return "";
        var p = Math.round(100 * (v / b - 1));
        return " (" + (p >= 0 ? "+" : "−") + Math.abs(p) + "%)";
      };
      return [
        el("div", { className: "r-muted", style: "font-size:12px;margin-bottom:4px", textContent: "Throughput (tokens / s)" }),
        hbars(rows.map(function (r) { return [r[0], r[1], r[3]]; }), maxT, function (v) { return fmtInt(v) + diff(v, baseT); }),
        el("div", { className: "r-muted", style: "font-size:12px;margin:16px 0 4px", textContent: "Energy per token (mJ)" }),
        hbars(rows.map(function (r) { return [r[0], r[2], r[3]]; }), maxE, function (v) { return fmtInt(v) + " mJ" + diff(v, baseE); })
      ];
    });
  };

  function boot() {
    document.querySelectorAll("figure.fig[data-fig]").forEach(function (fig) {
      var stage = fig.querySelector(".fig-stage");
      var name = fig.getAttribute("data-fig");
      if (stage && !stage.childElementCount && FIGS[name]) {
        FIGS[name](stage);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
