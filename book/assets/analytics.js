/* ==========================================================
   Inside the Black Box — PostHog analytics
   Loaded in <head> on every page. Does nothing when the book is
   opened from disk (file://) or on localhost, so offline readers and
   local dev never send events. Add ?ph_debug=1 to force it on.

   Events go through /relay on our own domain (worker.js at repo
   root proxies it to PostHog), so ad blockers don't drop them.
   ========================================================== */
(function () {
  const POSTHOG_KEY = "phc_tbsjSZeJVk5pHwz5UMW3YVzFvcX8oHKTEPxsHusmYHs8";            // Project API key (public, safe to ship)
  const POSTHOG_UI = "https://us.posthog.com";      // or https://eu.posthog.com
  const PROD_HOSTS = ["mechinterp.neuralavb.com"];

  const debug = /[?&]ph_debug=1/.test(location.search);
  if (!debug && !PROD_HOSTS.includes(location.hostname)) return;
  if (POSTHOG_KEY.includes("REPLACE_ME")) return;

  /* ---------- official PostHog loader stub ---------- */
  !function(t,e){var o,n,p,r;e.__SV||(window.posthog&&window.posthog.__loaded)||(window.posthog=e,e._i=[],e.init=function(i,s,a){function g(t,e){var o=e.split(".");2==o.length&&(t=t[o[0]],e=o[1]),t[e]=function(){t.push([e].concat(Array.prototype.slice.call(arguments,0)))}}(p=t.createElement("script")).type="text/javascript",p.crossOrigin="anonymous",p.async=!0,p.src=s.api_host.replace(".i.posthog.com","-assets.i.posthog.com")+"/static/array.js",(r=t.getElementsByTagName("script")[0]).parentNode.insertBefore(p,r);var u=e;for(void 0!==a?u=e[a]=[]:a="posthog",u.people=u.people||[],u.toString=function(t){var e="posthog";return"posthog"!==a&&(e+="."+a),t||(e+=" (stub)"),e},u.people.toString=function(){return u.toString(1)+".people (stub)"},o="init capture register register_once register_for_session unregister unregister_for_session getFeatureFlag getFeatureFlagPayload isFeatureEnabled reloadFeatureFlags updateEarlyAccessFeatureEnrollment getEarlyAccessFeatures on onFeatureFlags onSessionId getSurveys getActiveMatchingSurveys renderSurvey canRenderSurvey getNextSurveyStep identify setPersonProperties group resetGroups setPersonPropertiesForFlags resetPersonPropertiesForFlags setGroupPropertiesForFlags resetGroupPropertiesForFlags reset get_distinct_id getGroups get_session_id get_session_replay_url alias set_config startSessionRecording stopSessionRecording sessionRecordingStarted captureException loadToolbar get_property getSessionProperty createPersonProfile opt_in_capturing opt_out_capturing has_opted_in_capturing has_opted_out_capturing clear_opt_in_out_capturing debug".split(" "),n=0;n<o.length;n++)g(u,o[n]);e._i.push([i,s,a])},e.__SV=1)}(document,window.posthog||[]);

  posthog.init(POSTHOG_KEY, {
    api_host: location.origin + "/relay",
    ui_host: POSTHOG_UI,
    person_profiles: "identified_only",   // anonymous readers stay cheap; no login on this site
    capture_pageview: false,              // sent by hand below, once the chapter is registered
    capture_pageleave: true,              // gives time-on-page and max scroll %
    autocapture: true,                    // feeds heatmaps / clickmaps
    enable_heatmaps: true,
    capture_performance: true,            // web vitals
    session_recording: { maskAllInputs: false, maskInputOptions: { password: true } },
    debug: debug,
  });

  /* ---------- context attached to every event ---------- */
  const chapterNum = () => parseInt(document.body?.dataset.chapter || "0", 10);
  function chapterProps() {
    const n = chapterNum();
    const c = (window.MI_CHAPTERS || []).find(x => x.n === n);
    return { chapter: n, chapter_title: c ? c.title : document.title };
  }
  // app.js defines MI_CHAPTERS at the end of <body>, so register on DOMContentLoaded
  // and send $pageview right after: every event, pageviews included, carries the chapter.
  function registerChapter() { posthog.register(chapterProps()); posthog.capture("$pageview"); }
  const track = (event, props) => posthog.capture(event, Object.assign(chapterProps(), props));

  const textOf = (el, max = 120) => (el ? el.textContent.replace(/\s+/g, " ").trim().slice(0, max) : "");
  const indexIn = (el, selector) => [...document.querySelectorAll(selector)].indexOf(el);

  document.addEventListener("DOMContentLoaded", () => {
    registerChapter();
    const article = document.querySelector(".article");
    if (!article) return;

    /* ---------- reading depth: 25/50/75/100% milestones ---------- */
    const sent = new Set();
    const start = performance.now();
    function depth() {
      const h = document.documentElement;
      const p = Math.round(100 * (h.scrollTop + h.clientHeight) / Math.max(1, h.scrollHeight));
      [25, 50, 75, 100].forEach(m => {
        if (p >= m && !sent.has(m)) {
          sent.add(m);
          track("chapter_read_depth", { depth: m, seconds_on_page: Math.round((performance.now() - start) / 1000) });
        }
      });
    }
    document.addEventListener("scroll", depth, { passive: true });

    /* ---------- section reached + chapter finished ---------- */
    if ("IntersectionObserver" in window) {
      const seenSections = new Set();
      const sectionObs = new IntersectionObserver(entries => entries.forEach(e => {
        if (!e.isIntersecting || seenSections.has(e.target.id)) return;
        seenSections.add(e.target.id);
        track("section_reached", { section_id: e.target.id, section_title: textOf(e.target, 80) });
      }), { rootMargin: "0px 0px -40% 0px" });
      article.querySelectorAll("h2[id]").forEach(h => sectionObs.observe(h));

      // The pager at the bottom is the "finished the chapter" marker.
      // app.js builds it, so look it up after app.js has run.
      setTimeout(() => {
        const pager = article.querySelector(".pager");
        if (!pager) return;
        const endObs = new IntersectionObserver(entries => {
          if (!entries[0].isIntersecting) return;
          endObs.disconnect();
          track("chapter_finished", { seconds_on_page: Math.round((performance.now() - start) / 1000) });
        });
        endObs.observe(pager);
      }, 0);

      /* ---------- interactive widgets: viewed → engaged funnel ---------- */
      const widgets = [...article.querySelectorAll(".widget")];
      const widgetProps = w => ({
        widget_id: w.id || "widget-" + widgets.indexOf(w),
        widget_title: textOf(w.querySelector(".widget-title"), 100).replace(/^Interactive\s*·\s*/, ""),
      });
      const viewed = new Set();
      const widgetObs = new IntersectionObserver(entries => entries.forEach(e => {
        if (!e.isIntersecting || viewed.has(e.target)) return;
        viewed.add(e.target);
        track("widget_viewed", widgetProps(e.target));
      }), { threshold: 0.5 });
      widgets.forEach(w => widgetObs.observe(w));

      const engaged = new Map();   // widget -> interaction count
      const onWidget = e => {
        const w = e.target.closest && e.target.closest(".article .widget");
        if (!w) return;
        const n = (engaged.get(w) || 0) + 1;
        engaged.set(w, n);
        if (n === 1) track("widget_engaged", widgetProps(w));
      };
      document.addEventListener("pointerdown", onWidget, true);
      document.addEventListener("keydown", onWidget, true);
      // Summary of how hard each widget got played with, sent when the reader leaves.
      window.addEventListener("pagehide", () => {
        engaged.forEach((count, w) => posthog.capture("widget_session",
          Object.assign(chapterProps(), widgetProps(w), { interactions: count }), { transport: "sendBeacon" }));
      });
    }
  });

  /* ---------- clicks on book components (delegated) ---------- */
  const answered = new Set();
  document.addEventListener("click", e => {
    const t = e.target;
    if (!t.closest) return;

    // Quiz: which option, right or wrong, and whether it was the first try.
    const opt = t.closest(".quiz .opts button");
    if (opt) {
      const q = opt.closest(".quiz");
      const btns = [...q.querySelectorAll(".opts button")];
      const choice = btns.indexOf(opt);
      const qi = indexIn(q, ".quiz");
      track("quiz_answered", {
        quiz_index: qi,
        question: textOf(q.querySelector(".q"), 160),
        choice,
        correct: choice === parseInt(q.dataset.answer, 10),
        first_attempt: !answered.has(qi),
      });
      answered.add(qi);
      return;
    }

    const tab = t.closest(".tab-buttons button");
    if (tab) { track("tab_switched", { tab_label: textOf(tab, 60) }); return; }

    const stepBtn = t.closest(".steps .stepper button, .steps .controls button");
    if (stepBtn) {
      const s = stepBtn.closest(".steps");
      track("stepper_advanced", {
        stepper_index: indexIn(s, ".steps"),
        step: +s.dataset.step,
        total_steps: s.querySelectorAll(":scope > .step").length,
      });
      return;
    }

    if (t.closest("#themeBtn")) {
      // app.js has already flipped it by the time this bubbling listener runs.
      track("theme_toggled", { theme: document.documentElement.dataset.theme });
      return;
    }

    const a = t.closest("a[href]");
    if (!a) return;
    if (a.closest(".pager")) {
      track("pager_clicked", { direction: a.classList.contains("next") ? "next" : "prev", to: a.getAttribute("href") });
      return;
    }
    if (a.closest(".sidebar")) {
      track("toc_clicked", { to: a.getAttribute("href"), kind: a.closest(".onpage") ? "section" : "chapter" });
      return;
    }
    if (a.classList.contains("search-result")) {
      const results = [...a.parentNode.children];
      track("search_result_clicked", { query: lastQuery, rank: results.indexOf(a) + 1, to: a.getAttribute("href") });
      return;
    }
    let url;
    try { url = new URL(a.href, location.href); } catch (err) { return; }
    if (url.origin !== location.origin) {
      const host = url.hostname.replace(/^www\./, "");
      const kind =
        /youtube\.com|youtu\.be/.test(host) ? "youtube" :
        host === "github.com" ? "github" :
        /(^|\.)x\.com|twitter\.com/.test(host) ? "x" :
        /arxiv\.org|transformer-circuits\.pub|distill\.pub|openreview\.net|aclanthology\.org/.test(host) ? "paper" : "other";
      track("outbound_click", {
        destination: kind,
        host,
        url: url.href,
        location: a.closest(".topbar") ? "topbar" : "article",
        link_text: textOf(a, 80),
      });
    }
  });

  /* ---------- glossary tooltips: count a term once it's been held ~0.4s ---------- */
  let hoverTimer = null;
  const termsSeen = new Set();
  function termStart(e) {
    const el = e.target.closest && e.target.closest(".term");
    if (!el) return;
    clearTimeout(hoverTimer);
    hoverTimer = setTimeout(() => {
      const term = (el.dataset.term || el.textContent).toLowerCase().trim();
      if (termsSeen.has(term)) return;
      termsSeen.add(term);
      track("glossary_term_viewed", { term });
    }, 400);
  }
  document.addEventListener("mouseover", termStart);
  document.addEventListener("focusin", termStart);
  document.addEventListener("mouseout", e => { if (e.target.closest && e.target.closest(".term")) clearTimeout(hoverTimer); });

  /* ---------- search: what people look for, and what they can't find ---------- */
  let lastQuery = "", searchTimer = null;
  document.addEventListener("input", e => {
    if (e.target.id !== "siteSearch") return;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      const query = e.target.value.trim().toLowerCase();
      if (query.length < 2 || query === lastQuery) return;
      lastQuery = query;
      const n = (window.MI_SEARCH_INDEX || []).filter(x => x.text.toLowerCase().includes(query)).length;
      track("search_performed", { query, result_count: n, no_results: n === 0 });
    }, 800);
  });
})();
