// Enhances the slideable main navigation tab bar across all pages:
// centers the active tab without vertical scroll jump, updates left/right edge-fade
// scroll cues, and maps vertical mouse-wheel scrolling when the strip overflows.
(() => {
  if (window.__hearthNavTabsInit) return;
  window.__hearthNavTabsInit = true;

  function initNavWrap(wrap) {
    const nav = wrap.querySelector(".main-nav-tabs");
    if (!nav) return;

    function updateScrollHints() {
      const maxScroll = nav.scrollWidth - nav.clientWidth;
      const hasOverflow = maxScroll > 2;
      wrap.classList.toggle("can-scroll-left", hasOverflow && nav.scrollLeft > 4);
      wrap.classList.toggle("can-scroll-right", hasOverflow && nav.scrollLeft < maxScroll - 4);
    }

    function centerActiveTab() {
      const active = nav.querySelector(".console-tab.active");
      if (!active || nav.scrollWidth <= nav.clientWidth) return;
      const target = active.offsetLeft - (nav.clientWidth - active.offsetWidth) / 2;
      nav.scrollLeft = Math.max(0, Math.min(target, nav.scrollWidth - nav.clientWidth));
    }

    nav.addEventListener("scroll", updateScrollHints, { passive: true });
    nav.addEventListener("wheel", (event) => {
      if (nav.scrollWidth <= nav.clientWidth) return;
      if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
        nav.scrollLeft += event.deltaY;
        event.preventDefault();
      }
    }, { passive: false });

    window.addEventListener("resize", updateScrollHints, { passive: true });
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(updateScrollHints).observe(nav);
    }

    requestAnimationFrame(() => {
      centerActiveTab();
      updateScrollHints();
    });
  }

  function setup() {
    document.querySelectorAll(".main-nav-wrap").forEach(initNavWrap);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setup, { once: true });
  } else {
    setup();
  }
})();
