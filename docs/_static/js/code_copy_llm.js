// Move the copy-to-llm plugin's per-code-block button into Material's code
// toolbar (nav.md-code__nav) so it sits next to the built-in copy button.
// The plugin looks for `.md-clipboard` to attach to, but public mkdocs-material
// renders `.md-code__button` inside `nav.md-code__nav`, so without this the
// plugin's button lands on its own line below the code block.
(function () {
  function relocate() {
    document.querySelectorAll(".highlight").forEach(function (block) {
      var button = block.querySelector(":scope > .copy-to-llm-code");
      var nav = block.querySelector(".md-code__nav");
      if (!button || !nav) return;
      // Drop the classes that make Material draw a second copy icon via ::after.
      button.classList.remove("md-clipboard", "md-icon");
      button.classList.add("md-code__button");
      nav.appendChild(button);
    });
  }

  // Use Material's own (translated) "Copied to clipboard" text when available.
  function copiedText(fallback) {
    try {
      var config = JSON.parse(document.getElementById("__config").textContent);
      return config.translations["clipboard.copied"] || fallback;
    } catch (e) {
      return fallback;
    }
  }

  // The plugin shows its own fixed, centered, pink toast. Replace it with
  // Material's notification (alert$) so both copy buttons confirm the same way
  // and follow the theme's light/dark colors. The observer callback runs before
  // the browser paints, so the plugin's toast never shows.
  if (typeof alert$ !== "undefined") {
    new MutationObserver(function (mutations) {
      mutations.forEach(function (mutation) {
        mutation.addedNodes.forEach(function (node) {
          if (node.classList && node.classList.contains("copy-to-llm-toast")) {
            var text = node.textContent.replace(/!$/, "");
            // Keep distinct messages (e.g. "Link copied"), unify the generic one.
            var message = /^Content copied/.test(text) ? copiedText(text) : text;
            node.remove();
            alert$.next(message);
          }
        });
      });
    }).observe(document.body, { childList: true });
  }

  // Run after the plugin's own document$ subscriber has injected its buttons.
  // document$ first emits on DOMContentLoaded (after all scripts have loaded),
  // then on every instant navigation; the timeout puts us after the plugin.
  function schedule() {
    setTimeout(relocate, 0);
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(schedule);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule);
  } else {
    schedule();
  }
})();
