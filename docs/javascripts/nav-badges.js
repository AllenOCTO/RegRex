/*
 * Mark sidebar entries with the interface a page uses: Hydra configuration,
 * the Python API, or both.
 *
 * The mapping lives in `extra.interface_badges` in mkdocs.yml and reaches the
 * page as JSON through `docs/overrides/main.html`, so adding or retagging a
 * page is a configuration change rather than an edit here.
 */
(function () {
  "use strict";

  /** Convert a docs source path into the URL path MkDocs serves it at. */
  function sourceToUrlPath(source) {
    var path = source.replace(/\.(md|ipynb)$/, "");
    if (path === "index") {
      path = "";
    } else if (path.endsWith("/index")) {
      path = path.slice(0, -"/index".length);
    }
    return path ? "/" + path + "/" : "/";
  }

  function readConfig() {
    var node = document.getElementById("interface-badges");
    if (!node) {
      return null;
    }
    try {
      var config = JSON.parse(node.textContent);
      if (!config || !config.pages) {
        return null;
      }
      var labels = config.labels || {};
      return {
        labels: labels,
        pages: config.pages,
        order: Object.keys(labels),
      };
    } catch (error) {
      return null;
    }
  }

  /** Order badge keys by where they appear in `labels`; unknown keys go last. */
  function sortByLabelOrder(keys, order) {
    return keys.slice().sort(function (a, b) {
      var ai = order.indexOf(a);
      var bi = order.indexOf(b);
      return (ai === -1 ? order.length : ai) - (bi === -1 ? order.length : bi);
    });
  }

  /*
   * Rows that need the badge for one page.
   *
   * With `toc.integrate`, the drawer renders the current page's row as a
   * <label> that opens the inline table of contents and hides the <a> beside
   * it, while wider layouts show the <a> and hide the label. Only one is ever
   * visible, so badge both and the right one shows at any width.
   *
   * A section that has an index page wraps its link and its expand toggle in a
   * `.md-nav__container`; there both are visible, so the link alone is badged.
   */
  function badgeTargets(link) {
    var targets = [link];
    var parent = link.parentElement;
    if (!parent || !parent.classList.contains("md-nav__item")) {
      return targets;
    }
    Array.prototype.forEach.call(parent.children, function (sibling) {
      if (
        sibling !== link &&
        sibling.tagName === "LABEL" &&
        sibling.classList.contains("md-nav__link")
      ) {
        targets.push(sibling);
      }
    });
    return targets;
  }

  function buildBadge(key, labels) {
    var label = labels[key] || {};
    var badge = document.createElement("span");
    badge.className = "nav-badge nav-badge--" + key;
    badge.textContent = label.text || key;
    // Tooltip plus an accessible name, since the short text is an abbreviation.
    badge.title = label.title || label.text || key;
    badge.setAttribute("aria-label", badge.title);
    return badge;
  }

  function decorate() {
    var config = readConfig();
    if (!config) {
      return;
    }

    // Longest URL path first, so /guides/data-preparation/tables/ is not
    // claimed by a shorter path that happens to be a suffix of it.
    var entries = Object.keys(config.pages)
      .map(function (source) {
        return { path: sourceToUrlPath(source), keys: config.pages[source] };
      })
      .filter(function (entry) {
        return Array.isArray(entry.keys) && entry.keys.length > 0;
      })
      .sort(function (a, b) {
        return b.path.length - a.path.length;
      });

    var links = document.querySelectorAll(
      ".md-sidebar--primary .md-nav__link[href]"
    );

    Array.prototype.forEach.call(links, function (link) {
      // Table-of-contents links point within the current page; skip them.
      if (link.getAttribute("href").indexOf("#") === 0) {
        return;
      }
      if (link.querySelector(".nav-badge")) {
        return;
      }

      var pathname;
      try {
        pathname = new URL(link.href, window.location.href).pathname;
      } catch (error) {
        return;
      }
      if (!pathname.endsWith("/")) {
        pathname += "/";
      }

      var match = null;
      for (var i = 0; i < entries.length; i++) {
        if (pathname.endsWith(entries[i].path)) {
          match = entries[i];
          break;
        }
      }
      if (!match) {
        return;
      }

      // Render in the order the labels are declared, so a page that lists its
      // interfaces the other way round still reads the same in the sidebar.
      var keys = sortByLabelOrder(match.keys, config.order);

      badgeTargets(link).forEach(function (target) {
        if (target.querySelector(".nav-badge")) {
          return;
        }
        var group = document.createElement("span");
        group.className = "nav-badge-group";
        keys.forEach(function (key) {
          group.appendChild(buildBadge(key, config.labels));
        });
        // Appended to the row itself, not inside `.md-ellipsis`, which clips
        // overflow and would hide the badges in the narrow drawer. Last, so
        // the title is read before its tags; the stylesheet then pushes the
        // group to the right edge to line the badges up in their own column.
        target.appendChild(group);
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", decorate);
  } else {
    decorate();
  }
})();
