// Crosshair tooltip for the server-rendered line charts.
// Reads the data embedded in data-chart; inserts text with textContent only.
(function () {
  function nearest(points, x) {
    let best = null;
    for (const p of points) {
      if (p[1] === null) continue;
      if (best === null || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
    }
    return best;
  }

  function bind(svg) {
    if (svg.dataset.bound) return;
    svg.dataset.bound = "1";
    const data = JSON.parse(svg.dataset.chart);
    const box = svg.closest(".chart-box");
    const tip = box.querySelector(".tooltip");
    const line = svg.querySelector(".crosshair");

    function show(evt) {
      const pt = svg.createSVGPoint();
      pt.x = evt.clientX;
      pt.y = evt.clientY;
      const local = pt.matrixTransform(svg.getScreenCTM().inverse());
      const frac = (local.x - data.x.left) / data.x.width;
      if (frac < 0 || frac > 1) return hide();
      const x = data.x.min + frac * (data.x.max - data.x.min);
      const anchor = nearest(data.series[0].points, x) || [x, null];
      const lx = data.x.left + data.x.width * (anchor[0] - data.x.min) / (data.x.max - data.x.min);
      line.setAttribute("x1", lx);
      line.setAttribute("x2", lx);
      line.setAttribute("visibility", "visible");
      tip.replaceChildren();
      const head = document.createElement("div");
      head.className = "tip-head";
      head.textContent = data.x.label + ": " + Number(anchor[0]).toFixed(1);
      tip.appendChild(head);
      for (const s of data.series) {
        const p = nearest(s.points, anchor[0]);
        const row = document.createElement("div");
        row.className = "tip-row";
        const key = document.createElement("span");
        key.className = "swatch-line s" + s.slot;
        const value = document.createElement("strong");
        value.textContent = p ? Number(p[1]).toFixed(1) + " " + data.unit : "-";
        const name = document.createElement("span");
        name.textContent = " " + s.name;
        row.append(key, value, name);
        tip.appendChild(row);
      }
      tip.hidden = false;
      const rect = box.getBoundingClientRect();
      const left = Math.min(evt.clientX - rect.left + 12, rect.width - tip.offsetWidth - 4);
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = Math.max(0, evt.clientY - rect.top - tip.offsetHeight - 8) + "px";
    }

    function hide() {
      line.setAttribute("visibility", "hidden");
      tip.hidden = true;
    }

    svg.addEventListener("pointermove", show);
    svg.addEventListener("pointerleave", hide);
  }

  function bindAll() {
    document.querySelectorAll("svg.line-chart[data-chart]").forEach(bind);
  }

  document.addEventListener("DOMContentLoaded", bindAll);
  document.addEventListener("htmx:afterSettle", bindAll);
})();
