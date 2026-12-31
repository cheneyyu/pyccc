document.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("docquery");
  document.addEventListener("keydown", (event) => {
    if (event.key === "/" && !event.metaKey && !event.ctrlKey && !event.altKey &&
        !event.target.matches("input,textarea,[contenteditable]") && input) {
      event.preventDefault();
      input.focus();
    }
  });
  const nav = document.getElementById("navigation");
  if (nav) {
    const compact = window.matchMedia("(max-width: 860px)");
    const resize = () => {nav.open = !compact.matches;};
    resize();
    compact.addEventListener("change", resize);
    const current = nav.querySelector("li.current");
    if (current && current.offsetTop > nav.parentNode.clientHeight - 32) {
      nav.parentNode.scrollTop = current.offsetTop - nav.parentNode.clientHeight / 2;
    }
  }
  // A stand-alone vector image can be enlarged on small screens.
  document.querySelectorAll('.body img[src$=".svg"]').forEach(img => {
    if (img.closest("a") || !/\/(overview|ranking|alignment|evaluation|weighting|ensemble)\.svg$/.test(img.src)) return;
    const link = document.createElement("a");
    link.href = img.src;
    link.className = "diagram";
    link.title = "Open full-size diagram";
    img.before(link);
    link.append(img);
  });
  const figure = document.getElementById("mif");
  if (!figure) return;
  const caption = document.getElementById("explain");
  const messages = {
    all: caption.textContent,
    0: "CD74–CD44 contributes more in monocytes (0.667) than in B cells (0.500).",
    1: "CD74–CXCR4 contributes more in B cells (0.667) than in monocytes (0.500)."
  };
  const controls = figure.querySelector(".switch");
  controls.hidden = false;
  controls.addEventListener("click", (event) => {
    const choice = event.target.closest("button");
    if (!choice) return;
    const key = choice.dataset.focus;
    figure.dataset.focus = key;
    caption.textContent = messages[key];
    controls.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === choice)));
  });
});
