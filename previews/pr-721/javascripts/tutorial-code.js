function initializeTutorialCodeControls() {
  const notebook = document.querySelector(".jupyter-wrapper .jp-Notebook");
  if (!notebook || notebook.dataset.codeControlsInitialized === "true") {
    return;
  }
  notebook.dataset.codeControlsInitialized = "true";

  const codeBlocks = Array.from(
    notebook.querySelectorAll(".jp-CodeCell > .jp-Cell-inputWrapper"),
  );
  if (codeBlocks.length === 0) {
    return;
  }

  for (const codeBlock of codeBlocks) {
    const input = codeBlock.querySelector(":scope > .jp-InputArea");
    if (!input) {
      continue;
    }

    codeBlock.classList.add("tutorial-code");
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "tutorial-code-toggle";
    toggle.setAttribute("aria-expanded", "true");
    toggle.textContent = "Hide code";
    toggle.addEventListener("click", () => {
      setCodeVisibility(codeBlock, toggle.getAttribute("aria-expanded") !== "true");
      updateButton();
    });
    codeBlock.prepend(toggle);
  }

  const controls = document.createElement("div");
  controls.className = "tutorial-code-controls";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "md-button md-button--primary";

  function updateButton() {
    const allOpen = Array.from(notebook.querySelectorAll(".tutorial-code-toggle")).every(
      (toggle) => toggle.getAttribute("aria-expanded") === "true",
    );
    button.textContent = allOpen ? "Hide all code" : "Show all code";
    button.dataset.action = allOpen ? "hide" : "show";
  }

  button.addEventListener("click", () => {
    const visible = button.dataset.action === "show";
    for (const codeBlock of notebook.querySelectorAll(".tutorial-code")) {
      setCodeVisibility(codeBlock, visible);
    }
    updateButton();
  });
  controls.append(button);
  notebook.prepend(controls);
  updateButton();
}

function setCodeVisibility(codeBlock, visible) {
  const input = codeBlock.querySelector(":scope > .jp-InputArea");
  const toggle = codeBlock.querySelector(":scope > .tutorial-code-toggle");
  if (!input || !toggle) {
    return;
  }
  input.hidden = !visible;
  toggle.setAttribute("aria-expanded", String(visible));
  toggle.textContent = visible ? "Hide code" : "Show code";
}

if (typeof document$ !== "undefined") {
  document$.subscribe(initializeTutorialCodeControls);
} else {
  document.addEventListener("DOMContentLoaded", initializeTutorialCodeControls);
}
