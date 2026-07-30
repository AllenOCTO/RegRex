function initializeTutorialCodeControls() {
  const notebook = document.querySelector(".jupyter-wrapper .jp-Notebook");
  if (!notebook || notebook.dataset.codeControlsInitialized === "true") {
    return;
  }
  notebook.dataset.codeControlsInitialized = "true";

  const codeBlocks = Array.from(notebook.querySelectorAll(".jp-Cell-inputWrapper"));
  if (codeBlocks.length === 0) {
    return;
  }

  for (const codeBlock of codeBlocks) {
    const details = document.createElement("details");
    details.className = "tutorial-code";
    details.open = true;

    const summary = document.createElement("summary");
    summary.textContent = "Code";
    details.append(summary);
    details.addEventListener("toggle", updateButton);
    codeBlock.replaceWith(details);
    details.append(codeBlock);
  }

  const controls = document.createElement("div");
  controls.className = "tutorial-code-controls";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "md-button md-button--primary";

  function updateButton() {
    const allOpen = Array.from(notebook.querySelectorAll("details.tutorial-code")).every(
      (details) => details.open,
    );
    button.textContent = allOpen ? "Collapse all code" : "Expand all code";
    button.dataset.action = allOpen ? "collapse" : "expand";
  }

  button.addEventListener("click", () => {
    const open = button.dataset.action === "expand";
    for (const details of notebook.querySelectorAll("details.tutorial-code")) {
      details.open = open;
    }
    updateButton();
  });
  controls.append(button);
  notebook.prepend(controls);
  updateButton();
}

if (typeof document$ !== "undefined") {
  document$.subscribe(initializeTutorialCodeControls);
} else {
  document.addEventListener("DOMContentLoaded", initializeTutorialCodeControls);
}
