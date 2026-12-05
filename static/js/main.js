/**
 * main.js
 * -------
 * Shared, site-wide JavaScript: scroll-reveal animation for elements with
 * the `.fade-up` class. Page-specific logic (upload / webcam / result)
 * lives in its own file to keep concerns separated.
 */

document.addEventListener("DOMContentLoaded", () => {
  const revealTargets = document.querySelectorAll(".fade-up");

  if ("IntersectionObserver" in window && revealTargets.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.15 }
    );
    revealTargets.forEach((el) => observer.observe(el));
  } else {
    // Fallback: just show everything immediately.
    revealTargets.forEach((el) => el.classList.add("visible"));
  }
});

/**
 * Small shared helpers used by both upload.js and webcam.js.
 */
const SignalUtils = {
  formatSeconds(seconds) {
    return `${Number(seconds).toFixed(2)}s`;
  },

  showAlert(alertEl, message) {
    alertEl.textContent = message;
    alertEl.classList.add("active");
  },

  hideAlert(alertEl) {
    alertEl.classList.remove("active");
    alertEl.textContent = "";
  },

  downloadTextFile(filename, text) {
    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  },
};
