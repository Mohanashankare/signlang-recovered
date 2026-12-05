/**
 * hand-art.js
 * -----------
 * Draws a decorative animated hand-landmark skeleton in the hero
 * "viewfinder" panel on the home page. This mirrors the exact 21-point /
 * connection structure MediaPipe Hands uses, so the illustration is a
 * faithful stand-in for what the backend actually overlays on real video.
 */

(function () {
  const svg = document.getElementById("handSvg");
  if (!svg) return;

  // Normalized (0-1) landmark positions approximating an open right hand,
  // scaled into the 400x300 viewBox. Loosely follows MediaPipe's 21-point
  // hand topology (wrist -> thumb -> index -> middle -> ring -> pinky).
  const points = [
    [0.50, 0.88], // 0 wrist
    [0.40, 0.78], [0.32, 0.66], [0.27, 0.55], [0.23, 0.46], // thumb
    [0.44, 0.58], [0.42, 0.38], [0.41, 0.24], [0.40, 0.13], // index
    [0.52, 0.55], [0.52, 0.32], [0.52, 0.16], [0.52, 0.05], // middle
    [0.60, 0.57], [0.62, 0.36], [0.63, 0.21], [0.64, 0.10], // ring
    [0.68, 0.62], [0.72, 0.46], [0.75, 0.35], [0.77, 0.26], // pinky
  ];

  const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const W = 400, H = 300;
  const toXY = ([nx, ny]) => [nx * W, ny * H];

  const linesGroup = document.getElementById("handLines");
  const dotsGroup = document.getElementById("handDots");

  connections.forEach(([a, b]) => {
    const [x1, y1] = toXY(points[a]);
    const [x2, y2] = toXY(points[b]);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", x1);
    line.setAttribute("y1", y1);
    line.setAttribute("x2", x2);
    line.setAttribute("y2", y2);
    line.setAttribute("class", "landmark-line");
    linesGroup.appendChild(line);
  });

  points.forEach(([nx, ny], i) => {
    const [x, y] = toXY([nx, ny]);
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", x);
    circle.setAttribute("cy", y);
    circle.setAttribute("r", i === 0 ? 5 : 3.4);
    circle.setAttribute("class", "landmark-dot");
    // Gentle staggered pulse so the constellation feels "alive" / tracking.
    circle.style.animation = `dotPulse 2.6s ease-in-out ${(i % 7) * 0.15}s infinite`;
    dotsGroup.appendChild(circle);
  });

  // Inject the keyframes once.
  const styleTag = document.createElement("style");
  styleTag.textContent = `
    @keyframes dotPulse {
      0%, 100% { opacity: 0.65; r: 3.4; }
      50% { opacity: 1; }
    }
  `;
  document.head.appendChild(styleTag);
})();
