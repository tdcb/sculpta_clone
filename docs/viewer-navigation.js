export function enableWasd(viewer) {
  const keys = new Map([
    ["KeyW", [0, 1]], ["KeyS", [0, -1]],
    ["KeyA", [-1, 0]], ["KeyD", [1, 0]],
  ]);
  const pressed = new Set();
  let frame = 0;
  let previousTime;

  function stop() {
    pressed.clear();
    cancelAnimationFrame(frame);
    frame = 0;
    previousTime = undefined;
  }

  function move(time) {
    if (previousTime !== undefined) {
      const elapsed = Math.min((time - previousTime) / 1000, 0.05);
      const { theta, radius } = viewer.getCameraOrbit();
      const { x, y, z } = viewer.getCameraTarget();
      let right = 0;
      let forward = 0;
      for (const code of pressed) {
        const [dx, dz] = keys.get(code);
        right += dx;
        forward += dz;
      }
      const speed = elapsed * Math.max(0.1, radius * 0.30) /
        Math.max(1, Math.hypot(right, forward));
      const sin = Math.sin(theta);
      const cos = Math.cos(theta);
      const nextX = x + speed * (right * cos - forward * sin);
      const nextZ = z + speed * (-right * sin - forward * cos);
      // Translate the orbit target and camera together on the ground plane.
      viewer.cameraTarget = `${nextX}m ${y}m ${nextZ}m`;
      viewer.jumpCameraToGoal();
    }
    previousTime = time;
    frame = requestAnimationFrame(move);
  }

  window.addEventListener("keydown", (event) => {
    if (!viewer.loaded || event.defaultPrevented || !keys.has(event.code) ||
        event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest?.("input, textarea, select, [contenteditable]")) return;
    event.preventDefault();
    pressed.add(event.code);
    if (!frame) frame = requestAnimationFrame(move);
  });
  window.addEventListener("keyup", (event) => {
    pressed.delete(event.code);
    if (!pressed.size) stop();
  });
  window.addEventListener("blur", stop);
  document.addEventListener("visibilitychange", stop);
}
