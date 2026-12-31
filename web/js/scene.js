// Three.js WebGL Point-Cloud Hero Scene ("Cross into the frequency domain").
// One point per pixel of the 224x224 face crop (~50,176 points).
// Morphs from flat RGB face (uMorph = 0) into 3D inferno frequency terrain (uMorph = 1).
// Pauses when tab hidden or off-screen. Caps DPR at 2. Disposes GPU resources on image change.

import * as THREE from "/static/vendor/three/three.module.min.js";

const GRID = 224;

const VERTEX_SHADER = `
  attribute vec3 aColorFace;
  attribute vec3 aColorSpec;
  attribute float aHeight;

  uniform float uMorph;
  uniform float uPointSize;
  uniform float uTime;
  uniform float uScanActive;
  uniform float uScanPos;

  varying vec3 vColor;
  varying float vScanGlow;

  void main() {
    float z = aHeight * 1.38 * uMorph;
    vec3 pos = vec3(position.x, position.y, z);

    // Subtle organic wave during morph transition only
    float mid = sin(uMorph * 3.14159265);
    pos.z += mid * 0.08 * sin(pos.x * 5.0 + uTime * 2.4) * cos(pos.y * 5.0 - uTime * 1.8);

    // Indeterminate scan plane along Y during analysis
    float dist = abs(position.y - uScanPos);
    vScanGlow = uScanActive * smoothstep(0.08, 0.0, dist);
    pos.z += vScanGlow * 0.14;

    vColor = mix(aColorFace, aColorSpec, smoothstep(0.12, 0.88, uMorph));

    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    float sizeBoost = mix(1.0, 1.18 + aHeight * 0.5, uMorph);
    gl_PointSize = clamp(uPointSize * sizeBoost * (3.2 / -mvPosition.z), 1.0, 5.5);
  }
`;

const FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vScanGlow;

  void main() {
    vec2 c = gl_PointCoord - 0.5;
    if (dot(c, c) > 0.25) discard;
    vec3 scanTint = vec3(0.988, 0.647, 0.039); // #FCA50A
    vec3 col = mix(vColor, scanTint, vScanGlow * 0.85);
    gl_FragColor = vec4(col, 1.0);
  }
`;

// Inferno colormap stops matching tokens.css
const INFERNO_STOPS = [
  [0.00, 0x42 / 255, 0x0A / 255, 0x68 / 255], // #420A68
  [0.28, 0x93 / 255, 0x26 / 255, 0x67 / 255], // #932667
  [0.56, 0xDD / 255, 0x51 / 255, 0x3A / 255], // #DD513A
  [0.82, 0xFC / 255, 0xA5 / 255, 0x0A / 255], // #FCA50A
  [1.00, 0xFC / 255, 0xFF / 255, 0xA4 / 255], // #FCFFA4
];

function sampleInferno(t) {
  const x = Math.max(0, Math.min(1, t));
  for (let i = 0; i < INFERNO_STOPS.length - 1; i++) {
    const a = INFERNO_STOPS[i];
    const b = INFERNO_STOPS[i + 1];
    if (x >= a[0] && x <= b[0]) {
      const f = (x - a[0]) / (b[0] - a[0]);
      return [
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
      ];
    }
  }
  const last = INFERNO_STOPS[INFERNO_STOPS.length - 1];
  return [last[1], last[2], last[3]];
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${src}`));
    img.src = src;
  });
}

function extractPixels(img, size) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size).data;
}

export function canUseWebGL() {
  try {
    const c = document.createElement("canvas");
    return Boolean(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl")));
  } catch {
    return false;
  }
}

export function createFrequencyScene(container, options = {}) {
  const reducedMotion = Boolean(options.reducedMotion);
  if (reducedMotion || !canUseWebGL() || !container) {
    return { supported: false };
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  } catch {
    return { supported: false };
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  container.appendChild(renderer.domElement);
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  renderer.domElement.style.display = "block";
  renderer.domElement.setAttribute("aria-hidden", "true");

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 20);
  camera.position.set(0, 0, 4.15);

  const group = new THREE.Group();
  scene.add(group);

  let points = null;
  let geometry = null;
  let material = null;

  let morphTarget = 0;
  let morphCurrent = 0;
  let tiltX = 0;
  let tiltY = 0;
  let pointerX = 0;
  let pointerY = 0;
  let scanActive = false;
  let isVisible = true;
  let isTabHidden = document.hidden;
  let destroyed = false;
  let rafId = null;
  let loadToken = 0;

  function resize() {
    if (destroyed) return;
    const rect = container.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Slightly pull back on narrow viewports so the full cloud fits
    camera.position.z = w < 520 ? 4.9 : 4.05;
    camera.updateProjectionMatrix();
    if (material) {
      material.uniforms.uPointSize.value = w < 520 ? 1.85 : 2.35;
    }
  }

  function disposeCurrent() {
    if (points) {
      group.remove(points);
      points = null;
    }
    if (geometry) {
      geometry.dispose();
      geometry = null;
    }
    if (material) {
      material.dispose();
      material = null;
    }
  }

  async function loadPair(faceSrc, spectrumSrc) {
    const token = ++loadToken;
    const [faceImg, specImg] = await Promise.all([loadImage(faceSrc), loadImage(spectrumSrc)]);
    if (destroyed || token !== loadToken) return;

    const faceData = extractPixels(faceImg, GRID);
    const specData = extractPixels(specImg, GRID);

    const count = GRID * GRID;
    const positions = new Float32Array(count * 3);
    const faceColors = new Float32Array(count * 3);
    const specColors = new Float32Array(count * 3);
    const heights = new Float32Array(count);

    const span = 2.55;
    for (let y = 0; y < GRID; y++) {
      for (let x = 0; x < GRID; x++) {
        const i = y * GRID + x;
        const px = i * 4;
        const u = x / (GRID - 1) - 0.5;
        const v = 0.5 - y / (GRID - 1);

        positions[i * 3] = u * span;
        positions[i * 3 + 1] = v * span;
        positions[i * 3 + 2] = 0;

        faceColors[i * 3] = faceData[px] / 255;
        faceColors[i * 3 + 1] = faceData[px + 1] / 255;
        faceColors[i * 3 + 2] = faceData[px + 2] / 255;

        // Spectrum luminance drives both terrain height and inferno color
        const lum = (0.299 * specData[px] + 0.587 * specData[px + 1] + 0.114 * specData[px + 2]) / 255;
        const boosted = Math.pow(lum, 0.92);
        heights[i] = boosted;
        const [ir, ig, ib] = sampleInferno(boosted);
        specColors[i * 3] = ir;
        specColors[i * 3 + 1] = ig;
        specColors[i * 3 + 2] = ib;
      }
    }

    disposeCurrent();

    geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("aColorFace", new THREE.BufferAttribute(faceColors, 3));
    geometry.setAttribute("aColorSpec", new THREE.BufferAttribute(specColors, 3));
    geometry.setAttribute("aHeight", new THREE.BufferAttribute(heights, 1));

    const rect = container.getBoundingClientRect();
    material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: {
        uMorph: { value: morphCurrent },
        uPointSize: { value: rect.width < 520 ? 1.85 : 2.35 },
        uTime: { value: 0 },
        uScanActive: { value: scanActive ? 1.0 : 0.0 },
        uScanPos: { value: 0.0 },
      },
      transparent: true,
      depthTest: true,
    });

    points = new THREE.Points(geometry, material);
    group.add(points);
    renderOnce(performance.now());
  }

  function renderOnce(nowMs) {
    if (!points || !material || destroyed) return;
    const t = nowMs * 0.001;
    morphCurrent += (morphTarget - morphCurrent) * 0.14;
    if (Math.abs(morphTarget - morphCurrent) < 0.001) morphCurrent = morphTarget;

    const baseTiltX = morphCurrent * -0.58;
    const baseTiltY = morphCurrent * 0.24;
    const targetRotX = baseTiltX + pointerY * 0.18;
    const targetRotY = baseTiltY + pointerX * 0.24;

    tiltX += (targetRotX - tiltX) * 0.1;
    tiltY += (targetRotY - tiltY) * 0.1;

    group.rotation.x = tiltX;
    group.rotation.y = tiltY;

    material.uniforms.uMorph.value = morphCurrent;
    material.uniforms.uTime.value = t;
    material.uniforms.uScanActive.value = scanActive ? 1.0 : 0.0;
    material.uniforms.uScanPos.value = Math.sin(t * 2.1) * 1.25;

    renderer.render(scene, camera);
  }

  function loop(nowMs) {
    if (destroyed || !isVisible || isTabHidden) {
      rafId = null;
      return;
    }
    renderOnce(nowMs);
    rafId = requestAnimationFrame(loop);
  }

  function startLoop() {
    if (rafId == null && !destroyed && isVisible && !isTabHidden) {
      rafId = requestAnimationFrame(loop);
    }
  }

  function stopLoop() {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  // Pointer tilt
  function onPointerMove(e) {
    const rect = container.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointerX = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
    pointerY = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
  }
  function onPointerLeave() {
    pointerX = 0;
    pointerY = 0;
  }
  container.addEventListener("pointermove", onPointerMove);
  container.addEventListener("pointerleave", onPointerLeave);

  // Pause when off-screen
  const io = new IntersectionObserver(
    (entries) => {
      isVisible = Boolean(entries[0] && entries[0].isIntersecting);
      if (isVisible) startLoop();
      else stopLoop();
    },
    { threshold: 0.02 }
  );
  io.observe(container);

  // Pause when tab hidden
  function onVisibility() {
    isTabHidden = document.hidden;
    if (isTabHidden) stopLoop();
    else startLoop();
  }
  document.addEventListener("visibilitychange", onVisibility);

  // Resize observer
  const ro = new ResizeObserver(() => resize());
  ro.observe(container);
  resize();
  startLoop();

  return {
    supported: true,
    loadPair,
    setMorph(val) {
      morphTarget = Math.max(0, Math.min(1, Number(val) || 0));
      if (!rafId) renderOnce(performance.now());
    },
    getMorph() {
      return morphTarget;
    },
    setScanActive(active) {
      scanActive = Boolean(active);
    },
    destroy() {
      destroyed = true;
      stopLoop();
      io.disconnect();
      ro.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      container.removeEventListener("pointermove", onPointerMove);
      container.removeEventListener("pointerleave", onPointerLeave);
      disposeCurrent();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    },
  };
}
