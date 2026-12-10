// What js/viewer.js needs from three.js, bundled into src/cadvert/static/app/js/vendor/three.js.
// To update it, in an empty folder:
//
//   npm init -y && npm i three@0.187.0 esbuild
//   npx esbuild three-entry.js --bundle --format=esm --minify --target=es2022 --legal-comments=none
//
// and put the result under the licence comment at the top of the vendored file.
export {
  AmbientLight, BufferAttribute, BufferGeometry, Color, DirectionalLight, DoubleSide, Group,
  LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, MeshPhongMaterial, PerspectiveCamera,
  Raycaster, Scene, Vector2, Vector3, WebGLRenderer,
} from 'three';
export { OrbitControls } from 'three/addons/controls/OrbitControls.js';
