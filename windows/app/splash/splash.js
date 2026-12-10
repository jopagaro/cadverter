// Shown until the engine's own page is ready, and again if the engine stops.
const $ = (id) => document.getElementById(id);
const { invoke } = window.__TAURI__.core;

let slow;
function starting() {
  $('starting').hidden = false;
  $('failed').hidden = $('slow').hidden = true;
  clearTimeout(slow);
  slow = setTimeout(() => { $('slow').hidden = false; }, 8000);
}

// src/engine.rs loads this page as index.html#<what went wrong>.
async function show() {
  const reason = decodeURIComponent(location.hash.slice(1));
  if (!reason) return starting();
  clearTimeout(slow);
  $('reason').textContent = reason;
  $('log').textContent = await invoke('engine_log');
  $('starting').hidden = true;
  $('failed').hidden = false;
}

$('retry').onclick = () => { history.replaceState(null, '', location.pathname); starting(); invoke('restart_engine'); };
window.addEventListener('hashchange', show);
show();
