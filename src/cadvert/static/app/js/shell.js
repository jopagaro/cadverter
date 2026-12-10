// What a web page can't do by itself, asked of the desktop app around it (windows/app). In a
// plain browser (cadvert-server, then /app/) each has a fallback.

const invoke = window.__TAURI__?.core.invoke;
export const inApp = Boolean(invoke);

/** API keys: Windows Credential Manager in the app, this browser's storage otherwise. */
export async function loadKey(provider) {
  if (inApp) return (await invoke('load_key', { provider })) || '';
  return localStorage.getItem(`cadvert_key_${provider}`) || '';
}

export async function saveKey(provider, key) {
  if (inApp) await invoke('save_key', { provider, key });
  else if (key) localStorage.setItem(`cadvert_key_${provider}`, key);
  else localStorage.removeItem(`cadvert_key_${provider}`);
}

/** Save a file where the user chooses. Resolves to false if they cancel. */
export async function saveFile(name, blob) {
  if (inApp) {
    return invoke('save_file', await blob.arrayBuffer(), { headers: { 'x-name': encodeURIComponent(name) } });
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
  return true;
}

/** The CAD file the app was opened with (a double-click in Explorer), or null. */
export async function openedFile() {
  if (!inApp) return null;
  const name = await invoke('opened_file_name');
  return name ? new File([await invoke('opened_file')], name) : null;
}

/** Called when another CAD file is opened while the app is running. */
export function onFileOpened(callback) {
  window.addEventListener('cadvert-file-opened', callback);
}

export const engineLog = () => invoke('engine_log');
