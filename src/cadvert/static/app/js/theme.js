// Runs before the page is drawn, so it never flashes in the wrong theme.
(() => {
  const system = matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;

  function saved() {
    try { return localStorage.getItem('cadvert_theme') || 'system'; } catch { return 'system'; }
  }
  function apply() {
    const choice = saved();
    root.dataset.theme = choice === 'system' ? (system.matches ? 'dark' : 'light') : choice;
    window.dispatchEvent(new Event('themechange'));
  }
  system.addEventListener('change', apply);
  window.cadvertTheme = {
    saved,
    set(choice) { localStorage.setItem('cadvert_theme', choice); apply(); },
  };
  apply();
})();
