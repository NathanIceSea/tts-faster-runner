// Apply the chosen theme before the first paint. Loaded as a plain blocking script by the admin page and by the
// page shown without the admin token; js/main.js keeps the theme in step afterwards.
{
  let choice = null;
  try {
    choice = localStorage.getItem('tts-theme');
  } catch {
    // Blocked storage: follow the system.
  }
  const dark = choice === 'dark' || (choice !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
}
