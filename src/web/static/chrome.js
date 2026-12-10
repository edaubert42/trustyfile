// TrustyFile — the theme toggle in the header every page shares (src/site/chrome.py).
// The choice is applied before the first paint (THEME_SCRIPT); this only
// flips it and keeps it for the next visit. Pages without the button stay dark.
(function () {
    var toggle = document.querySelector('.tf-theme-toggle');
    if (!toggle) return;
    toggle.addEventListener('click', function () {
        var root = document.documentElement;
        var next = root.dataset.theme === 'light' ? 'dark' : 'light';
        root.dataset.theme = next;
        try { localStorage.setItem('tf-theme', next); } catch (e) { /* private mode */ }
    });
})();
