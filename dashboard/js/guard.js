// Customer Pulse — load-failure guard.
// If this page is opened as a local file (file://) or the data fetch fails
// for any other reason, show a clear on-page explanation instead of quietly
// rendering empty chart boxes. Include this script BEFORE the page's own
// data-loading script.
window.CPGuard = (function () {
  function banner(message, detail) {
    const el = document.createElement('div');
    el.style.cssText = [
      'position:fixed', 'top:0', 'left:0', 'right:0', 'z-index:9999',
      'background:#F2DCD5', 'color:#5A2419', 'border-bottom:1px solid #A8412E',
      'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif',
      'font-size:14px', 'line-height:1.5', 'padding:14px 24px',
    ].join(';');
    el.innerHTML = `<strong>Data didn't load, so charts/tables below are empty.</strong> ${message}` +
      (detail ? `<div style="margin-top:6px;font-family:Consolas,monospace;font-size:12px;opacity:0.8;">${detail}</div>` : '');
    document.body.prepend(el);
  }

  function checkProtocolOrWarn() {
    if (location.protocol === 'file:') {
      banner(
        'This page was opened directly from disk (file://), and browsers block local data ' +
        'requests from file:// pages. Serve this folder over HTTP instead — e.g. run ' +
        '<code>python -m http.server 8000</code> in the dashboard folder and open ' +
        '<code>http://localhost:8000/' + location.pathname.split('/').pop() + '</code>.'
      );
      return true; // is blocked
    }
    return false;
  }

  function reportFetchFailure(err) {
    banner(
      'The dashboard could not load its data files. If you\'re running a local server, ' +
      'confirm the <code>data/</code> folder sits next to this HTML file and the server is ' +
      'serving from the <code>dashboard/</code> directory.',
      String(err && err.message ? err.message : err)
    );
  }

  return { checkProtocolOrWarn, reportFetchFailure };
})();
