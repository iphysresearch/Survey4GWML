// Share the blog's MapMyVisitors counter; keep a visible fallback if it is blocked.
(function () {
  'use strict';

  var host = document.getElementById('site-visitor-map');
  var canvas = document.getElementById('site-visitor-map-canvas');
  var status = document.getElementById('site-visitor-map-status');
  if (!host || !canvas || !status || document.getElementById('mapmyvisitors')) return;

  var channels = getComputedStyle(document.body).backgroundColor.match(/[0-9.]+/g);
  var rgb = channels && channels.length >= 3 ? channels.slice(0, 3).map(Number) : [255, 255, 255];
  if (channels && channels.length === 4 && Number(channels[3]) === 0) rgb = [255, 255, 255];
  var background = rgb.map(function (channel) {
    return Math.round(channel).toString(16).padStart(2, '0');
  }).join('');
  var dark = rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114 < 128;
  var params = new URLSearchParams({
    cl: dark ? 'ffffff' : '080808',
    w: String(Math.min(300, host.clientWidth || 300)),
    t: 'tt',
    d: 'fDGXEKwkIjpXkmbF-qWHFQos-ka-wzQ5YHEnYx0vacI',
    co: background,
    cmo: '3acc3a',
    cmn: 'ff5353',
    ct: dark ? 'ffffff' : '666666'
  });
  host.dataset.state = 'loading';
  function unavailable() {
    host.dataset.state = 'unavailable';
    status.hidden = false;
    status.textContent = 'Visitor map is temporarily unavailable or blocked by your browser.';
  }
  // The provider loads data after its script has loaded. onload alone is not proof
  // of a working map. Continue observing after a timeout to allow a slow recovery.
  var observer = new MutationObserver(function () {
    if (!canvas.querySelector('#mapmyvisitors-widget svg') || canvas.querySelector('.mapmyvisitors-loading')) return;
    observer.disconnect();
    clearTimeout(timeout);
    host.dataset.state = 'ready';
    status.hidden = true;
    var link = canvas.querySelector('#mapmyvisitors-widget');
    if (link && link.href.indexOf('http:') === 0) link.href = link.href.replace('http:', 'https:');
  });
  observer.observe(canvas, {childList: true, subtree: true});
  var timeout = setTimeout(unavailable, 15000);
  var script = document.createElement('script');
  script.id = 'mapmyvisitors';
  script.async = true;
  script.src = 'https://mapmyvisitors.com/map.js?' + params.toString();
  script.onerror = function () { clearTimeout(timeout); observer.disconnect(); unavailable(); };
  canvas.appendChild(script);
}());
