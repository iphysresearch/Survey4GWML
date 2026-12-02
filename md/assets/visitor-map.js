// Share the blog's MapMyVisitors statistics and match the surrounding page.
(function () {
  'use strict';

  var host = document.getElementById('site-visitor-map');
  if (!host || document.getElementById('mapmyvisitors')) return;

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
  var script = document.createElement('script');
  script.id = 'mapmyvisitors';
  script.async = true;
  script.src = 'https://mapmyvisitors.com/map.js?' + params.toString();
  host.appendChild(script);
}());
