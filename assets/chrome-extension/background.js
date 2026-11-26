// Llama Code: loads web pages in this browser for the Llama Code app's WebFetch
// tool, so pages see the user's own Chrome (their logins, history, GPU) instead
// of an automated one.
//
// The app reaches it through a native messaging host (`llama_code native-host`).
// It only does what the app asks: open a page in a minimized window of its own,
// read it with a script in an isolated world (pages can't see it), close it, and
// remove the visits it added to the history. No DevTools protocol is used.

const HOST = 'com.llama_code.browser';
const VERSION = chrome.runtime.getManifest().version;

let port = null;

function connect() {
  if (port) return;
  try {
    port = chrome.runtime.connectNative(HOST);
  } catch (e) {
    port = null;
    return;
  }
  port.onMessage.addListener(onMessage);
  port.onDisconnect.addListener(() => {
    void chrome.runtime.lastError;
    port = null;
  });
  port.postMessage({ type: 'hello', version: VERSION, userAgent: navigator.userAgent });
}

// The host can be missing (the app isn't set up yet) or exit; keep trying.
// An open native port keeps this service worker running.
chrome.alarms.create('connect', { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(connect);
chrome.runtime.onStartup.addListener(connect);
chrome.runtime.onInstalled.addListener(connect);
connect();

function reply(msg) {
  if (port) port.postMessage(msg);
}

async function onMessage(msg) {
  if (msg.type === 'ping') {
    reply({ id: msg.id, ok: true, version: VERSION, userAgent: navigator.userAgent });
  } else if (msg.type === 'reload') {
    // The app updated the extension's files: load them.
    reply({ id: msg.id, ok: true });
    chrome.runtime.reload();
  } else if (msg.type === 'windows') {
    // Windows the user has open: the app quits a Chrome it started only if none.
    const all = await chrome.windows.getAll();
    reply({ id: msg.id, ok: true, windows: all.filter((w) => !ours.has(w.id)).length });
  } else if (msg.type === 'load') {
    try {
      reply({ id: msg.id, ok: true, ...(await load(msg.url, msg)) });
    } catch (e) {
      reply({ id: msg.id, ok: false, error: String((e && e.message) || e) });
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- each page loads in a window of its own: minimized, not focused, closed
// when read. (An active tab opened in a minimized window would bring it up.)
// A popup window: Chrome leaves those out of the session it restores. No tab
// group to label it: Chrome saves groups to the bookmarks bar.

// The windows pages are loading in right now.
const ours = new Set();

// ---- reading a page (these run in the page, in an isolated world)

function probe() {
  const h = document.documentElement ? document.documentElement.outerHTML.slice(0, 300000) : '';
  const t = document.title || '';
  return {
    ready: document.readyState,
    n: document.body ? document.body.innerText.length : 0,
    check:
      /just a moment|attention required|checking your browser|prove your humanity|access to this page has been denied|verify you are human|are you a robot/i.test(t) ||
      /^(one moment|please wait)/i.test(t.trim()) ||
      location.pathname.startsWith('/sorry/') ||
      /_cf_chl_opt|captcha-delivery\.com|<div id="px-captcha"|name="js_challenge"/.test(h),
  };
}

function snapshot() {
  const nav = performance.getEntriesByType('navigation')[0] || {};
  const html = document.contentType === 'text/html' || document.contentType === 'application/xhtml+xml';
  return {
    url: location.href,
    title: document.title,
    type: document.contentType,
    status: nav.responseStatus || 0,
    visibility: document.visibilityState,
    html: document.documentElement ? document.documentElement.outerHTML.slice(0, 8000000) : '',
    text: html ? '' : document.body ? document.body.innerText : '',
  };
}

async function run(tabId, func) {
  const [r] = await chrome.scripting.executeScript({ target: { tabId }, func });
  return r.result;
}

// Remove the history entries this visit added (a page the user visited before
// keeps its history: visits can't be removed one by one).
async function forget(urls, since) {
  for (const url of new Set(urls.filter(Boolean))) {
    try {
      const visits = await chrome.history.getVisits({ url });
      if (visits.length > 0 && visits.every((v) => v.visitTime >= since)) {
        await chrome.history.deleteUrl({ url });
      }
    } catch {}
  }
}

// Load `url` and return the page once it has settled: loaded, its text no
// longer growing (or a few seconds after load, for pages with live parts), and
// no bot check showing (they often solve themselves and reload). A check still
// showing after a few seconds brings the window up, without focus: pages in a
// minimized window may be throttled, and some checks want a person to click.
async function load(url, opts) {
  let pageTimeout = opts.timeoutMs || 30000;
  let checkTimeout = opts.checkMs || 15000;
  const settleMax = opts.settleMs || 4000;
  const started = Date.now();
  let tabId = null;
  let windowId = null;
  let raised = false;
  let failed = null;
  // Every address the tab showed (redirects, bot checks reloading, script
  // navigation): their history entries go afterwards.
  const visited = [url];
  const onError = (d) => {
    if (d.tabId === tabId && d.frameId === 0 && d.error !== 'net::ERR_ABORTED') failed = d.error;
  };
  const onVisit = (d) => {
    if (d.tabId === tabId && d.frameId === 0) visited.push(d.url);
  };
  const visits = [
    chrome.webNavigation.onCommitted,
    chrome.webNavigation.onHistoryStateUpdated,
    chrome.webNavigation.onReferenceFragmentUpdated,
  ];
  chrome.webNavigation.onErrorOccurred.addListener(onError);
  for (const e of visits) e.addListener(onVisit);
  try {
    const w = await chrome.windows.create({
      url: 'about:blank',
      type: 'popup',
      focused: false,
      state: opts.windowState || 'minimized',
    });
    windowId = w.id;
    ours.add(windowId);
    tabId = w.tabs[0].id;
    await chrome.tabs.update(tabId, { url });
    let last = -1;
    let steady = 0;
    let challenge = false;
    let checkSince = null;
    let loadedSince = null;
    while (Date.now() - started < pageTimeout) {
      await sleep(300);
      if (failed) throw new Error(`the page didn't load (${failed})`);
      let p = null;
      try {
        p = await run(tabId, probe);
      } catch {}
      if (!p) {
        // Mostly a navigation in progress.
        steady = 0;
        continue;
      }
      challenge = p.check;
      if (!challenge) {
        checkSince = null;
      } else {
        checkSince = checkSince || Date.now();
        if (!raised && Date.now() - checkSince > 3000) {
          raised = true;
          await chrome.windows.update(windowId, { state: 'normal', focused: false }).catch(() => {});
          checkTimeout = Math.max(checkTimeout, 25000);
          pageTimeout += 10000;
        }
        if (Date.now() - checkSince > checkTimeout) break;
      }
      if (p.ready === 'complete' && !challenge) {
        loadedSince = loadedSince || Date.now();
        steady = p.n === last ? steady + 1 : 0;
        last = p.n;
        if (steady >= 3 || Date.now() - loadedSince > settleMax) break;
      } else {
        loadedSince = null;
        steady = 0;
        last = p.n;
      }
    }
    let s = null;
    for (let i = 0; i < 10 && !s; i++) {
      s = await run(tabId, snapshot).catch(() => null);
      if (!s) await sleep(300);
    }
    if (!s) throw new Error("the page couldn't be read");
    visited.push(s.url);
    return { ...s, challenge };
  } finally {
    chrome.webNavigation.onErrorOccurred.removeListener(onError);
    for (const e of visits) e.removeListener(onVisit);
    if (windowId !== null) {
      await chrome.windows.remove(windowId).catch(() => {});
      ours.delete(windowId);
      forget(visited, started);
    }
  }
}
