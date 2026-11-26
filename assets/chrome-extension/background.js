// Llama Code: loads web pages in this browser for the Llama Code app's WebFetch
// tool, so pages see the user's own Chrome (their logins, history, GPU) instead
// of an automated one.
//
// The app reaches it through a native messaging host (`llama_code native-host`).
// It only does what the app asks: open a page in a minimized window of its own,
// read it with a script in an isolated world (pages can't see it), and close it.
// No DevTools protocol is used.

const HOST = 'com.llama_code.browser';
const VERSION = chrome.runtime.getManifest().version;
// The version of this code. Chrome can go on running an older copy of the code
// after the extension's files were updated (it reads the new manifest when it
// starts, but keeps the code it had): the app checks this and has it reload.
const CODE = '1.5.3';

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
  port.postMessage({ type: 'hello', version: VERSION, code: CODE, userAgent: navigator.userAgent });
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

// Every request gets an answer, also when something in here fails.
async function onMessage(msg) {
  try {
    await handle(msg);
  } catch (e) {
    if (msg.id !== undefined) reply({ id: msg.id, ok: false, error: String((e && e.message) || e) });
  }
}

// A window call that may never finish (seen on Wayland) must not hold up an
// answer: `null` after `ms`.
function within(ms, promise) {
  return Promise.race([promise, new Promise((r) => setTimeout(() => r(null), ms))]);
}

async function handle(msg) {
  if (msg.type === 'ping') {
    reply({ id: msg.id, ok: true, version: VERSION, code: CODE, userAgent: navigator.userAgent });
  } else if (msg.type === 'reload') {
    // The app updated the extension's files: load them.
    reply({ id: msg.id, ok: true });
    chrome.runtime.reload();
  } else if (msg.type === 'adopt') {
    await adopt();
  } else if (msg.type === 'used') {
    // From what the user did, not from window states: on Wayland a minimized
    // window can still say "maximized".
    const all = await within(2000, chrome.windows.getAll());
    // How the windows look, for diagnosis (no addresses or titles).
    const windows = (all || []).map((w) => ({ state: w.state, type: w.type, focused: w.focused, ours: ours.has(w.id) }));
    reply({ id: msg.id, ok: true, used, windows });
  } else if (msg.type === 'load') {
    try {
      reply({ id: msg.id, ok: true, ...(await load(msg.url, msg)) });
    } catch (e) {
      reply({ id: msg.id, ok: false, error: String((e && e.message) || e) });
    }
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The windows pages are loading in right now.
const ours = new Set();
// The title of page.html, which every page window shows first.
const PAGE_TITLE = 'Llama Code: loading a page';

// ---- a Chrome the app opened for its pages: its first windows are minimized,
// and the app closes it again later unless the user used it meanwhile.

let adoptUntil = 0;
let used = false;
// The windows Chrome opened at its start, kept minimized for a few seconds.
const startup = new Set();
// Page windows being created: Chrome reports them before `create` returns.
let creating = 0;

async function adopt() {
  adoptUntil = Date.now() + 6000;
  // What happened before this was Chrome starting up (its first window being
  // created and focused, often before the app's message arrives), not the user.
  used = false;
  for (const w of (await within(2000, chrome.windows.getAll())) || []) {
    if (!ours.has(w.id)) startup.add(w.id);
  }
  // On Wayland, a window minimized before the compositor shows it stays up:
  // ask a few times while Chrome starts.
  for (const delay of [0, 500, 1000, 2000, 3000, 4500, 6000]) {
    setTimeout(() => {
      for (const id of startup) chrome.windows.update(id, { state: 'minimized' }).catch(() => {});
    }, delay);
  }
}

chrome.windows.onCreated.addListener((w) => {
  if (creating > 0 || ours.has(w.id)) return;
  if (Date.now() < adoptUntil) {
    startup.add(w.id);
    chrome.windows.update(w.id, { state: 'minimized' }).catch(() => {});
  } else {
    used = true;
  }
});

chrome.windows.onRemoved.addListener((id) => startup.delete(id));

chrome.windows.onFocusChanged.addListener((id) => {
  if (id !== chrome.windows.WINDOW_ID_NONE && !ours.has(id) && Date.now() >= adoptUntil) used = true;
});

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

// Load `url` in a window of its own (minimized, not focused; an active tab
// opened in a minimized window would bring it up) and return the page once it
// has settled: loaded, its text no longer growing (or a few seconds after load,
// for pages with live parts), and no bot check showing (they often solve
// themselves and reload). A check still showing after a few seconds brings the
// window up, without focus: pages in a minimized window may be throttled, and
// some checks want a person to click.
async function load(url, opts) {
  let pageTimeout = opts.timeoutMs || 30000;
  let checkTimeout = opts.checkMs || 15000;
  const settleMax = opts.settleMs || 4000;
  const started = Date.now();
  let tabId = null;
  let windowId = null;
  let raised = false;
  let failed = null;
  const onError = (d) => {
    if (d.tabId === tabId && d.frameId === 0 && d.error !== 'net::ERR_ABORTED') failed = d.error;
  };
  chrome.webNavigation.onErrorOccurred.addListener(onError);
  try {
    creating += 1;
    let w;
    try {
      // First a page of ours, whose title the desktop (KWin) keeps minimized:
      // Chrome can't minimize its windows on Wayland.
      w = await chrome.windows.create({
        url: chrome.runtime.getURL('page.html'),
        focused: false,
        state: opts.windowState || 'minimized',
      });
    } finally {
      creating -= 1;
    }
    windowId = w.id;
    ours.add(windowId);
    tabId = w.tabs[0].id;
    // Let the window show that page's title first (the desktop knows it by it),
    // and give the desktop a moment.
    for (let i = 0; i < 20; i++) {
      const t = await chrome.tabs.get(tabId).catch(() => null);
      if (t && t.status === 'complete' && t.title === PAGE_TITLE) break;
      await sleep(50);
    }
    await sleep(100);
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
          // On KDE, KWin brings it up (the host asks it).
          const tab = await chrome.tabs.get(tabId).catch(() => null);
          if (port && tab && tab.title) port.postMessage({ type: 'raise', title: tab.title });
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
    return { ...s, challenge };
  } finally {
    chrome.webNavigation.onErrorOccurred.removeListener(onError);
    if (windowId !== null) {
      await chrome.windows.remove(windowId).catch(() => {});
      ours.delete(windowId);
    }
  }
}
