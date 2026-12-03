# Web access

## WebFetch

WebFetch reads a page and gives the model its main text as Markdown (menus, ads and scripts
left out, links shortened). It also reads plain text, JSON, PDFs (with `pdftotext` from
`poppler-utils`) and images. Long pages come in parts. Pages are cached for 15 minutes.

Requests carry Chrome's TLS and HTTP/2 fingerprint and headers
([wreq](https://github.com/0x676e67/wreq)), which gets past checks that turn away ordinary
HTTP clients. A page that still refuses (Cloudflare's "Just a moment…", a 401 or 403, a
JavaScript check) or shows nothing without JavaScript is loaded in a browser instead. What
stays blocked, like a CAPTCHA that wants a person, is reported so the model looks
elsewhere.

Settings → Web → **Load pages in a browser** picks which browser:

- **Your Chrome** (default): your running Chrome, through the Llama Code extension. Sites see
  the browser they already trust, logged in as you. Each page opens in a minimized window
  of its own and is closed when read; the visits stay in your history. If a bot check stays
  up, the window comes forward so it can finish or you can solve it.
- **Separate**: a hidden Chrome of the app's own with a fresh profile and no logins. It also
  stands in while your Chrome isn't connected.
- **Off**: no browser.

When no browser gets the page (none installed, **Off**, or still blocked there), WebFetch asks
again posing as Safari, then as the link previews of Slack and iMessage, which many sites
let through so shared links show a preview. The page says which one got it. These tricks come
from [sharp-search](https://github.com/Belluxx/sharp-search). On its list of 61 pages behind
bot checks (Cloudflare, Akamai, DataDome, PerimeterX and others), WebFetch without a browser
read 35 before and 42 with them (sharp-search: 38 in the same run); a site's verdict also
depends on the IP and the day. Anubis's proof-of-work page and Akamai's and DuckDuckGo's
CAPTCHAs are recognized as bot checks too.

Except in Bypass mode, reading a page asks first; **Always allow** on the card covers that
site in this project folder.

## WebSearch

WebSearch searches Google in your own Chrome, through the extension, whatever Settings → Web
says: Google turns automated browsers away. The model gets the results (title, link,
snippet) and Google's AI Overview, and reads the pages that matter with WebFetch.

Without the extension connected, or when Google turns a search away, WebSearch asks Yahoo,
Bing and DuckDuckGo directly (their plain HTML pages, posing as Safari), at once, and merges
their lists: a page several engines list goes up. The results say where they came from and
which engine didn't answer (DuckDuckGo asks for a CAPTCHA after many searches in a row). On
25 coding and documentation searches the expected site was in the top 5 every time. The idea
is sharp-search's, which merges engines through SearXNG.

## Setting up the extension

1. Installing the app (`llama_code install`, see [Install](install.md)) writes the
   extension and registers its helper with Chrome. Settings → Web → **Set up** does the same.
2. In Chrome, open `chrome://extensions` and turn on **Developer mode** (top right).
3. Click **Load unpacked** and choose `~/.local/share/llama_code/browser/extension`.

`llama-code setup-chrome` says whether it is connected. The app updates the extension's files
when it changes and asks Chrome to reload it.

When Chrome is closed, the app opens it as usual and minimizes it at once, then closes it
again after 5 idle minutes, unless you used it meanwhile. Chrome can't minimize its own
windows on Wayland, so on KDE Plasma the app has KWin do it. If the extension doesn't connect
after Chrome starts, the separate Chrome stands in and the app waits 10 minutes before trying
again.

On other Wayland desktops (GNOME, Sway, Hyprland…) nothing can keep those windows out of
sight, so the app doesn't use your Chrome there: pages load in the separate Chrome and
searches go to Yahoo, Bing and DuckDuckGo. Settings → Web → **Show Chrome's page windows**
uses your Chrome anyway, each page showing a window until it is read. On X11 Chrome minimizes
them itself.

Chrome or Chromium installed as a Flatpak or a Snap (Ubuntu's Chromium is only a Snap) can't
be used yet: its sandbox keeps out the extension's helper and the separate Chrome's profile
folder. Settings → Web and `llama-code doctor` name it; install Google Chrome from
google.com/chrome, or Chromium from your distribution's packages.

## Trying it by hand

```bash
llama-code fetch https://example.com            # what the model would get
llama-code fetch --browser https://example.com  # load it in a browser right away
llama-code fetch --raw https://example.com      # the plain response: status, headers, body
llama-code web-search "rust async traits"       # a Google search through your Chrome
llama-code web-search --engines "rust async traits"  # Yahoo, Bing and DuckDuckGo instead
```
