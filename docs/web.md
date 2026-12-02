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
- **Off**: such pages are reported as blocked.

Except in Bypass mode, reading a page asks first; **Always allow** on the card covers that
site in this project folder.

## WebSearch

WebSearch searches Google in your own Chrome, through the extension, whatever Settings → Web
says: Google turns automated browsers away. The model gets the results (title, link,
snippet) and Google's AI Overview, and reads the pages that matter with WebFetch. Without the
extension connected, a search fails and says why.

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

## Trying it by hand

```bash
llama-code fetch https://example.com            # what the model would get
llama-code fetch --browser https://example.com  # load it in a browser right away
llama-code fetch --raw https://example.com      # the plain response: status, headers, body
llama-code web-search "rust async traits"       # a Google search through your Chrome
```
