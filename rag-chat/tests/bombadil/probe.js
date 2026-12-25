// Put into every page by serve.py, before the page's own scripts. It answers confirm() by turns, watches what the
// page sends, and keeps what the spec reads in window.__probe. It removes its own <script>, so nothing it holds
// counts as page text.
(() => {
  document.currentScript.remove();
  const store = (key, value) => {
    if (value !== undefined) sessionStorage.setItem("__probe_" + key, JSON.stringify(value));
    return JSON.parse(sessionStorage.getItem("__probe_" + key) || "null");
  };
  const probe = (window.__probe = {
    secrets: Array.from(new Set([...(store("secrets") || []), ...__SECRETS__])),
    createdHere: [], // secrets of the keys made on this page load: #secret shows the last one, or the one before
    // until the page has read the new reply
    unconfirmed: [], // destructive requests sent without a fresh, accepted confirm()
    streaming: 0, // chat replies still arriving
    checking: 0, // failed replies whose error is still being looked for: the spec stays on the page
    silentFailures: [], // failed replies that showed no error, or left the page unable to send
    seen: store("seen") || {},
  });
  const saw = (what) => store("seen", Object.assign(probe.seen, { [what]: (probe.seen[what] || 0) + 1 }));

  // Alternate confirm() accept/refuse across calls (including reloads) for coverage,
  // but keep acceptance strictly in-memory and one-shot per request so stale confirms
  // never survive across non-destructive fetches or page loads.
  let fetchSeq = 0;
  let confirmedAtSeq = -1;
  window.confirm = () => {
    const next = !store("confirmTurn");
    store("confirmTurn", next);
    confirmedAtSeq = next ? fetchSeq : -1;
    saw(next ? "confirm accepted" : "confirm refused");
    return next;
  };
  window.alert = () => {};
  window.prompt = () => null;

  const DESTRUCTIVE = /^\/(api-keys\/(?!session$)|conversations\/|api\/voice\/clones\/)/;
  const realFetch = window.fetch.bind(window);

  const visible = (el) => el && el.checkVisibility() && el.textContent.trim();
  const FAILURE = /fail|cut off|no response|error/i;

  // The page has 1 s to say that a reply failed and to let the user send again. The status has to be written after
  // the request went out: an error still showing from the reply before doesn't count.
  function expectError(kind, statusWritten, onDone) {
    saw("failed reply: " + kind);
    probe.checking += 1;
    const until = Date.now() + 1000;
    let said = false;
    const look = () => {
      const status = document.getElementById("status");
      said = said || (statusWritten() && visible(status) && FAILURE.test(status.textContent));
      const usable = !document.getElementById("send").disabled || probe.streaming > 0;
      if (!(said && usable) && Date.now() < until) return void setTimeout(look, 25);
      probe.checking -= 1;
      if (onDone) onDone();
      if (said && usable) return;
      probe.silentFailures.push(`${kind}: ${said ? "send stayed disabled" : "no visible error"}`);
    };
    look();
  }

  async function chat(args) {
    probe.streaming += 1;
    let written = false;
    const statusEl = document.getElementById("status");
    const observer = statusEl ? new MutationObserver(() => { written = true; }) : null;
    if (observer) observer.observe(statusEl, { childList: true });
    let disconnected = false;
    const disconnect = () => {
      if (disconnected) return;
      disconnected = true;
      if (observer) observer.disconnect();
    };
    let ended = false;
    const end = (kind) => {
      if (ended) return;
      ended = true;
      probe.streaming -= 1;
      if (kind) expectError(kind, () => written, disconnect);
      else {
        disconnect();
        saw("answered reply");
      }
    };
    let response;
    try {
      response = await realFetch(...args);
    } catch (e) {
      end("request failed");
      throw e;
    }
    if (!response.ok || !response.body) {
      end("status " + response.status);
      return response;
    }
    // Hand the body on chunk by chunk, reading along to know how the reply ended.
    let text = "";
    const decoder = new TextDecoder();
    const reader = response.body.getReader();
    const body = new ReadableStream({
      async pull(controller) {
        let part;
        try {
          part = await reader.read();
        } catch (e) {
          end("connection lost");
          return controller.error(e);
        }
        if (!part.done) {
          text += decoder.decode(part.value, { stream: true });
          return controller.enqueue(part.value);
        }
        const failed = /^data: \{"error"/m.test(text) ? "error event" : !/^data: \[DONE\]/m.test(text) ? "no [DONE]"
          : !/"content":"/.test(text) ? "empty" : null;
        end(failed);
        controller.close();
      },
      cancel() {
        if (!ended) {
          ended = true;
          probe.streaming -= 1;
        }
        disconnect();
      },
    });
    return new Response(body, { status: response.status, headers: response.headers });
  }

  window.fetch = async (...args) => {
    const url = new URL(args[0] instanceof Request ? args[0].url : args[0], location.href);
    const method = ((args[1] && args[1].method) || (args[0] instanceof Request && args[0].method) || "GET").toUpperCase();
    const seq = fetchSeq;
    fetchSeq += 1;
    const wasConfirmed = confirmedAtSeq === seq;
    confirmedAtSeq = -1; // one yes, one immediately following request
    if (method === "DELETE" && DESTRUCTIVE.test(url.pathname)) {
      saw("DELETE " + url.pathname.split("/").slice(1, -1).join("/"));
      if (!wasConfirmed) probe.unconfirmed.push(url.pathname);
    }
    if (method === "POST" && url.pathname === "/chat") return chat(args);
    const response = await realFetch(...args);
    if (method === "POST" && url.pathname === "/api-keys" && response.ok) {
      const { secret } = await response.clone().json();
      probe.createdHere.push(secret);
      probe.secrets.push(secret);
      store("secrets", probe.secrets);
      saw("key created");
    }
    if (url.pathname === "/api/guard/check" && response.ok) {
      const { safe } = await response.clone().json();
      saw(safe ? "guard: safe" : "guard: unsafe");
    }
    return response;
  };
})();
