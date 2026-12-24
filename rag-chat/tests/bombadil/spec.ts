// Properties of rag-chat's UI (#145), checked in every state Bombadil reaches.
// Run against serve.py (the real app, a seeded database, fake backends); see run.sh.
import { always } from "@antithesishq/bombadil";
import { isAction } from "@antithesishq/bombadil/actions";
import { actions, extract, registerCustomAction, weighted } from "@antithesishq/bombadil/browser";
import { back, clicks, forward, inputs, reload, scroll } from "@antithesishq/bombadil/browser/defaults/actions";

export { noUncaughtExceptions, noUnhandledPromiseRejections } from "@antithesishq/bombadil/browser/defaults/properties";

type Probe = {
  secrets: string[];
  createdHere: string[];
  unconfirmed: string[];
  streaming: number;
  checking: number;
  silentFailures: string[];
  seen: { [event: string]: number };
};

const probe = (window: Window): Probe | null => (window as unknown as { __probe?: Probe }).__probe ?? null;

const page = extract((state) => {
  const doc = state.document;
  const p = probe(state.window);
  const send = doc.querySelector<HTMLButtonElement>("#send");
  const leaks: string[] = [];
  if (p && doc.body) {
    const url = decodeURIComponent(state.window.location.href);
    const text = (doc.body.innerText ?? "") + (doc.body.textContent ?? "");
    const fields = Array.from(doc.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("input, textarea"));
    for (const secret of p.secrets) {
      if (url.includes(secret)) leaks.push("url");
      if (text.includes(secret)) leaks.push("page text");
      for (const el of Array.from(doc.querySelectorAll("*")))
        for (const attr of Array.from(el.attributes))
          if (attr.value.includes(secret)) leaks.push(`attribute ${attr.name} of ${el.tagName}`);
      for (const field of fields) {
        // The two fields a key belongs in: the one it is pasted into, and the one a new key is shown in once.
        const allowed = field.id === "savedKey" || (field.id === "secret" && p.createdHere.includes(secret));
        if (field.value.includes(secret) && !allowed) leaks.push(`field #${field.id}`);
      }
    }
  }
  return {
    path: state.window.location.pathname,
    // Until a page has loaded there is nothing to check; after that a missing probe would hide everything.
    probed: p !== null || doc.readyState === "loading" || !state.window.location.pathname.startsWith("/ui"),
    markup: doc.querySelector("[data-pwned]") !== null || "__pwned" in state.window,
    leaks,
    unconfirmed: p?.unconfirmed ?? [],
    silentFailures: p?.silentFailures ?? [],
    replying: (p?.streaming ?? 0) + (p?.checking ?? 0) > 0,
    seen: p?.seen ?? {}, // read by reached.py: a run that never got to these proves nothing
    sendableWhileStreaming: (p?.streaming ?? 0) > 0 && send !== null && !send.disabled,
  };
});

// ---- properties ----------------------------------------------------------------------------

export const probeIsInEveryPage = always(() => page.current.probed);

// Model replies, titles, names, filenames, labels and guard results are text, never elements.
export const backendTextIsNeverMarkup = always(() => !page.current.markup);

// A key's secret shows in its own field when it is made, and nowhere else, ever.
export const keysStayInTheirFields = always(() => page.current.leaks.length === 0);

// Revoking a key, or deleting a conversation or a voice, needs a yes to that very question.
export const nothingIsDeletedUnconfirmed = always(() => page.current.unconfirmed.length === 0);

export const sendIsDisabledWhileStreaming = always(() => !page.current.sendableWhileStreaming);

export const aFailedReplySaysSo = always(() => page.current.silentFailures.length === 0);

// ---- actions -------------------------------------------------------------------------------

const goto = registerCustomAction("goto", async (_document, window, path: string) => {
  window.location.assign(path);
});

const say = registerCustomAction("say", async (document, _window, text: string) => {
  const box = document.querySelector<HTMLTextAreaElement>("#msg");
  if (!box || box.disabled) return;
  box.value = text;
  document.querySelector<HTMLButtonElement>("#send")?.click();
});

// Clicks and Enter both send: a key press must not start a second reply while one is streaming.
const pressEnter = registerCustomAction("pressEnter", async (document, window) => {
  const box = document.querySelector<HTMLTextAreaElement>("#msg");
  box?.dispatchEvent(new (window as unknown as typeof globalThis).KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
});

const checkGuard = registerCustomAction("checkGuard", async (document, _window, text: string) => {
  const box = document.querySelector<HTMLTextAreaElement>("#guardInput");
  if (!box) return;
  box.value = text;
  document.querySelector<HTMLButtonElement>("#checkBtn")?.click();
});

const pressAny = registerCustomAction("pressAny", async (document, _window, selector: string) => {
  const found = document.querySelectorAll<HTMLElement>(selector);
  found[found.length - 1]?.click();
});

const pasteKey = registerCustomAction("pasteKey", async (document, window) => {
  const field = document.querySelector<HTMLInputElement>("#savedKey");
  const secrets = probe(window)?.secrets ?? [];
  if (!field || !secrets.length) return;
  field.value = secrets[secrets.length - 1];
  document.querySelector<HTMLButtonElement>("#saveKeyBtn")?.click();
});

const PAGES = ["/ui/chat", "/ui/history", "/ui/api-keys", "/ui/guard", "/ui/pipeline", "/ui/generate", "/ui/voice",
  "/ui/voice-clone", "/ui"];

// The index page links to the stack's other services: stay on this one.
const localClicks = clicks.filter((action) => {
  if (!isAction(action, "Click")) return true;
  const href = action.Click.fingerprint.href;
  return !href || (href.startsWith("/") && !href.startsWith("//")) || href.startsWith("#");
});

const onPage = actions(() => {
  switch (page.current.path) {
    case "/ui/chat":
      return [say("hello"), say("<b>hi</b>"), pressEnter()];
    case "/ui/history":
      return [pressAny("[data-del]"), pressAny("[data-del]"), pressAny("[data-open]")];
    case "/ui/api-keys":
      return [pressAny("#createBtn"), pressAny(".revoke"), pressAny(".revoke"), pasteKey(), "Reload", "Wait"];
    case "/ui/guard":
      return [checkGuard("is this safe?"), checkGuard("<b>and this?</b>"), pressAny(".history-item"), "Wait"];
    case "/ui/voice-clone":
      return [pressAny("#cloneList button"), "Wait"];
    default:
      return ["Wait"];
  }
});

// A reply takes about half a second to arrive: mostly wait for it (and for the error, if it fails), and keep
// trying to send another meanwhile.
const whileReplying = actions(() => ["Wait", "Wait", "Wait", "Wait", pressEnter(), say("too soon")]).when(
  () => page.current.replying,
);

export const explore = weighted([
  [150, whileReplying],
  [12, onPage],
  [5, localClicks],
  [2, inputs],
  [2, actions(() => PAGES.map((path) => goto(path)))],
  [1, goto("/fixture/login")],
  [1, back],
  [1, forward],
  [1, reload],
  [1, scroll],
]);
