// The phrases a user may say about the page on screen, for the "vocabulary" message.
//
// The whole file is one expression that runs inside the page and returns a list:
//   Chrome extension:  chrome.scripting.executeScript({ target, files: ["web/page_phrases.js"] })
//   Playwright:        page.evaluate(open("page_phrases.js").read())
//
// What is in view comes first. What the user is typing is never read: not the value of a
// field, nor the text of an editor such as a mail or a chat message being written.
(() => {
  const MOST = 2000;
  const LONGEST = 100;
  const SILENT = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "TEXTAREA"]);
  const EDITORS = "textarea, [contenteditable]:not([contenteditable=false]), [role=textbox], [role=searchbox]";
  const shown = { checkOpacity: true, checkVisibilityCSS: true };
  // In a paragraph, only what speech does not spell: README.md, WhisperLiveKit, Q3, Ada Lovelace.
  const NAMES = /[\p{L}\d]+(?:[._\/-][\p{L}\d]+)+|\p{L}*\p{Ll}\p{Lu}\p{L}*|\p{Lu}[\p{Lu}\d]+|\p{Lu}\p{Ll}+(?: \p{Lu}\p{Ll}+)+/gu;
  const inView = new Set();
  const outOfView = new Set();

  const add = (text, element) => {
    const phrase = (text || "").replace(/\s+/g, " ").trim();
    if (phrase.length < 2 || (element.checkVisibility && !element.checkVisibility(shown))) return;
    const box = element.getBoundingClientRect();
    const seen = box.bottom > 0 && box.top < innerHeight && box.right > 0 && box.left < innerWidth;
    for (const each of phrase.length <= LONGEST ? [phrase] : phrase.match(NAMES) || []) {
      // "the end.Next sentence" is a missing space, not a name.
      if (!/\p{Ll}\.\p{Lu}/u.test(each) || phrase.length <= LONGEST) (seen ? inView : outOfView).add(each);
    }
  };

  const read = (root) => {
    for (const element of root.querySelectorAll("*")) {
      if (SILENT.has(element.tagName) || element.isContentEditable || element.closest(EDITORS)) continue;
      for (const name of ["aria-label", "placeholder", "title", "alt"]) add(element.getAttribute(name), element);
      if (element.matches("input[type=button], input[type=submit]")) add(element.value, element);
      // The text of a button or a cell is one phrase, even when part of it is in bold.
      const inline = element.matches("a, button, label, summary, td, th, [role]") && element.children.length < 4
        && !element.querySelector(EDITORS);
      if (inline) add(element.innerText, element);
      for (const node of element.childNodes) if (node.nodeType === Node.TEXT_NODE) add(node.data, element);
      if (element.shadowRoot) read(element.shadowRoot);
    }
  };

  if (document.designMode !== "on") {
    add(document.title, document.documentElement);
    read(document);
  }
  return [...new Set([...inView, ...outOfView])].slice(0, MOST);
})();
