// The one place where a native app can say that it shows this page. The page works the same without it.
//
// Before the page loads, the app may set (Swift: WKUserScript at document start, Kotlin: addDocumentStartJavaScript):
//
//   window.SaySoShell = {
//     name: "ios",                 // any short word; shown nowhere
//     openSettings() { ... },      // optional: opens the app's own settings; the page then offers a button for it
//     talk() { ... },              // optional: starts a conversation with the app's own microphone; the page then offers a button
//     went(address) { ... },       // optional: is told whenever the page shows another screen
//   };
//
// The page then leaves out its own top bar, because the app has one. To go to a screen the app loads its address, such as
// /people/Maya, or calls window.SaySoPage.go("/people/Maya") when the page is open already. Described in docs/interfaces/admin-api.md.

const given = typeof window.SaySoShell === "object" && window.SaySoShell ? window.SaySoShell : null;

export const shell = {
  isApp: Boolean(given),
  can: (what) => typeof given?.[what] === "function",
  tell(what, ...args) {
    try {
      if (shell.can(what)) given[what](...args);
    } catch (error) {
      console.warn("the app did not take this:", what, error);
    }
  },
};

export function prepare(go) {
  if (shell.isApp) document.documentElement.dataset.shell = "app";
  window.SaySoPage = Object.freeze({ go });
}
