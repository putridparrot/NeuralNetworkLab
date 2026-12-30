// The little that has to be JavaScript: the browser's own theme, storage and splash. Everything else is C#.
window.NeuralNetworkLab = {
    // kept for the next start's splash, which shows before the app's settings can be read
    rememberTheme: function (mode) {
        try { localStorage.setItem("nl-theme", mode); } catch (e) { /* storage refused */ }
    },

    osPrefersDark: function () {
        return window.matchMedia("(prefers-color-scheme: dark)").matches;
    },

    hideSplash: function () {
        const splash = document.getElementById("nl-splash");
        if (splash) {
            splash.classList.add("out");
            setTimeout(function () {
                splash.remove();
                document.documentElement.classList.remove("nl-theme-dark", "nl-theme-light");
            }, 300);
        }
    },

    // keeps drawing when the pointer leaves the pad mid-stroke
    capturePointer: function (element, pointerId) {
        try { element.setPointerCapture(pointerId); } catch (e) { /* the pointer has already gone */ }
    },

    scrollToEnd: function (element) {
        if (element) { element.scrollTop = element.scrollHeight; }
    },

    copy: async function (text) {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch (e) { /* not every web view allows it: the old way */ }
        const box = document.createElement("textarea");
        box.value = text;
        box.style.position = "fixed";
        document.body.append(box);
        box.select();
        const copied = document.execCommand("copy");
        box.remove();
        return copied;
    },

    // whether there's a page to go back to, and one to go forward to
    places: function () {
        const at = (history.state && history.state.nlPlace) || 0;
        return [at > 0, at < (window.NeuralNetworkLab.lastPlace || 0)];
    },

    go: function (by) { history.go(by); }
};

// The browser won't say where it is in its history, so number each page as it's added.
(function () {
    const push = history.pushState, replace = history.replaceState;
    const place = function () { return (history.state && history.state.nlPlace) || 0; };
    history.replaceState = function (state, title, url) {
        replace.call(history, Object.assign({}, state, { nlPlace: place() }), title, url);
    };
    history.pushState = function (state, title, url) {
        if (url && new URL(url, location.href).href === location.href) {
            history.replaceState(state, title, url); // choosing the page you're on isn't somewhere new to go back from
            return;
        }

        const next = place() + 1;
        window.NeuralNetworkLab.lastPlace = next; // going somewhere new forgets what was forward
        push.call(history, Object.assign({}, state, { nlPlace: next }), title, url);
    };
})();
