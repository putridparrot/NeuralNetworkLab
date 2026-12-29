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
    }
};
