using Microsoft.AspNetCore.Components;
using Microsoft.JSInterop;

namespace NeuralNetworkLab.Desktop;

/// <summary>
/// What <c>--check</c> does: uses the app in its real window, then exits with 0 if it worked. It shows that a download has
/// everything it needs, on systems nobody is sitting at (see .github/workflows/release.yml).
/// </summary>
internal sealed class StartupCheck : ComponentBase
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(90);

    // each has to be true before the next is tried
    private static readonly (string What, string Script)[] Steps =
    [
        ("the page is there", "!!document.querySelector('.nl-page')"),
        ("its styles have loaded", "getComputedStyle(document.querySelector('.nl-main')).display == 'flex' && [...document.styleSheets].some(s => s.href?.includes('NeuralNetworkLab.styles'))"),
        ("its scripts have loaded", "!!window.NeuralNetworkLab && !!customElements.get('fluent-button')"),
        ("the Run button can be pressed", "(() => { const run = [...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == '▶ Run'); run?.click(); return !!run; })()"),
        ("the network is learning", "+document.querySelector('.nl-stat b').innerText > 5")
    ];

    private static string _waitingFor = "the window to open";

    [Inject] private IJSRuntime JS { get; set; } = default!;

    /// <summary>Gives up if the window never gets as far as running this.</summary>
    public static void StartWatching() => new Thread(() =>
    {
        Thread.Sleep(Patience);
        Finish($"FAILED, still waiting for: {_waitingFor}", 1);
    }) { IsBackground = true }.Start();

    protected override async Task OnAfterRenderAsync(bool firstRender)
    {
        if (!firstRender)
        {
            return;
        }

        foreach (var (what, script) in Steps)
        {
            _waitingFor = what;
            while (!await IsTrue(script))
            {
                await Task.Delay(200);
            }

            Console.WriteLine($"ok: {what}");
        }

        Finish("The app works.", 0);
    }

    private async Task<bool> IsTrue(string script)
    {
        try
        {
            return await JS.InvokeAsync<bool>("eval", script);
        }
        catch (JSException)
        {
            return false; // not there yet
        }
    }

    private static void Finish(string message, int code)
    {
        Console.WriteLine(message);
        Console.Out.Flush();
        Environment.Exit(code);
    }
}
