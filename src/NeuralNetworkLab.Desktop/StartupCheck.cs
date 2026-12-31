using Microsoft.AspNetCore.Components;
using Microsoft.JSInterop;

namespace NeuralNetworkLab.Desktop;

/// <summary>
/// What <c>--check</c> does: uses the app in its real window, trains a network and closes the window as a person would.
/// <c>--check-again</c>, run after it, opens the app again and looks for what was learnt. Each exits with 0 if it worked.
/// They show that a download has everything it needs, and keeps what it learns, on systems nobody is sitting at (see
/// .github/workflows/release.yml).
/// </summary>
internal sealed class StartupCheck : ComponentBase
{
    private const string OpenDigits = "(() => { const link = document.querySelector('.nl-main a[href$=\"/digits\"]'); link?.click(); return !!link; })()";
    private const string DigitsEpoch = "+[...document.querySelectorAll('.nl-stat')].find(s => s.innerText.includes('Epoch') && location.pathname.endsWith('/digits')).querySelector('b').innerText";
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(90);

    // each has to be true before the next is tried
    private static readonly (string What, string Script)[] Opening =
    [
        ("the page is there", "!!document.querySelector('.nl-page')"),
        ("its styles have loaded", "getComputedStyle(document.querySelector('.nl-main')).display == 'flex' && [...document.styleSheets].some(s => s.href?.includes('NeuralNetworkLab.styles'))"),
        ("its scripts have loaded", "!!window.NeuralNetworkLab && !!customElements.get('fluent-button')")
    ];

    private const string PressRun = "(() => { const run = [...document.querySelectorAll('fluent-button')].find(b => b.textContent.trim() == '▶ Run'); run?.click(); return !!run; })()";

    private static readonly (string What, string Script)[] First =
    [
        .. Opening,
        ("the Run button can be pressed", PressRun),
        ("the network is learning", "+document.querySelector('.nl-stat b').innerText > 5"),
        ("the Digits page can be opened", OpenDigits),
        ("the digits have loaded", $"{DigitsEpoch} == 0"),
        ("they can be run", PressRun),
        ("the digits network is learning", $"{DigitsEpoch} >= 2") // and still is when the window closes
    ];

    private static readonly (string What, string Script)[] Again =
    [
        .. Opening,
        ("the Digits page can be opened", OpenDigits),
        ("the digits network is still trained", $"{DigitsEpoch} >= 2 && document.body.innerText.includes('Still trained from last time')")
    ];

    private static string _waitingFor = "the window to open";
    private static bool _again;

    [Inject] private IJSRuntime JS { get; set; } = default!;

    /// <summary>Where the app keeps things while it's being checked, away from the user's own.</summary>
    public static string Folder { get; } = Path.Combine(Path.GetTempPath(), "neuralnetworklab-check");

    /// <summary>Closes the window, the way its close button does.</summary>
    public static Action Close { get; set; } = () => { };

    /// <summary>Removes what an earlier check learnt, or it could be taken for this one's.</summary>
    public static void Forget()
    {
        var trained = Path.Combine(Folder, "trained");
        if (Directory.Exists(trained))
        {
            Directory.Delete(trained, recursive: true);
        }
    }

    /// <summary>Gives up if the window never gets as far as running this, or won't close.</summary>
    /// <param name="again">Whether the app has been checked and closed, and is now open again.</param>
    public static void StartWatching(bool again)
    {
        _again = again;
        new Thread(() =>
        {
            Thread.Sleep(Patience);
            Finish($"FAILED, still waiting for: {_waitingFor}", 1);
        }) { IsBackground = true }.Start();
    }

    protected override async Task OnAfterRenderAsync(bool firstRender)
    {
        if (!firstRender)
        {
            return;
        }

        foreach (var (what, script) in _again ? Again : First)
        {
            _waitingFor = what;
            while (!await IsTrue(script))
            {
                await Task.Delay(200);
            }

            Say($"ok: {what}");
        }

        if (_again)
        {
            Finish("It kept what it learnt.", 0);
        }

        _waitingFor = "the window to close";
        Say("The app works. Closing it.");
        Close();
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

    private static void Say(string message)
    {
        Console.WriteLine(message);
        Console.Out.Flush();
    }

    private static void Finish(string message, int code)
    {
        Say(message);
        Environment.Exit(code);
    }
}
