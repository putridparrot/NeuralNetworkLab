using System.Runtime.CompilerServices;
using Bunit;

namespace NeuralNetworkLab.UI.Tests;

internal static class Patience
{
    /// <summary>
    /// How long a test waits for a page to change, unless it says otherwise. bUnit's own second isn't always enough on a
    /// busy machine. Nothing takes longer for it: a test carries on as soon as the page has changed.
    /// </summary>
    [ModuleInitializer]
    internal static void WaitLonger() => BunitContext.DefaultWaitTimeout = TimeSpan.FromSeconds(10);
}
