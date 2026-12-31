using Bunit;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Memories;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

/// <summary>Remembering shapes, and the neurons on the Digits page that aren't in use.</summary>
public sealed class RecallPageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();

    public RecallPageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
    }

    public Task InitializeAsync() => Task.CompletedTask;
    public async Task DisposeAsync() => await _context.DisposeAsync();

    private T Get<T>() where T : notnull => _context.Services.GetRequiredService<T>();

    [Fact]
    public async Task ADamagedShapeIsRepaired()
    {
        var recall = Get<RecallState>();
        var page = _context.Render<RecallPage>();
        await page.InvokeAsync(() => page.Find("[aria-label='Put T on the grid']").Click());
        Assert.Contains("✓ T", page.Find(".rc-status").TextContent);

        foreach (var square in new[] { 0, 9, 30, 50 })
        {
            await page.InvokeAsync(() => page.FindAll(".rc-grid button")[square].Click(new MouseEventArgs())); // from the keyboard
        }

        Assert.Contains("Not settled", page.Find(".rc-status").TextContent);
        await page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent == "One neuron").Click());
        Assert.Equal(1, recall.Turns);
        await page.InvokeAsync(() => page.Find(".nl-run").Click());
        page.WaitForAssertion(() => Assert.Contains("✓ T", page.Find(".rc-status").TextContent), TimeSpan.FromSeconds(30));
        Assert.False(recall.IsRunning);
        Assert.Equal(Shape.Get("T").Squares, recall.Squares);
        Assert.True(recall.Energies[^1] < recall.Energies[0]);
    }

    [Fact]
    public async Task TheSumsAreForTheSquareYouPointAt()
    {
        var recall = Get<RecallState>();
        var page = _context.Render<RecallPage>();
        // the top left two squares: on in X, T and L alike, so they match in all three
        await page.InvokeAsync(() => page.FindAll(".rc-grid button")[0].PointerEnter(new PointerEventArgs()));
        Assert.Contains("match in 3 of 3 shapes, and differ in 0. Link: (3 − 0) ÷ 64 = 0.047", page.Find(".rc-link").TextContent);
        Assert.Contains("should be on, and it is", page.Find(".rc-pull").TextContent);
        await page.InvokeAsync(() => recall.Set(0, false));
        page.WaitForAssertion(() => Assert.Contains("should be on. It will change when its turn comes", page.Find(".rc-pull").TextContent));

        foreach (var shape in recall.Remembered)
        {
            await page.InvokeAsync(() => recall.Toggle(shape));
        }

        page.WaitForAssertion(() => Assert.Empty(page.FindAll(".rc-sum")));
    }

    [Fact]
    public async Task TooManyAlikeAreLost()
    {
        var page = _context.Render<RecallPage>();
        Assert.Empty(page.FindAll(".nl-advice"));
        foreach (var name in new[] { "Heart", "H" })
        {
            await page.InvokeAsync(() => page.Find($"[aria-label='Remember {name}']").Click());
        }

        Assert.Equal(("5", "4"), (page.Find(".rc-count").TextContent, page.Find(".rc-holding").TextContent));
        Assert.Single(page.FindAll(".rc-mark.lost"));
        Assert.Single(page.FindAll(".nl-advice"));
    }

    [Fact]
    public async Task YourOwnIsRememberedAndForgotten()
    {
        var recall = Get<RecallState>();
        var page = _context.Render<RecallPage>();
        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Clear").Click());
        Assert.NotNull(recall.WhyNotRemember);
        await page.InvokeAsync(() => page.FindAll(".rc-grid button")[0].PointerDown(new PointerEventArgs()));
        await page.InvokeAsync(() => page.FindAll(".rc-grid button")[1].PointerEnter(new PointerEventArgs { Buttons = 1 })); // dragged
        await page.InvokeAsync(() => page.FindAll(".rc-grid button")[2].PointerEnter(new PointerEventArgs())); // not dragged
        Assert.Equal([0, 1], Enumerable.Range(0, 64).Where(i => recall.Squares[i]));

        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Remember this").Click());
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll("[aria-label='Put Yours 1 on the grid']")));
        await page.InvokeAsync(() => page.Find("[aria-label='Remember Yours 1']").Click());
        page.WaitForAssertion(() => Assert.Empty(page.FindAll("[aria-label='Put Yours 1 on the grid']")));

        foreach (var shape in recall.Remembered)
        {
            await page.InvokeAsync(() => recall.Toggle(shape));
        }

        page.WaitForAssertion(() => Assert.Contains("It remembers nothing", page.Markup));
        Assert.Null(recall.Repaired);
    }

    [Fact]
    public async Task DigitsSaysWhichNeuronsAreNotInUse()
    {
        var digits = Get<DigitsState>();
        // with every weight at 0, no ReLU neuron ever switches on
        digits.Change(digits.Spec with { Initialiser = InitialiserKind.Zeros, HiddenLayers = [new LayerSpec(4, ActivationKind.ReLU)] });
        var page = _context.Render<DigitsPage>();
        page.WaitForAssertion(() => Assert.Equal(4, page.FindAll(".dg-weights figure").Count), TimeSpan.FromSeconds(10));
        Assert.Empty(page.FindAll(".dg-weights .dead")); // it hasn't been trained yet
        await Task.Run(digits.Session.StepEpoch);
        page.WaitForAssertion(() => Assert.Equal(4, page.FindAll(".dg-weights .dead").Count), TimeSpan.FromSeconds(10));
        Assert.Contains("4 neurons aren't in use", page.Find(".dg-dead").TextContent);
    }
}
