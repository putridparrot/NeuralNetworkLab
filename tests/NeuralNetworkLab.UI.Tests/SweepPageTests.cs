using Bunit;
using Microsoft.AspNetCore.Components;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Services;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.UI.Tests;

public sealed class SweepPageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();

    public SweepPageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
    }

    public Task InitializeAsync() => Task.CompletedTask;
    public async Task DisposeAsync() => await _context.DisposeAsync();

    [Fact]
    public void ASweepRunsAndItsWinnerCanBeUsed()
    {
        var state = _context.Services.GetRequiredService<SweepState>();
        var lab = _context.Services.GetRequiredService<LabState>();
        var before = lab.Session;
        state.Seeds = 3;
        state.Epochs = 10;
        var page = _context.Render<SweepPage>();
        Assert.Contains("4 values × 3 seeds = 12 runs", page.Markup);
        page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent.Trim() == "▶ Run").Click());
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".sw-verdict")), TimeSpan.FromSeconds(20));
        Assert.Contains("12 of 12 runs", page.Markup);
        Assert.Equal(12, page.FindAll(".sd-dot").Count);
        Assert.Same(before, lab.Session); // the Lab's own run isn't touched
        Assert.Equal(0.01f, lab.Spec.LearningRate);

        page.InvokeAsync(() => page.FindAll(".sd button").Single(b => b.TextContent == "Use 0.03").Click());
        page.WaitForAssertion(() => Assert.Equal(0.03f, lab.Spec.LearningRate));
        Assert.EndsWith("/", _context.Services.GetRequiredService<NavigationManager>().Uri);
    }

    [Fact]
    public void ValuesStayWithinWhatTheChartCanShow()
    {
        var state = _context.Services.GetRequiredService<SweepState>();
        foreach (var option in state.Options)
        {
            if (state.Chosen.All(c => c.Name != option.Name))
            {
                state.Toggle(option);
            }
        }

        Assert.Equal(SweepState.MostValues, state.Chosen.Count);
        while (state.Chosen.Count > 1)
        {
            state.Toggle(state.Chosen[0]);
        }

        Assert.False(state.CanStart);
        state.Toggle(state.Chosen[0]);
        Assert.Single(state.Chosen);

        // a setting that the Lab's experiment no longer has
        state.Kind = SweepKind.Noise;
        var lab = _context.Services.GetRequiredService<LabState>();
        lab.Change(lab.Spec.WithProblem(ProblemKind.GateXor));
        Assert.Equal(SweepKind.LearningRate, state.Kind);
        Assert.True(state.CanStart);
    }

    [Fact]
    public void DigitsCanBeSwept()
    {
        var state = _context.Services.GetRequiredService<SweepState>();
        state.OnDigits = true;
        state.Kind = SweepKind.L2;
        Assert.DoesNotContain(SweepKind.Points, state.Kinds);
        Assert.Contains(state.Chosen, c => c.Name == "0.001"); // what the page is set to
        state.Seeds = 3;
        state.Epochs = 1;
        var page = _context.Render<SweepPage>();
        page.InvokeAsync(state.StartAsync);
        page.WaitForAssertion(() => Assert.Contains("12 of 12 runs", page.Markup), TimeSpan.FromSeconds(60));
        Assert.All(state.Current!.Runs, r => Assert.InRange(r.Right!.Value, 0.5, 1));
        Assert.Equal("/digits", state.Use(state.Current, 0));
    }
}
