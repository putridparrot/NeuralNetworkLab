using Bunit;
using Microsoft.AspNetCore.Components;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Services;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.UI.Tests;

public sealed class ComparePageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();
    private readonly string _folder = Directory.CreateTempSubdirectory("nnl-compare-").FullName;
    private readonly LabState _lab;
    private readonly ExperimentLibrary _library;
    private readonly CompareState _state;

    public ComparePageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(_folder);
        _lab = _context.Services.GetRequiredService<LabState>();
        _library = _context.Services.GetRequiredService<ExperimentLibrary>();
        _state = _context.Services.GetRequiredService<CompareState>();
        (_state.Seeds, _state.Epochs) = (3, 10);
    }

    public Task InitializeAsync() => Task.CompletedTask;

    public async Task DisposeAsync()
    {
        await _context.DisposeAsync();
        Directory.Delete(_folder, recursive: true);
    }

    private void Save(string name, ExperimentSpec spec) => Assert.Null(_library.Save(name, spec));

    private static void Run(IRenderedComponent<ComparePage> page)
    {
        page.InvokeAsync(() => page.FindAll("fluent-button").Single(b => b.TextContent.Trim() == "▶ Run").Click());
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".sw-verdict")), TimeSpan.FromSeconds(30));
        page.WaitForAssertion(() => Assert.True(page.Instance.IsUpToDate));
    }

    [Fact]
    public void WithNothingSavedItSaysHow()
    {
        var page = _context.Render<ComparePage>();
        Assert.Contains("nothing saved to compare yet", page.Find(".cp-none").TextContent);
        Assert.False(_state.CanStart);
    }

    [Fact]
    public void TwoSavedExperimentsAreTrainedAndEitherCanBeOpened()
    {
        Save("Deep", new ExperimentSpec());
        Save("Flat", new ExperimentSpec { HiddenLayers = [], Seed = 9 });
        var before = _lab.Session;
        var page = _context.Render<ComparePage>();
        var row = Assert.Single(page.FindAll(".cp-settings tbody tr"));
        Assert.Contains("Hidden layers", row.TextContent);
        page.InvokeAsync(() => page.Find("input[type=checkbox]").Change(true));
        page.WaitForAssertion(() => Assert.True(page.FindAll(".cp-settings tbody tr").Count > 15));

        Run(page);
        Assert.Contains("6 of 6 runs", page.Markup);
        Assert.Equal(6, page.FindAll(".sd-dot").Count);
        page.WaitForAssertion(() => Assert.Equal(2, page.FindAll(".cp-pictures .pv image").Count)); // what each learnt
        Assert.Single(page.FindAll(".lc")); // both on one chart
        Assert.Same(before, _lab.Session); // the Lab's own run isn't touched

        page.InvokeAsync(() => page.FindAll("button").Single(b => b.TextContent == "Open Flat in the Lab").Click());
        page.WaitForAssertion(() => Assert.Empty(_lab.Spec.HiddenLayers));
        Assert.Equal(9, _lab.Spec.Seed); // as it was saved, not with the other's seed
        Assert.EndsWith("/", _context.Services.GetRequiredService<NavigationManager>().Uri);
    }

    [Fact]
    public void DifferentLossesGetAChartEach()
    {
        Save("Cross", new ExperimentSpec());
        Save("Squared", new ExperimentSpec { Loss = LossKind.MeanSquaredError });
        var page = _context.Render<ComparePage>();
        Run(page);
        Assert.Equal(2, page.FindAll(".lc").Count);
        Assert.NotEmpty(page.FindAll(".cp-scales"));
        Assert.DoesNotContain(page.FindAll(".nl-chip"), b => b.TextContent == "Loss"); // it couldn't judge them by it
    }

    [Fact]
    public void ACurveAndAForecastWork()
    {
        var curve = new ExperimentSpec().WithProblem(ProblemKind.Sine);
        Save("A", curve);
        Save("B", curve with { LearningRate = 0.001f });
        var page = _context.Render<ComparePage>();
        Run(page);
        page.WaitForAssertion(() => Assert.Equal(2, page.FindAll(".cp-pictures .cv-curve").Count));

        var forecast = new ExperimentSpec().WithProblem(ProblemKind.Forecast);
        Save("A", forecast);
        Save("B", forecast with { Series = SeriesData.Example with { Changes = false } });
        page = _context.Render<ComparePage>(); // saved over since, so the old results go
        Assert.Null(_state.Run);
        Run(page);
        Assert.Contains("on average, in co2,", page.Markup);
        Assert.Empty(page.FindAll(".cp-pictures"));
    }

    [Fact]
    public void TheLabCanBeOneOfThemAndChoicesNeverMatch()
    {
        Save("Saved", new ExperimentSpec());
        _state.Refresh();
        Assert.Equal(("Saved", CompareState.FromLab), (_state.First.Name, _state.Second.Name));
        Assert.Contains("same settings", _state.Comparison!.WhyNot);
        Assert.False(_state.CanStart);

        _lab.Change(_lab.Spec with { LearningRate = 0.1f });
        _state.Refresh();
        Assert.True(_state.CanStart);
        _state.ChooseFirst(CompareState.FromLab); // on the other side already: they swap
        Assert.Equal((CompareState.FromLab, "Saved"), (_state.First.Name, _state.Second.Name));
        _state.ChooseFirst("Saved");
        Assert.Equal(("Saved", CompareState.FromLab), (_state.First.Name, _state.Second.Name));
    }

    [Fact]
    public async Task ResultsStayUntilTheyAreAboutSomethingElse()
    {
        Save("A", new ExperimentSpec());
        Save("B", new ExperimentSpec { LearningRate = 0.1f });
        _state.Refresh();
        await _state.StartAsync();
        var run = _state.Run;
        Assert.NotNull(run);
        _state.Refresh();
        Assert.Same(run, _state.Run); // only looked at another page
        _state.ChooseSecond(CompareState.FromLab);
        Assert.Null(_state.Run);
    }

    [Fact]
    public void ABrokenFileSaysSo()
    {
        Save("Good", new ExperimentSpec());
        File.WriteAllText(Path.Combine(_library.Folder, "Bad.json"), "not an experiment");
        var page = _context.Render<ComparePage>();
        Assert.Contains("Couldn't open Bad", page.Find("[role=alert]").TextContent);
        Assert.Empty(page.FindAll(".cp-settings"));
        Assert.False(_state.CanStart);
    }

    [Fact]
    public void DifferentProblemsAreNotScored()
    {
        Save("Ring", new ExperimentSpec());
        Save("Sine", new ExperimentSpec().WithProblem(ProblemKind.Sine));
        var page = _context.Render<ComparePage>();
        Assert.Contains("different problems", page.Find(".cp-why").TextContent);
        Assert.False(_state.CanStart);
    }
}
