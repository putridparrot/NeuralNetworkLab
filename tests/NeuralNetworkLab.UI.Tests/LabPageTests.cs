using AngleSharp.Dom;
using Bunit;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Concepts;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public sealed class LabPageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "nnl-tests-" + Guid.NewGuid().ToString("N"));
    private readonly LabState _lab;

    public LabPageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(_folder);
        _lab = _context.Services.GetRequiredService<LabState>();
    }

    public Task InitializeAsync() => Task.CompletedTask;

    public async Task DisposeAsync()
    {
        await _context.DisposeAsync();
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, recursive: true);
        }
    }

    private IRenderedComponent<LabPage> Open()
    {
        var page = _context.Render<LabPage>();
        Settle(page);
        return page;
    }

    // the page redraws itself as training moves on: wait for it, or it can replace a button between finding and clicking it
    // Asked on the renderer, where getting the pictures and drawing them cannot be caught half done.
    private static void Settle(IRenderedComponent<LabPage> page)
    {
        var settled = false;
        for (var i = 0; i < 1000 && !settled; i++)
        {
            page.InvokeAsync(() => settled = page.Instance.IsUpToDate).GetAwaiter().GetResult();
            if (!settled)
            {
                Thread.Sleep(5);
            }
        }

        Assert.True(settled, "The page never caught up.");
    }

    private static void Act(IRenderedComponent<LabPage> page, Action action)
    {
        Settle(page);
        action();
        page.InvokeAsync(() => { }).GetAwaiter().GetResult();
        Settle(page);
    }


    private static IElement Button(IRenderedComponent<LabPage> page, string text) =>
        page.FindAll("fluent-button, button").Single(b => b.TextContent.Trim() == text);

    [Fact]
    public void ATrainedNetworkCanBeAskedAndTakenAway()
    {
        _lab.Change(_lab.Spec.WithProblem(ProblemKind.NoisyLine) with { HiddenLayers = [] });
        _lab.Session.SetWeight(0, 0, 0, 0.7f);
        _lab.Session.SetWeight(0, 0, null, 0.1f);
        var page = Open();
        Assert.Empty(page.FindAll(".ui-answer"));
        Act(page, () => Button(page, "Use it").Click());
        Assert.Equal("y = 0.45", page.Find(".ui-answer").TextContent.Trim());
        Assert.Contains("0.7 × 0.5 + 0.1 = 0.45", page.Find(".ui-sums").TextContent);
        Assert.Empty(page.FindAll(".ui-outside"));

        Act(page, () => page.Find("input[aria-label='Value for x']").Input("2"));
        Assert.Equal("y = 1.5", page.Find(".ui-answer").TextContent.Trim());
        Assert.Single(page.FindAll(".ui-outside"));
        Act(page, () => page.Find("input[aria-label='Value for x']").Input(""));
        Assert.Empty(page.FindAll(".ui-answer"));

        // saving twice keeps both
        Act(page, () => Button(page, "Save C#").Click());
        Act(page, () => Button(page, "Save C#").Click());
        Act(page, () => Button(page, "Save JSON").Click());
        var files = Directory.GetFiles(Path.Combine(_folder, "exports")).Select(Path.GetFileName).Order(StringComparer.Ordinal);
        Assert.Equal(["StraightLine-2.cs", "StraightLine.cs", "StraightLine.json"], files);
    }

    [Fact]
    public void GoesBackToTheDefaultsAfterALesson()
    {
        _lab.StartLesson(LessonLibrary.Find("vanishing"));
        _lab.StartLesson(null);
        var page = Open();
        Act(page, () => page.Find("select[aria-label='Problem']").Change("Moons"));
        Assert.Equal(5, _lab.Spec.HiddenLayers.Count); // another problem keeps the lesson's network
        Assert.False(Button(page, "Back to defaults").HasAttribute("disabled"));

        Act(page, () => Button(page, "Back to defaults").Click());
        Assert.Equal(ProblemKind.Moons, _lab.Spec.Problem);
        Assert.True(_lab.Spec.IsSameAs(new Training.ExperimentSpec { Problem = ProblemKind.Moons }));
        Assert.Equal(0, _lab.Session.Current.Epoch);
        Assert.True(Button(page, "Back to defaults").HasAttribute("disabled"));
    }

    [Fact]
    public void EveryProblemCanBeUsed()
    {
        var page = Open();
        Act(page, () => Button(page, "Use it").Click());
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            Act(page, () => page.InvokeAsync(() => _lab.Change(_lab.Spec.WithProblem(problem))).GetAwaiter().GetResult());
            Assert.NotEmpty(page.Find(".ui-answer").TextContent.Trim());
            Assert.Contains("Predict(", page.Find(".ui-code").TextContent);
        }
    }

    [Fact]
    public void DrawsANeuronForEveryNeuron()
    {
        var page = Open();
        Assert.Equal(2, page.FindAll(".nd-input").Count);
        Assert.Equal(6 + 4 + 1, page.FindAll(".nd-neuron").Count);
        page.WaitForAssertion(() => Assert.Equal(2 + 11, page.FindAll(".nd-input image, .nd-neuron image").Count));
    }

    [Fact]
    public async Task TickingSkipConnectionsDrawsThem()
    {
        AngleSharp.Dom.IElement Box(IRenderedComponent<LabPage> p) => p.FindAll("label.nl-check").Single(l => l.TextContent.Contains("Skip connections")).QuerySelector("input")!;
        var page = Open();
        Assert.True(Box(page).HasAttribute("disabled")); // 6 neurons, then 4
        Act(page, () => page.InvokeAsync(() => _lab.Change(_lab.Spec with { HiddenLayers = [.. Enumerable.Repeat(new Networks.LayerSpec(3, ActivationKind.Tanh), 3)] })).GetAwaiter().GetResult());
        Assert.False(Box(page).HasAttribute("disabled"));
        Assert.Empty(page.FindAll(".nd-skip"));

        Act(page, () => Box(page).Change(true));
        Assert.True(_lab.Spec.Skips);
        Assert.Equal(2, page.FindAll(".nd-skip").Count);
        Act(page, () => Button(page, "Use it").Click());
        Assert.Contains("that skipped =", page.Find(".ui-sums").TextContent);

        var steps = _context.Render<StepsPage>();
        Assert.Contains("+ the input beside it", steps.Markup);
        await steps.InvokeAsync(() => steps.FindAll(".st-stage")[2].Click()); // waits its turn: the Lab page is refreshing too
        Assert.Contains("came straight past the next layer", steps.Markup);

        Act(page, () => Box(page).Change(false));
        Assert.Empty(page.FindAll(".nd-skip"));
    }

    [Fact]
    public void AddsAndRemovesNeuronsAndLayers()
    {
        var page = Open();
        Act(page, () => page.Find("button[aria-label='Add a neuron to hidden layer 1']").Click());
        Assert.Equal(7, _lab.Session.Current.Network.Layers[0].NeuronCount);
        Assert.Equal(12, page.FindAll(".nd-neuron").Count);

        Act(page, () => Button(page, "+ Hidden layer").Click());
        Assert.Equal(3, _lab.Spec.HiddenLayers.Count);

        Act(page, () => page.Find("button[aria-label='Remove hidden layer 1']").Click());
        Assert.Equal([4, 4], _lab.Spec.HiddenLayers.Select(l => l.Neurons));
        Assert.Equal(9, page.FindAll(".nd-neuron").Count);
    }

    [Fact]
    public void ChangesActivationsInputsAndProblem()
    {
        var page = Open();
        Act(page, () => page.Find("select[aria-label='Activation function of hidden layer 2']").Change("3"));
        Assert.Equal(ActivationKind.ReLU, _lab.Session.Current.Network.Layers[1].Activation);

        Act(page, () => page.FindAll(".nl-chip").Single(c => c.TextContent == "x₁x₂").Click());
        Assert.Equal(3, page.FindAll(".nd-input").Count);

        Act(page, () => page.Find("select[aria-label='Problem']").Change("Sine"));
        Assert.Equal(ProblemKind.Sine, _lab.Spec.Problem);
        Assert.Single(page.FindAll(".nd-input"));
        Assert.NotEmpty(page.FindAll(".cv-curve"));
    }

    [Fact]
    public void RunsPausesStepsAndResets()
    {
        var page = Open();
        Act(page, () => Button(page, "Step").Click());
        Assert.Equal(1, _lab.Session.Current.Steps);
        Act(page, () => Button(page, "Epoch").Click());
        Assert.Equal(1, _lab.Session.Current.Epoch);

        Button(page, "▶ Run").Click(); // not settled again until it is paused
        page.WaitForState(() => _lab.Session.Current.Epoch > 3, TimeSpan.FromSeconds(10));
        Act(page, () => Button(page, "⏸ Pause").Click());
        Assert.False(_lab.Session.IsRunning);

        Act(page, () => Button(page, "↺ Reset").Click());
        Assert.Equal(0, _lab.Session.Current.Steps);
    }

    [Fact]
    public void TheLearningRateChangesWithoutStartingOver()
    {
        var page = Open();
        Act(page, () => Button(page, "Epoch").Click());
        var session = _lab.Session;
        Act(page, () => page.Find("select[aria-label='Learning rate']").Change("9"));
        Assert.Equal(0.1f, _lab.Spec.LearningRate);
        Assert.Same(session, _lab.Session);
        Assert.Equal(1, _lab.Session.Current.Epoch);
    }

    [Fact]
    public void AWeightCanBeChangedByHand()
    {
        var page = Open();
        Act(page, () => page.FindAll(".nd-neuron")[2].Click());
        Assert.Contains("Hidden layer 1, neuron 3", page.Markup);
        Act(page, () => page.Find("input[aria-label='Weight from x₂']").Input("2.5"));
        Assert.Equal(2.5f, _lab.Session.Current.Network.Layers[0].Weights[2, 1]);

        // clicking a line opens the neuron it leads to
        Act(page, () => page.FindAll(".nd-edge-hit")[^1].Click());
        Assert.Contains("Output neuron", page.Markup);
    }

    [Fact]
    public void WarnsAboutZeroWeights()
    {
        var page = Open();
        Act(page, () => page.Find("select[aria-label='Starting weights']").Change("0"));
        Assert.Contains("Every neuron is a copy", page.Markup);
    }

    [Fact]
    public void KeepsARunToCompareWith()
    {
        var page = Open();
        Act(page, () => Button(page, "Epoch").Click());
        page.WaitForAssertion(() => Assert.False(Button(page, "Keep run").HasAttribute("disabled")));
        Act(page, () => Button(page, "Keep run").Click());
        Act(page, () => page.Find("select[aria-label='Learning rate']").Change("9"));
        Assert.Contains("Run 1 (test)", page.Markup);
        Assert.Contains("Learning rate: 0.01 → 0.1", page.Markup);
        Act(page, () => page.Find("button[aria-label='Remove Run 1 (test)']").Click());
        Assert.Empty(_lab.Kept);
    }

    [Fact]
    public void SavesAndOpensAnExperiment()
    {
        var page = Open();
        Act(page, () => page.Find("button[aria-label='Remove hidden layer 2']").Click());
        Act(page, () => Button(page, "Save or open").Click());
        Act(page, () => page.Find("input[aria-label='Experiment name']").Input("One layer"));
        Act(page, () => Button(page, "Save").Click());
        Act(page, () => Button(page, "+ Hidden layer").Click());
        Assert.Equal(2, _lab.Spec.HiddenLayers.Count);
        Act(page, () => Button(page, "One layer").Click());
        Assert.Single(_lab.Spec.HiddenLayers);
    }

    [Theory]
    [InlineData("../escape")]
    [InlineData("a/b")]
    [InlineData("..")]
    [InlineData(" ")]
    public void RefusesNamesThatArentFileNames(string name) =>
        Assert.NotNull(_context.Services.GetRequiredService<ExperimentLibrary>().Save(name, _lab.Spec));

    [Fact]
    public void TheTableCanBeEdited()
    {
        var page = Open();
        Act(page, () => page.Find("select[aria-label='Problem']").Change("Table"));
        Act(page, () => page.Find("input[aria-label='Row 1, column 4']").Change("1"));
        Assert.Equal(1, _lab.Spec.Table.Rows[0][3]);
        Act(page, () => page.Find("button[aria-label='One input more']").Click());
        Assert.Equal(4, page.FindAll(".nd-input").Count);
        Act(page, () => Button(page, "+ Row").Click());
        Assert.Equal(9, _lab.Session.Data.Train.Count);
    }

    [Fact]
    public void ALessonStartsWithTheIdeaAndThePictureSaysWhatItsColoursAre()
    {
        var lesson = LessonLibrary.Find("picture")!;
        _lab.StartLesson(lesson);
        var page = Open();
        Assert.Contains(lesson.Idea, page.Find(".lp-idea[open]").TextContent);
        Assert.Contains("Dots: the examples", page.Find(".pv-caption").TextContent);
        Act(page, () => page.Find(".pv-caption button").Click());
        Assert.Contains(ConceptLibrary.Get("picture").Summary, page.Find(".pv-caption .nl-explain-card").TextContent);

        Act(page, () => Button(page, "Next").Click()); // still there to look back at, but out of the way
        Assert.False(page.Find(".lp-idea").HasAttribute("open"));
    }

    [Fact]
    public void ALessonStepShowsItsFindingOnceDone()
    {
        _lab.StartLesson(LessonLibrary.Find("initialisation"));
        var page = Open();
        Assert.Contains("Step 1 of 3", page.Markup);
        Assert.DoesNotContain("What you're seeing", page.Markup);
        for (var i = 0; i < 50; i++)
        {
            _lab.Session.StepEpoch();
        }

        page.WaitForAssertion(() => Assert.Contains("What you're seeing", page.Markup), TimeSpan.FromSeconds(5));
        Act(page, () => Button(page, "Next").Click());
        Assert.Contains("Step 2 of 3", page.Markup);
        Assert.Equal(0, _lab.Session.Current.Epoch);
    }
}
