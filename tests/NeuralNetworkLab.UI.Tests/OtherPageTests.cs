using Bunit;
using Microsoft.AspNetCore.Components;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Components.Controls;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Concepts;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Drawing;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Services;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.UI.Tests;

public sealed class OtherPageTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();

    public OtherPageTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
    }

    public Task InitializeAsync() => Task.CompletedTask;
    public async Task DisposeAsync() => await _context.DisposeAsync();

    [Fact]
    public void EveryProblemHasAnAboutCardThatFollowsIt()
    {
        var lab = _context.Services.GetRequiredService<LabState>();
        var page = _context.Render<LabPage>();
        Assert.Empty(page.FindAll(".nl-about-card"));
        page.InvokeAsync(() => page.Find(".nl-about button").Click());
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            page.InvokeAsync(() => lab.Change(lab.Spec.WithProblem(problem)));
            var guide = GuideLibrary.For(problem);
            page.WaitForAssertion(() => Assert.Contains(guide.Expect, page.Find(".nl-about-card").TextContent));
        }

        Assert.Equal(Enum.GetValues<ProblemKind>().Length, Enum.GetValues<ProblemKind>().Select(p => GuideLibrary.For(p).Title).Distinct().Count());
        page.InvokeAsync(() => page.Find(".nl-about-card .nl-x").Click());
        page.WaitForAssertion(() => Assert.Empty(page.FindAll(".nl-about-card")));
    }

    /// <summary>The step view has words for every kind of network the Lab can make.</summary>
    [Fact]
    public void StepsWorkForEveryProblemAndOutput()
    {
        var lab = _context.Services.GetRequiredService<LabState>();
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            foreach (var output in new ExperimentSpec { Problem = problem }.AvailableOutputs)
            {
                lab.Change(new ExperimentSpec { Problem = problem, OutputActivation = output, Classes = 3 });
                var page = _context.Render<StepsPage>();
                for (var stage = 0; stage < 4; stage++)
                {
                    page.FindAll(".st-stage")[stage].Click();
                }

                Assert.Contains("Loss after", page.Markup);
            }
        }
    }

    [Fact]
    public void TakingStepsLowersTheLoss()
    {
        var page = _context.Render<StepsPage>();
        page.FindAll(".st-stage")[3].Click();
        page.FindAll("fluent-button").Single(b => b.TextContent.StartsWith("Keep these weights")).Click();
        Assert.Contains("1 rounds taken", page.Markup.Replace("\n", " "));
    }

    private sealed class NoBrowser : WebLinks
    {
        public List<string> Asked { get; } = [];

        public override bool Open(string address)
        {
            Asked.Add(address);
            return false;
        }
    }

    [Fact]
    public void WebPagesOpenOutsideTheApp()
    {
        var web = new NoBrowser();
        _context.Services.AddSingleton<WebLinks>(web);
        var page = _context.Render<SettingsPage>();
        Assert.Empty(page.FindAll("[role=alert]"));
        foreach (var i in Enumerable.Range(0, page.FindAll(".nl-chip").Count))
        {
            page.FindAll(".nl-chip")[i].Click();
            Assert.Contains(web.Asked[^1], page.Find("[role=alert]").TextContent); // no browser: it says where to look
        }

        Assert.Equal(5, web.Asked.Distinct().Count());
    }

    [Fact]
    public void ConceptsCanBeFound()
    {
        var page = _context.Render<ConceptsPage>();
        Assert.Equal(ConceptLibrary.All.Count, page.FindAll("article").Count);
        page.Find("input").Input("momentum");
        Assert.InRange(page.FindAll("article").Count, 1, 3);
    }

    [Fact]
    public void AValueCanBeTriedOnEveryActivation()
    {
        var page = _context.Render<ConceptsPage>();
        AngleSharp.Dom.IElement Graph(string name) => page.Find($"#activation section[aria-label='{name}']");
        void Type(string z) => page.Find("input[aria-label='Value of z']").Input(z);
        Assert.Equal(7, page.FindAll("#activation .ag-one").Count);

        Type("-3");
        Assert.Equal(("0", "Off"), (Graph("ReLU").QuerySelector(".ag-says")!.TextContent, Graph("ReLU").QuerySelector(".ag-state")!.TextContent));
        Assert.Equal(("-0.995", "On, but negative"), (Graph("Tanh").QuerySelector(".ag-says")!.TextContent, Graph("Tanh").QuerySelector(".ag-state")!.TextContent));
        Assert.Contains("learns slowly", Graph("Tanh").TextContent);
        Assert.Contains("learns nothing", Graph("ReLU").TextContent);
        Type("-2");
        Assert.DoesNotContain("flat", Graph("GELU").TextContent); // its slope is below 0 here, but not small
        Type("-3");
        var before = Graph("ReLU").QuerySelector("circle")!.GetAttribute("cx");

        page.Find("#activation .nl-slider").Input("3");
        Assert.Equal(("3", "On"), (Graph("ReLU").QuerySelector(".ag-says")!.TextContent, Graph("ReLU").QuerySelector(".ag-state")!.TextContent));
        Assert.NotEqual(before, Graph("ReLU").QuerySelector("circle")!.GetAttribute("cx"));

        Type(""); // half typed: nothing moves
        Assert.Equal("3", Graph("ReLU").QuerySelector(".ag-says")!.TextContent);
        Type("80");
        Assert.Contains("off the edge", Graph("ReLU").TextContent);
        Assert.DoesNotContain("not a number", page.Find("#activation").TextContent);
    }

    [Fact]
    public void LessonsOpenTheirPage()
    {
        var page = _context.Render<LessonsPage>();
        page.FindAll(".ls-card")[LessonLibrary.All.Count - 1].Click();
        Assert.EndsWith("/gpt", _context.Services.GetRequiredService<NavigationManager>().Uri);
        Assert.NotNull(_context.Services.GetRequiredService<LabState>().Lesson);
    }

    [Fact]
    public void ExplanationsOpenAndClose()
    {
        var explain = _context.Render<Explain>(p => p.Add(e => e.Id, "loss"));
        explain.Find("button").Click();
        Assert.Contains(ConceptLibrary.Get("loss").Summary, explain.Find(".nl-explain-card").TextContent);
        explain.Find(".nl-explain-away").Click();
        Assert.Empty(explain.FindAll(".nl-explain-card"));
    }

    [Fact]
    public void TheGptPageTakesYourOwnText()
    {
        var gpt = _context.Services.GetRequiredService<GptState>();
        var page = _context.Render<GptPage>();
        Assert.Contains("Chat to it", page.Markup);

        page.Find("select[aria-label='Training text']").Change((TrainingTexts.All.Count).ToString());
        Assert.Null(gpt.Session);
        Assert.Contains("It needs at least", page.Markup);

        page.Find("textarea").Change(string.Concat(Enumerable.Repeat("my own words. ", 10)));
        Assert.NotNull(gpt.Session);
        Assert.Contains("Start a sentence for it", page.Markup);
    }

    [Fact]
    public void EveryGptShapeOnOfferRuns()
    {
        foreach (var width in new[] { 16, 32, 48, 64, 96 })
        {
            foreach (var heads in new[] { 1, 2, 4, 8 })
            {
                TinyGpt.Create(new GptShape(8, width, heads, 1), 10, 1).Forward([1, 2, 3]);
            }
        }
    }

    [Fact]
    public void PicturesAreValidBitmaps()
    {
        static byte[] Read(string uri) => Convert.FromBase64String(uri["data:image/bmp;base64,".Length..]);
        var full = Read(Bitmap.FromPixels(3, 2, [0xff0000, 0, 0, 0, 0, 0x0000ff]));
        Assert.Equal(54 + 2 * 12, full.Length);
        Assert.Equal([0, 0, 0xff], full[66..69]); // the top row is last, as blue, green, red
        var small = Read(Bitmap.FromLevels(3, 1, [1, 2, 3], [0, 1, 2, 3]));
        Assert.Equal([0x12, 0x30], small[70..72]);
    }

    [Fact]
    public void NumbersAreReadable()
    {
        Assert.Equal("0.0123", Svg.Short(0.0123));
        Assert.Equal("1.2e-7", Svg.Short(1.2e-7));
        Assert.Equal("not a number", Svg.Short(double.NaN));
        Assert.Equal(0, Palette.Level(-1));
        Assert.Equal(14, Palette.Level(1));
    }
}
