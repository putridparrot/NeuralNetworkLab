using Bunit;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Services;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.UI.Tests;

/// <summary>Squeezing digits, learning to play, forecasting with a memory, and the lessons about them.</summary>
public sealed class NewPagesTests : IAsyncLifetime
{
    private readonly BunitContext _context = new();

    public NewPagesTests()
    {
        _context.JSInterop.Mode = JSRuntimeMode.Loose;
        _context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
    }

    public Task InitializeAsync() => Task.CompletedTask;
    public async Task DisposeAsync() => await _context.DisposeAsync();

    private T Get<T>() where T : notnull => _context.Services.GetRequiredService<T>();

    [Fact]
    public async Task TheMapDrawsFromAnyPlace()
    {
        var page = _context.Render<DigitMapPage>();
        page.WaitForAssertion(() => Assert.Equal(600, page.FindAll(".dm-digit").Count));
        Assert.Equal(20, page.FindAll(".dm-pairs img").Count);
        Get<DigitMapState>().Session.StepEpoch();
        page.WaitForAssertion(() => Assert.Equal("1", page.Find(".nl-stat b").TextContent));

        string? Here() => page.Find(".dm-map img").GetAttribute("src");
        var before = Here();
        await page.InvokeAsync(() => page.Find(".dm-map svg").PointerMove(new PointerEventArgs { OffsetX = 5, OffsetY = 5 }));
        Assert.NotEqual(before, Here());

        await page.InvokeAsync(() => page.Find(".dm-map svg").PointerMove(new PointerEventArgs { OffsetX = 435, OffsetY = 435 }));
        await page.InvokeAsync(() => page.Find("[aria-label='Pick out the 7s']").Click()); // a fourth takes the first one's place
        Assert.Equal([7, 1, 4], Get<DigitMapState>().Shown);
        await page.InvokeAsync(() => page.Find("[aria-label='Pick out the 1s']").Click());
        Assert.Equal([7, null, 4], Get<DigitMapState>().Shown);

        await page.InvokeAsync(() => page.Find(".dm-map svg").PointerMove(new PointerEventArgs { OffsetX = 200, OffsetY = 200 }));
        await page.InvokeAsync(() => page.Find("input[type=checkbox]").Change(true));
        page.WaitForAssertion(() => Assert.Single(page.FindAll(".dm-map image")));
        Assert.Empty(page.FindAll(".dm-digit"));
    }

    [Fact]
    public async Task ADrawingIsRedrawnAndMoreNumbersMeanNoMap()
    {
        var page = _context.Render<DigitMapPage>();
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".dp")));
        Assert.Empty(page.FindAll(".dm-own"));
        await page.InvokeAsync(() => page.Find(".dp").PointerDown(new PointerEventArgs { OffsetX = 100, OffsetY = 40 }));
        await page.InvokeAsync(() => page.Find(".dp").PointerMove(new PointerEventArgs { OffsetX = 110, OffsetY = 180 }));
        page.WaitForAssertion(() => Assert.Single(page.FindAll(".dm-own")));
        Assert.Equal(2, page.FindAll(".dm-draw img").Count);

        await page.InvokeAsync(() => page.Find("select[title^='How many numbers']").Change("3"));
        page.WaitForAssertion(() => Assert.Contains("No map with 8 numbers", page.Markup));
        Assert.Empty(page.FindAll(".dm-map"));
        Assert.Equal(8, Get<DigitMapState>().Session.Current.Network.Layers[1].NeuronCount);
        page.WaitForAssertion(() => Assert.Equal(2, page.FindAll(".dm-draw img").Count));
    }

    [Fact]
    public async Task TheGamePlaysAndLearns()
    {
        var game = Get<GameState>();
        var page = _context.Render<PlayPage>();
        string Board() => page.Find(".pl-game svg").GetAttribute("aria-label")!;
        var still = Board();
        await Task.Delay(600); // three turns, if it were playing
        Assert.Equal((still, "Paused"), (Board(), page.Find(".pl-result").TextContent));

        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Play without learning").Click());
        page.WaitForAssertion(() => Assert.Contains(page.Find(".pl-result").TextContent, new[] { "✓ Caught", "✗ Missed" })); // it gets to the end of a game
        Assert.Equal(0, game.Session.Current.Games);
        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Stop playing").Click());

        await page.InvokeAsync(() => page.Find(".nl-run").Click());
        still = Board();
        page.WaitForAssertion(() => Assert.NotEqual(still, Board()));
        await page.InvokeAsync(() => page.Find(".nl-run").Click());
        await Task.Delay(300);
        still = Board();
        await Task.Delay(600);
        Assert.Equal(still, Board()); // Pause stops the game too

        await page.InvokeAsync(game.Reset);
        game.Session.StepGame();
        page.WaitForAssertion(() => Assert.Equal("1", page.Find(".nl-stat b").TextContent));

        await page.InvokeAsync(() => page.Find("select[title^='How much a reward']").Change("0"));
        Assert.Equal((0, 1), (game.Spec.Future, game.Session.Current.Games)); // carries on
        await page.InvokeAsync(() => page.Find("select[title^='Neurons in each']").Change("0"));
        Assert.Equal((4, 0), (game.Session.Current.Network.Layers[0].NeuronCount, game.Session.Current.Games)); // starts again
    }

    [Fact]
    public async Task AForecastCanHaveAMemory()
    {
        var lab = Get<LabState>();
        lab.Change(lab.Spec.WithProblem(ProblemKind.Forecast));
        var page = _context.Render<LabPage>();
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll("select[title=Memory]")));
        Assert.Empty(page.FindAll(".mr-bar"));
        await page.InvokeAsync(() => page.Find("select[title=Memory]").Change("1"));
        Assert.Equal(4, lab.Spec.Memory);
        page.WaitForAssertion(() => Assert.Equal(12, page.FindAll(".mr-bar").Count));
        Assert.Equal(4, page.FindAll(".nd-input").Count);
        Assert.Contains("memory 4", page.Markup);

        await page.InvokeAsync(() => page.Find(".nd-neuron").Click());
        page.WaitForAssertion(() => Assert.Contains("Weight from memory 1", page.Markup));

        var steps = _context.Render<StepsPage>();
        Assert.Equal(12, steps.FindAll(".st-line").Count(l => l.TextContent.Contains("reads")));
        await steps.InvokeAsync(() => steps.FindAll(".st-stage")[2].Click()); // waits its turn: the Lab page is refreshing too
        Assert.Contains("backpropagation through time", steps.Markup);
        await steps.InvokeAsync(() => steps.FindAll(".st-stage")[3].Click());
        Assert.Contains("memory 1", steps.Markup);
    }

    [Fact]
    public void TheBackpropagationLessonUsesTheTinyNetwork()
    {
        var lab = Get<LabState>();
        lab.StartLesson(LessonLibrary.Find("backpropagation"));
        var page = _context.Render<StepsPage>();
        Assert.Contains("Step 1 of 5", page.Markup);
        Assert.Equal(3, page.FindAll(".st-line").Count); // two hidden neurons and an output
        page.FindAll(".st-stage")[2].Click();
        var delta = page.FindAll(".st-line b")[0].TextContent;
        Assert.All(page.FindAll(".st-line").Skip(1), l => Assert.Contains(delta, l.TextContent)); // the number the lesson says to look for
        page.FindAll(".st-stage")[3].Click();
        Assert.Contains("A little better", page.Markup);
    }

    [Fact]
    public async Task ItDrawsFromNoise()
    {
        var drawing = Get<DiffusionState>();
        Get<LabState>().StartLesson(LessonLibrary.Find("diffusion"));
        var page = _context.Render<DiffusionPage>();
        page.WaitForAssertion(() => Assert.Equal(20, page.FindAll(".df-ten img").Count));
        Assert.Contains("Step 1 of 5", page.Markup);
        string? Drawn() => page.FindAll(".df-watch img")[0].GetAttribute("src");

        var untrained = Drawn();
        await Task.Run(() => drawing.Session.Step(20));
        page.WaitForAssertion(() => Assert.NotEqual(untrained, Drawn()));

        await page.InvokeAsync(() => page.Find("select[title^='How many goes']").Change("2")); // five
        page.WaitForAssertion(() => Assert.Contains("5 of 5", page.Markup));
        await page.InvokeAsync(() => page.Find("input[title=Go]").Input("0"));
        page.WaitForAssertion(() => Assert.Contains("Nothing but noise", page.Markup));
        Assert.Single(page.FindAll(".df-none"));

        await page.InvokeAsync(() => page.Find("[aria-label='Draw a 7']").Click()); // plays from noise to the end, then stops
        Assert.Equal(7, drawing.Digit);
        page.WaitForAssertion(() => Assert.Contains("Finished", page.Markup));
        Assert.Contains(page.FindAll(".nl-chip"), b => b.TextContent == "Watch again");

        var seven = Drawn();
        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "Other noise").Click());
        page.WaitForAssertion(() => Assert.True(page.Markup.Contains("Finished") && Drawn() != seven));

        var noisy = page.FindAll(".df-learn img")[1].GetAttribute("src");
        await page.InvokeAsync(() => page.Find("input[title=Noise]").Input("50"));
        page.WaitForAssertion(() => Assert.NotEqual(noisy, page.FindAll(".df-learn img")[1].GetAttribute("src")));
    }

    [Fact]
    public async Task ItCanBeFooled()
    {
        var digits = Get<DigitsState>();
        Get<LabState>().StartLesson(LessonLibrary.Find("fool"));
        var page = _context.Render<FoolPage>();
        page.WaitForAssertion(() => Assert.Contains("nothing to fool yet", page.Markup));
        Assert.Contains("Step 1 of 5", page.Markup);
        Assert.Empty(page.FindAll(".fl-fooled"));

        await Task.Run(() =>
        {
            for (var i = 0; i < 5; i++)
            {
                digits.Session.StepEpoch();
            }
        });
        page.WaitForAssertion(() => Assert.Contains("It has had 5 epochs", page.Markup));
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".fl-fooled")));
        page.WaitForAssertion(() => Assert.Contains("It says 7", page.Find(".fl-pictures").TextContent));
        Assert.DoesNotContain("nothing to fool yet", page.Markup);

        await page.InvokeAsync(() => page.Find("[aria-label='Make it say 3']").Click());
        page.WaitForAssertion(() => Assert.Equal("Now it says 3", page.Find(".fl-says").TextContent));
        await page.InvokeAsync(() => page.Find("input[title='How much of the change']").Input("0"));
        page.WaitForAssertion(() => Assert.Equal("Now it says 7", page.Find(".fl-says").TextContent));
        Assert.Equal("0", page.Find(".fl-chances").TextContent); // no change at all, so none of them could

        await page.InvokeAsync(() => page.FindAll(".nl-chip").Single(b => b.TextContent == "My drawing").Click());
        page.WaitForAssertion(() => Assert.Contains("Draw a digit to change", page.Markup));
        await page.InvokeAsync(() => page.Find(".dp").PointerDown(new PointerEventArgs { OffsetX = 100, OffsetY = 40 }));
        await page.InvokeAsync(() => page.Find(".dp").PointerMove(new PointerEventArgs { OffsetX = 110, OffsetY = 180 }));
        page.WaitForAssertion(() => Assert.Equal(3, page.FindAll(".fl-pictures img").Count));
        Assert.DoesNotContain("really a", page.Markup); // nobody has said what it is
    }

    [Theory]
    [InlineData("redraw", typeof(DigitMapPage))]
    [InlineData("play", typeof(PlayPage))]
    [InlineData("remember", typeof(RecallPage))]
    public void LessonsShowOnTheirPages(string lesson, Type type)
    {
        Get<LabState>().StartLesson(LessonLibrary.Find(lesson));
        var page = _context.Render(b => { b.OpenComponent(0, type); b.CloseComponent(); });
        Assert.Contains("Step 1 of 4", page.Markup);
        Assert.Equal(LessonLibrary.Find(lesson)!.Page, type.GetCustomAttributes(false).OfType<Microsoft.AspNetCore.Components.RouteAttribute>().Single().Template);
    }
}
