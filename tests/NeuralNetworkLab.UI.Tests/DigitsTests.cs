using Bunit;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public class DigitsTests
{
    [Fact]
    public void ADrawnFiveIsStillAFiveAfterALongRun()
    {
        // down the back, then round the bowl, leaning over: the page's settings without L2 call this a 3 by epoch 75
        var bowl = Enumerable.Range(0, 30).Select(i => (-120 + 260 * i / 29f) * MathF.PI / 180)
            .Select(a => (X: 0.25f + 0.33f * MathF.Cos(a), Y: 0.69f + 0.31f * MathF.Sin(a)));
        var five = new[] { (X: 0.55f, Y: 0f), (X: 0.08f, Y: 0f), (X: 0.04f, Y: 0.43f) }.Concat(bowl)
            .Select(p => (0.7f * p.X + 0.2f * p.Y, p.Y)).ToArray();

        using var digits = new DigitsState();
        for (var i = 0; i < 75; i++)
        {
            digits.Session.StepEpoch();
        }

        Assert.True(digits.Session.Current.TestAccuracy > 0.95);
        Assert.Equal(5, Dataset.Largest(digits.Session.Current.Network.Forward(DigitDrawing.ToImage([five]))));
    }

    [Fact]
    public async Task FiltersShowWhatTheyFoundInADrawing()
    {
        await using var context = new BunitContext();
        context.JSInterop.Mode = JSRuntimeMode.Loose;
        context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
        var digits = context.Services.GetRequiredService<DigitsState>();
        context.Services.GetRequiredService<LabState>().StartLesson(LessonLibrary.Find("filters"));
        var page = context.Render<DigitsPage>();
        page.WaitForAssertion(() => Assert.Equal(24, page.FindAll(".dg-weights img").Count));
        Assert.Contains("Step 1 of 4", page.Markup);
        Assert.Empty(page.FindAll(".dg-filters"));

        await page.InvokeAsync(() => page.Find("select[aria-label=Filters]").Change("1"));
        page.WaitForAssertion(() => Assert.Equal(4, page.FindAll(".dg-filters img").Count));
        Assert.Equal(4, digits.Session.Current.Network.Filters!.FilterCount);
        Assert.Contains("Draw a digit to see", page.Markup);

        await page.InvokeAsync(() => page.Find(".dp").PointerDown(new PointerEventArgs { OffsetX = 100, OffsetY = 40 }));
        await page.InvokeAsync(() => page.Find(".dp").PointerMove(new PointerEventArgs { OffsetX = 110, OffsetY = 180 }));
        page.WaitForAssertion(() => Assert.Equal(4, page.FindAll(".dg-map").Count));
    }

    [Fact]
    public async Task TheLessonOnReadingADigitNamesWhatIsOnThePage()
    {
        await using var context = new BunitContext();
        context.JSInterop.Mode = JSRuntimeMode.Loose;
        context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
        var digits = context.Services.GetRequiredService<DigitsState>();
        var lesson = LessonLibrary.Find("seven")!;
        context.Services.GetRequiredService<LabState>().StartLesson(lesson);
        for (var i = 0; i < 20; i++)
        {
            digits.Session.StepEpoch();
        }

        // a 7 with a bar across it, as the first step asks for
        digits.Strokes.Add([(0.31f, 0.27f), (0.67f, 0.27f), (0.58f, 0.49f), (0.47f, 0.83f)]);
        digits.Strokes.Add([(0.4f, 0.53f), (0.68f, 0.5f)]);
        var page = context.Render<DigitsPage>();
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".pp")));
        Assert.Contains("Step 1 of 5", page.Markup);
        Assert.Equal("7", page.Find(".dg-guess .nl-stat b").TextContent);
        var titles = page.FindAll(".nl-card-title").Select(t => t.TextContent).ToArray();
        foreach (var (step, title) in new[] { (1, "What each first-layer neuron looks for"), (2, "What pushed the 7 up or down") })
        {
            Assert.Contains(title, lesson.Steps[step].Task);
            Assert.Contains(title, titles);
        }
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 0)]
    [InlineData(2, 0)]
    [InlineData(0, 4)]
    [InlineData(1, 4)]
    public async Task ADrawingShowsWhatPushedEachDigit(int hidden, int filters)
    {
        await using var context = new BunitContext();
        context.JSInterop.Mode = JSRuntimeMode.Loose;
        context.Services.AddNeuralNetworkLabUI(Path.Combine(Path.GetTempPath(), "nnl-tests-none"));
        var digits = context.Services.GetRequiredService<DigitsState>();
        digits.Change(digits.Spec with { HiddenLayers = Enumerable.Repeat(digits.Spec.HiddenLayers[0], hidden).ToArray(), Filters = filters });
        digits.Session.StepEpoch();
        var before = digits.Session.Current.Network.Parameters.Select(p => p.Values.ToArray()).ToArray();

        var page = context.Render<DigitsPage>();
        page.WaitForAssertion(() => Assert.NotEmpty(page.FindAll(".dp")));
        Assert.Empty(page.FindAll(".pp"));
        Assert.Empty(page.FindAll(".bars-pick"));
        await page.InvokeAsync(() => page.Find(".dp").PointerDown(new PointerEventArgs { OffsetX = 100, OffsetY = 40 }));
        await page.InvokeAsync(() => page.Find(".dp").PointerMove(new PointerEventArgs { OffsetX = 110, OffsetY = 180 }));

        var network = digits.Session.Current.Network.Clone();
        var guess = Dataset.Largest(network.Forward(DigitDrawing.ToImage(digits.Strokes)));
        var other = (guess + 1) % 10;
        Assert.Contains($"What pushed the {guess} ", page.Find(".pp").TextContent);
        Assert.Contains($"its guess is {guess}.", page.Find(".pp-verdict").TextContent);
        Assert.Equal(Score(guess), page.Find(".pp-score").TextContent);
        Assert.Equal(filters > 0 ? 0 : hidden == 0 ? 10 : 24, page.FindAll(".dg-output").Count + page.FindAll(".dg-weights .dead").Count);

        await page.InvokeAsync(() => page.FindAll(".bars-pick")[other].Click());
        Assert.Contains($"What pushed the {other} ", page.Find(".pp").TextContent);
        Assert.Contains($"Its guess is {guess} because", page.Find(".pp-verdict").TextContent);
        Assert.Equal(Score(other), page.Find(".pp-score").TextContent);

        await page.InvokeAsync(() => page.FindAll(".bars-pick")[other].Click()); // again, to go back to its guess
        Assert.Contains($"What pushed the {guess} ", page.Find(".pp").TextContent);

        await page.InvokeAsync(() => page.FindAll("button").Single(b => b.TextContent == "Clear").Click());
        Assert.Empty(page.FindAll(".pp"));
        Assert.Equal(before, digits.Session.Current.Network.Parameters.Select(p => p.Values)); // asking isn't learning

        string Score(int digit) => network.Output.Sums[digit].ToString("+0.00;−0.00;0.00");
    }
}
