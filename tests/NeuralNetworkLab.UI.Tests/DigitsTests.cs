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
}
