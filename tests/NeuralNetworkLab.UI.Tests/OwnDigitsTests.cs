using Bunit;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using NeuralNetworkLab.Components.Pages;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public sealed class OwnDigitsTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), $"nnl-digits-{Guid.NewGuid():N}");

    private string FilePath => Path.Combine(_folder, "digits.json");

    public void Dispose()
    {
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, recursive: true);
        }
    }

    [Fact]
    public void AMisreadFiveIsLearntFromAFewDrawings()
    {
        using var digits = new DigitsState();
        for (var i = 0; i < 20; i++)
        {
            digits.Session.StepEpoch();
        }

        var before = digits.Session.Current;
        var unseen = Enumerable.Range(0, 20).Select(i => Five(100 + i)).ToArray();
        int Right() => unseen.Count(f => Dataset.Largest(digits.Session.Current.Network.Forward(DigitDrawing.ToImage(f))) == 5);
        Assert.InRange(Right(), 0, 5); // nearly all taken for 0s

        for (var i = 0; i < 3; i++)
        {
            digits.Own.Add(5, Five(i));
        }

        Assert.Equal(before.Epoch, digits.Session.Current.Epoch); // carries on rather than starting again
        Assert.Equal(before.TestAccuracy, digits.Session.Current.TestAccuracy);
        for (var i = 0; i < 5; i++)
        {
            digits.Session.StepEpoch();
        }

        Assert.InRange(Right(), 17, 20);
        Assert.True(digits.Session.Current.TestAccuracy > before.TestAccuracy - 0.02);
        Assert.Equal(3823, digits.Session.Data.Train.Count); // so the training score is for the real digits alone

        digits.Reset();
        Assert.Equal(3, digits.Own.All.Count);
        Assert.Equal(3823 + 3 * OwnDigits.Times, digits.Data.Train.Count);
    }

    [Fact]
    public void TheyAreKeptUntilRemoved()
    {
        var own = new OwnDigits(FilePath);
        var three = own.Add(3, Five(0))!;
        own.Add(8, Five(1));
        own.Add(5, Five(0), instead: three); // said the wrong number at first
        Assert.Equal([8, 5], own.All.Select(d => d.Digit));

        var again = new OwnDigits(FilePath);
        Assert.DoesNotContain("Example", File.ReadAllText(FilePath));
        Assert.Equal([8, 5], again.All.Select(d => d.Digit));
        Assert.Equal(own.Examples[1].Inputs, again.Examples[1].Inputs);
        again.Remove(again.All[0]);
        Assert.Equal(5, Assert.Single(new OwnDigits(FilePath).All).Digit);
        again.Clear();
        Assert.Empty(new OwnDigits(FilePath).All);
    }

    [Fact]
    public void ThereIsALimit()
    {
        var own = new OwnDigits();
        OwnDigit? last = null;
        for (var i = 0; i < OwnDigits.Most; i++)
        {
            last = own.Add(5, Five(0));
        }

        Assert.Null(own.Add(5, Five(0)));
        Assert.NotNull(own.Add(6, Five(0), instead: last));
        Assert.Equal(OwnDigits.Most, own.All.Count);
    }

    [Fact]
    public void AFileThatCannotBeReadIsPutAside()
    {
        Directory.CreateDirectory(_folder);
        File.WriteAllText(FilePath, "not json");
        var own = new OwnDigits(FilePath);
        Assert.Empty(own.All);
        Assert.NotNull(own.Error);
        Assert.Equal("not json", File.ReadAllText(FilePath + ".bad"));

        File.WriteAllText(FilePath, """[null, {"Digit":12,"Strokes":[[0,0]]}, {"Digit":4}, {"Digit":4,"Strokes":[[0.1]]}, {"Digit":7,"Strokes":[[0.1,0.1,0.5,0.5]]}]""");
        Assert.Equal(7, Assert.Single(new OwnDigits(FilePath).All).Digit);
    }

    [Fact]
    public async Task ThePageLearnsFromADrawing()
    {
        await using var context = new BunitContext();
        context.JSInterop.Mode = JSRuntimeMode.Loose;
        context.Services.AddNeuralNetworkLabUI(_folder);
        var own = context.Services.GetRequiredService<OwnDigits>();
        var page = context.Render<DigitsPage>();
        page.WaitForAssertion(() => Assert.True(page.Find("[aria-label=\"It's a 5\"]").HasAttribute("disabled")));

        await page.InvokeAsync(() => page.Find(".dp").PointerDown(new PointerEventArgs { OffsetX = 100, OffsetY = 40 }));
        await page.InvokeAsync(() => page.Find(".dp").PointerMove(new PointerEventArgs { OffsetX = 110, OffsetY = 180 }));
        await page.InvokeAsync(() => page.Find("[aria-label=\"It's a 5\"]").ClickAsync(new MouseEventArgs()));
        await page.InvokeAsync(() => page.Find("[aria-label=\"It's a 1\"]").ClickAsync(new MouseEventArgs())); // a slip put right
        Assert.Equal(1, Assert.Single(own.All).Digit);
        page.WaitForAssertion(() => Assert.Single(page.FindAll(".dg-own figure")));
        Assert.Contains("Added as a 1", page.Markup);

        AngleSharp.Dom.IElement All() => page.FindAll(".nl-chip").Single(b => b.TextContent.Contains("remove", StringComparison.OrdinalIgnoreCase));
        await page.InvokeAsync(() => All().ClickAsync(new MouseEventArgs()));
        Assert.Single(own.All); // asks first
        await page.InvokeAsync(() => All().ClickAsync(new MouseEventArgs()));
        Assert.Empty(own.All);
        page.WaitForAssertion(() => Assert.Empty(page.FindAll(".dg-own")));
    }

    /// <summary>A 5 with a short top and a tail that curls right round, which it takes for a 0. Each seed wobbles its own way.</summary>
    private static (float X, float Y)[][] Five(int seed)
    {
        var random = new Random(seed);
        float Wobble() => (random.NextSingle() - 0.5f) * 0.05f;
        var bowl = Enumerable.Range(0, 17).Select(i => (-120 + 20 * i) * MathF.PI / 180)
            .Select(a => (0.45f + 0.26f * MathF.Cos(a) + Wobble() / 3, 0.585f + 0.265f * MathF.Sin(a) + Wobble() / 3));
        return [[(0.5f + Wobble(), 0.15f + Wobble()), (0.38f + Wobble(), 0.15f + Wobble()), (0.37f + Wobble(), 0.36f + Wobble()), .. bowl]];
    }
}
